"""Test receiver for the Pi frame stream: prints headers and flags lost frames (issue #5).

    python -m server.ingest.receiver tcp://<left-pi>:5555 tcp://<right-pi>:5555

Prints one header line per camera per second (--every) and every gap. Ctrl-C prints a summary.
Stage 1 ingest (server/ingest/ingest.py, #9) reuses subscribe(); this stays as a quick probe.
"""

import argparse
import collections
from collections.abc import Iterator

import zmq

from lib.contracts import FrameMessage
from lib.transport import GapDetector, unpack


def subscribe(endpoints: list[str], context: zmq.Context | None = None) -> zmq.Socket:
    """One SUB socket connected to every Pi; ZeroMQ reconnects on its own if a Pi restarts.

    A SUB never sends, so a Pi that loses power leaves a dead TCP connection the Mac never
    notices. TCP keepalive drops it within ~5 s and ZeroMQ reconnects. Not ZMTP heartbeats: with
    the receive queue full they trip a libzmq assertion that kills the server (2026-12-12).

    RCVHWM: at most about 1 s of frames wait here. A server that falls behind drops frames (the
    picture skips to the next keyframe, 0.26 s) instead of showing ever older ones.
    """
    socket = (context or zmq.Context.instance()).socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE, b"")
    socket.setsockopt(zmq.RCVHWM, 50)
    socket.setsockopt(zmq.TCP_KEEPALIVE, 1)
    socket.setsockopt(zmq.TCP_KEEPALIVE_IDLE, 2)
    socket.setsockopt(zmq.TCP_KEEPALIVE_INTVL, 1)
    socket.setsockopt(zmq.TCP_KEEPALIVE_CNT, 3)
    for endpoint in endpoints:
        socket.connect(endpoint)
    return socket


def receive(socket: zmq.Socket) -> Iterator[tuple[FrameMessage, int]]:
    """Yield (frame, frames lost just before it) forever."""
    gaps = GapDetector()
    while True:
        message = unpack(socket.recv_multipart())
        yield message, gaps.missing(message.header)


def describe(message: FrameMessage) -> str:
    h = message.header
    return (
        f"{h.camera_id:<10} #{h.frame_number:07d}  t={h.sensor_timestamp_ns} ns  "
        f"exp={h.exposure_us} us  dur={h.frame_duration_us} us  "
        f"{len(message.payload) / 1024:.1f} KB"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("endpoints", nargs="+", help="e.g. tcp://pi-left.local:5555")
    p.add_argument("--every", type=int, default=46, help="print every Nth header per camera")
    args = p.parse_args()

    received = collections.Counter()
    lost = collections.Counter()
    try:
        for message, missing in receive(subscribe(args.endpoints)):
            camera = message.header.camera_id
            received[camera] += 1
            if missing > 0:
                lost[camera] += missing
                print(
                    f"GAP  {camera}: {missing} frame(s) lost before #{message.header.frame_number}"
                )
            elif missing < 0:
                print(f"RESTART  {camera}: frame_number went back to {message.header.frame_number}")
            if (received[camera] - 1) % args.every == 0:
                print(describe(message))
    except KeyboardInterrupt:
        pass
    for camera in sorted(received):
        print(f"{camera}: received {received[camera]}, lost {lost[camera]}")


if __name__ == "__main__":
    main()
