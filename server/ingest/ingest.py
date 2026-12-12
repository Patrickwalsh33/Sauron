"""Stage 1 ingest: receive both cameras, record, decode, buffer (architecture §7 stage 1, #9).

    python main.py ingest tcp://<left-pi>:5555 tcp://<right-pi>:5555    # live: record a session
    python main.py ingest --replay data/sessions/<session>               # offline, same code path

Live and replay both produce FrameMessages; everything after that (gap check, decode, buffer) is
the same code. A session folder holds, per camera, <camera>.h264 plus <camera>.jsonl (one header
line per frame with its byte size): the same format the Pi writes to its SD card, so a Pi
recording replays here too. session.json gets the per-camera counts at the end.
"""

import argparse
import collections
import dataclasses
import pathlib
import time
from collections.abc import Iterable, Iterator

import zmq

from lib.contracts import Frame, FrameMessage
from lib.transport import GapDetector, unpack
from server.ingest.decoder import Decoder
from server.ingest.decoder import is_keyframe as is_keyframe
from server.ingest.receiver import subscribe
from server.ingest.recording import SessionRecorder, read_recording, replay
from server.ingest.recording import _read_recording as _read_recording

ROOT = pathlib.Path(__file__).resolve().parents[2]


def live(socket: zmq.Socket) -> Iterator[FrameMessage]:
    while True:
        yield unpack(socket.recv_multipart())


class FrameBuffer:
    """The last `seconds` of decoded frames per camera, in sensor-time order.

    ponytail: holds decoded images (~3.8 MB each), so 4 s x 46 fps x 2 cameras is ~1.4 GB.
    If memory gets tight, buffer the encoded messages instead and decode a window on demand.
    """

    def __init__(self, seconds: float):
        self.span_ns = int(seconds * 1e9)
        self.frames = collections.defaultdict(collections.deque)

    def add(self, frame: Frame):
        frames = self.frames[frame.header.camera_id]
        frames.append(frame)
        oldest_allowed_ns = frame.header.sensor_timestamp_ns - self.span_ns
        while frames[0].header.sensor_timestamp_ns < oldest_allowed_ns:
            frames.popleft()

    def between(self, camera: str, t0_ns: int, t1_ns: int) -> list[Frame]:
        """Frames from one camera with t0_ns <= sensor timestamp <= t1_ns."""
        return [f for f in self.frames[camera] if t0_ns <= f.header.sensor_timestamp_ns <= t1_ns]


@dataclasses.dataclass
class CameraCounts:
    received: int = 0
    lost: int = 0  # frame_number gaps
    skipped: int = 0  # received but not decodable (before a keyframe, or corrupt)
    decoded: int = 0


def ingest(
    messages: Iterable[FrameMessage],
    recorder: SessionRecorder | None = None,
    buffer: FrameBuffer | None = None,
    counts: dict | None = None,
) -> Iterator[Frame]:
    """Record, gap-check, decode and buffer each message; yield decoded frames.

    ponytail: one thread does it all; SUB's queue absorbs short decode spikes and anything
    beyond shows up as frame_number gaps. Split recording onto its own thread if gaps appear.
    """
    counts = {} if counts is None else counts
    gaps = GapDetector()
    decoders = collections.defaultdict(Decoder)
    for message in messages:
        camera = message.header.camera_id
        c = counts.setdefault(camera, CameraCounts())
        c.received += 1
        if recorder is not None:
            recorder.write(message)
        missing = gaps.missing(message.header)
        if missing:  # lost frames, or the Pi restarted: next P-frames are undecodable
            c.lost += max(missing, 0)
            decoders[camera].wait_for_keyframe()
        for frame in decoders[camera].decode(message):
            yield from _keep(frame, buffer, c)
        c.skipped = decoders[camera].skipped
    for camera, decoder in decoders.items():
        for frame in decoder.flush():
            yield from _keep(frame, buffer, counts[camera])


def _keep(frame, buffer, c):
    c.decoded += 1
    if buffer is not None:
        buffer.add(frame)
    yield frame


def frames_from(path: pathlib.Path) -> Iterator[Frame]:
    """Decoded frames from one <stem>.jsonl recording or a whole session folder."""
    path = pathlib.Path(path)
    messages = read_recording(path) if path.suffix == ".jsonl" else replay(path)
    return ingest(messages)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("endpoints", nargs="*", help="Pi streams, e.g. tcp://pi-left.local:5555")
    p.add_argument("--replay", type=pathlib.Path, help="session folder to run offline instead")
    p.add_argument("--out", type=pathlib.Path, default=ROOT / "data" / "sessions")
    p.add_argument("--buffer-seconds", type=float, default=4.0)
    args = p.parse_args()
    if bool(args.endpoints) == bool(args.replay):
        p.error("give either Pi endpoints or --replay")

    counts: dict[str, CameraCounts] = {}
    recorder = None
    if args.replay:
        messages = replay(args.replay)
        print(f"replaying {args.replay}")
    else:
        recorder = SessionRecorder(args.out / time.strftime("%Y%m%d_%H%M%S"))
        messages = live(subscribe(args.endpoints))
        print(f"recording to {recorder.folder} (Ctrl-C to stop)")
    buffer = FrameBuffer(args.buffer_seconds)

    started = last_print = time.monotonic()
    try:
        for _ in ingest(messages, recorder, buffer, counts):
            if not args.replay and time.monotonic() - last_print >= 1:
                last_print = time.monotonic()
                print("  ".join(f"{cam}: {vars(c)}" for cam, c in sorted(counts.items())))
    except KeyboardInterrupt:
        pass
    summary = {cam: vars(c) for cam, c in sorted(counts.items())}
    summary["seconds"] = round(time.monotonic() - started, 1)
    if recorder is not None:
        recorder.close(summary)
    for cam, c in sorted(counts.items()):
        print(
            f"{cam}: received {c.received}, lost {c.lost}, skipped {c.skipped}, decoded {c.decoded}"
        )
