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
import heapq
import json
import pathlib
import time
from collections.abc import Iterable, Iterator

import av
import zmq

from lib.contracts import Frame, FrameHeader, FrameMessage
from lib.transport import GapDetector, unpack
from server.ingest.receiver import subscribe

ROOT = pathlib.Path(__file__).resolve().parents[2]
HEADER_FIELDS = [field.name for field in dataclasses.fields(FrameHeader)]


# ---- sources: live and replay yield the same FrameMessages ----


def live(socket: zmq.Socket) -> Iterator[FrameMessage]:
    while True:
        yield unpack(socket.recv_multipart())


def replay(session: pathlib.Path) -> Iterator[FrameMessage]:
    """Every recorded frame in the folder, all cameras merged in the order they arrived live.

    Each Pi's sensor timestamps are on its own kernel clock, so they can't order two cameras.
    ponytail: Pi SD-card recordings carry no arrival order, so two of them still merge by sensor
    time; order those by server time once stage 2 (#13) can convert it.
    """
    streams = [_read_recording(jsonl) for jsonl in sorted(pathlib.Path(session).glob("*.jsonl"))]
    for _, message in heapq.merge(*streams, key=lambda ordered: ordered[0]):
        yield message


def read_recording(jsonl: pathlib.Path) -> Iterator[FrameMessage]:
    """One camera recording (<stem>.jsonl + <stem>.h264), from the server or a Pi."""
    return (message for _, message in _read_recording(jsonl))


def _read_recording(jsonl: pathlib.Path) -> Iterator[tuple[int, FrameMessage]]:
    with open(jsonl) as lines, open(jsonl.with_suffix(".h264"), "rb") as h264:
        for line in lines:
            saved = json.loads(line)
            payload = h264.read(saved["size"])
            if saved["sensor_timestamp_ns"] is None:  # Pi frame with no metadata: skip it
                continue
            header = FrameHeader.from_dict({k: saved[k] for k in HEADER_FIELDS})
            yield saved.get("arrival", header.sensor_timestamp_ns), FrameMessage(header, payload)


# ---- recording ----


class SessionRecorder:
    """Writes each camera's raw H.264 and header lines into one session folder."""

    def __init__(self, folder: pathlib.Path):
        self.folder = pathlib.Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.files = {}
        self.arrivals = 0  # one count across cameras, so replay can restore the live order

    def write(self, message: FrameMessage):
        camera = message.header.camera_id
        if camera not in self.files:
            self.files[camera] = (
                open(self.folder / f"{camera}.h264", "wb"),
                open(self.folder / f"{camera}.jsonl", "w"),
            )
        h264, jsonl = self.files[camera]
        h264.write(message.payload)
        saved = {**message.header.as_dict(), "size": len(message.payload), "arrival": self.arrivals}
        jsonl.write(json.dumps(saved) + "\n")
        self.arrivals += 1

    def close(self, counts: dict):
        for h264, jsonl in self.files.values():
            h264.close()
            jsonl.close()
        (self.folder / "session.json").write_text(json.dumps(counts, indent=1))


# ---- decoding ----


def is_keyframe(payload: bytes) -> bool:
    """True if the H.264 access unit holds an IDR slice (NAL type 5) or SPS (type 7)."""
    i = payload.find(b"\x00\x00\x01")
    while i != -1 and i + 3 < len(payload):
        if payload[i + 3] & 0x1F in (5, 7):
            return True
        i = payload.find(b"\x00\x00\x01", i + 3)
    return False


class Decoder:
    """One camera's H.264 decoder. Waits for a keyframe at the start and after every gap:
    a P-frame that refers to a lost frame decodes into a corrupted image."""

    def __init__(self):
        self.codec = av.CodecContext.create("h264", "r")
        self.headers = {}  # frame_number -> header; the decoder hands pts back on its frame
        self.waiting = True
        self.skipped = 0

    def wait_for_keyframe(self):
        self.waiting = True

    def decode(self, message: FrameMessage) -> list[Frame]:
        if self.waiting and not is_keyframe(message.payload):
            self.skipped += 1
            return []
        self.waiting = False
        packet = av.Packet(message.payload)
        packet.pts = message.header.frame_number
        self.headers[message.header.frame_number] = message.header
        try:
            return self._frames(self.codec.decode(packet))
        except av.error.InvalidDataError:
            self.skipped += 1
            self.headers.pop(message.header.frame_number, None)
            self.wait_for_keyframe()
            return []

    def flush(self) -> list[Frame]:
        return self._frames(self.codec.decode(None))

    def _frames(self, decoded) -> list[Frame]:
        frames = []
        for f in decoded:
            header = self.headers.pop(f.pts, None)
            if header is not None:  # no header means we can't time the frame: drop it
                # The Pi encodes Rec.709 but the stream doesn't say so, and the decoder would assume
                # BT.601: colours (the ball's yellow too) would come out slightly green.
                image = f.reformat(format="bgr24", src_colorspace="ITU709", dst_colorspace="ITU709")
                frames.append(Frame(header=header, image=image.to_ndarray()))
        return frames


# ---- buffer ----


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
        while frames[-1].header.sensor_timestamp_ns - frames[0].header.sensor_timestamp_ns > (
            self.span_ns
        ):
            frames.popleft()

    def between(self, camera: str, t0_ns: int, t1_ns: int) -> list[Frame]:
        """Frames from one camera with t0_ns <= sensor timestamp <= t1_ns."""
        return [f for f in self.frames[camera] if t0_ns <= f.header.sensor_timestamp_ns <= t1_ns]


# ---- the shared path ----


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


# ---- command line ----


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
