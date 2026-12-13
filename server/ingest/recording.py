import dataclasses
import heapq
import json
import pathlib
from collections.abc import Iterator

from lib.contracts import FrameHeader, FrameMessage

HEADER_FIELDS = [field.name for field in dataclasses.fields(FrameHeader)]  # older ones lack some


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
            header = FrameHeader.from_dict({k: saved[k] for k in HEADER_FIELDS if k in saved})
            yield saved.get("arrival", header.sensor_timestamp_ns), FrameMessage(header, payload)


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
