"""Wire format for frames from a Pi to the server (architecture §5, issue #5).

One ZeroMQ multipart message per frame:
    part 1: FrameHeader as UTF-8 JSON
    part 2: H.264 payload, raw bytes (not base64, which would add a third to every frame)
"""

import json

from common.contracts import FrameHeader, FrameMessage


def pack(header: FrameHeader, payload: bytes) -> list[bytes]:
    return [json.dumps(header.as_dict()).encode(), payload]


def unpack(parts: list[bytes]) -> FrameMessage:
    header_json, payload = parts
    return FrameMessage(header=FrameHeader.from_dict(json.loads(header_json)), payload=payload)


class GapDetector:
    """Tracks frame_number per camera to spot frames lost on the network.

    The first frame seen from a camera is never a gap: the receiver may have joined mid-stream.
    """

    def __init__(self):
        self.last: dict[str, int] = {}

    def missing(self, header: FrameHeader) -> int:
        """Frames lost just before this one. Negative means the node restarted its count."""
        previous = self.last.get(header.camera_id)
        self.last[header.camera_id] = header.frame_number
        return 0 if previous is None else header.frame_number - previous - 1
