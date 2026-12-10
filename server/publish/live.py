"""Live camera pictures for the umpire screens: Pi streams in, the newest JPEG per camera out.

The umpire server subscribes to the Pis itself (PUB/SUB lets it listen next to `main.py ingest`),
decodes with stage 1's code and keeps only the newest small JPEG per camera, which
/cameras/<left|right>/live.mjpg sends to every screen.

ponytail: one picture in EVERY_NTH frames, LIVE_WIDTH_PX wide: enough to see the court, and cheap
enough to sit beside the judging. Raise both if the live view ever needs full detail.
"""

import threading
from collections.abc import Iterable

import cv2

from lib.contracts import Frame
from server.ingest.ingest import ingest, live
from server.ingest.receiver import subscribe

EVERY_NTH = 3  # 46 fps in, about 15 pictures a second out
LIVE_WIDTH_PX = 640
JPEG_QUALITY = 70


class LiveCameras:
    """The newest JPEG per side ("left", "right"); screens wait on `changed` for the next one."""

    def __init__(self):
        self.pictures: dict[str, bytes] = {}
        self.changed = threading.Condition()

    def put(self, side: str, jpeg: bytes):
        with self.changed:
            self.pictures[side] = jpeg
            self.changed.notify_all()

    def show(self, frames: Iterable[Frame]):
        """Turn decoded frames into pictures; runs until the frames stop."""
        for frame in frames:
            if frame.header.frame_number % EVERY_NTH:
                continue
            height, width = frame.image.shape[:2]
            small = cv2.resize(frame.image, (LIVE_WIDTH_PX, round(height * LIVE_WIDTH_PX / width)))
            is_encoded, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if is_encoded:
                self.put(frame.header.camera_id.removeprefix("side_"), jpeg.tobytes())

    def watch(self, endpoints: list[str]):
        """Subscribe to the Pis (e.g. tcp://10.54.129.182:5555) and keep showing their frames."""
        frames = ingest(live(subscribe(endpoints)))
        threading.Thread(target=self.show, args=(frames,), daemon=True).start()
