"""Serve clips for setup: record both court cameras while someone serves, then label the clip
legal or fault (with a note, e.g. "too high"), to build a set of known serves to test the judge on.

Every clip is a folder in data/serve-clips/ (local, like the other recordings):
    left.mp4, right.mp4   each camera, H.264 so the browser plays it back
    label.json            {"label": LEGAL | FAULT | NOT_A_SERVE, "note": "..."}; once labelled
"""

import json
import pathlib
import re
import secrets
import threading
import time

import av

from lib.config import CONFIG_DIR
from lib.contracts import VerdictResult

CLIPS_FOLDER = CONFIG_DIR.parent / "data" / "serve-clips"
SIDES = ("left", "right")
MAX_RECORD_S = 60  # Stop ends it sooner; this only stops a forgotten recording filling the disk
CAMERA_FPS = 46
LABEL = "label.json"
LABELS = {VerdictResult.LEGAL, VerdictResult.FAULT, VerdictResult.NOT_A_SERVE}


class ServeClips:
    """Record both cameras at once into a new clip; list, play and label the clips."""

    def __init__(self, feeds, clips_folder=CLIPS_FOLDER):
        self.feeds, self.clips_folder = feeds, clips_folder
        self.ends_at = 0.0  # time.time() the recording stops; 0 when not recording
        self.started_at = 0.0

    def start(self) -> None:
        """Record every camera into a new clip until stop() or MAX_RECORD_S."""
        if self.ends_at:
            return
        name = f"{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(2)}"
        folder = self.clips_folder / name
        folder.mkdir(parents=True)
        self.started_at, self.ends_at = time.time(), time.time() + MAX_RECORD_S
        threads = [
            threading.Thread(target=self._record, args=(side, folder / f"{side}.mp4"), daemon=True)
            for side in SIDES
        ]
        for thread in threads:
            thread.start()
        threading.Thread(target=self._finish, args=(threads, folder), daemon=True).start()

    def stop(self) -> None:
        if self.ends_at:
            self.ends_at = time.time()

    def _finish(self, threads, folder: pathlib.Path) -> None:
        for thread in threads:
            thread.join()
        self.ends_at = 0.0
        if not any(folder.iterdir()):  # no camera sent a frame: leave no empty clip behind
            folder.rmdir()

    def _record(self, side, path: pathlib.Path) -> None:
        """Write every new frame of one camera until the recording ends."""
        container = stream = frame = None
        try:
            while time.time() < self.ends_at:
                newest = self.feeds.next_frame(side, frame, timeout=0.5)
                if newest is None:
                    continue
                frame = newest
                if (
                    container is None
                ):  # PyAV's libx264, as server/publish/clips.py: OpenCV has no H.264 on Linux
                    container = av.open(str(path), "w", options={"movflags": "+faststart"})
                    stream = container.add_stream("libx264", rate=CAMERA_FPS)
                    stream.height, stream.width = frame.image.shape[:2]
                    stream.pix_fmt = "yuv420p"
                    stream.options = {"preset": "veryfast"}
                container.mux(
                    stream.encode(av.VideoFrame.from_ndarray(frame.image, format="bgr24"))
                )
        finally:
            if container is not None:
                container.mux(stream.encode())
                container.close()

    def clip(self, name: str) -> pathlib.Path | None:
        folder = self.clips_folder / name
        return folder if re.fullmatch(r"[\w-]+", name or "") and folder.is_dir() else None

    def video(self, name: str, side: str) -> pathlib.Path | None:
        folder = self.clip(name)
        return folder / f"{side}.mp4" if folder and side in SIDES else None

    def label(self, name: str, label: str, note: str = "") -> dict:
        """Save the clip's label; ValueError for an unknown clip or label."""
        folder = self.clip(name)
        if folder is None:
            raise ValueError("no such clip")
        if label not in LABELS:
            raise ValueError(f"label must be one of {sorted(LABELS)}")
        (folder / LABEL).write_text(json.dumps({"label": label, "note": str(note)[:200]}))
        return self.snapshot()

    def snapshot(self) -> dict:
        """The page's readings: recording or not, and every clip newest first with its label."""
        clips = []
        for folder in sorted(self.clips_folder.glob("*/"), reverse=True):
            saved = json.loads((folder / LABEL).read_text()) if (folder / LABEL).exists() else {}
            sides = [side for side in SIDES if (folder / f"{side}.mp4").exists()]
            clips.append(
                {
                    "name": folder.name,
                    "sides": sides,
                    "label": saved.get("label"),
                    "note": saved.get("note", ""),
                }
            )
        recording = bool(self.ends_at)
        return {
            "recording": recording,
            "seconds": round(time.time() - self.started_at, 1) if recording else 0,
            "clips": clips,
        }


if __name__ == "__main__":  # self-check: record from fake feeds, label, list
    import tempfile
    from types import SimpleNamespace

    import numpy as np

    class FakeFeeds:
        def next_frame(self, side, last, timeout):
            time.sleep(1 / CAMERA_FPS)
            return SimpleNamespace(image=np.zeros((64, 96, 3), np.uint8))

    with tempfile.TemporaryDirectory() as tmp:
        clips = ServeClips(FakeFeeds(), pathlib.Path(tmp))
        clips.start()
        time.sleep(0.5)
        clips.stop()
        while clips.snapshot()["recording"]:
            time.sleep(0.05)
        [clip] = clips.snapshot()["clips"]
        assert clip["sides"] == ["left", "right"] and clip["label"] is None
        assert av.open(str(clips.video(clip["name"], "left"))).streams.video[0].frames > 0
        assert clips.label(clip["name"], "FAULT", "too high")["clips"][0]["label"] == "FAULT"
        assert clips.clip("../x") is None and clips.clip("..") is None
        print("ok")
