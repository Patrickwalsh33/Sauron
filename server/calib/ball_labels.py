"""Ball labelling for setup: record 30 s from a camera (or take a video), keep about 150 frames,
and save where the umpire clicks the ball in each, as data/labels/<clip>.json (lib/labels.py).

Each clip folder keeps its whole video as video.mp4, and a label's frame_number is that video's
frame index: the WASB fine-tune (data/ball-training) reads the frames either side of each label.
"""

import json
import pathlib
import threading
import time
from dataclasses import dataclass

import cv2

from lib.config import CONFIG_DIR
from lib.contracts import CameraId, VerdictResult
from lib.labels import BallLabel, ServeLabel, load_serve_label, save_serve_label
from server.calib.ball_training import TrainingClip, training_clips

CLIPS_FOLDER = CONFIG_DIR.parent / "data" / "labelling"
LABELS_FOLDER = CONFIG_DIR.parent / "data" / "labels"
COUNTDOWN_S = 3
RECORD_S = 30
FRAMES_TO_LABEL = 150  # the default: about 8 minutes of clicking
FRAMES_TO_LABEL_RANGE = (10, 1000)
CAMERA_FPS = 46
JPEG_QUALITY = 90
VIDEO_NAME = "video.mp4"


@dataclass(frozen=True)
class ClipFrame:
    """One kept frame: where it came from, so its label lines up with the recording."""

    frame_number: int
    sensor_timestamp_ns: int


def keep_every(frame_count: int, frames_to_label: int) -> int:
    """Keep every Nth frame so about frames_to_label are left."""
    return max(1, round(frame_count / frames_to_label))


def checked_frames_to_label(value) -> int:
    """How many frames the umpire chose to label, checked to be in range; ValueError if not."""
    count = int(value)
    low, high = FRAMES_TO_LABEL_RANGE
    if not low <= count <= high:
        raise ValueError(f"frames to label must be {low} to {high}")
    return count


def write_clip(folder: pathlib.Path, images, clip_frames: list[ClipFrame]) -> None:
    """Save the kept frames as numbered JPEGs, with their frame numbers and times."""
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images):
        cv2.imwrite(
            str(folder / "frames" / f"{index:04d}.jpg"),
            image,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )
    frames = [[frame.frame_number, frame.sensor_timestamp_ns] for frame in clip_frames]
    (folder / "frames.json").write_text(json.dumps(frames))


def video_frames(video: pathlib.Path, frames_to_label: int):
    """Every kept frame of a video file, numbered by index and timed from its start."""
    capture = cv2.VideoCapture(str(video))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or frames_to_label
    step = keep_every(frame_count, frames_to_label)
    images, clip_frames, index = [], [], 0
    has_frame, image = capture.read()
    while has_frame:
        if index % step == 0:
            time_ns = round(capture.get(cv2.CAP_PROP_POS_MSEC) * 1_000_000)
            images.append(image)
            clip_frames.append(ClipFrame(index, time_ns))
        index += 1
        has_frame, image = capture.read()
    return images, clip_frames


class BallLabelling:
    """Per camera: the clip being labelled, recording it from the live feed, and its labels."""

    def __init__(self, feeds, clips_folder=CLIPS_FOLDER, labels_folder=LABELS_FOLDER):
        self.feeds, self.clips_folder, self.labels_folder = feeds, clips_folder, labels_folder
        self.recording = {}  # side → (phase, ends_at): countdown or recording

    def clip(self, side) -> pathlib.Path | None:
        """The camera's newest clip folder, or None before the first."""
        clips = sorted(self.clips_folder.glob(f"{side}_*/frames.json"))
        return clips[-1].parent if clips else None

    def new_clip(self, side) -> pathlib.Path:
        """A fresh, empty clip folder named by camera and time."""
        return self.clips_folder / f"{side}_{time.strftime('%Y%m%d_%H%M%S')}"

    def record(self, side, frames_to_label: int = FRAMES_TO_LABEL) -> None:
        """Count down, then keep every Nth live frame for RECORD_S seconds (in the background)."""
        if side not in self.recording:
            self.recording[side] = ("countdown", time.time() + COUNTDOWN_S)
            threading.Thread(target=self._record, args=(side, frames_to_label), daemon=True).start()

    def _record(self, side, frames_to_label: int) -> None:
        """The recording thread: countdown, record, write the clip, then idle again."""
        try:
            time.sleep(COUNTDOWN_S)
            self.recording[side] = ("recording", time.time() + RECORD_S)
            folder = self.new_clip(side)
            folder.mkdir(parents=True)
            images, clip_frames = self._live_frames(side, folder / VIDEO_NAME, frames_to_label)
            if images:
                write_clip(folder, images, clip_frames)
        finally:
            self.recording.pop(side, None)

    def _live_frames(self, side, video: pathlib.Path, frames_to_label: int):
        """Write every live frame to the video until the recording ends; keep every Nth to label."""
        step = keep_every(RECORD_S * CAMERA_FPS, frames_to_label)
        index, frame, writer = 0, None, None
        images, clip_frames = [], []
        while time.time() < self.recording[side][1]:
            newest = self.feeds.next_frame(side, frame, timeout=1.0)
            if newest is None:  # no new picture: write nothing rather than repeat the last one
                continue
            frame = newest
            if writer is None:
                height, width = frame.image.shape[:2]
                codec = cv2.VideoWriter.fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(video), codec, CAMERA_FPS, (width, height))
            writer.write(frame.image)
            if index % step == 0:
                images.append(frame.image)
                clip_frames.append(ClipFrame(index, frame.header.sensor_timestamp_ns))
            index += 1
        if writer is not None:
            writer.release()
        return images, clip_frames

    def upload(self, side, video_bytes: bytes, frames_to_label: int = FRAMES_TO_LABEL) -> dict:
        """Take an uploaded video as the camera's new clip; its readings."""
        folder = self.new_clip(side)
        folder.mkdir(parents=True)
        (folder / VIDEO_NAME).write_bytes(video_bytes)
        images, clip_frames = video_frames(folder / VIDEO_NAME, frames_to_label)
        if not images:
            raise ValueError("no frames could be read from that video")
        write_clip(folder, images, clip_frames)
        return self.snapshot(side)

    def training_clips(self) -> list[TrainingClip]:
        """Every clip with a whole video and saved labels, for the Colab bundle."""
        return training_clips(self.clips_folder, self.labels_folder)

    def labels_path(self, clip: pathlib.Path) -> pathlib.Path:
        """Where a clip's labels are saved: data/labels/ball-<clip>.json."""
        return self.labels_folder / f"ball-{clip.name}.json"

    def save(self, side, labels: dict) -> dict:
        """Save {frame index: [u, v, radius] in pixels, or None for no ball}; its readings."""
        clip = self.clip(side)
        frames = json.loads((clip / "frames.json").read_text())
        camera_id = CameraId(f"side_{side}")
        ball_labels = [
            BallLabel(camera_id, *frames[int(index)], tuple(ball[:2]), ball[2])
            if ball
            else BallLabel(camera_id, *frames[int(index)], None)
            for index, ball in labels.items()
        ]
        label = ServeLabel(
            f"ball-{clip.name}", clip.name, VerdictResult.NOT_A_SERVE, None, ball_labels
        )
        self.labels_folder.mkdir(parents=True, exist_ok=True)
        save_serve_label(label, self.labels_path(clip))
        return self.snapshot(side)

    def saved_labels(self, clip: pathlib.Path) -> dict:
        """The clip's saved labels as {frame index: [u, v, radius] or None}."""
        path = self.labels_path(clip)
        if not path.exists():
            return {}
        frames = [tuple(frame) for frame in json.loads((clip / "frames.json").read_text())]
        index_of = {frame_number: index for index, (frame_number, _) in enumerate(frames)}
        return {
            index_of[label.frame_number]: [*label.uv, label.radius_px] if label.uv else None
            for label in load_serve_label(path).ball_labels
        }

    def frame_path(self, side, index: int) -> pathlib.Path | None:
        """The JPEG of one kept frame of the camera's clip."""
        clip = self.clip(side)
        path = clip / "frames" / f"{index:04d}.jpg" if clip else None
        return path if path and path.is_file() else None

    def snapshot(self, side) -> dict:
        """What the ball page shows: recording progress, the clip and its saved labels."""
        phase, ends_at = self.recording.get(side, ("idle", 0.0))
        clip = self.clip(side)
        frames = len(json.loads((clip / "frames.json").read_text())) if clip else 0
        size = cv2.imread(str(self.frame_path(side, 0))).shape[:2] if frames else (0, 0)
        return {
            "phase": phase,
            "seconds_left": max(0, round(ends_at - time.time(), 1)),
            "clip": clip.name if clip else None,
            "frames": frames,
            "width": size[1],
            "height": size[0],
            "labels": self.saved_labels(clip) if clip else {},
        }

    def summary(self) -> dict:
        """GET /calibration → ball.<side>: frames in the clip and how many are labelled."""
        return {
            side: {"frames": reading["frames"], "labelled": len(reading["labels"])}
            for side in ("left", "right")
            for reading in [self.snapshot(side)]
        }
