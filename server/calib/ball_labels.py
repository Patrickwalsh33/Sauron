"""Ball labelling for setup: record 30 s from a court camera (or upload a video from one), keep
the number of frames the umpire picks, and save where the ball is clicked in each.

Every clip is a folder in ball-clips/, kept in git so the whole team's clips train together:
    video.mp4    the whole video; a label's frame_number is this video's frame index, so the
                 WASB fine-tune (tools/train) can read the frames either side of each label
    frames.json  the kept frames: [frame index, time in ns] each
    labels.json  the clicked ball per kept frame (lib/labels.py ServeLabel)
    frames/      the kept frames as JPEGs to click on; not in git, rebuilt from the video
"""

import json
import pathlib
import secrets
import threading
import time
from dataclasses import dataclass

import cv2

from lib.config import CONFIG_DIR, read_yaml
from lib.contracts import CameraId, VerdictResult
from lib.labels import BallLabel, ServeLabel, load_serve_label, save_serve_label
from server.calib.ball_training import TrainingClip, training_clips

CLIPS_FOLDER = CONFIG_DIR.parent / "ball-clips"
CAMERA_SIZE = tuple(read_yaml(CONFIG_DIR / "node.yaml")["sensor"]["size"])  # [width, height]
COUNTDOWN_S = 3
RECORD_S = 30
FRAMES_TO_LABEL = 150  # the default: about 8 minutes of clicking
FRAMES_TO_LABEL_RANGE = (10, 1000)
CAMERA_FPS = 46
JPEG_QUALITY = 90
VIDEO, FRAMES, LABELS = "video.mp4", "frames.json", "labels.json"


@dataclass(frozen=True)
class ClipFrame:
    """One kept frame: where it came from, so its label lines up with the video."""

    frame_number: int
    time_ns: int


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


def write_jpegs(folder: pathlib.Path, images) -> None:
    """Save the kept frames as numbered JPEGs to click on."""
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images):
        path = str(folder / "frames" / f"{index:04d}.jpg")
        cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])


def write_clip(folder: pathlib.Path, images, clip_frames: list[ClipFrame]) -> None:
    """Save the kept frames as JPEGs, with their frame numbers and times."""
    write_jpegs(folder, images)
    frames = [[frame.frame_number, frame.time_ns] for frame in clip_frames]
    (folder / FRAMES).write_text(json.dumps(frames))


def video_images(video: pathlib.Path, is_kept):
    """The video's frames whose index is_kept(index) says to keep, with that index and time."""
    capture = cv2.VideoCapture(str(video))
    images, clip_frames, index = [], [], 0
    has_frame, image = capture.read()
    while has_frame:
        if is_kept(index):
            images.append(image)
            clip_frames.append(ClipFrame(index, round(capture.get(cv2.CAP_PROP_POS_MSEC) * 1e6)))
        index += 1
        has_frame, image = capture.read()
    return images, clip_frames


def video_frames(video: pathlib.Path, frames_to_label: int):
    """Every Nth frame of a court-camera video, so about frames_to_label are kept."""
    capture = cv2.VideoCapture(str(video))
    size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if size != CAMERA_SIZE:  # training needs every clip the size of the court cameras
        raise ValueError(f"the video is {size[0]}×{size[1]}: use one from a court camera")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or frames_to_label
    step = keep_every(frame_count, frames_to_label)
    return video_images(video, lambda index: index % step == 0)


def rebuild_jpegs(clip: pathlib.Path) -> None:
    """After a git pull the JPEGs are missing: cut them from the video again."""
    kept = {frame_number for frame_number, _ in json.loads((clip / FRAMES).read_text())}
    write_jpegs(clip, video_images(clip / VIDEO, kept.__contains__)[0])


class BallLabelling:
    """Every clip in ball-clips/, recording new ones from the live feed, and their labels."""

    def __init__(self, feeds, clips_folder=CLIPS_FOLDER):
        self.feeds, self.clips_folder = feeds, clips_folder
        self.recording = {}  # side → (phase, ends_at): countdown or recording

    def clips(self, side) -> list[pathlib.Path]:
        """The camera's clips, oldest first."""
        return sorted(path.parent for path in self.clips_folder.glob(f"{side}_*/{FRAMES}"))

    def clip(self, side, name: str | None = None) -> pathlib.Path | None:
        """This camera's clip called name, or its newest; None if there is none."""
        clips = self.clips(side)
        if name:
            return next((clip for clip in clips if clip.name == name), None)
        return clips[-1] if clips else None

    def new_clip(self, side) -> pathlib.Path:
        """A fresh, empty clip folder named by camera, time and a few random letters, so two
        teammates' clips never share a name."""
        name = f"{side}_{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(2)}"
        folder = self.clips_folder / name
        folder.mkdir(parents=True)
        return folder

    def record(self, side, frames_to_label: int = FRAMES_TO_LABEL) -> None:
        """Count down, then record RECORD_S seconds of the live camera (in the background)."""
        if side not in self.recording:
            self.recording[side] = ("countdown", time.time() + COUNTDOWN_S)
            threading.Thread(target=self._record, args=(side, frames_to_label), daemon=True).start()

    def _record(self, side, frames_to_label: int) -> None:
        """The recording thread: countdown, record, write the clip, then idle again."""
        try:
            time.sleep(COUNTDOWN_S)
            self.recording[side] = ("recording", time.time() + RECORD_S)
            folder = self.new_clip(side)
            images, clip_frames = self._live_frames(side, folder / VIDEO, frames_to_label)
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
                codec = cv2.VideoWriter.fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(video), codec, CAMERA_FPS, CAMERA_SIZE)
            writer.write(frame.image)
            if index % step == 0:
                images.append(frame.image)
                clip_frames.append(ClipFrame(index, frame.header.sensor_timestamp_ns))
            index += 1
        if writer is not None:
            writer.release()
        return images, clip_frames

    def upload(self, side, video_bytes: bytes, frames_to_label: int = FRAMES_TO_LABEL) -> dict:
        """Take an uploaded court-camera video as a new clip of this camera; its readings."""
        folder = self.new_clip(side)
        (folder / VIDEO).write_bytes(video_bytes)
        try:
            images, clip_frames = video_frames(folder / VIDEO, frames_to_label)
            if not images:
                raise ValueError("no frames could be read from that video")
        except ValueError:
            (folder / VIDEO).unlink()
            folder.rmdir()
            raise
        write_clip(folder, images, clip_frames)
        return self.snapshot(side, folder.name)

    def training_clips(self) -> list[TrainingClip]:
        """Every clip with a whole video and saved labels: the whole team's, after a pull."""
        return training_clips(self.clips_folder)

    def save(self, side, name: str | None, labels: dict) -> dict:
        """Save {frame index: [u, v, radius] in pixels, or None for no ball}; its readings."""
        clip = self.clip(side, name)
        if clip is None:
            raise ValueError("no such clip")
        frames = json.loads((clip / FRAMES).read_text())
        camera_id = CameraId(f"side_{side}")
        ball_labels = [
            BallLabel(camera_id, *frames[int(index)], tuple(ball[:2]), ball[2])
            if ball
            else BallLabel(camera_id, *frames[int(index)], None)
            for index, ball in labels.items()
        ]
        label = ServeLabel(clip.name, clip.name, VerdictResult.NOT_A_SERVE, None, ball_labels)
        save_serve_label(label, clip / LABELS)
        return self.snapshot(side, clip.name)

    def saved_labels(self, clip: pathlib.Path) -> dict:
        """The clip's saved labels as {frame index: [u, v, radius] or None}."""
        if not (clip / LABELS).exists():
            return {}
        frames = json.loads((clip / FRAMES).read_text())
        index_of = {frame_number: index for index, (frame_number, _) in enumerate(frames)}
        return {
            index_of[label.frame_number]: [*label.uv, label.radius_px] if label.uv else None
            for label in load_serve_label(clip / LABELS).ball_labels
        }

    def frame_path(self, side, name: str | None, index: int) -> pathlib.Path | None:
        """The JPEG of one kept frame of a clip, cut from its video first if it is missing."""
        clip = self.clip(side, name)
        if clip is None:
            return None
        if not (clip / "frames").is_dir():
            rebuild_jpegs(clip)
        path = clip / "frames" / f"{index:04d}.jpg"
        return path if path.is_file() else None

    def progress(self, clip: pathlib.Path) -> dict:
        """One clip in the list: its name, frames to label and how many are labelled."""
        frames = len(json.loads((clip / FRAMES).read_text()))
        return {"name": clip.name, "frames": frames, "labelled": len(self.saved_labels(clip))}

    def snapshot(self, side, name: str | None = None) -> dict:
        """The ball page's readings: recording, every clip, the chosen one and its labels."""
        phase, ends_at = self.recording.get(side, ("idle", 0.0))
        clip = self.clip(side, name)
        return {
            "phase": phase,
            "seconds_left": max(0, round(ends_at - time.time(), 1)),
            "clips": [self.progress(other) for other in reversed(self.clips(side))],
            "clip": clip.name if clip else None,
            "frames": self.progress(clip)["frames"] if clip else 0,
            "width": CAMERA_SIZE[0],
            "height": CAMERA_SIZE[1],
            "labels": self.saved_labels(clip) if clip else {},
        }

    def summary(self) -> dict:
        """GET /calibration → ball.<side>: the newest clip's frames and how many are labelled."""
        summary = {}
        for side in ("left", "right"):
            clip = self.clip(side)
            summary[side] = self.progress(clip) if clip else {"frames": 0, "labelled": 0}
        return summary
