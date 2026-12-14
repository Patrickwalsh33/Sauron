"""Colab training bundle: every labelled clip from the Ball page, zipped with the code to fine-tune
the live WASB model on them, and the Colab cells that run it.

The fine-tune continues from the live model, so a few epochs on clips from one room adapt it to
that room without forgetting what it learnt before.
"""

import io
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import dataclass

from lib.config import CONFIG_DIR

ROOT = CONFIG_DIR.parent
TRAINING_SCRIPT = ROOT / "tools" / "train" / "finetune_wasb.py"
LIVE_MODEL = ROOT / "data" / "models" / "wasb_finetuned.pth.tar"
CODE_FOLDERS = ("lib", "config", "server/detect")  # what finetune_wasb.py imports, with config
CODE_FILES = ("server/__init__.py",)
EPOCHS = 4  # ~90 s each on a T4 for ~200 labels; the best epoch is usually 3 or 4
ZIP_NAME = "sauron-ball-training.zip"


@dataclass(frozen=True)
class TrainingClip:
    """One labelled clip: its whole video and its labels file."""

    name: str
    video: pathlib.Path
    labels: pathlib.Path


def training_clips(clips_folder: pathlib.Path, labels_folder: pathlib.Path) -> list[TrainingClip]:
    """Every clip with a whole video and saved labels, oldest first."""
    clips = []
    for video in sorted(clips_folder.glob("*/video.mp4")):
        labels = labels_folder / f"ball-{video.parent.name}.json"
        if labels.is_file():
            clips.append(TrainingClip(video.parent.name, video, labels))
    return clips


def output_name(today: str) -> str:
    """The checkpoint name Colab writes, one per day: wasb_<yyyymmdd>.pth.tar."""
    return f"wasb_{today}.pth.tar"


def colab_cells(clips: list[TrainingClip], today: str) -> list[str]:
    """The Colab cells, in order: unpack and install, then train."""
    pairs = " ".join(f"clips/{clip.name}.mp4 clips/{clip.name}.json" for clip in clips)
    return [
        f"!unzip -q -o {ZIP_NAME} && pip -q install opencv-python-headless pyyaml",
        f"%cd repo\n!PYTHONPATH=. python finetune_wasb.py {output_name(today)} {pairs} "
        f"--start {LIVE_MODEL.name} --epochs {EPOCHS}",
    ]


def training_zip(clips: list[TrainingClip]) -> bytes:
    """The zip to upload to Colab: repo/ with the code, the live model and every clip."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as bundle:  # videos do not compress
        for folder in CODE_FOLDERS:
            for path in sorted((ROOT / folder).rglob("*")):
                if path.suffix in (".py", ".yaml") and "__pycache__" not in path.parts:
                    bundle.write(path, f"repo/{path.relative_to(ROOT)}")
        for name in CODE_FILES:
            bundle.write(ROOT / name, f"repo/{name}")
        bundle.write(TRAINING_SCRIPT, "repo/finetune_wasb.py")
        bundle.write(LIVE_MODEL, f"repo/{LIVE_MODEL.name}")
        for clip in clips:
            bundle.write(clip.video, f"repo/clips/{clip.name}.mp4")
            bundle.write(clip.labels, f"repo/clips/{clip.name}.json")
    return buffer.getvalue()


def training_summary(clips: list[TrainingClip]) -> dict:
    """What the Train on Colab view shows: the clips going in and the cells to run."""
    today = time.strftime("%Y%m%d")
    return {
        "clips": [clip.name for clip in clips],
        "start": LIVE_MODEL.name,
        "output": output_name(today),
        "epochs": EPOCHS,
        "zip": ZIP_NAME,
        "cells": colab_cells(clips, today) if clips else [],
        "ready": bool(clips) and TRAINING_SCRIPT.is_file() and LIVE_MODEL.is_file(),
    }


TEAMMATE_CLIP = re.compile(r"repo/clips/([\w-]+)\.(mp4|json)")


def import_clips(
    bundle_bytes: bytes, clips_folder: pathlib.Path, labels_folder: pathlib.Path
) -> list[str]:
    """Add the labelled clips from a teammate's zip (saved from their Train view) to this
    computer's: each video to <clips>/<name>/video.mp4, its labels to <labels>/ball-<name>.json.
    Clips already here are skipped. Returns the names added."""
    with zipfile.ZipFile(io.BytesIO(bundle_bytes)) as bundle:
        found = {}
        for member in bundle.namelist():
            if match := TEAMMATE_CLIP.fullmatch(member):  # nothing else in the zip is written
                found.setdefault(match[1], {})[match[2]] = member
        added = []
        for name, members in sorted(found.items()):
            folder = clips_folder / name
            if set(members) != {"mp4", "json"} or folder.exists():
                continue
            folder.mkdir(parents=True)
            (folder / "video.mp4").write_bytes(bundle.read(members["mp4"]))
            labels_folder.mkdir(parents=True, exist_ok=True)
            (labels_folder / f"ball-{name}.json").write_bytes(bundle.read(members["json"]))
            added.append(name)
    return added


class LocalTraining:
    """The same fine-tune on this computer, for when Colab is not wanted: slower, and heavy on the
    battery, so the screen asks first. Checkpoints land in data/models/ beside the live model,
    which is left alone."""

    OUTPUT_LINES = 14

    def __init__(self):
        self.state, self.lines, self.process = "idle", [], None

    def start(self, clips: list[TrainingClip]) -> None:
        """Begin training in the background unless it is already running."""
        if self.state != "running" and clips:
            self.state, self.lines = "running", []
            threading.Thread(target=self._run, args=(clips,), daemon=True).start()

    def stop(self) -> None:
        """End a run part way; the epochs already saved stay."""
        if self.process and self.state == "running":
            self.process.terminate()

    def _run(self, clips: list[TrainingClip]) -> None:
        out = LIVE_MODEL.parent / output_name(time.strftime("%Y%m%d"))
        pairs = [str(path) for clip in clips for path in (clip.video, clip.labels)]
        command = [sys.executable, str(TRAINING_SCRIPT), str(out), *pairs]
        command += ["--start", str(LIVE_MODEL), "--epochs", str(EPOCHS)]
        self.process = subprocess.Popen(
            command,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in self.process.stdout:
            if "objc[" not in line:  # the harmless OpenCV/PyAV warning
                self.lines = [*self.lines, line.rstrip()][-self.OUTPUT_LINES :]
        returncode = self.process.wait()
        self.state = "done" if returncode == 0 else "stopped" if returncode < 0 else "failed"

    def snapshot(self) -> dict:
        """The run's state (idle, running, done, stopped, failed) and its latest output."""
        return {"state": self.state, "output": "\n".join(self.lines)}
