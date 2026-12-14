"""Colab training bundle: every labelled clip from the Ball page, zipped with the code to fine-tune
the live WASB model on them, and the Colab cells that run it.

The fine-tune continues from the live model, so a few epochs on clips from one room adapt it to
that room without forgetting what it learnt before.
"""

import io
import pathlib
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
