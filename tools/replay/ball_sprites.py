"""The 3D padel ball as one pre-rendered turn, for the replay video (see main.py render-ball)."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

BALL_FRAMES_DIR = Path("data/ball_frames")
SCENE_BALL_PX = 128  # the ball in the scene is never drawn bigger than about 40 px


@dataclass(frozen=True, eq=False)
class BallSprites:
    """One full turn of the ball in even steps: full size for the card, small for the scene."""

    turns: tuple[Image.Image, ...]
    small_turns: tuple[np.ndarray, ...]  # RGBA, SCENE_BALL_PX square

    def turn_at(self, spin_deg: float) -> int:
        """Return the index of the turn nearest this spin angle."""
        return round(spin_deg / 360 * len(self.turns)) % len(self.turns)


def ball_sprites(turns: list[Image.Image]) -> BallSprites:
    """Return the sprites for one turn of RGBA images."""
    small_side = (SCENE_BALL_PX, SCENE_BALL_PX)
    small_turns = tuple(np.asarray(turn.resize(small_side, Image.LANCZOS)) for turn in turns)
    return BallSprites(tuple(turns), small_turns)


def load_ball_sprites(folder: Path = BALL_FRAMES_DIR) -> BallSprites:
    """Return the ball's turn rendered into folder, one PNG per step."""
    paths = sorted(folder.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no ball frames in {folder}: run python main.py render-ball once")
    return ball_sprites([Image.open(path).convert("RGBA") for path in paths])
