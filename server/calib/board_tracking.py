"""Where the ChArUco board is in the picture: which grid squares it covers and how far it moved."""

from dataclasses import dataclass

import numpy as np

GRID = 4  # the picture is split GRID x GRID squares; the board has to visit every one


@dataclass(frozen=True)
class Sighting:
    """The board found in one frame."""

    sensor_s: float
    ids: np.ndarray
    image_points: np.ndarray
    object_points: np.ndarray
    seen_at: float  # monotonic s


def squares_touched(image_points, image_size):
    """The GRID x GRID squares of the picture that the board's corners fall in."""
    touched = np.zeros((GRID, GRID), bool)
    cell = (image_points / image_size * GRID).astype(int).clip(0, GRID - 1)
    touched[cell[:, 1], cell[:, 0]] = True
    return touched


def drift_px(before: Sighting, after: Sighting):
    """Mean distance in pixels the corners seen in both sightings moved; None if too few in
    common. Measured against where the hold began, so per-frame corner noise does not add up."""
    _, in_before, in_after = np.intersect1d(
        before.ids.ravel(), after.ids.ravel(), return_indices=True
    )
    if len(in_before) < 4:
        return None
    moved = before.image_points[in_before] - after.image_points[in_after]
    return float(np.linalg.norm(moved, axis=1).mean())
