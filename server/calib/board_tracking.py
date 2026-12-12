import numpy as np

GRID = 4  # the picture is split GRID x GRID squares; the board has to visit every one


def squares_touched(image_points, image_size):
    """The GRID x GRID squares of the picture that the board's corners fall in."""
    touched = np.zeros((GRID, GRID), bool)
    cell = (image_points / image_size * GRID).astype(int).clip(0, GRID - 1)
    touched[cell[:, 1], cell[:, 0]] = True
    return touched


def drift_px(before, after):
    """Mean distance in pixels the corners seen in both (ids, image points) moved; None if too few
    in common. Measured against where the hold began, so per-frame corner noise does not add up."""
    before_ids, after_ids = before[0].ravel(), after[0].ravel()
    _, in_before, in_after = np.intersect1d(before_ids, after_ids, return_indices=True)
    if len(in_before) < 4:
        return None
    return float(np.linalg.norm(before[1][in_before] - after[1][in_after], axis=1).mean())
