"""Stage 5 body: the server's waist height, from the hip midpoint plus a per-player offset.

The hip joints a pose model finds sit below the waist the FIP rule refers to, by an amount that
differs per player and per clothing; server/fuse/waist-definition.md explains the definition we use.
"""

from collections.abc import Sequence

import numpy as np

from lib.contracts import Joint, Skeleton3D


def hip_midpoint_height_m(skeleton: Skeleton3D) -> float | None:
    """Return the height of the point midway between both hips, or None if either is missing."""
    if Joint.LEFT_HIP not in skeleton.joints or Joint.RIGHT_HIP not in skeleton.joints:
        return None
    left_hip_height_m = skeleton.joints[Joint.LEFT_HIP][2]
    right_hip_height_m = skeleton.joints[Joint.RIGHT_HIP][2]
    return float((left_hip_height_m + right_hip_height_m) / 2)


def waist_height_m(skeleton: Skeleton3D, waist_offset_m: float) -> float | None:
    """Return the player's waist height, or None if either hip is missing."""
    hip_height_m = hip_midpoint_height_m(skeleton)
    if hip_height_m is None:
        return None
    return hip_height_m + waist_offset_m


def calibrate_waist_offset_m(
    standing_skeletons: Sequence[Skeleton3D], measured_waist_height_m: float
) -> float:
    """Return how far the player's waist sits above their hip midpoint while standing still.

    measured_waist_height_m is read off the marked pole at the player's waist.
    """
    hip_heights_m = [hip_midpoint_height_m(skeleton) for skeleton in standing_skeletons]
    seen_hip_heights_m = [height_m for height_m in hip_heights_m if height_m is not None]
    if not seen_hip_heights_m:
        raise ValueError("no standing frame shows both hips, so the waist offset is unknown")
    # The median ignores the odd frame where the pose model jumps.
    return measured_waist_height_m - float(np.median(seen_hip_heights_m))
