"""Stage 5 body: the server's waist height, from the hips and shoulders of the 3D skeleton.

The hip joints a pose model finds sit below the waist the FIP rule refers to, so the waist is a
fixed share of the way from the hips up to the shoulders and scales with each body
(server/fuse/waist-definition.md).
"""

import statistics
from collections.abc import Sequence

from lib.contracts import Joint, Skeleton3D


def midpoint_height_m(skeleton: Skeleton3D, left: Joint, right: Joint) -> float | None:
    """Return the height midway between a left and right joint, or None if either is missing."""
    if left not in skeleton.joints or right not in skeleton.joints:
        return None
    return float((skeleton.joints[left][2] + skeleton.joints[right][2]) / 2)


def waist_height_m(skeleton: Skeleton3D, share_of_hip_to_shoulder: float) -> float | None:
    """Return the player's waist height, or None if a hip or shoulder is missing."""
    hip_height_m = midpoint_height_m(skeleton, Joint.LEFT_HIP, Joint.RIGHT_HIP)
    shoulder_height_m = midpoint_height_m(skeleton, Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER)
    if hip_height_m is None or shoulder_height_m is None:
        return None
    return hip_height_m + share_of_hip_to_shoulder * (shoulder_height_m - hip_height_m)


def side_height_m(skeleton: Skeleton3D, left: Joint, right: Joint) -> float | None:
    """The mean height of whichever of a left and right joint was found; None for neither."""
    found = [skeleton.joints[joint][2] for joint in (left, right) if joint in skeleton.joints]
    return float(sum(found) / len(found)) if found else None


def clip_waist_height_m(
    skeletons: Sequence[Skeleton3D], share_of_hip_to_shoulder: float
) -> float | None:
    """The player's waist over the clip: the median of every frame's, each from whichever hips and
    shoulders were found. None if no frame found both a hip and a shoulder: guessing the hips from
    the shoulders gave 0.68 m for a 0.95 m waist, the player bent over (2026-12-13).

    The waist barely moves in a serve, but at the hit a joint is often hidden (an arm across the
    body, the body turned): from that one frame, 2 of 3 serves had no waist (2026-12-13).
    """
    waists = []
    for skeleton in skeletons:
        hip = side_height_m(skeleton, Joint.LEFT_HIP, Joint.RIGHT_HIP)
        shoulder = side_height_m(skeleton, Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER)
        if hip is not None and shoulder is not None:
            waists.append(hip + share_of_hip_to_shoulder * (shoulder - hip))
    return statistics.median(waists) if waists else None
