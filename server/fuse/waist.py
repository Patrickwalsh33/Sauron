"""Stage 5 body: the server's waist height, from the hips and shoulders of the 3D skeleton.

The hip joints a pose model finds sit below the waist the FIP rule refers to, so the waist is a
fixed share of the way from the hips up to the shoulders and scales with each body
(server/fuse/waist-definition.md).
"""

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
