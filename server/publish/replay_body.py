"""Marks the player's waist on a replay picture: a small red dash with "hip" beside it."""

from collections.abc import Sequence

import cv2
import numpy as np

from lib.camera import CameraConfig, project
from lib.contracts import Joint, Skeleton3D

RED = (40, 40, 235)  # BGR
HIPS = (Joint.LEFT_HIP, Joint.RIGHT_HIP)
MAX_HIP_AGE_NS = 1_000_000_000  # the judge's skeletons can stop short of the contact
DASH_PX = 9  # either side of the middle of the hips


def nearest_hips(skeletons: Sequence[Skeleton3D], now_ns: int) -> Skeleton3D | None:
    """Return the skeleton with a hip nearest now_ns, or None if none is within MAX_HIP_AGE_NS."""
    near = [
        each
        for each in skeletons
        if abs(each.t_ns - now_ns) <= MAX_HIP_AGE_NS and any(hip in each.joints for hip in HIPS)
    ]
    return min(near, key=lambda each: abs(each.t_ns - now_ns), default=None)


def draw_hip(
    picture: np.ndarray,
    scale: float,
    camera: CameraConfig,
    skeleton: Skeleton3D,
    waist_height_m: float | None,
) -> None:
    """Draw the mark on `picture`, which is `scale` times the camera's frame size."""
    joints = skeleton.joints
    hips_m = [joints[each] for each in HIPS if each in joints]
    if waist_height_m is None or not hips_m:
        return
    waist_m = np.array([[*np.mean(hips_m, axis=0)[:2], waist_height_m]])
    u, v = np.rint(project(camera, waist_m)[0] * scale).astype(int).tolist()
    cv2.line(picture, (u - DASH_PX, v), (u + DASH_PX, v), RED, 4, cv2.LINE_AA)
    beside = (u + DASH_PX + 5, v + 4)
    cv2.putText(picture, "hip", beside, cv2.FONT_HERSHEY_SIMPLEX, 0.4, RED, 1, cv2.LINE_AA)
