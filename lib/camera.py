"""Calibrated camera model: lens distortion on top of the pinhole geometry in lib.geometry.

Shared by the server (segmentation, sync) and the calibration tools.
"""

import math

import cv2
import numpy as np

from lib.config import CameraConfig
from lib.contracts import CameraId


def project(camera: CameraConfig, world: np.ndarray) -> np.ndarray:
    """World points (N x 3) to distorted pixels (N x 2), as they appear in the raw image."""
    rvec, _ = cv2.Rodrigues(camera.rotation_matrix)
    pixels, _ = cv2.projectPoints(
        np.asarray(world, float).reshape(-1, 3),
        rvec,
        camera.translation_m.astype(float),
        camera.camera_matrix,
        camera.distortion_coefficients,
    )
    return pixels.reshape(-1, 2)


def in_view(camera: CameraConfig, world: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Which world points a pinhole camera would see (margin as a fraction of the image).

    Use this, not the distorted projection: the k1 < 0 polynomial folds points far outside the
    view back into the picture.
    """
    cam = (camera.rotation_matrix @ np.asarray(world, float).reshape(-1, 3).T).T
    cam += camera.translation_m
    front = cam[:, 2] > 0.1
    uv = (camera.camera_matrix @ (cam / np.where(front, cam[:, 2], 1.0)[:, None]).T).T[:, :2]
    w, h = camera.image_width_px, camera.image_height_px
    inside = (uv[:, 0] > -margin * w) & (uv[:, 0] < (1 + margin) * w)
    return front & inside & (uv[:, 1] > -margin * h) & (uv[:, 1] < (1 + margin) * h)


def undistort(camera: CameraConfig, uv: np.ndarray) -> np.ndarray:
    """Raw image pixels (N x 2) -> pixels of an ideal pinhole camera, which P works in.

    Every detection must go through this before it meets camera.projection_matrix: with
    k1 ~ -0.42 a point near the edge moves by tens of pixels.
    """
    pts = np.asarray(uv, float).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-6)  # strong distortion
    k = camera.camera_matrix
    out = cv2.undistortPoints(
        pts, k, camera.distortion_coefficients, R=None, P=k, criteria=criteria
    )
    return out.reshape(-1, 2)


# OV5647 at 1296 x 972 with the stock lens: about 53.5 degrees across, so f = 648 / tan(26.75).
IMAGE_WIDTH_PX = 1296
IMAGE_HEIGHT_PX = 972
FOCAL_LENGTH_PX = 1286.0

# Architecture §2: one camera per side wall, 4.3 m from the back wall, level at 1 m,
# turned 40 degrees from facing straight across the court toward the back wall.
CAMERA_DISTANCE_FROM_BACK_WALL_M = 4.3
CAMERA_HEIGHT_M = 1.0
CAMERA_TURN_TOWARD_BACK_WALL_DEG = 40.0
SIDE_WALL_X_M = {CameraId.SIDE_LEFT: -5.0, CameraId.SIDE_RIGHT: 5.0}


def planned_camera(camera_id: CameraId, focal_length_px: float = FOCAL_LENGTH_PX) -> CameraConfig:
    """Return a distortion-free camera at the planned side-wall pose."""
    facing_across_x = -np.sign(SIDE_WALL_X_M[camera_id])
    turn_rad = math.radians(CAMERA_TURN_TOWARD_BACK_WALL_DEG)
    forward = np.array([facing_across_x * math.cos(turn_rad), -math.sin(turn_rad), 0.0])
    right = np.cross(forward, [0.0, 0.0, 1.0])
    down = np.cross(forward, right)
    rotation_matrix = np.vstack([right, down, forward])
    centre_m = np.array(
        [SIDE_WALL_X_M[camera_id], CAMERA_DISTANCE_FROM_BACK_WALL_M, CAMERA_HEIGHT_M]
    )
    camera_matrix = np.array(
        [
            [focal_length_px, 0.0, IMAGE_WIDTH_PX / 2],
            [0.0, focal_length_px, IMAGE_HEIGHT_PX / 2],
            [0.0, 0.0, 1.0],
        ]
    )
    return CameraConfig(
        camera_id=camera_id,
        image_width_px=IMAGE_WIDTH_PX,
        image_height_px=IMAGE_HEIGHT_PX,
        camera_matrix=camera_matrix,
        distortion_coefficients=np.zeros(5),
        rotation_matrix=rotation_matrix,
        translation_m=-rotation_matrix @ centre_m,
    )


def planned_cameras(focal_length_px: float = FOCAL_LENGTH_PX) -> dict[CameraId, CameraConfig]:
    """Return both planned side cameras, keyed by id."""
    return {camera_id: planned_camera(camera_id, focal_length_px) for camera_id in CameraId}
