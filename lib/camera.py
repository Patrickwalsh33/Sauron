"""Calibrated camera model: lens distortion on top of the pinhole geometry in lib.geometry.

Shared by the server (segmentation, sync) and the calibration tools.
"""

import cv2
import numpy as np

from lib.config import CameraConfig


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
