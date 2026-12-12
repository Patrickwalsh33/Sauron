"""World frame and camera geometry: projecting world points to pixels and triangulating back.

World frame: metres, origin at the centre of the back wall, X across the court, Y toward the
net, Z up. A projection matrix P (3 x 4) maps homogeneous world points to homogeneous pixels.
"""

from collections.abc import Sequence

import numpy as np

GRAVITY_M_PER_S2 = np.array([0.0, 0.0, -9.81])


def projection_matrix(
    camera_matrix: np.ndarray, rotation_matrix: np.ndarray, translation_m: np.ndarray
) -> np.ndarray:
    """Return P = K [R | t] for a camera whose pose maps world points into camera coordinates."""
    pose = np.hstack([rotation_matrix, np.reshape(translation_m, (3, 1))])
    return camera_matrix @ pose


def project(camera_projection: np.ndarray, world_point_m: np.ndarray) -> tuple[float, float]:
    """Return the (u, v) pixel where a world point appears, ignoring lens distortion."""
    homogeneous_pixel = camera_projection @ np.append(world_point_m, 1.0)
    u, v = homogeneous_pixel[:2] / homogeneous_pixel[2]
    return float(u), float(v)


def triangulate(
    camera_projections: Sequence[np.ndarray], pixels: Sequence[tuple[float, float]]
) -> np.ndarray:
    """Return the world point that best fits one pixel per camera (linear DLT, 2+ views)."""
    if len(camera_projections) < 2 or len(camera_projections) != len(pixels):
        raise ValueError("triangulate needs one pixel for each of at least two cameras")
    rows = []
    for camera_projection, (u, v) in zip(camera_projections, pixels, strict=True):
        rows.append(u * camera_projection[2] - camera_projection[0])
        rows.append(v * camera_projection[2] - camera_projection[1])
    # The point is the right singular vector with the smallest singular value.
    _, _, right_singular_vectors = np.linalg.svd(np.array(rows))
    homogeneous_point = right_singular_vectors[-1]
    return homogeneous_point[:3] / homogeneous_point[3]


def distance_to_sight_line_m(
    camera_projection: np.ndarray, pixel: tuple[float, float], world_point_m: np.ndarray
) -> float:
    """Return how far a world point is from the line of sight through an undistorted pixel."""
    intrinsics_times_rotation, translation_term = camera_projection[:, :3], camera_projection[:, 3]
    camera_centre_m = -np.linalg.solve(intrinsics_times_rotation, translation_term)
    direction = np.linalg.solve(intrinsics_times_rotation, np.array([pixel[0], pixel[1], 1.0]))
    direction /= np.linalg.norm(direction)
    offset_m = np.asarray(world_point_m) - camera_centre_m
    return float(np.linalg.norm(offset_m - (offset_m @ direction) * direction))
