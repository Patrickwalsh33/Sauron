"""Stage 5 ball fit: one ballistic curve through both cameras' detections, each at its own time.

Minimises the reprojection error of p(t) = p0 + v0 t + g t^2 / 2, so the cameras need not be
in sync. A linear solve gives the starting guess and Gauss-Newton refines it.
"""

from dataclasses import dataclass

import numpy as np

from common.ballistics import NANOSECONDS_PER_SECOND
from common.config import BallFitSettings
from common.contracts import BallDetection2D, BallSegment3D, CameraId, SegmentKind
from common.geometry import GRAVITY_M_PER_S2

PARAMETER_COUNT = 6
MIN_CAMERAS = 2
MIN_DETECTIONS_PER_CAMERA = 2
MAX_GAUSS_NEWTON_STEPS = 20
CONVERGED_STEP_SIZE = 1e-10


@dataclass(frozen=True, eq=False)
class BallFit:
    """A fitted segment plus the detections kept and rejected to make it."""

    segment: BallSegment3D
    inliers: list[BallDetection2D]
    outliers: list[BallDetection2D]


@dataclass(frozen=True, eq=False)
class Observations:
    """Detections as aligned arrays: projection (n x 3 x 4), seconds (n) and pixel (n x 2)."""

    projections: np.ndarray
    seconds: np.ndarray
    pixels: np.ndarray


def as_observations(
    detections: list[BallDetection2D], projections: dict[CameraId, np.ndarray], t_start_ns: int
) -> Observations:
    """Return the detections as arrays, with times in seconds since t_start_ns."""
    return Observations(
        projections=np.array([projections[detection.camera_id] for detection in detections]),
        seconds=np.array(
            [(detection.t_ns - t_start_ns) / NANOSECONDS_PER_SECOND for detection in detections]
        ),
        pixels=np.array([detection.uv for detection in detections]),
    )


def gravity_offset_m(t: float | np.ndarray) -> np.ndarray:
    """Return how far gravity has moved the ball after t seconds (3, or n x 3 for n times)."""
    return 0.5 * np.multiply.outer(np.square(t), GRAVITY_M_PER_S2)


def linear_estimate(observations: Observations) -> np.ndarray:
    """Return p0 and v0 from a linear solve; good as a start, though not reprojection-optimal."""
    rows, right_hand_side = [], []
    for projection, t, pixel in zip(
        observations.projections, observations.seconds, observations.pixels, strict=True
    ):
        # Each pixel coordinate gives (coordinate * P row 3 - P row k) . [p(t), 1] = 0.
        for axis in (0, 1):
            equation = pixel[axis] * projection[2] - projection[axis]
            spatial, constant = equation[:3], equation[3]
            rows.append(np.concatenate([spatial, spatial * t]))
            right_hand_side.append(-(spatial @ gravity_offset_m(t) + constant))
    params, *_ = np.linalg.lstsq(np.array(rows), np.array(right_hand_side), rcond=None)
    return params


def residuals_and_jacobian(
    observations: Observations, params: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the pixel residuals (2n) and their derivatives with respect to p0, v0 (2n x 6)."""
    seconds = observations.seconds
    world_m = params[:3] + np.outer(seconds, params[3:]) + gravity_offset_m(seconds)
    homogeneous_world = np.hstack([world_m, np.ones((len(seconds), 1))])
    homogeneous = np.einsum("nij,nj->ni", observations.projections, homogeneous_world)
    predicted_pixels = homogeneous[:, :2] / homogeneous[:, 2:]
    pixel_by_world = (
        observations.projections[:, :2, :3]
        - predicted_pixels[:, :, np.newaxis] * observations.projections[:, np.newaxis, 2, :3]
    ) / homogeneous[:, 2, np.newaxis, np.newaxis]
    # World position depends on p0 with weight 1 and on v0 with weight t.
    pixel_by_params = np.concatenate(
        [pixel_by_world, pixel_by_world * seconds[:, np.newaxis, np.newaxis]], axis=2
    )
    residuals = predicted_pixels - observations.pixels
    return residuals.reshape(-1), pixel_by_params.reshape(-1, PARAMETER_COUNT)


def refine(observations: Observations, params: np.ndarray) -> np.ndarray:
    """Return params that minimise reprojection error, by Gauss-Newton from the given start."""
    for _ in range(MAX_GAUSS_NEWTON_STEPS):
        residuals, jacobian = residuals_and_jacobian(observations, params)
        step, *_ = np.linalg.lstsq(jacobian, -residuals, rcond=None)
        params = params + step
        if np.linalg.norm(step) < CONVERGED_STEP_SIZE:
            break
    return params


def reprojection_errors_px(observations: Observations, params: np.ndarray) -> np.ndarray:
    """Return each detection's distance from the fitted curve, in pixels."""
    residuals, _ = residuals_and_jacobian(observations, params)
    return np.linalg.norm(residuals.reshape(-1, 2), axis=1)


def params_covariance(observations: Observations, params: np.ndarray) -> np.ndarray:
    """Return the 6 x 6 covariance of p0 and v0, scaled by the noise the residuals show."""
    residuals, jacobian = residuals_and_jacobian(observations, params)
    noise_variance_px2 = residuals @ residuals / (len(residuals) - PARAMETER_COUNT)
    return noise_variance_px2 * np.linalg.inv(jacobian.T @ jacobian)


def has_enough_views(detections: list[BallDetection2D]) -> bool:
    """Return whether at least two cameras each have at least two detections."""
    counts = [
        sum(detection.camera_id is camera_id for detection in detections) for camera_id in CameraId
    ]
    return sum(count >= MIN_DETECTIONS_PER_CAMERA for count in counts) >= MIN_CAMERAS


def fit_ballistic_segment(
    kind: SegmentKind,
    detections: list[BallDetection2D],
    projections: dict[CameraId, np.ndarray],
    settings: BallFitSettings,
) -> BallFit:
    """Return the curve through the detections, dropping the worst one until all fit."""
    inliers, outliers = list(detections), []
    while True:
        if not has_enough_views(inliers):
            raise ValueError("a two-camera fit needs two detections in each of two cameras")
        t_start_ns = min(detection.t_ns for detection in inliers)
        observations = as_observations(inliers, projections, t_start_ns)
        params = refine(observations, linear_estimate(observations))
        errors_px = reprojection_errors_px(observations, params)
        worst_index = int(np.argmax(errors_px))
        if errors_px[worst_index] <= settings.max_reprojection_error_px:
            break
        outliers.append(inliers.pop(worst_index))
    segment = BallSegment3D(
        kind=kind,
        t_start_ns=t_start_ns,
        t_end_ns=max(detection.t_ns for detection in inliers),
        params=params,
        covariance=params_covariance(observations, params),
        residual_px=float(np.sqrt(np.mean(errors_px**2))),
    )
    return BallFit(segment=segment, inliers=inliers, outliers=outliers)
