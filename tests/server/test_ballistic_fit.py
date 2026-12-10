"""Checks the ballistic fit against synthetic serves with known true paths."""

import unittest
from dataclasses import replace

import numpy as np

from lib.ballistics import position_at, velocity_at
from lib.camera import planned_cameras
from lib.config import BallFitSettings
from lib.contracts import CameraId, SegmentKind
from server.fuse.ballistic_fit import fit_ballistic_segment
from tests.generators.synthetic_serve import (
    CaptureSettings,
    ServeScenario,
    make_synthetic_serve,
)

FIT_SETTINGS = BallFitSettings(max_reprojection_error_px=8.0)
PROJECTIONS = {
    camera_id: camera.projection_matrix for camera_id, camera in planned_cameras().items()
}
SEEDS = range(50)


def detections_in(serve, kind):
    """Return both cameras' detections that fall inside the true segment of the given kind."""
    (segment,) = [segment for segment in serve.segments if segment.kind is kind]
    return segment, [
        detection
        for camera_detections in serve.detections.values()
        for detection in camera_detections
        if segment.t_start_ns <= detection.t_ns < segment.t_end_ns
    ]


def fit_errors(kind, seed):
    """Return the fitted start position and velocity errors for one noisy serve."""
    serve = make_synthetic_serve(ServeScenario(), CaptureSettings(seed=seed))
    true_segment, detections = detections_in(serve, kind)
    fit = fit_ballistic_segment(kind, detections, PROJECTIONS, FIT_SETTINGS)
    start_ns = true_segment.t_start_ns
    position_error_m = position_at(fit.segment, start_ns) - position_at(true_segment, start_ns)
    velocity_error = velocity_at(fit.segment, start_ns) - velocity_at(true_segment, start_ns)
    return fit, position_error_m, velocity_error


def errors_over_seeds(kind):
    """Return start position errors (n x 3) and velocity errors (n x 3) over many noisy serves."""
    errors = [fit_errors(kind, seed)[1:] for seed in SEEDS]
    return np.array([error[0] for error in errors]), np.array([error[1] for error in errors])


def root_mean_square(vector_errors):
    """Return the root mean square length of a set of error vectors."""
    return float(np.sqrt(np.mean(np.sum(vector_errors**2, axis=1))))


class AccuracyTest(unittest.TestCase):
    def test_noise_free_detections_give_the_exact_path(self):
        serve = make_synthetic_serve(ServeScenario(), CaptureSettings(pixel_noise_sd_px=0.0))
        true_segment, detections = detections_in(serve, SegmentKind.POST_BOUNCE)
        fit = fit_ballistic_segment(SegmentKind.POST_BOUNCE, detections, PROJECTIONS, FIT_SETTINGS)
        start_ns = fit.segment.t_start_ns
        np.testing.assert_allclose(
            position_at(fit.segment, start_ns), position_at(true_segment, start_ns), atol=1e-6
        )
        self.assertLess(fit.segment.residual_px, 1e-6)

    def test_typical_error_meets_the_issue_tolerance(self):
        for kind in (SegmentKind.DROP, SegmentKind.POST_BOUNCE):
            position_errors_m, velocity_errors = errors_over_seeds(kind)
            with self.subTest(segment=kind):
                self.assertLess(root_mean_square(position_errors_m), 0.01)
                self.assertLess(root_mean_square(velocity_errors), 0.1)

    def test_height_error_is_a_few_millimetres(self):
        for kind in (SegmentKind.DROP, SegmentKind.POST_BOUNCE):
            position_errors_m, _ = errors_over_seeds(kind)
            with self.subTest(segment=kind):
                self.assertLess(root_mean_square(position_errors_m[:, 2:]), 0.005)

    def test_fit_is_unbiased(self):
        position_errors_m, _ = errors_over_seeds(SegmentKind.POST_BOUNCE)
        standard_error_m = position_errors_m.std(axis=0) / np.sqrt(len(position_errors_m))
        np.testing.assert_array_less(np.abs(position_errors_m.mean(axis=0)), 3 * standard_error_m)

    def test_residual_reports_the_pixel_noise(self):
        fit, _, _ = fit_errors(SegmentKind.POST_BOUNCE, seed=1)
        self.assertAlmostEqual(fit.segment.residual_px, 2.0 * np.sqrt(2), delta=0.6)

    def test_segment_spans_its_detections(self):
        fit, _, _ = fit_errors(SegmentKind.DROP, seed=2)
        detection_times = [detection.t_ns for detection in fit.inliers]
        self.assertEqual(fit.segment.t_start_ns, min(detection_times))
        self.assertEqual(fit.segment.t_end_ns, max(detection_times))
        self.assertIs(fit.segment.kind, SegmentKind.DROP)


class CovarianceTest(unittest.TestCase):
    def test_predicted_height_spread_matches_the_observed_spread(self):
        height_errors_m, predicted_sds_m = [], []
        for seed in range(40):
            fit, position_error_m, _ = fit_errors(SegmentKind.POST_BOUNCE, seed)
            height_errors_m.append(position_error_m[2])
            predicted_sds_m.append(np.sqrt(fit.segment.covariance[2, 2]))
        ratio = np.std(height_errors_m) / np.mean(predicted_sds_m)
        self.assertTrue(0.6 < ratio < 1.6, f"observed / predicted spread = {ratio:.2f}")


class OutlierTest(unittest.TestCase):
    def test_a_far_off_detection_is_rejected_and_the_fit_stays_accurate(self):
        serve = make_synthetic_serve(ServeScenario(), CaptureSettings(seed=4))
        true_segment, detections = detections_in(serve, SegmentKind.POST_BOUNCE)
        bad_detection = replace(detections[5], uv=(detections[5].uv[0] + 40.0, detections[5].uv[1]))
        detections = detections[:5] + [bad_detection] + detections[6:]

        fit = fit_ballistic_segment(SegmentKind.POST_BOUNCE, detections, PROJECTIONS, FIT_SETTINGS)

        self.assertEqual(fit.outliers, [bad_detection])
        self.assertEqual(len(fit.inliers), len(detections) - 1)
        start_ns = true_segment.t_start_ns
        position_error_m = position_at(fit.segment, start_ns) - position_at(true_segment, start_ns)
        self.assertLess(np.linalg.norm(position_error_m), 0.01)


class TooFewViewsTest(unittest.TestCase):
    def test_one_camera_alone_is_refused(self):
        serve = make_synthetic_serve(ServeScenario(), CaptureSettings(seed=0))
        _, detections = detections_in(serve, SegmentKind.POST_BOUNCE)
        left_only = [
            detection for detection in detections if detection.camera_id is CameraId.SIDE_LEFT
        ]
        with self.assertRaises(ValueError):
            fit_ballistic_segment(SegmentKind.POST_BOUNCE, left_only, PROJECTIONS, FIT_SETTINGS)
