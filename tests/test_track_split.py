"""Checks that a serve's ball track splits at the bounce and the hit, and nowhere else."""

import unittest
from dataclasses import replace

from common.config import BallFitSettings, TrackSplitSettings
from common.contracts import CameraId, SegmentKind
from server.fuse.track_split import BreakKind, split_track
from tools.synthetic_serve import (
    CaptureSettings,
    ServeScenario,
    make_synthetic_serve,
    planned_cameras,
)

FIT_SETTINGS = BallFitSettings(max_reprojection_error_px=8.0)
SPLIT_SETTINGS = TrackSplitSettings(
    min_detections_to_start_segment=6, consecutive_misses_for_break=2, max_bounce_height_m=0.15
)
WIDE_LENS_FOCAL_LENGTH_PX = 525.0
WIDE_LENS = CaptureSettings(focal_length_px=WIDE_LENS_FOCAL_LENGTH_PX)
FRAME_PERIOD_NS = 1e9 / CaptureSettings().frame_rate_hz


def split_serve(scenario, settings):
    """Return the synthetic serve and how split_track divides its detections."""
    serve = make_synthetic_serve(scenario, settings)
    projections = {
        camera_id: camera.projection_matrix
        for camera_id, camera in planned_cameras(settings.focal_length_px).items()
    }
    detections = [
        detection
        for camera_detections in serve.detections.values()
        for detection in camera_detections
    ]
    return serve, split_track(detections, projections, FIT_SETTINGS, SPLIT_SETTINGS)


def misassigned_count(serve, track):
    """Return how many kept detections sit in a fitted segment of the wrong true kind."""
    true_segments = {segment.kind: segment for segment in serve.segments}
    return sum(
        not true_segments[fit.segment.kind].t_start_ns
        <= detection.t_ns
        <= true_segments[fit.segment.kind].t_end_ns
        for fit in track.segments
        for detection in fit.inliers
    )


class WideLensSplitTest(unittest.TestCase):
    def test_serve_splits_into_drop_post_bounce_and_outgoing(self):
        serve, track = split_serve(ServeScenario(), replace(WIDE_LENS, pixel_noise_sd_px=0.0))
        self.assertEqual(
            [fit.segment.kind for fit in track.segments],
            [SegmentKind.DROP, SegmentKind.POST_BOUNCE, SegmentKind.OUTGOING],
        )
        self.assertEqual(
            [track_break.kind for track_break in track.breaks], [BreakKind.BOUNCE, BreakKind.HIT]
        )
        self.assertEqual(misassigned_count(serve, track), 0)

    def test_breaks_land_within_a_frame_of_the_true_bounce_and_contact(self):
        serve, track = split_serve(ServeScenario(), replace(WIDE_LENS, pixel_noise_sd_px=0.0))
        bounce, hit = track.breaks
        self.assertLess(abs(bounce.t_ns - serve.segments[0].t_end_ns), FRAME_PERIOD_NS)
        self.assertLess(abs(hit.t_ns - serve.contact_t_ns), FRAME_PERIOD_NS)

    def test_noisy_serves_split_the_same_way(self):
        for seed in range(20):
            serve, track = split_serve(ServeScenario(), replace(WIDE_LENS, seed=seed))
            with self.subTest(seed=seed):
                self.assertEqual(
                    [track_break.kind for track_break in track.breaks],
                    [BreakKind.BOUNCE, BreakKind.HIT],
                )
                self.assertLessEqual(misassigned_count(serve, track), 1)


class StockLensSplitTest(unittest.TestCase):
    def test_hit_is_found_and_one_camera_tail_is_left_for_the_fallback_fit(self):
        _, track = split_serve(ServeScenario(), CaptureSettings(seed=0))
        self.assertEqual(
            [fit.segment.kind for fit in track.segments],
            [SegmentKind.DROP, SegmentKind.POST_BOUNCE],
        )
        self.assertEqual(
            [track_break.kind for track_break in track.breaks], [BreakKind.BOUNCE, BreakKind.HIT]
        )
        self.assertGreater(len(track.trailing_detections), 0)
        self.assertEqual(
            {detection.camera_id for detection in track.trailing_detections}, {CameraId.SIDE_RIGHT}
        )


class MissedSwingTest(unittest.TestCase):
    def test_missed_swing_has_no_hit_break(self):
        for seed in range(10):
            _, track = split_serve(
                replace(ServeScenario(), is_missed_swing=True), CaptureSettings(seed=seed)
            )
            with self.subTest(seed=seed):
                self.assertNotIn(BreakKind.HIT, [track_break.kind for track_break in track.breaks])
                self.assertEqual(
                    [fit.segment.kind for fit in track.segments],
                    [SegmentKind.DROP, SegmentKind.POST_BOUNCE],
                )


class OutlierTest(unittest.TestCase):
    def test_one_stray_detection_does_not_split_the_track(self):
        serve = make_synthetic_serve(ServeScenario(), replace(WIDE_LENS, seed=2))
        projections = {
            camera_id: camera.projection_matrix
            for camera_id, camera in planned_cameras(WIDE_LENS_FOCAL_LENGTH_PX).items()
        }
        detections = sorted(
            (
                detection
                for camera_detections in serve.detections.values()
                for detection in camera_detections
            ),
            key=lambda detection: detection.t_ns,
        )
        stray_index = 40
        stray = replace(
            detections[stray_index],
            uv=(detections[stray_index].uv[0], detections[stray_index].uv[1] - 50.0),
        )
        detections[stray_index] = stray

        track = split_track(detections, projections, FIT_SETTINGS, SPLIT_SETTINGS)

        self.assertEqual(
            [track_break.kind for track_break in track.breaks], [BreakKind.BOUNCE, BreakKind.HIT]
        )
        self.assertTrue(any(stray in fit.outliers for fit in track.segments))
