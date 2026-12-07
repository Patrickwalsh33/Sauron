"""Checks that stage 6 finds the serve's hit and rejects throws, catches and missed swings."""

import unittest
from dataclasses import replace

import numpy as np

from common.config import (
    BallFitSettings,
    CourtConfig,
    HitRuleSettings,
    TrackSplitSettings,
)
from common.contracts import Joint, SegmentKind, Skeleton3D
from server.contact.hit_rules import check_hit
from server.fuse.track_split import split_track
from tools.synthetic_serve import (
    CaptureSettings,
    Finish,
    ServeScenario,
    make_synthetic_serve,
    planned_cameras,
)

FIT_SETTINGS = BallFitSettings(max_reprojection_error_px=8.0)
SPLIT_SETTINGS = TrackSplitSettings(
    min_detections_to_start_segment=6,
    consecutive_misses_for_break=2,
    max_bounce_height_m=0.15,
    min_hit_speed_toward_net_m_per_s=8.0,
)
HIT_SETTINGS = HitRuleSettings(
    min_break_height_m=0.3,
    max_gap_between_flights_s=0.035,
    max_speed_gain_after_hit_m_per_s=2.0,
    min_wrist_distance_m=0.4,
    max_wrist_distance_m=0.7,
    min_outgoing_frames_for_intersection=3,
)
COURT = CourtConfig(width_m=10.0, net_y_m=10.0, service_line_distance_from_net_m=6.95)
WIDE_LENS = CaptureSettings(focal_length_px=525.0)


def judge_hit(scenario, settings=WIDE_LENS, skeleton=None):
    """Return the synthetic serve and stage 6's decision on it."""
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
    track = split_track(detections, projections, FIT_SETTINGS, SPLIT_SETTINGS)
    return serve, check_hit(track, COURT, HIT_SETTINGS, skeleton)


def failed_reasons(decision):
    """Return the reasons that report a failed rule."""
    return [reason for reason in decision.reasons if reason.startswith("FAIL")]


def skeleton_with_wrist(t_ns, wrist_position_m):
    """Return a skeleton holding only a right wrist at the given position."""
    return Skeleton3D(t_ns=t_ns, joints={Joint.RIGHT_WRIST: np.asarray(wrist_position_m)})


class ValidServeTest(unittest.TestCase):
    def test_serve_is_a_hit_with_drop_post_bounce_and_outgoing(self):
        for seed in range(10):
            _, decision = judge_hit(ServeScenario(), replace(WIDE_LENS, seed=seed))
            with self.subTest(seed=seed):
                self.assertTrue(decision.is_hit, decision.reasons)
                self.assertIs(decision.post_bounce.segment.kind, SegmentKind.POST_BOUNCE)
                self.assertIs(decision.outgoing.segment.kind, SegmentKind.OUTGOING)
                self.assertEqual(failed_reasons(decision), [])

    def test_hit_break_is_at_the_true_contact(self):
        serve, decision = judge_hit(ServeScenario(), replace(WIDE_LENS, pixel_noise_sd_px=0.0))
        frame_period_ns = 1e9 / WIDE_LENS.frame_rate_hz
        self.assertLess(abs(decision.hit_break.t_ns - serve.contact_t_ns), frame_period_ns)

    def test_bounce_and_catch_routine_is_skipped_and_the_last_bounce_used(self):
        routine = replace(ServeScenario(), pre_serve_bounce_catches=2)
        serve, decision = judge_hit(routine, replace(WIDE_LENS, seed=1))
        self.assertTrue(decision.is_hit, decision.reasons)
        last_true_bounce_ns = serve.segments[-2].t_start_ns
        frame_period_ns = 1e9 / WIDE_LENS.frame_rate_hz
        self.assertLess(
            abs(decision.post_bounce.segment.t_start_ns - last_true_bounce_ns), frame_period_ns
        )


class NotAServeTest(unittest.TestCase):
    def test_missed_swing(self):
        _, decision = judge_hit(replace(ServeScenario(), finish=Finish.MISSED_SWING))
        self.assertFalse(decision.is_hit)
        self.assertIn("no flight leaves toward the net", " ".join(failed_reasons(decision)))

    def test_quick_and_slow_hand_throws(self):
        for carry_duration_s in (0.15, 0.3):
            throw = replace(
                ServeScenario(),
                finish=Finish.CATCH_AND_THROW,
                throw_carry_duration_s=carry_duration_s,
            )
            for seed in range(10):
                _, decision = judge_hit(throw, replace(WIDE_LENS, seed=seed))
                with self.subTest(carry_duration_s=carry_duration_s, seed=seed):
                    self.assertFalse(decision.is_hit)
                    self.assertNotEqual(failed_reasons(decision), [])

    def test_bounce_in_front_of_the_service_line(self):
        in_front = replace(ServeScenario(), release_position_m=(1.5, 3.4, 1.0))
        _, decision = judge_hit(in_front)
        self.assertFalse(decision.is_hit)
        self.assertIn("service line", " ".join(failed_reasons(decision)))

    def test_hit_too_low(self):
        _, decision = judge_hit(replace(ServeScenario(), contact_height_m=0.2))
        self.assertFalse(decision.is_hit)
        self.assertIn("height", " ".join(failed_reasons(decision)))

    def test_stock_lens_outgoing_seen_by_one_camera_says_why(self):
        _, decision = judge_hit(ServeScenario(), CaptureSettings(seed=0))
        self.assertFalse(decision.is_hit)
        self.assertIn("one camera", " ".join(failed_reasons(decision)))


class WristRuleTest(unittest.TestCase):
    def test_without_a_skeleton_the_wrist_rule_is_skipped(self):
        _, decision = judge_hit(ServeScenario(), replace(WIDE_LENS, pixel_noise_sd_px=0.0))
        self.assertTrue(any(reason.startswith("SKIP") for reason in decision.reasons))

    def test_wrist_at_racket_length_passes_and_far_away_fails(self):
        serve = make_synthetic_serve(ServeScenario(), replace(WIDE_LENS, pixel_noise_sd_px=0.0))
        contact_m = serve.contact_position
        for wrist_offset_m, should_hit in ((0.55, True), (1.2, False)):
            wrist_m = contact_m - np.array([0.0, 0.0, wrist_offset_m])
            skeleton = skeleton_with_wrist(serve.contact_t_ns, wrist_m)
            _, decision = judge_hit(
                ServeScenario(), replace(WIDE_LENS, pixel_noise_sd_px=0.0), skeleton
            )
            with self.subTest(wrist_offset_m=wrist_offset_m):
                self.assertEqual(decision.is_hit, should_hit, decision.reasons)
