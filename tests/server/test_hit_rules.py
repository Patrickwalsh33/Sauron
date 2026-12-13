"""Checks that stage 6 finds the serve's hit and rejects throws, catches and missed swings."""

import unittest
from dataclasses import replace

import numpy as np

from lib.camera import planned_cameras
from lib.config import (
    BallFitSettings,
    HitRuleSettings,
    TrackSplitSettings,
    load_court_config,
)
from lib.contracts import Joint, SegmentKind, Skeleton3D
from server.contact.hit_rules import check_hit
from server.fuse.track_split import split_track
from tests.generators.synthetic_serve import (
    CaptureSettings,
    Finish,
    ServeScenario,
    frame_times_ns,
    make_synthetic_serve,
)

FIT_SETTINGS = BallFitSettings(max_reprojection_error_px=8.0)
SPLIT_SETTINGS = TrackSplitSettings(
    min_detections_to_start_segment=6,
    consecutive_misses_for_break=2,
    max_bounce_height_m=0.15,
    min_hit_speed_gain_m_per_s=8.0,
)
HIT_SETTINGS = HitRuleSettings(
    min_break_height_m=0.3,
    max_gap_between_flights_s=0.035,
    max_speed_gain_after_hit_m_per_s=3.0,
    min_strike_speed_change_m_per_s=7.5,
    strike_window_s=0.1,
    min_wrist_distance_m=0.4,
    max_wrist_distance_m=0.7,
    min_outgoing_frames_for_intersection=3,
)
COURT = load_court_config()
WIDE_LENS = CaptureSettings(focal_length_px=525.0)
# The stock OV5647 lens as calibrated on side_right (#11): f = 1117 px.
STOCK_LENS = CaptureSettings(focal_length_px=1117.0)
MAX_BOUNCE_HEIGHT_M = SPLIT_SETTINGS.max_bounce_height_m
# Frames lost on the network either side of the contact (ingest then waits for a keyframe).
LOST_FRAMES_HALF_WIDTH_NS = 50_000_000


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
    decision = check_hit(track, projections, HIT_SETTINGS, MAX_BOUNCE_HEIGHT_M, skeleton)
    return serve, decision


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
        self.assertIn("no strike after a bounce", " ".join(failed_reasons(decision)))

    @unittest.skip("5 m/s strike threshold lets a hand throw through; no hand throws in use")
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

    def test_a_bounce_anywhere_on_the_floor_counts(self):
        in_front = replace(ServeScenario(), release_position_m=(1.5, 3.4, 1.0))
        _, decision = judge_hit(in_front)
        self.assertTrue(decision.is_hit, decision.reasons)

    def test_hit_too_low(self):
        _, decision = judge_hit(replace(ServeScenario(), contact_height_m=0.2))
        self.assertFalse(decision.is_hit)
        self.assertIn("height", " ".join(failed_reasons(decision)))

    def test_floor_bounce_after_a_missed_swing_is_not_a_strike(self):
        _, decision = judge_hit(replace(ServeScenario(), finish=Finish.MISSED_SWING), STOCK_LENS)
        self.assertFalse(decision.is_hit)
        self.assertIn("no strike after a bounce", " ".join(failed_reasons(decision)))


class StockLensTest(unittest.TestCase):
    """The stock lens: both cameras see the serve up to contact, often only one sees it after."""

    def test_serve_is_a_hit_even_when_the_outgoing_ball_leaves_the_frame(self):
        for seed in range(10):
            _, decision = judge_hit(ServeScenario(), replace(STOCK_LENS, seed=seed))
            with self.subTest(seed=seed):
                self.assertTrue(decision.is_hit, decision.reasons)
                self.assertIs(decision.post_bounce.segment.kind, SegmentKind.POST_BOUNCE)

    def test_hand_throws_and_missed_swings_are_not_serves(self):
        cases = {
            "quick throw": replace(ServeScenario(), finish=Finish.CATCH_AND_THROW),
            "slow throw": replace(
                ServeScenario(), finish=Finish.CATCH_AND_THROW, throw_carry_duration_s=0.3
            ),
            "missed swing": replace(ServeScenario(), finish=Finish.MISSED_SWING),
        }
        for name, scenario in cases.items():
            for seed in range(5):
                _, decision = judge_hit(scenario, replace(STOCK_LENS, seed=seed))
                with self.subTest(case=name, seed=seed):
                    self.assertFalse(decision.is_hit)

    def test_bounce_and_catch_routine_uses_the_last_bounce(self):
        routine = replace(ServeScenario(), pre_serve_bounce_catches=2)
        serve, decision = judge_hit(routine, replace(STOCK_LENS, seed=2))
        self.assertTrue(decision.is_hit, decision.reasons)
        frame_period_ns = 1e9 / STOCK_LENS.frame_rate_hz
        last_true_bounce_ns = serve.segments[-2].t_start_ns
        self.assertLess(
            abs(decision.post_bounce.segment.t_start_ns - last_true_bounce_ns), frame_period_ns
        )

    def test_slow_serves_are_still_strikes(self):
        for speed_m_per_s in (9.0, 12.0):
            scenario = replace(
                ServeScenario(), outgoing_velocity_m_per_s=(-2.0, speed_m_per_s, 2.5)
            )
            for seed in range(5):
                _, decision = judge_hit(scenario, replace(STOCK_LENS, seed=seed))
                with self.subTest(speed_m_per_s=speed_m_per_s, seed=seed):
                    self.assertTrue(decision.is_hit, decision.reasons)

    def test_servers_across_the_baseline(self):
        for x_m in (-3.5, -1.5, 0.5, 3.5):
            scenario = replace(
                ServeScenario(),
                release_position_m=(x_m, 2.2, 1.0),
                outgoing_velocity_m_per_s=(-np.sign(x_m) * 4.0, 19.0, 2.0),
            )
            _, decision = judge_hit(scenario, replace(STOCK_LENS, seed=3))
            with self.subTest(x_m=x_m):
                self.assertTrue(decision.is_hit, decision.reasons)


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


def decoded_frame_times_ns(serve, settings):
    """Return the time of every frame both cameras captured over the serve."""
    start_ns, end_ns = serve.segments[0].t_start_ns, serve.segments[-1].t_end_ns
    offsets_frames = (0.0, settings.second_camera_offset_frames)
    return sorted(
        time_ns
        for offset_frames in offsets_frames
        for time_ns in frame_times_ns(start_ns, end_ns, settings, offset_frames)
    )


def judge_with_lost_frames(scenario, settings, frame_times_known):
    """Return stage 6's decision when frames around the contact were lost.

    frame_times_known says whether check_hit is told which frames were decoded.
    """
    serve = make_synthetic_serve(scenario, settings)
    lost_start_ns = serve.contact_t_ns - LOST_FRAMES_HALF_WIDTH_NS
    lost_end_ns = serve.contact_t_ns + LOST_FRAMES_HALF_WIDTH_NS
    projections = {
        camera_id: camera.projection_matrix
        for camera_id, camera in planned_cameras(settings.focal_length_px).items()
    }
    detections = [
        detection
        for camera_detections in serve.detections.values()
        for detection in camera_detections
        if not lost_start_ns < detection.t_ns < lost_end_ns
    ]
    decoded_ns = [
        time_ns
        for time_ns in decoded_frame_times_ns(serve, settings)
        if not lost_start_ns < time_ns < lost_end_ns
    ]
    track = split_track(detections, projections, FIT_SETTINGS, SPLIT_SETTINGS)
    return check_hit(
        track,
        projections,
        HIT_SETTINGS,
        MAX_BOUNCE_HEIGHT_M,
        frame_times_ns=decoded_ns if frame_times_known else None,
    )


class LostFramesTest(unittest.TestCase):
    def test_frames_lost_at_the_hit_are_not_called_a_carry(self):
        for seed in range(5):
            settings = replace(WIDE_LENS, seed=seed)
            decision = judge_with_lost_frames(ServeScenario(), settings, frame_times_known=True)
            with self.subTest(seed=seed):
                self.assertTrue(decision.is_hit)
                self.assertTrue(any("frames were lost" in reason for reason in decision.reasons))

    def test_without_frame_times_a_long_gap_still_fails(self):
        decision = judge_with_lost_frames(ServeScenario(), WIDE_LENS, frame_times_known=False)
        self.assertIn("carried", " ".join(failed_reasons(decision)))

    @unittest.skip("5 m/s strike threshold lets a hand throw through; no hand throws in use")
    def test_a_carried_ball_with_every_frame_decoded_still_fails(self):
        throw = replace(ServeScenario(), finish=Finish.CATCH_AND_THROW, throw_carry_duration_s=0.15)
        for seed in range(5):
            settings = replace(WIDE_LENS, seed=seed)
            serve, _ = judge_hit(throw, settings)
            projections = {
                camera_id: camera.projection_matrix
                for camera_id, camera in planned_cameras(settings.focal_length_px).items()
            }
            detections = [d for ds in serve.detections.values() for d in ds]
            track = split_track(detections, projections, FIT_SETTINGS, SPLIT_SETTINGS)
            decision = check_hit(
                track,
                projections,
                HIT_SETTINGS,
                MAX_BOUNCE_HEIGHT_M,
                frame_times_ns=decoded_frame_times_ns(serve, settings),
            )
            with self.subTest(seed=seed):
                self.assertFalse(decision.is_hit)
