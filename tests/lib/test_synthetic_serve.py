"""Checks the synthetic serve: its physics, its camera views and the detection noise."""

import json
import unittest
from dataclasses import replace

import numpy as np

from lib.ballistics import position_at, velocity_at
from lib.camera import planned_cameras
from lib.contracts import CameraId, SegmentKind
from lib.geometry import project
from tests.generators.synthetic_serve import (
    CaptureSettings,
    Finish,
    ServeScenario,
    SyntheticServe,
    make_synthetic_serve,
)

NOISE_FREE = CaptureSettings(pixel_noise_sd_px=0.0)
# Camera Module 3 Wide: about 102 degrees across, so f = 648 / tan(51) at 1296 px.
WIDE_LENS_FOCAL_LENGTH_PX = 525.0


def segment_of(serve, kind):
    """Return the true segment of the given kind."""
    (segment,) = [segment for segment in serve.segments if segment.kind is kind]
    return segment


def frames_seen(serve, camera_id, kind):
    """Return how many of the camera's detections fall inside the segment of the given kind."""
    segment = segment_of(serve, kind)
    return sum(
        segment.t_start_ns <= detection.t_ns < segment.t_end_ns
        for detection in serve.detections[camera_id]
    )


class PhysicsTest(unittest.TestCase):
    def setUp(self):
        self.scenario = ServeScenario()
        self.serve = make_synthetic_serve(self.scenario, NOISE_FREE)

    def test_segments_come_in_serve_order_and_meet_end_to_end(self):
        kinds = [segment.kind for segment in self.serve.segments]
        self.assertEqual(kinds, [SegmentKind.DROP, SegmentKind.POST_BOUNCE, SegmentKind.OUTGOING])
        for earlier, later in zip(self.serve.segments, self.serve.segments[1:], strict=False):
            self.assertEqual(earlier.t_end_ns, later.t_start_ns)
            # Boundaries are whole nanoseconds, so the ends agree to well under a micron.
            np.testing.assert_allclose(
                position_at(earlier, earlier.t_end_ns),
                position_at(later, later.t_start_ns),
                atol=1e-6,
            )

    def test_bounce_is_on_the_floor_and_loses_speed(self):
        drop = segment_of(self.serve, SegmentKind.DROP)
        impact_velocity = velocity_at(drop, drop.t_end_ns)
        post_bounce = segment_of(self.serve, SegmentKind.POST_BOUNCE)
        self.assertAlmostEqual(position_at(drop, drop.t_end_ns)[2], 0.0, places=6)
        rebound_velocity = velocity_at(post_bounce, post_bounce.t_start_ns)
        self.assertAlmostEqual(rebound_velocity[2], -self.scenario.restitution * impact_velocity[2])

    def test_contact_is_at_the_requested_height_while_the_ball_falls(self):
        post_bounce = segment_of(self.serve, SegmentKind.POST_BOUNCE)
        self.assertAlmostEqual(self.serve.contact_position[2], 0.7, places=6)
        self.assertEqual(self.serve.contact_t_ns, post_bounce.t_end_ns)
        self.assertLess(velocity_at(post_bounce, post_bounce.t_end_ns)[2], 0.0)

    def test_missed_swing_has_no_contact_and_falls_back_to_the_floor(self):
        serve = make_synthetic_serve(replace(self.scenario, finish=Finish.MISSED_SWING), NOISE_FREE)
        self.assertEqual(
            [segment.kind for segment in serve.segments],
            [SegmentKind.DROP, SegmentKind.POST_BOUNCE],
        )
        self.assertIsNone(serve.contact_t_ns)
        post_bounce = segment_of(serve, SegmentKind.POST_BOUNCE)
        self.assertAlmostEqual(position_at(post_bounce, post_bounce.t_end_ns)[2], 0.0, places=6)

    def test_contact_above_the_bounce_apex_is_rejected(self):
        with self.assertRaises(ValueError):
            make_synthetic_serve(replace(self.scenario, contact_height_m=2.0), NOISE_FREE)


class CameraTest(unittest.TestCase):
    def test_level_camera_sees_points_at_its_height_on_the_middle_row(self):
        for camera in planned_cameras().values():
            _, v = project(camera.projection_matrix, np.array([0.0, 2.0, 1.0]))
            self.assertAlmostEqual(v, camera.image_height_px / 2)

    def test_both_cameras_see_the_ball_up_to_contact(self):
        serve = make_synthetic_serve(ServeScenario(), NOISE_FREE)
        for camera_id, camera in planned_cameras().items():
            for kind in (SegmentKind.DROP, SegmentKind.POST_BOUNCE):
                with self.subTest(camera=camera_id, segment=kind):
                    self.assertGreaterEqual(frames_seen(serve, camera_id, kind), 3)
            u, v = project(camera.projection_matrix, serve.contact_position)
            self.assertTrue(0 <= u < camera.image_width_px and 0 <= v < camera.image_height_px)

    def test_one_camera_sees_enough_of_the_outgoing_ball_for_path_intersection(self):
        serve = make_synthetic_serve(ServeScenario(), NOISE_FREE)
        outgoing_frames = [
            frames_seen(serve, camera_id, SegmentKind.OUTGOING) for camera_id in serve.detections
        ]
        self.assertGreaterEqual(max(outgoing_frames), 3)

    def test_wide_lens_lets_both_cameras_follow_the_outgoing_ball(self):
        wide_lens = replace(NOISE_FREE, focal_length_px=WIDE_LENS_FOCAL_LENGTH_PX)
        serve = make_synthetic_serve(ServeScenario(), wide_lens)
        for camera_id in serve.detections:
            with self.subTest(camera=camera_id):
                self.assertGreaterEqual(frames_seen(serve, camera_id, SegmentKind.OUTGOING), 3)


class DetectionTest(unittest.TestCase):
    def test_noise_free_detections_are_exact_projections(self):
        serve = make_synthetic_serve(ServeScenario(), NOISE_FREE)
        cameras = planned_cameras()
        for detection in serve.detections[CameraId.SIDE_LEFT]:
            true_position = serve.true_position_at(detection.t_ns)
            expected_uv = project(cameras[detection.camera_id].projection_matrix, true_position)
            np.testing.assert_allclose(detection.uv, expected_uv)

    def test_second_camera_runs_half_a_frame_behind(self):
        serve = make_synthetic_serve(ServeScenario(), NOISE_FREE)
        frame_period_ns = 1e9 / NOISE_FREE.frame_rate_hz
        first_left = serve.detections[CameraId.SIDE_LEFT][0].t_ns
        offsets = [
            (detection.t_ns - first_left) % frame_period_ns
            for detection in serve.detections[CameraId.SIDE_RIGHT]
        ]
        np.testing.assert_allclose(offsets, frame_period_ns / 2, atol=1.0)

    def test_pixel_noise_has_the_requested_spread(self):
        noisy = make_synthetic_serve(ServeScenario(), CaptureSettings(seed=7))
        exact = make_synthetic_serve(ServeScenario(), NOISE_FREE)
        errors = [
            np.subtract(noisy_detection.uv, exact_detection.uv)
            for camera_id in exact.detections
            for noisy_detection, exact_detection in zip(
                noisy.detections[camera_id], exact.detections[camera_id], strict=True
            )
        ]
        self.assertAlmostEqual(float(np.std(errors)), 2.0, delta=0.4)

    def test_dropped_detections_are_removed(self):
        settings = replace(NOISE_FREE, dropout_probability=0.5, seed=3)
        full = make_synthetic_serve(ServeScenario(), NOISE_FREE)
        thinned = make_synthetic_serve(ServeScenario(), settings)
        for camera_id in full.detections:
            self.assertLess(len(thinned.detections[camera_id]), len(full.detections[camera_id]))

    def test_same_seed_gives_the_same_serve(self):
        first = make_synthetic_serve(ServeScenario(), CaptureSettings(seed=11))
        second = make_synthetic_serve(ServeScenario(), CaptureSettings(seed=11))
        self.assertEqual(first.as_dict(), second.as_dict())


class RoutineAndThrowTest(unittest.TestCase):
    def test_routine_brings_the_ball_back_to_the_release_point_before_each_drop(self):
        scenario = replace(ServeScenario(), pre_serve_bounce_catches=2)
        serve = make_synthetic_serve(scenario, NOISE_FREE)
        self.assertEqual(len(serve.held_pieces), 2)
        for piece in serve.held_pieces:
            np.testing.assert_allclose(
                serve.true_position_at(piece.t_end_ns), scenario.release_position_m, atol=1e-6
            )

    def test_throw_has_no_racket_contact_and_leaves_from_the_hand(self):
        throw = replace(ServeScenario(), finish=Finish.CATCH_AND_THROW)
        serve = make_synthetic_serve(throw, NOISE_FREE)
        (carry,) = serve.held_pieces
        outgoing = segment_of(serve, SegmentKind.OUTGOING)
        self.assertIsNone(serve.contact_t_ns)
        self.assertEqual(carry.t_end_ns, outgoing.t_start_ns)
        np.testing.assert_allclose(
            velocity_at(outgoing, outgoing.t_start_ns), throw.outgoing_velocity_m_per_s
        )


class SavedServeTest(unittest.TestCase):
    def test_routine_serve_round_trips_through_json(self):
        routine = replace(ServeScenario(), pre_serve_bounce_catches=1)
        serve = make_synthetic_serve(routine, CaptureSettings(seed=5))
        rebuilt = SyntheticServe.from_dict(json.loads(json.dumps(serve.as_dict())))
        self.assertEqual(rebuilt.as_dict(), serve.as_dict())

    def test_json_round_trip(self):
        serve = make_synthetic_serve(ServeScenario(), CaptureSettings(seed=5))
        rebuilt = SyntheticServe.from_dict(json.loads(json.dumps(serve.as_dict())))
        self.assertEqual(rebuilt.as_dict(), serve.as_dict())


def test_fixture_gives_a_serve_with_both_cameras(synthetic_serve):
    assert set(synthetic_serve.detections) == {CameraId.SIDE_LEFT, CameraId.SIDE_RIGHT}
