"""Checks the live serve trigger: a moving ball starts a serve, quiet ends it, a still one never."""

import unittest

from lib.config import LiveServeSettings
from lib.contracts import BallDetection2D, CameraId
from server.segment.live_serve import LiveServe

SETTINGS = LiveServeSettings(
    min_move_px=6.0,
    min_start_sightings=3,
    quiet_s=1.0,
    max_serve_s=6.0,
    bounce_drop_px=150.0,
    hit_min_px_s=1500.0,
    hit_speedup=2.0,
    hit_max_turn_deg=30.0,
    seconds_before_hit=1.2,
    seconds_after_hit=0.3,
)
LEFT, RIGHT = CameraId("side_left"), CameraId("side_right")
FRAME_NS = 21_739_130  # 46 fps


def sighting(camera_id, frame_number, u, v=300.0):
    """Return a ball found at (u, v) in one camera's frame."""
    return BallDetection2D(camera_id, frame_number * FRAME_NS, (u, v), 0.95, None)


def ball_moving(camera_id, frame_numbers):
    """Return sightings of a ball moving 20 px a frame."""
    return [sighting(camera_id, number, 100.0 + 20.0 * number) for number in frame_numbers]


class LiveServeTest(unittest.TestCase):
    def test_a_ball_lying_still_never_starts_a_serve(self):
        serve = LiveServe(SETTINGS)
        for number in range(50):
            serve.add(sighting(LEFT, number, 400.0 + number % 2), now_s=number * 0.02)
        self.assertFalse(serve.is_over(now_s=100.0))

    def test_a_ball_moved_and_stopped_with_no_hit_is_forgotten_not_judged(self):
        serve = LiveServe(SETTINGS)
        for number, found in enumerate(ball_moving(LEFT, range(10))):
            serve.add(found, now_s=number * 0.1)
        self.assertIsNotNone(serve.started_at_s)
        self.assertFalse(serve.is_over(now_s=1.95))  # quiet for a second: carried, not served
        self.assertEqual(serve.moving, [])
        self.assertIsNone(serve.started_at_s)

    def test_a_ball_that_keeps_moving_with_no_hit_is_never_judged(self):
        serve = LiveServe(SETTINGS)
        for number, found in enumerate(ball_moving(LEFT, range(100))):
            serve.add(found, now_s=number * 0.1)
            self.assertFalse(serve.is_over(now_s=number * 0.1))

    def test_the_same_frame_twice_is_not_movement(self):
        serve = LiveServe(SETTINGS)
        serve.add(sighting(LEFT, 3, 100.0), now_s=0.0)
        serve.add(sighting(LEFT, 3, 100.0), now_s=0.1)
        self.assertEqual(serve.moving, [])


def path(camera_id, points):
    """Sightings at (frame number, u, v)."""
    return [sighting(camera_id, number, u, v) for number, u, v in points]


class HitTest(unittest.TestCase):
    def feed(self, sightings):
        serve = LiveServe(SETTINGS)
        for each in sightings:
            serve.add(each, each.t_ns / 1e9)
        return serve

    def test_a_hit_ends_the_serve_soon_after_and_the_window_is_around_it(self):
        # Dropped (60 px a frame down), bounced at frame 6, rising slowly, then hit at frame 12.
        drop = [(n, 400.0, 200.0 + 60 * n) for n in range(6)] + [(6, 400.0, 530.0)]
        slow = [(7 + n, 400.0 + 10 * n, 520.0 - 5 * n) for n in range(6)]
        hit = [(13, 570.0, 490.0), (14, 690.0, 485.0)]
        serve = self.feed(path(LEFT, drop + slow + hit))
        self.assertEqual(serve.hit.t_ns, 12 * FRAME_NS)  # the last sighting before the hit
        hit_at_s = 14 * FRAME_NS / 1e9
        self.assertFalse(serve.is_over(hit_at_s + 0.1))
        self.assertTrue(serve.is_over(hit_at_s + 0.31))  # no waiting for the ball to stop
        start_ns, end_ns = serve.window({LEFT: 0, RIGHT: 0})[LEFT]
        self.assertEqual(
            (start_ns, end_ns), (12 * FRAME_NS - 1_200_000_000, 12 * FRAME_NS + 300_000_000)
        )
        right_start_ns, _ = serve.window({LEFT: 0, RIGHT: 1_000_000})[RIGHT]
        self.assertEqual(right_start_ns, start_ns - 1_000_000)  # on the right camera's own clock

    def test_a_bounce_is_not_a_hit(self):
        # Falling fast (60 px a frame), bouncing, rising slower (40 px a frame).
        fall = [(n, 300.0, 100.0 + 60 * n) for n in range(6)]
        rise = [(6, 300.0, 360.0), (7, 300.0, 320.0), (8, 300.0, 280.0)]
        self.assertIsNone(self.feed(path(LEFT, fall + rise)).hit)

    def test_a_tossed_ball_speeding_up_as_it_falls_is_not_a_hit(self):
        # Tossed up, slowing to the top, then falling faster and faster: no bounce yet.
        up = [(n, 400.0, 500.0 - 40 * n + 2 * n * n) for n in range(10)]
        down = [(10 + n, 400.0, up[-1][2] + 5 * (n + 1) ** 2) for n in range(8)]
        self.assertIsNone(self.feed(path(LEFT, up + down)).hit)

    def test_false_sightings_jumping_about_are_not_a_hit(self):
        slow = [(n, 400.0 + 10 * n, 500.0) for n in range(6)]
        jumps = [(6, 900.0, 200.0), (7, 300.0, 800.0)]
        self.assertIsNone(self.feed(path(LEFT, slow + jumps)).hit)
