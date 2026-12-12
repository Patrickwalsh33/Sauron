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
    seconds_before_first_sighting=0.5,
    seconds_after_last_sighting=0.5,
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

    def test_a_moving_ball_starts_it_and_a_quiet_second_ends_it(self):
        serve = LiveServe(SETTINGS)
        for number, found in enumerate(ball_moving(LEFT, range(10))):
            serve.add(found, now_s=number * 0.1)
        self.assertFalse(serve.is_over(now_s=1.5))  # last moving ball at 0.9 s
        self.assertTrue(serve.is_over(now_s=1.95))

    def test_a_serve_that_keeps_moving_ends_at_the_longest_serve(self):
        serve = LiveServe(SETTINGS)
        for number, found in enumerate(ball_moving(LEFT, range(70))):
            serve.add(found, now_s=number * 0.1)
        self.assertTrue(serve.is_over(now_s=6.9))  # still moving, but 6 s after it started

    def test_a_lone_flicker_long_before_the_serve_is_forgotten(self):
        serve = LiveServe(SETTINGS)
        serve.add(sighting(LEFT, 1, 100.0), now_s=0.0)
        serve.add(sighting(LEFT, 2, 140.0), now_s=0.1)  # one false jump: not a serve yet
        self.assertFalse(serve.is_over(now_s=5.0))
        for number, found in enumerate(ball_moving(LEFT, range(50, 54))):
            serve.add(found, now_s=5.0 + number * 0.1)
        self.assertEqual(len(serve.moving), 4)  # the flicker is gone; only the serve is left
        self.assertTrue(serve.is_over(now_s=6.5))

    def test_the_same_frame_twice_is_not_movement(self):
        serve = LiveServe(SETTINGS)
        serve.add(sighting(LEFT, 3, 100.0), now_s=0.0)
        serve.add(sighting(LEFT, 3, 100.0), now_s=0.1)
        self.assertEqual(serve.moving, [])

    def test_window_covers_the_serve_on_each_cameras_own_clock(self):
        serve = LiveServe(SETTINGS)
        for number, found in enumerate(ball_moving(LEFT, range(10, 20))):
            serve.add(found, now_s=number * 0.1)
        offsets_ns = {LEFT: 0, RIGHT: 1_000_000}  # right's clock reads 1 ms behind shared time
        window = serve.window(offsets_ns)
        first_ns, last_ns = 11 * FRAME_NS, 19 * FRAME_NS  # frame 10 has nothing to move from
        self.assertEqual(window[LEFT], (first_ns - 500_000_000, last_ns + 500_000_000))
        self.assertEqual(window[RIGHT], (first_ns - 501_000_000, last_ns + 499_000_000))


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
        # Rising slowly after the bounce (10 px a frame), then hit: 120 px a frame, one way.
        slow = [(n, 400.0 + 10 * n, 500.0 - 5 * n) for n in range(6)]
        hit = [(6, 570.0, 475.0), (7, 690.0, 470.0)]
        serve = self.feed(path(LEFT, slow + hit))
        self.assertEqual(serve.hit.t_ns, 5 * FRAME_NS)  # the last sighting before the hit
        hit_at_s = 7 * FRAME_NS / 1e9
        self.assertFalse(serve.is_over(hit_at_s + 0.1))
        self.assertTrue(serve.is_over(hit_at_s + 0.31))  # no waiting for the ball to stop
        start_ns, end_ns = serve.window({LEFT: 0, RIGHT: 0})[LEFT]
        self.assertEqual(
            (start_ns, end_ns), (5 * FRAME_NS - 1_200_000_000, 5 * FRAME_NS + 300_000_000)
        )

    def test_a_bounce_is_not_a_hit(self):
        # Falling fast (60 px a frame), bouncing, rising slower (40 px a frame).
        fall = [(n, 300.0, 100.0 + 60 * n) for n in range(6)]
        rise = [(6, 300.0, 360.0), (7, 300.0, 320.0), (8, 300.0, 280.0)]
        self.assertIsNone(self.feed(path(LEFT, fall + rise)).hit)

    def test_false_sightings_jumping_about_are_not_a_hit(self):
        slow = [(n, 400.0 + 10 * n, 500.0) for n in range(6)]
        jumps = [(6, 900.0, 200.0), (7, 300.0, 800.0)]
        self.assertIsNone(self.feed(path(LEFT, slow + jumps)).hit)
