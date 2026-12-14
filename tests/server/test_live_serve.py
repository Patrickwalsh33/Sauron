"""The live serve trigger: the serve state machines find the hit; nothing else is judged."""

import unittest

from lib.config import load_judge_config
from lib.contracts import BallDetection2D, CameraId
from server.segment.live_serve import LiveServe
from server.segment.serve_machine import State
from tests.server.test_serve_machine import NS_PER_FRAME, Sim

CONFIG = load_judge_config()
LEFT, RIGHT = CameraId("side_left"), CameraId("side_right")


def feed(sim, camera_id=LEFT, every=3):
    """Feed a simulated path as live sees it (one frame in three); return the serve and the
    time of the last sighting."""
    serve = LiveServe(CONFIG.live_serve, CONFIG.serve_machine)
    now_s = 0.0
    for i, frame in enumerate(sim.frames):
        if frame is not None and i % every == 0:
            now_s = i * NS_PER_FRAME / 1e9
            serve.add(BallDetection2D(camera_id, i * NS_PER_FRAME, frame, 0.9, None), now_s)
    return serve, now_s


class LiveServeTest(unittest.TestCase):
    def test_a_serve_ends_soon_after_the_hit_and_the_window_is_around_it(self):
        sim = Sim().hold(30).bounce_then_rise_to(728).hit(-1150, -1610, frames=15)
        serve, last_s = feed(sim)
        later_s = last_s + 1.0  # the ball has left the picture: the hit is decided
        serve.is_over(later_s)
        self.assertIsNotNone(serve.hit)
        self.assertLessEqual(abs(serve.hit.t_ns / NS_PER_FRAME - sim.hit_frame), 3)
        self.assertEqual(serve.ball_state(), State.STRUCK)
        self.assertTrue(serve.is_over(later_s + CONFIG.live_serve.seconds_after_hit + 0.01))
        start_ns, end_ns = serve.window({LEFT: 0, RIGHT: 1_000_000})[RIGHT]
        before_ns = round(CONFIG.live_serve.seconds_before_hit * 1e9)
        after_ns = round(CONFIG.live_serve.seconds_after_hit * 1e9)
        self.assertEqual(end_ns - start_ns, before_ns + after_ns)
        self.assertEqual(start_ns, serve.hit.t_ns - before_ns - 1_000_000)  # right's clock

    def test_a_ball_dropped_and_rolling_away_is_never_judged(self):
        sim = Sim().hold(30)
        sim.du = -345
        serve, last_s = feed(sim.roll(80))
        self.assertFalse(serve.is_over(last_s + 5.0))
        self.assertIsNone(serve.hit)

    def test_the_state_follows_the_ball(self):
        sim = Sim().hold(30)
        serve, _ = feed(sim)
        self.assertEqual(serve.ball_state(), State.HELD)
        sim.fly_until(lambda each: each.v > 800)
        serve, _ = feed(sim)
        self.assertEqual(serve.ball_state(), State.DROPPED)

    def test_a_skeleton_before_any_ball_is_fine(self):
        serve = LiveServe(CONFIG.live_serve, CONFIG.serve_machine)
        serve.see(CameraId.SIDE_LEFT, None)  # the live skeleton arrives before the first ball
        self.assertFalse(serve.is_over(1.0))

    def test_a_ball_lying_still_never_starts_a_serve(self):
        serve = LiveServe(CONFIG.live_serve, CONFIG.serve_machine)
        for number in range(50):
            found = BallDetection2D(
                LEFT, number * NS_PER_FRAME, (400.0 + number % 2, 300.0), 0.9, None
            )
            serve.add(found, now_s=number * 0.02)
        self.assertFalse(serve.is_over(now_s=100.0))
        self.assertEqual(serve.moving, [])


if __name__ == "__main__":
    unittest.main()
