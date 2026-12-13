"""Checks the replay video copes with real serves: no contact, no waist, far half, late ball."""

import unittest
from dataclasses import replace

import numpy as np
from PIL import Image, ImageDraw

from lib.config import load_court_config
from lib.contracts import VerdictResult
from tests.generators.synthetic_serve import Finish, ServeScenario
from tests.server.test_pipeline import run
from tools.replay.ball_sprites import ball_sprites
from tools.replay.replay import build_replay
from tools.replay.replay_scene import HEIGHT, WIDTH
from tools.replay.verdict_card import FPS, HELVETICA
from tools.replay.video import (
    GAP_LABEL_FONT,
    camera_shot,
    framing,
    render_frame,
    replay_time_s,
    video_timing,
)

COURT = load_court_config()
STEP_NS = 20_000_000  # coarser than the real 2 ms, to keep the tests fast
MAX_GAP_NS = 35_000_000
HAS_FONTS = HELVETICA.exists() and GAP_LABEL_FONT.exists()  # macOS system fonts


def yellow_ball_turns(count=8) -> list[Image.Image]:
    """Return a stand-in for the rendered ball: plain yellow discs."""
    turns = []
    for _ in range(count):
        turn = Image.new("RGBA", (64, 64))
        ImageDraw.Draw(turn).ellipse((2, 2, 61, 61), fill=(230, 220, 60, 255))
        turns.append(turn)
    return turns


SPRITES = ball_sprites(yellow_ball_turns())
NO_CONTACT = replace(ServeScenario(), finish=Finish.CATCH_AND_THROW)


def replay_of(scenario=None):
    """Return the replay of a synthetic serve judged by the real pipeline."""
    _, record = run(scenario)
    return build_replay(record, COURT, STEP_NS, MAX_GAP_NS)


def rotated_to_far_half(replay):
    """Return the same serve played from the other end: half a turn about the court's middle."""

    def turned(point):
        if point is None:
            return None
        return np.array([-point[0], COURT.length_m - point[1], point[2]])

    body = [
        None if joints is None else {joint: turned(place) for joint, place in joints.items()}
        for joints in replay.body
    ]
    contact = replace(replay.contact, position=turned(replay.contact.position))
    ball = [turned(point) for point in replay.ball]
    return replace(replay, ball=ball, body=body, contact=contact)


class TimingTest(unittest.TestCase):
    def test_video_freezes_exactly_on_contact(self):
        replay = replay_of()
        timing = video_timing(replay)
        self.assertEqual(replay_time_s(timing, timing.freeze_s), replay.contact.time_s)
        self.assertEqual(replay_time_s(timing, timing.length_s), replay.contact.time_s)

    def test_replay_never_runs_backwards(self):
        timing = video_timing(replay_of())
        times = [
            replay_time_s(timing, number / FPS) for number in range(round(timing.length_s * FPS))
        ]
        self.assertTrue(
            all(later >= earlier for earlier, later in zip(times, times[1:], strict=False))
        )

    def test_without_a_contact_it_freezes_on_the_last_sample(self):
        replay = replay_of(NO_CONTACT)
        self.assertIsNone(replay.contact)
        timing = video_timing(replay)
        self.assertEqual(replay_time_s(timing, timing.length_s), replay.times_s[-1])


class CameraTest(unittest.TestCase):
    def test_net_is_on_the_right_from_either_end(self):
        for replay in (replay_of(), rotated_to_far_half(replay_of())):
            frame, timing = framing(replay), video_timing(replay)
            focus = frame.target
            shot = camera_shot(replay, timing, frame, timing.verdict_s)
            toward_net = np.array([0.0, np.sign(replay.court.net.y_m - focus[1]), 0.0])
            self.assertGreater(shot.project(focus + toward_net)[0], shot.project(focus)[0])

    def test_contact_stays_well_inside_the_frame_once_zoomed_in(self):
        for replay in (replay_of(), rotated_to_far_half(replay_of())):
            timing = video_timing(replay)
            shot = camera_shot(replay, timing, framing(replay), timing.verdict_s)
            right_px, down_px = shot.project(replay.contact.position)
            self.assertTrue(WIDTH * 0.2 < right_px < WIDTH * 0.8)
            self.assertTrue(HEIGHT * 0.2 < down_px < HEIGHT * 0.8)

    def test_the_whole_body_at_the_strike_is_in_frame(self):
        for replay in (replay_of(), rotated_to_far_half(replay_of())):
            timing = video_timing(replay)
            shot = camera_shot(replay, timing, framing(replay), timing.verdict_s)
            joints = replay.body[replay.contact.index]
            pixels = shot.project(list(joints.values()))
            self.assertTrue((pixels[:, 0] > 0).all() and (pixels[:, 0] < WIDTH).all())
            self.assertTrue((pixels[:, 1] > 0).all() and (pixels[:, 1] < HEIGHT).all())


@unittest.skipUnless(HAS_FONTS, "the card uses macOS system fonts")
class RenderTest(unittest.TestCase):
    def assert_renders(self, replay):
        timing = video_timing(replay)
        for seconds in (0.0, timing.freeze_s, timing.waist_s + 1, timing.verdict_s + 1):
            frame = render_frame(replay, timing, SPRITES, seconds)
            self.assertEqual(frame.shape, (HEIGHT, WIDTH, 3))

    def test_legal_serve(self):
        self.assert_renders(replay_of())

    def test_not_a_serve_without_a_contact(self):
        self.assert_renders(replay_of(NO_CONTACT))

    def test_uncertain_with_no_waist_measured(self):
        replay = replay_of()
        verdict = replace(
            replay.verdict,
            result=VerdictResult.UNCERTAIN,
            waist_height_m=None,
            margin_m=None,
            reasons=["no hips seen at contact"],
        )
        self.assert_renders(replace(replay, verdict=verdict, body=[None] * len(replay.body)))

    def test_serve_from_the_far_half(self):
        self.assert_renders(rotated_to_far_half(replay_of()))

    def test_ball_lost_for_the_first_frames(self):
        replay = replay_of()
        lost = len(replay.ball) // 4
        self.assert_renders(replace(replay, ball=[None] * lost + replay.ball[lost:]))

    def test_body_with_joints_missing(self):
        replay = replay_of()
        hips_only = [
            None if joints is None else {j: place for j, place in joints.items() if "hip" in j}
            for joints in replay.body
        ]
        self.assert_renders(replace(replay, body=hips_only))
