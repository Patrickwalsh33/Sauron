"""Detectors on the live pictures: they run while a screen watches and their findings are drawn."""

import time
import unittest

import numpy as np

from lib.contracts import BallDetection2D, CameraId, Frame, FrameHeader
from server.detect.live import LiveDetector
from server.detect.live_ball import YELLOW, Trail, draw_ball, grown, speed_colour
from server.ingest.feeds import STREAM_WIDTH, CameraFeeds, small

WIDTH, HEIGHT = 1296, 972


def frame(number):
    """A black left-camera frame with this frame number."""
    header = FrameHeader(CameraId.SIDE_LEFT, number, number * 21_712_000, 10000, 21712)
    return Frame(header=header, image=np.zeros((HEIGHT, WIDTH, 3), np.uint8))


class LiveDetectorTest(unittest.TestCase):
    def test_a_watched_camera_gets_its_finding_drawn_on_three_frames_in_a_row(self):
        feeds, seen = CameraFeeds(), []

        def make_finder(side):
            def find(frames):
                seen.append([each.header.frame_number for each in frames])
                return "found"

            return find

        drawn = []
        detector = LiveDetector(feeds, make_finder, lambda *found: drawn.append(found), frames_in=3)
        draw = detector.overlay("left")
        picture = draw(frame(0).image, small(frame(0).image))  # a screen watches the left camera
        for number in range(1, 5):
            feeds.put(frame(number))
            time.sleep(0.05)
        self.assertEqual(picture.shape[1], STREAM_WIDTH)
        self.assertIn([2, 3, 4], seen)  # consecutive frames, oldest first
        draw(frame(5).image, small(frame(5).image))
        self.assertEqual(drawn[-1][1:], ("found", STREAM_WIDTH / WIDTH))

    def test_an_unwatched_camera_runs_nothing(self):
        feeds, calls = CameraFeeds(), []
        LiveDetector(feeds, lambda side: calls.append, lambda *found: None)
        feeds.put(frame(1))
        time.sleep(0.2)
        self.assertEqual(calls, [])


class DrawBallTest(unittest.TestCase):
    def test_ring_is_drawn_round_the_ball_at_screen_scale(self):
        picture = np.zeros((480, 640, 3), np.uint8)
        ball = BallDetection2D(
            CameraId.SIDE_LEFT, 0, uv=(400.0, 300.0), confidence=0.9, blur_vec=None
        )
        draw_ball(picture, Trail((ball,), 0), scale=0.5)
        ring = picture[150, 200 - 16 : 200 + 17]  # the row through the ball's centre at half size
        self.assertTrue((ring == YELLOW).all(axis=1).any())
        self.assertFalse(picture[150, 200].any())  # the ball itself is left visible


def sighting(t_ms, x):
    return BallDetection2D(CameraId.SIDE_LEFT, t_ms * 1_000_000, (x, 300.0), 0.9, None)


class TrailTest(unittest.TestCase):
    def test_trail_keeps_new_sightings_of_the_last_three_quarters_of_a_second(self):
        trail = grown([], [sighting(0, 100.0), None, sighting(40, 140.0)], now_ns=40_000_000)
        trail = grown(trail, [sighting(40, 140.0), sighting(780, 900.0)], now_ns=780_000_000)
        self.assertEqual(
            [each.t_ns // 1_000_000 for each in trail], [40, 780]
        )  # 0 ms is over 0.75 s old; 40 ms not added twice

    def test_a_camera_whose_clock_restarted_starts_a_new_trail(self):
        trail = grown([], [sighting(5000, 100.0)], now_ns=5_000_000_000)
        trail = grown(trail, [sighting(10, 140.0)], now_ns=10_000_000)  # its Pi rebooted
        self.assertEqual([each.t_ns // 1_000_000 for each in trail], [10])

    def test_a_fast_ball_is_red_a_slow_one_blue(self):
        self.assertEqual(speed_colour(10_000.0), (0, 0, 255))
        self.assertEqual(speed_colour(0.0), (255, 0, 0))

    def test_a_moving_ball_leaves_a_line_and_a_gap_breaks_it(self):
        picture = np.zeros((480, 640, 3), np.uint8)
        moving = (sighting(0, 100.0), sighting(20, 200.0), sighting(500, 500.0))
        draw_ball(picture, Trail(moving, 500_000_000), scale=1.0)
        self.assertTrue(picture[300, 150].any())  # 0 -> 20 ms: drawn
        self.assertFalse(picture[300, 350].any())  # 20 -> 500 ms: a gap, not drawn

    def test_the_trail_bends_through_the_sightings_not_in_straight_lines(self):
        picture = np.zeros((480, 640, 3), np.uint8)
        heights = (400.0, 220.0, 160.0, 220.0, 400.0)  # a ball going up and coming down
        arc = tuple(
            BallDetection2D(CameraId.SIDE_LEFT, i * 40_000_000, (100.0 + 60 * i, y), 0.9, None)
            for i, y in enumerate(heights)
        )
        draw_ball(picture, Trail(arc, 160_000_000), scale=1.0)
        self.assertTrue(picture[175, 190].any())  # halfway from the 2nd to the 3rd: on the curve
        self.assertFalse(picture[190, 190].any())  # where a straight line would cut the corner

    def test_a_jump_no_ball_could_make_draws_no_line(self):
        picture = np.zeros((480, 640, 3), np.uint8)
        jump = (sighting(0, 100.0), sighting(20, 600.0))  # 500 px in 20 ms: 25000 px/s
        draw_ball(picture, Trail(jump, 20_000_000), scale=1.0)
        self.assertFalse(picture[300, 350].any())
