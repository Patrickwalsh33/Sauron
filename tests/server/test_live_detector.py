"""Detectors on the live pictures: they run while a screen watches and their findings are drawn."""

import time
import unittest

import numpy as np

from lib.contracts import BallDetection2D, CameraId, Frame, FrameHeader
from server.detect.live import LiveDetector
from server.detect.live_ball import YELLOW, draw_ball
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
        draw_ball(picture, ball, scale=0.5)
        ring = picture[150, 200 - 16 : 200 + 17]  # the row through the ball's centre at half size
        self.assertTrue((ring == YELLOW).all(axis=1).any())
        self.assertFalse(picture[150, 200].any())  # the ball itself is left visible
