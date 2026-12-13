"""A ball-like spot that never moves is passed over; a moving ball, and any spot at first, is kept."""

import unittest

from lib.contracts import CameraId
from server.detect.still_spots import RECENT_FRAMES, StillSpots

LEFT, RIGHT = CameraId("side_left"), CameraId("side_right")
WINDOW_PANE = (100.0, 50.0)


class StillSpotsTest(unittest.TestCase):
    def test_a_spot_seen_in_every_frame_is_passed_over_and_the_moving_ball_kept(self):
        spots = StillSpots()
        for frame in range(RECENT_FRAMES):
            spots.moving_spots(LEFT, [WINDOW_PANE])
        ball = (300.0, 200.0)
        self.assertEqual(spots.moving_spots(LEFT, [WINDOW_PANE, ball]), [ball])

    def test_until_a_second_of_frames_is_seen_every_spot_is_kept(self):
        spots = StillSpots()
        for frame in range(RECENT_FRAMES - 1):
            self.assertEqual(spots.moving_spots(LEFT, [WINDOW_PANE]), [WINDOW_PANE])

    def test_a_moving_ball_is_never_passed_over(self):
        spots = StillSpots()
        for frame in range(2 * RECENT_FRAMES):
            ball = (10.0 * frame, 100.0)
            self.assertEqual(spots.moving_spots(LEFT, [ball]), [ball])

    def test_each_camera_remembers_its_own_spots(self):
        spots = StillSpots()
        for frame in range(RECENT_FRAMES):
            spots.moving_spots(LEFT, [WINDOW_PANE])
        self.assertEqual(spots.moving_spots(RIGHT, [WINDOW_PANE]), [WINDOW_PANE])
