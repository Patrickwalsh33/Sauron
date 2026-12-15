"""The ball's path: a hand or face marked once the ball has gone is not the ball; a hit ball is."""

import unittest

import numpy as np

from server.detect.ball_path import BallPath, Mark, is_yellow

FRAME_NS = 21_739_130
FACE = Mark((300.0, 200.0), 0.99)


def ball(u, v):
    return Mark((float(u), float(v)), 0.95)


def times(count, first=0):
    return [(first + number) * FRAME_NS for number in range(count)]


class BallPathTest(unittest.TestCase):
    def test_the_ball_is_followed_though_a_face_is_marked_stronger(self):
        marks = [[FACE, ball(600, 400 + 20 * number)] for number in range(8)]
        chosen = BallPath().follow(times(8), marks)
        self.assertEqual(chosen, [each[1] for each in marks])

    def test_once_the_ball_has_gone_a_face_is_not_the_ball(self):
        flight = [[ball(900 + 60 * number, 400)] for number in range(6)]
        chosen = BallPath().follow(times(26), flight + [[FACE]] * 20)
        self.assertEqual(chosen[6:], [None] * 20)

    def test_a_hit_that_turns_the_ball_is_followed_from_its_first_mark(self):
        falling = [[ball(600, 300 + 20 * number)] for number in range(6)]
        struck = [[ball(600 - 120 * number, 400 - 60 * number)] for number in range(1, 5)]
        chosen = BallPath().follow(times(10), falling + struck)
        self.assertEqual(chosen, [each[0] for each in falling + struck])

    def test_the_path_carries_on_from_one_run_of_frames_to_the_next(self):
        path = BallPath()
        path.follow(times(3), [[ball(600, 300 + 20 * number)] for number in range(3)])
        self.assertEqual(path.follow(times(1, first=3), [[FACE, ball(600, 360)]]), [ball(600, 360)])

    def test_live_runs_that_overlap_keep_the_ball_as_it_slows(self):
        heights = [400, 370, 345, 325, 310, 300, 295, 293, 292, 293]  # to the top of its bounce
        marks, found = [[ball(600, height)] for height in heights], {}
        path = BallPath()
        for first in range(len(marks) - 2):  # live looks at frames 0-2, then 1-3, then 2-4...
            chosen = path.follow(times(3, first), marks[first : first + 3])
            found |= {first + place: mark for place, mark in enumerate(chosen) if mark}
        self.assertEqual([found.get(number) for number in range(10)], [each[0] for each in marks])

    def test_an_earlier_time_starts_afresh(self):
        path = BallPath()
        path.follow(times(3, first=100), [[ball(600, 300 + 20 * number)] for number in range(3)])
        self.assertEqual(path.follow(times(1), [[ball(600, 360)]]), [None])


class YellowTest(unittest.TestCase):
    def test_a_yellow_spot_is_yellow_and_skin_and_the_picture_edge_are_not(self):
        image = np.full((100, 100, 3), (120, 150, 200), np.uint8)  # BGR skin
        self.assertFalse(is_yellow(image, (50, 50)))
        image[45:55, 45:55] = (60, 230, 210)
        self.assertTrue(is_yellow(image, (50, 50)))
        self.assertFalse(is_yellow(image, (-40, 50)))
