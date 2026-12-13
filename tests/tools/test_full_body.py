"""The replay's stickman is always whole: dropped joints are filled in, measured ones kept."""

import unittest

import numpy as np

from lib.contracts import Joint
from tools.replay.full_body import completed_body


class CompletedBodyTest(unittest.TestCase):
    def test_arms_and_hips_alone_become_a_whole_body_standing_on_the_floor(self):
        measured = {
            Joint.LEFT_WRIST: np.array([0.3, 0.2, 0.9]),
            Joint.RIGHT_WRIST: np.array([0.6, 0.4, 1.0]),
            Joint.LEFT_HIP: np.array([0.0, 0.0, 0.95]),
            Joint.RIGHT_HIP: np.array([0.24, 0.0, 0.95]),
        }
        whole = completed_body(measured)
        self.assertEqual(len(whole), 13)  # every COCO body joint the replay draws
        for joint, place in measured.items():
            np.testing.assert_array_equal(whole[joint], place)  # measured joints untouched
        self.assertAlmostEqual(whole[Joint.LEFT_ANKLE][2], 0.08)
        self.assertGreater(whole[Joint.NOSE][2], whole[Joint.LEFT_SHOULDER][2])

    def test_no_body_stays_no_body(self):
        self.assertIsNone(completed_body(None))
