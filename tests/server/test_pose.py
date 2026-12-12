"""Checks that pose model output becomes Keypoints2D with the right joint at the right place."""

import json
import unittest

import numpy as np

from lib.contracts import CameraId, Frame, FrameHeader, Joint, Keypoints2D
from server.detect.pose import (
    COCO_17_JOINT_INDEX,
    body_row,
    estimate_keypoints,
    estimate_keypoints_in_frame,
    keypoints_from_model_output,
    most_confident_person,
)
from server.sync.sync import FrameClock

FRAME_TIME_NS = 1_796_649_000_000_000_000
IMAGE = np.zeros((972, 1296, 3), dtype=np.uint8)


def coco_output_with_distinct_values():
    """Return 17 COCO keypoints where keypoint n sits at pixel (n, 100 + n) with score n / 100."""
    keypoint_numbers = np.arange(17, dtype=float)
    pixel_points = np.column_stack([keypoint_numbers, 100 + keypoint_numbers])
    return pixel_points, keypoint_numbers / 100


class FixedOutputModel:
    """Pose model stand-in that returns the same output for every image."""

    def __init__(self, output):
        self.output = output

    def estimate(self, image):
        return self.output


class KeypointsFromModelOutputTest(unittest.TestCase):
    def setUp(self):
        pixel_points, scores = coco_output_with_distinct_values()
        self.keypoints = keypoints_from_model_output(
            CameraId.SIDE_LEFT, FRAME_TIME_NS, pixel_points, scores, COCO_17_JOINT_INDEX
        )

    def test_keeps_every_joint_in_the_contract(self):
        self.assertEqual(set(self.keypoints.points), set(Joint))

    def test_reads_each_joint_from_its_coco_index(self):
        self.assertEqual(self.keypoints.points[Joint.NOSE], (0.0, 100.0, 0.0))
        self.assertEqual(self.keypoints.points[Joint.LEFT_WRIST], (9.0, 109.0, 0.09))
        self.assertEqual(self.keypoints.points[Joint.RIGHT_ANKLE], (16.0, 116.0, 0.16))

    def test_carries_camera_and_time(self):
        self.assertEqual(self.keypoints.camera_id, CameraId.SIDE_LEFT)
        self.assertEqual(self.keypoints.t_ns, FRAME_TIME_NS)

    def test_survives_json_round_trip(self):
        json_text = json.dumps(self.keypoints.as_dict())
        self.assertEqual(Keypoints2D.from_dict(json.loads(json_text)), self.keypoints)


class EstimateKeypointsTest(unittest.TestCase):
    def test_returns_keypoints_when_a_person_is_found(self):
        model = FixedOutputModel(coco_output_with_distinct_values())
        keypoints = estimate_keypoints(model, CameraId.SIDE_RIGHT, FRAME_TIME_NS, IMAGE)
        self.assertEqual(keypoints.camera_id, CameraId.SIDE_RIGHT)
        self.assertEqual(keypoints.points[Joint.LEFT_HIP], (11.0, 111.0, 0.11))

    def test_returns_none_when_no_person_is_found(self):
        model = FixedOutputModel(None)
        self.assertIsNone(estimate_keypoints(model, CameraId.SIDE_RIGHT, FRAME_TIME_NS, IMAGE))


class MostConfidentPersonTest(unittest.TestCase):
    def people(self, mean_scores):
        """Return points and scores for people whose 17 keypoints all score their mean."""
        person_count = len(mean_scores)
        people_points = np.stack([np.full((17, 2), float(index)) for index in range(person_count)])
        people_scores = np.stack([np.full(17, score) for score in mean_scores])
        return people_points, people_scores

    def test_picks_the_person_with_the_highest_mean_score(self):
        people_points, people_scores = self.people([0.6, 0.9, 0.7])
        pixel_points, scores = most_confident_person(people_points, people_scores, 0.3)
        self.assertEqual(pixel_points[0, 0], 1.0)
        self.assertEqual(scores[0], 0.9)

    def test_returns_none_when_nobody_is_confident_enough(self):
        people_points, people_scores = self.people([0.1, 0.2])
        self.assertIsNone(most_confident_person(people_points, people_scores, 0.3))

    def test_returns_none_when_nobody_is_found(self):
        no_points, no_scores = np.zeros((0, 17, 2)), np.zeros((0, 17))
        self.assertIsNone(most_confident_person(no_points, no_scores, 0.3))


class RowTimeTest(unittest.TestCase):
    """#72: a skeleton is timed by the median row of its confident joints."""

    def test_body_row_is_the_median_row_of_confident_joints(self):
        pixel_points, scores = coco_output_with_distinct_values()
        # The contract's joints sit at rows 100 and 105-116; none scores 0.3, so all 13 count.
        self.assertEqual(body_row(pixel_points, scores), 110.0)
        knees_and_ankles_sure = np.where(np.arange(17) >= 13, 0.9, 0.1)
        self.assertEqual(body_row(pixel_points, knees_and_ankles_sure), 114.5)

    def test_keypoints_in_frame_are_timed_by_the_body_row(self):
        pixel_points, scores = coco_output_with_distinct_values()
        model = FixedOutputModel((pixel_points, scores))
        header = FrameHeader(CameraId.SIDE_RIGHT, 0, 1_000_000, 1993, 21733)
        clock = FrameClock({CameraId.SIDE_RIGHT: 0}, 21_000)
        keypoints = estimate_keypoints_in_frame(model, Frame(header, IMAGE), clock)
        self.assertEqual(keypoints.t_ns, clock.time_ns(header, 110.0))
        self.assertEqual(keypoints.camera_id, CameraId.SIDE_RIGHT)

    def test_no_person_gives_none(self):
        header = FrameHeader(CameraId.SIDE_RIGHT, 0, 0, 1993, 21733)
        clock = FrameClock({CameraId.SIDE_RIGHT: 0}, 21_000)
        frame = Frame(header, IMAGE)
        self.assertIsNone(estimate_keypoints_in_frame(FixedOutputModel(None), frame, clock))
