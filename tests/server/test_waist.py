"""Checks waist height from the skeleton: a set share of the way from the hips to the shoulders."""

import unittest

import numpy as np

from lib.contracts import Joint, Skeleton3D
from server.fuse.waist import midpoint_height_m, waist_height_m
from tests.server.test_skeleton import fused_skeletons, staggered_observations

SHARE_OF_HIP_TO_SHOULDER = 0.25
# Issue #29 done-when: the waist within 2 cm.
MAX_WAIST_ERROR_M = 0.02


def standing_skeleton() -> Skeleton3D:
    """Return a skeleton with hips at 0.94 and 0.98 m and shoulders at 1.46 and 1.50 m."""
    return Skeleton3D(
        t_ns=0,
        joints={
            Joint.LEFT_HIP: np.array([1.4, 2.0, 0.94]),
            Joint.RIGHT_HIP: np.array([1.6, 2.0, 0.98]),
            Joint.LEFT_SHOULDER: np.array([1.3, 2.0, 1.46]),
            Joint.RIGHT_SHOULDER: np.array([1.7, 2.0, 1.50]),
        },
    )


def skeleton_without(joint: Joint) -> Skeleton3D:
    """Return a standing skeleton with one joint missing."""
    joints = {name: position for name, position in standing_skeleton().joints.items()}
    del joints[joint]
    return Skeleton3D(t_ns=0, joints=joints)


class MidpointHeightTest(unittest.TestCase):
    def test_is_the_mean_of_both_joint_heights(self):
        height_m = midpoint_height_m(standing_skeleton(), Joint.LEFT_HIP, Joint.RIGHT_HIP)
        self.assertAlmostEqual(height_m, 0.96)

    def test_is_none_when_either_joint_is_missing(self):
        for joint in (Joint.LEFT_HIP, Joint.RIGHT_HIP):
            skeleton = skeleton_without(joint)
            self.assertIsNone(midpoint_height_m(skeleton, Joint.LEFT_HIP, Joint.RIGHT_HIP))


class WaistHeightTest(unittest.TestCase):
    def test_is_the_set_share_of_the_way_from_hips_to_shoulders(self):
        waist_m = waist_height_m(standing_skeleton(), SHARE_OF_HIP_TO_SHOULDER)
        self.assertAlmostEqual(waist_m, 0.96 + 0.25 * (1.48 - 0.96))

    def test_is_none_when_a_hip_or_shoulder_is_missing(self):
        for joint in (Joint.RIGHT_HIP, Joint.LEFT_SHOULDER):
            with self.subTest(joint=joint):
                skeleton = skeleton_without(joint)
                self.assertIsNone(waist_height_m(skeleton, SHARE_OF_HIP_TO_SHOULDER))


class WaistFromTriangulatedSkeletonTest(unittest.TestCase):
    def test_waist_stays_within_2_cm_across_the_clip(self):
        hip_m, shoulder_m = 0.95, 1.45  # the standing body in test_skeleton
        expected_waist_m = hip_m + SHARE_OF_HIP_TO_SHOULDER * (shoulder_m - hip_m)
        for skeleton in fused_skeletons(staggered_observations()):
            with self.subTest(t_ns=skeleton.t_ns):
                waist_m = waist_height_m(skeleton, SHARE_OF_HIP_TO_SHOULDER)
                self.assertAlmostEqual(waist_m, expected_waist_m, delta=MAX_WAIST_ERROR_M)

    def test_the_clip_waist_survives_a_hidden_joint_in_each_frame(self):
        from server.fuse.waist import clip_waist_height_m

        frames = [skeleton_without(Joint.RIGHT_SHOULDER), skeleton_without(Joint.LEFT_HIP)]
        frames.append(skeleton_without(Joint.RIGHT_HIP))
        waist_m = clip_waist_height_m(frames, SHARE_OF_HIP_TO_SHOULDER)
        self.assertAlmostEqual(waist_m, 0.96 + 0.25 * 0.52, delta=MAX_WAIST_ERROR_M)

    def test_no_clip_waist_without_a_hip(self):
        from server.fuse.waist import clip_waist_height_m

        frames = [skeleton_without(Joint.LEFT_HIP), skeleton_without(Joint.RIGHT_HIP)]
        hipless = [
            Skeleton3D(0, {j: p for j, p in f.joints.items() if "hip" not in j}) for f in frames
        ]
        self.assertIsNone(clip_waist_height_m(hipless, SHARE_OF_HIP_TO_SHOULDER))
