"""Checks waist height from the skeleton and the per-player offset from the standing calibration."""

import unittest

import numpy as np

from lib.contracts import Joint, Skeleton3D
from server.fuse.waist import calibrate_waist_offset_m, hip_midpoint_height_m, waist_height_m
from tests.server.test_skeleton import fused_skeletons, staggered_observations

LEFT_HIP_HEIGHT_M = 0.94
RIGHT_HIP_HEIGHT_M = 0.98
HIP_MIDPOINT_HEIGHT_M = 0.96
POLE_WAIST_MARK_M = 1.02
TRUE_OFFSET_M = POLE_WAIST_MARK_M - HIP_MIDPOINT_HEIGHT_M
# Issue #29 done-when: the waist matches the pole mark within 2 cm.
MAX_WAIST_ERROR_M = 0.02


def standing_skeleton(t_ns: int, hip_jitter_m: float = 0.0) -> Skeleton3D:
    """Return a skeleton with both hips at their standing heights, shifted by hip_jitter_m."""
    return Skeleton3D(
        t_ns=t_ns,
        joints={
            Joint.LEFT_HIP: np.array([1.4, 2.0, LEFT_HIP_HEIGHT_M + hip_jitter_m]),
            Joint.RIGHT_HIP: np.array([1.6, 2.0, RIGHT_HIP_HEIGHT_M + hip_jitter_m]),
        },
    )


def skeleton_without(joint: Joint) -> Skeleton3D:
    """Return a standing skeleton with one joint missing."""
    skeleton = standing_skeleton(0)
    joints = {name: position for name, position in skeleton.joints.items() if name != joint}
    return Skeleton3D(t_ns=0, joints=joints)


class HipMidpointHeightTest(unittest.TestCase):
    def test_is_the_mean_of_both_hip_heights(self):
        self.assertAlmostEqual(hip_midpoint_height_m(standing_skeleton(0)), HIP_MIDPOINT_HEIGHT_M)

    def test_is_none_when_either_hip_is_missing(self):
        self.assertIsNone(hip_midpoint_height_m(skeleton_without(Joint.LEFT_HIP)))
        self.assertIsNone(hip_midpoint_height_m(skeleton_without(Joint.RIGHT_HIP)))


class WaistHeightTest(unittest.TestCase):
    def test_adds_the_player_offset_to_the_hip_midpoint(self):
        waist_m = waist_height_m(standing_skeleton(0), TRUE_OFFSET_M)
        self.assertAlmostEqual(waist_m, POLE_WAIST_MARK_M)

    def test_is_none_when_a_hip_is_missing(self):
        self.assertIsNone(waist_height_m(skeleton_without(Joint.RIGHT_HIP), TRUE_OFFSET_M))


class CalibrateWaistOffsetTest(unittest.TestCase):
    def test_recovers_the_offset_from_a_jittery_standing_clip(self):
        jitters_m = np.random.default_rng(0).normal(0.0, 0.01, size=92)
        standing = [standing_skeleton(i, jitter) for i, jitter in enumerate(jitters_m)]
        offset_m = calibrate_waist_offset_m(standing, POLE_WAIST_MARK_M)
        self.assertAlmostEqual(offset_m, TRUE_OFFSET_M, delta=0.005)

    def test_ignores_frames_with_a_missing_hip(self):
        standing = [standing_skeleton(0), skeleton_without(Joint.LEFT_HIP), standing_skeleton(2)]
        self.assertAlmostEqual(calibrate_waist_offset_m(standing, POLE_WAIST_MARK_M), TRUE_OFFSET_M)

    def test_rejects_a_clip_where_no_frame_has_both_hips(self):
        with self.assertRaises(ValueError):
            calibrate_waist_offset_m([skeleton_without(Joint.LEFT_HIP)], POLE_WAIST_MARK_M)


class WaistFromTriangulatedSkeletonTest(unittest.TestCase):
    def test_waist_stays_within_2_cm_of_the_pole_mark_across_the_clip(self):
        skeletons = fused_skeletons(staggered_observations())
        offset_m = calibrate_waist_offset_m(skeletons, POLE_WAIST_MARK_M)
        for skeleton in skeletons:
            with self.subTest(t_ns=skeleton.t_ns):
                waist_m = waist_height_m(skeleton, offset_m)
                self.assertAlmostEqual(waist_m, POLE_WAIST_MARK_M, delta=MAX_WAIST_ERROR_M)
