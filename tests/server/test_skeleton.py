"""Checks that 2D keypoints from both cameras become a stable, accurate 3D skeleton."""

import math
import unittest

import numpy as np

from lib.ballistics import NANOSECONDS_PER_SECOND
from lib.camera import planned_cameras
from lib.contracts import CameraId, Joint, Keypoints2D, Skeleton3D
from lib.geometry import project
from server.fuse.skeleton import (
    interpolate_keypoints,
    skeleton_at,
    smooth_skeletons,
    swap_left_and_right,
    triangulate_skeletons,
)

FRAME_RATE_HZ = 46.0
DURATION_S = 1.0
PIXEL_NOISE_SD_PX = 2.0
MIN_JOINT_CONFIDENCE = 0.5
MAX_REPROJECTION_ERROR_PX = 10.0
# Where a second person (the partner) stands when one camera's pose model picks them instead.
OTHER_PERSON_SHIFT_M = np.array([0.0, 1.5, 0.0])
SMOOTHING_WINDOW_FRAMES = 5
# About 1.5 frames at 46 fps: a longer wait means frames were lost (ingest skips to a keyframe).
MAX_FRAME_GAP_NS = 35_000_000
LOST_FRAMES_START_S = 0.2
LOST_FRAMES_END_S = 0.7
MAX_JOINT_ERROR_M = 0.03
MAX_BONE_LENGTH_SPREAD_M = 0.03
# Hip width lies across the court, the axis the facing side cameras pin down least (about 2x
# the height error). Measured 3-6 cm over 20 noise seeds; the judge only uses hip height.
MAX_HIP_WIDTH_SPREAD_M = 0.06
OBSERVED_CONFIDENCE = 0.9
UNSURE_CONFIDENCE = 0.1
SWING_AMPLITUDE_RAD = 1.2
SWING_FREQUENCY_HZ = 1.0

# A standing server facing the net (+Y); their right is +X. Offsets from the feet, in metres.
STANDING_OFFSETS_M = {
    Joint.NOSE: (0.0, 0.1, 1.65),
    Joint.LEFT_SHOULDER: (-0.2, 0.0, 1.45),
    Joint.RIGHT_SHOULDER: (0.2, 0.0, 1.45),
    Joint.LEFT_ELBOW: (-0.25, 0.0, 1.15),
    Joint.RIGHT_ELBOW: (0.25, 0.0, 1.15),
    Joint.LEFT_WRIST: (-0.28, 0.05, 0.9),
    Joint.RIGHT_WRIST: (0.28, 0.05, 0.9),
    Joint.LEFT_HIP: (-0.1, 0.0, 0.95),
    Joint.RIGHT_HIP: (0.1, 0.0, 0.95),
    Joint.LEFT_KNEE: (-0.1, 0.02, 0.5),
    Joint.RIGHT_KNEE: (0.1, 0.02, 0.5),
    Joint.LEFT_ANKLE: (-0.1, 0.0, 0.08),
    Joint.RIGHT_ANKLE: (0.1, 0.0, 0.08),
}
FEET_START_M = np.array([1.5, 2.0, 0.0])
WALKING_VELOCITY_M_PER_S = np.array([0.0, 0.4, 0.0])
SWINGING_JOINTS = (Joint.RIGHT_ELBOW, Joint.RIGHT_WRIST)
LIMB_BONES = [
    (Joint.LEFT_SHOULDER, Joint.LEFT_ELBOW),
    (Joint.LEFT_ELBOW, Joint.LEFT_WRIST),
    (Joint.RIGHT_SHOULDER, Joint.RIGHT_ELBOW),
    (Joint.RIGHT_ELBOW, Joint.RIGHT_WRIST),
    (Joint.LEFT_HIP, Joint.LEFT_KNEE),
    (Joint.LEFT_KNEE, Joint.LEFT_ANKLE),
    (Joint.RIGHT_HIP, Joint.RIGHT_KNEE),
    (Joint.RIGHT_KNEE, Joint.RIGHT_ANKLE),
]
HIP_WIDTH = (Joint.LEFT_HIP, Joint.RIGHT_HIP)


def true_joint_positions_m(t_ns: int) -> dict[Joint, np.ndarray]:
    """Return the synthetic server's joints: walking forward while swinging the right arm."""
    elapsed_s = t_ns / NANOSECONDS_PER_SECOND
    feet_m = FEET_START_M + WALKING_VELOCITY_M_PER_S * elapsed_s
    swing_rad = SWING_AMPLITUDE_RAD * math.sin(2 * math.pi * SWING_FREQUENCY_HZ * elapsed_s)
    # Rotation about the X axis through the right shoulder keeps the arm's bone lengths fixed.
    swing = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(swing_rad), -math.sin(swing_rad)],
            [0.0, math.sin(swing_rad), math.cos(swing_rad)],
        ]
    )
    shoulder_offset = np.array(STANDING_OFFSETS_M[Joint.RIGHT_SHOULDER])
    positions = {}
    for joint, offset in STANDING_OFFSETS_M.items():
        offset = np.array(offset)
        if joint in SWINGING_JOINTS:
            offset = shoulder_offset + swing @ (offset - shoulder_offset)
        positions[joint] = feet_m + offset
    return positions


def frame_times_ns(offset_frames: float) -> list[int]:
    """Return each frame time over the clip for a camera started offset_frames late."""
    frame_period_ns = NANOSECONDS_PER_SECOND / FRAME_RATE_HZ
    frame_count = int(DURATION_S * FRAME_RATE_HZ)
    return [round((i + offset_frames) * frame_period_ns) for i in range(frame_count)]


def observed_keypoints(
    camera_id: CameraId, offset_frames: float, random: np.random.Generator
) -> list[Keypoints2D]:
    """Return what one camera's pose model would report: projected joints plus pixel noise."""
    projection = planned_cameras()[camera_id].projection_matrix
    keypoints_sequence = []
    for t_ns in frame_times_ns(offset_frames):
        points = {}
        for joint, position_m in true_joint_positions_m(t_ns).items():
            u, v = project(projection, position_m)
            noise_u, noise_v = random.normal(0.0, PIXEL_NOISE_SD_PX, size=2)
            points[joint] = (u + noise_u, v + noise_v, OBSERVED_CONFIDENCE)
        keypoints_sequence.append(Keypoints2D(camera_id=camera_id, t_ns=t_ns, points=points))
    return keypoints_sequence


def staggered_observations(seed: int = 0) -> dict[CameraId, list[Keypoints2D]]:
    """Return both cameras' keypoints, the right camera half a frame behind the left."""
    random = np.random.default_rng(seed)
    return {
        CameraId.SIDE_LEFT: observed_keypoints(CameraId.SIDE_LEFT, 0.0, random),
        CameraId.SIDE_RIGHT: observed_keypoints(CameraId.SIDE_RIGHT, 0.5, random),
    }


def camera_projections() -> dict[CameraId, np.ndarray]:
    """Return the planned cameras' projection matrices, keyed by id."""
    return {camera_id: camera.projection_matrix for camera_id, camera in planned_cameras().items()}


def raw_skeletons(observations) -> list[Skeleton3D]:
    """Return the triangulated, unsmoothed skeletons for the given observations."""
    return triangulate_skeletons(
        camera_projections(),
        observations,
        MIN_JOINT_CONFIDENCE,
        MAX_REPROJECTION_ERROR_PX,
        MAX_FRAME_GAP_NS,
    )


def fused_skeletons(observations) -> list[Skeleton3D]:
    """Return the triangulated then smoothed skeletons for the given observations."""
    return smooth_skeletons(raw_skeletons(observations), SMOOTHING_WINDOW_FRAMES, MAX_FRAME_GAP_NS)


def bone_length_spread_m(skeletons, bone) -> float:
    """Return how much a bone's length varies (longest minus shortest) across the skeletons."""
    lengths_m = [bone_length_m(skeleton, bone) for skeleton in skeletons]
    return max(lengths_m) - min(lengths_m)


def bone_length_m(skeleton, bone) -> float:
    """Return the distance between a bone's two joints."""
    first_joint, second_joint = bone
    return float(np.linalg.norm(skeleton.joints[first_joint] - skeleton.joints[second_joint]))


class InterpolateKeypointsTest(unittest.TestCase):
    def test_halfway_between_frames_gives_the_midpoint(self):
        before = Keypoints2D(CameraId.SIDE_RIGHT, 0, {Joint.NOSE: (100.0, 200.0, 0.9)})
        after = Keypoints2D(CameraId.SIDE_RIGHT, 20, {Joint.NOSE: (110.0, 220.0, 0.7)})
        halfway = interpolate_keypoints([before, after], 10, MAX_FRAME_GAP_NS)
        self.assertEqual(halfway.t_ns, 10)
        self.assertEqual(halfway.points[Joint.NOSE], (105.0, 210.0, 0.7))

    def test_returns_none_outside_the_recorded_frames(self):
        only_frame = Keypoints2D(CameraId.SIDE_RIGHT, 0, {Joint.NOSE: (100.0, 200.0, 0.9)})
        self.assertIsNone(interpolate_keypoints([only_frame], 10, MAX_FRAME_GAP_NS))

    def test_drops_a_joint_missing_from_either_frame(self):
        before = Keypoints2D(CameraId.SIDE_RIGHT, 0, {Joint.NOSE: (100.0, 200.0, 0.9)})
        after = Keypoints2D(CameraId.SIDE_RIGHT, 20, {})
        halfway = interpolate_keypoints([before, after], 10, MAX_FRAME_GAP_NS)
        self.assertNotIn(Joint.NOSE, halfway.points)

    def test_returns_none_across_lost_frames(self):
        before = Keypoints2D(CameraId.SIDE_RIGHT, 0, {Joint.NOSE: (100.0, 200.0, 0.9)})
        after = Keypoints2D(CameraId.SIDE_RIGHT, 500_000_000, {Joint.NOSE: (110.0, 220.0, 0.9)})
        self.assertIsNone(interpolate_keypoints([before, after], 250_000_000, MAX_FRAME_GAP_NS))


class TriangulateSkeletonsTest(unittest.TestCase):
    def setUp(self):
        self.skeletons = fused_skeletons(staggered_observations())

    def test_one_skeleton_per_reference_frame_that_both_cameras_cover(self):
        # The right camera starts half a frame late, so the first left frame has no partner.
        self.assertEqual(len(self.skeletons), int(DURATION_S * FRAME_RATE_HZ) - 1)

    def test_every_joint_lands_near_its_true_position(self):
        for skeleton in self.skeletons:
            truth = true_joint_positions_m(skeleton.t_ns)
            for joint, position_m in skeleton.joints.items():
                with self.subTest(t_ns=skeleton.t_ns, joint=joint):
                    error_m = np.linalg.norm(position_m - truth[joint])
                    self.assertLess(error_m, MAX_JOINT_ERROR_M)

    def test_limb_bone_lengths_stay_within_3_cm_across_the_clip(self):
        for bone in LIMB_BONES:
            with self.subTest(bone=bone):
                spread_m = bone_length_spread_m(self.skeletons, bone)
                self.assertLess(spread_m, MAX_BONE_LENGTH_SPREAD_M)

    def test_hip_width_stays_within_its_wider_across_court_limit(self):
        self.assertLess(bone_length_spread_m(self.skeletons, HIP_WIDTH), MAX_HIP_WIDTH_SPREAD_M)

    def test_skips_a_joint_that_either_camera_is_unsure_of(self):
        observations = staggered_observations()
        unsure_points = dict(observations[CameraId.SIDE_RIGHT][10].points)
        unsure_points[Joint.LEFT_ANKLE] = (*unsure_points[Joint.LEFT_ANKLE][:2], UNSURE_CONFIDENCE)
        observations[CameraId.SIDE_RIGHT][10] = Keypoints2D(
            CameraId.SIDE_RIGHT, observations[CameraId.SIDE_RIGHT][10].t_ns, unsure_points
        )
        skeletons = raw_skeletons(observations)
        skeletons_missing_ankle = [
            skeleton for skeleton in skeletons if Joint.LEFT_ANKLE not in skeleton.joints
        ]
        # Interpolated frames on both sides of the unsure one inherit its low confidence.
        self.assertEqual(len(skeletons_missing_ankle), 2)
        self.assertTrue(all(Joint.LEFT_HIP in skeleton.joints for skeleton in skeletons))

    def test_no_skeleton_is_made_up_while_one_camera_has_lost_frames(self):
        observations = staggered_observations()
        right_views = observations[CameraId.SIDE_RIGHT]
        first_ns = right_views[0].t_ns
        lost_start_ns = first_ns + int(LOST_FRAMES_START_S * NANOSECONDS_PER_SECOND)
        lost_end_ns = first_ns + int(LOST_FRAMES_END_S * NANOSECONDS_PER_SECOND)
        observations[CameraId.SIDE_RIGHT] = [
            view for view in right_views if not lost_start_ns < view.t_ns < lost_end_ns
        ]
        skeleton_times_ns = [skeleton.t_ns for skeleton in raw_skeletons(observations)]
        self.assertFalse(any(lost_start_ns < t < lost_end_ns for t in skeleton_times_ns))
        self.assertTrue(any(t > lost_end_ns for t in skeleton_times_ns))


class SmoothSkeletonsTest(unittest.TestCase):
    def jittery_still_nose(self):
        """Return skeletons whose nose sits still at 1.6 m but jitters 1 cm up and down."""
        return [
            Skeleton3D(t_ns=i, joints={Joint.NOSE: np.array([0.0, 0.0, 1.6 + 0.01 * (-1) ** i])})
            for i in range(10)
        ]

    def test_keeps_every_time_step(self):
        skeletons = self.jittery_still_nose()
        smoothed = smooth_skeletons(skeletons, SMOOTHING_WINDOW_FRAMES, MAX_FRAME_GAP_NS)
        smoothed_times_ns = [skeleton.t_ns for skeleton in smoothed]
        self.assertEqual(smoothed_times_ns, [skeleton.t_ns for skeleton in skeletons])

    def test_reduces_jitter_on_a_still_joint(self):
        smoothed = smooth_skeletons(
            self.jittery_still_nose(), SMOOTHING_WINDOW_FRAMES, MAX_FRAME_GAP_NS
        )
        # Away from the ends, a 5-frame window averages 3 ups and 2 downs, or the reverse.
        for skeleton in smoothed[2:-2]:
            self.assertAlmostEqual(skeleton.joints[Joint.NOSE][2], 1.6, delta=0.0021)

    def test_does_not_average_across_lost_frames(self):
        before_gap = [
            Skeleton3D(t_ns=i * 20_000_000, joints={Joint.NOSE: np.array([0.0, 0.0, 1.0])})
            for i in range(5)
        ]
        after_gap = [
            Skeleton3D(
                t_ns=1_000_000_000 + i * 20_000_000, joints={Joint.NOSE: np.array([0.0, 0.0, 2.0])}
            )
            for i in range(5)
        ]
        smoothed = smooth_skeletons(
            before_gap + after_gap, SMOOTHING_WINDOW_FRAMES, MAX_FRAME_GAP_NS
        )
        heights_m = [skeleton.joints[Joint.NOSE][2] for skeleton in smoothed]
        self.assertEqual(heights_m, [1.0] * 5 + [2.0] * 5)


class FacingCamerasTest(unittest.TestCase):
    """The two side cameras look at the server from opposite sides of the court."""

    def test_clean_views_keep_every_joint(self):
        for skeleton in raw_skeletons(staggered_observations()):
            self.assertEqual(set(skeleton.joints), set(Joint))

    def test_a_camera_that_swaps_left_and_right_still_gives_the_true_skeleton(self):
        observations = staggered_observations()
        right_camera = observations[CameraId.SIDE_RIGHT]
        observations[CameraId.SIDE_RIGHT] = [swap_left_and_right(view) for view in right_camera]
        clean_skeletons = raw_skeletons(staggered_observations())
        for swapped, clean in zip(raw_skeletons(observations), clean_skeletons, strict=True):
            self.assertEqual(set(swapped.joints), set(Joint))
            for joint in Joint:
                np.testing.assert_allclose(swapped.joints[joint], clean.joints[joint])

    def test_a_joint_seen_on_a_different_person_is_dropped(self):
        observations = staggered_observations()
        projection = camera_projections()[CameraId.SIDE_RIGHT]
        mixed_up_views = []
        for view in observations[CameraId.SIDE_RIGHT]:
            other_person_wrist_m = true_joint_positions_m(view.t_ns)[Joint.LEFT_WRIST]
            u, v = project(projection, other_person_wrist_m + OTHER_PERSON_SHIFT_M)
            points = {**view.points, Joint.LEFT_WRIST: (u, v, OBSERVED_CONFIDENCE)}
            mixed_up_views.append(Keypoints2D(view.camera_id, view.t_ns, points))
        observations[CameraId.SIDE_RIGHT] = mixed_up_views
        skeletons = raw_skeletons(observations)
        self.assertTrue(all(Joint.LEFT_WRIST not in skeleton.joints for skeleton in skeletons))
        self.assertTrue(all(Joint.LEFT_HIP in skeleton.joints for skeleton in skeletons))


class SkeletonAtTest(unittest.TestCase):
    def two_skeletons(self, gap_ns=20_000_000):
        """Return a nose rising from 1.0 m to 1.2 m over gap_ns."""
        return [
            Skeleton3D(t_ns=0, joints={Joint.NOSE: np.array([0.0, 0.0, 1.0])}),
            Skeleton3D(t_ns=gap_ns, joints={Joint.NOSE: np.array([0.0, 0.0, 1.2])}),
        ]

    def test_interpolates_each_joint_to_the_time(self):
        halfway = skeleton_at(self.two_skeletons(), 10_000_000, MAX_FRAME_GAP_NS)
        self.assertEqual(halfway.t_ns, 10_000_000)
        np.testing.assert_allclose(halfway.joints[Joint.NOSE], [0.0, 0.0, 1.1])

    def test_returns_the_matching_skeleton_at_a_frame_time(self):
        skeletons = self.two_skeletons()
        self.assertIs(skeleton_at(skeletons, 0, MAX_FRAME_GAP_NS), skeletons[0])

    def test_none_outside_the_clip_or_across_lost_frames(self):
        self.assertIsNone(skeleton_at(self.two_skeletons(), 30_000_000, MAX_FRAME_GAP_NS))
        lost = self.two_skeletons(gap_ns=500_000_000)
        self.assertIsNone(skeleton_at(lost, 250_000_000, MAX_FRAME_GAP_NS))
