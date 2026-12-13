"""Camera positions from a person walking: a made-up kitchen with two known cameras."""

import unittest

import numpy as np

from lib.config import CameraConfig
from lib.contracts import CameraId
from server.calib.body_position import BodyPair, solve_positions

HEIGHT_M = 1.85
FOCAL_PX = 1140.0
JOINT_HEIGHT_SHARES = [
    0.93,
    0.94,
    0.94,
    0.93,
    0.93,
    0.818,
    0.818,
    0.63,
    0.63,
    0.49,
    0.49,
    0.53,
    0.53,
    0.29,
    0.29,
    0.039,
    0.039,
]  # COCO-17, standing
JOINT_SIDEWAYS_M = [
    0,
    -0.03,
    0.03,
    -0.07,
    0.07,
    -0.19,
    0.19,
    -0.22,
    0.22,
    -0.24,
    0.24,
    -0.1,
    0.1,
    -0.1,
    0.1,
    -0.1,
    0.1,
]


def camera_at(camera_id, centre_m, looking_at_m) -> CameraConfig:
    """A distortion-free camera at centre_m pointing at looking_at_m."""
    forward = np.subtract(looking_at_m, centre_m) / np.linalg.norm(
        np.subtract(looking_at_m, centre_m)
    )
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    rotation = np.vstack([right, np.cross(forward, right), forward])
    matrix = np.array([[FOCAL_PX, 0, 648.0], [0, FOCAL_PX, 486.0], [0, 0, 1]])
    return CameraConfig(
        camera_id, 1296, 972, matrix, np.zeros(5), rotation, -rotation @ np.asarray(centre_m)
    )


def body_at(feet_m, facing_rad) -> np.ndarray:
    """A standing person's 17 joints, feet at feet_m (on the floor), facing facing_rad."""
    sideways = np.array([np.cos(facing_rad), np.sin(facing_rad), 0.0])
    return np.array(
        [
            np.asarray(feet_m) + side * sideways + [0, 0, share * HEIGHT_M]
            for share, side in zip(JOINT_HEIGHT_SHARES, JOINT_SIDEWAYS_M, strict=True)
        ]
    )


def pixels(camera: CameraConfig, points_m: np.ndarray) -> np.ndarray:
    in_camera = points_m @ camera.rotation_matrix.T + camera.translation_m
    return (in_camera[:, :2] / in_camera[:, 2:3]) * FOCAL_PX + [648.0, 486.0]


LEFT = camera_at(CameraId.SIDE_LEFT, [-0.6, -2.2, 0.8], [0, 0, 0.9])
RIGHT = camera_at(CameraId.SIDE_RIGHT, [0.6, -2.2, 0.8], [0, 0, 0.9])
RIGHT_FURTHER_BACK = camera_at(CameraId.SIDE_RIGHT, [0.6, -2.6, 0.8], [0, 0, 0.9])


def walk(right: CameraConfig = RIGHT) -> list[BodyPair]:
    """A person walking slowly round a 1 m square in front of both cameras."""
    rng = np.random.default_rng(7)
    pairs, scores = [], np.ones(17)
    for step in range(120):
        feet = [0.5 * np.cos(step / 10), 0.5 * np.sin(step / 10), 0.0]
        body = body_at(feet, step / 7)
        noise = rng.normal(0, 1.0, (2, 17, 2))  # skeleton-model jitter, pixels
        pairs.append(
            BodyPair(pixels(LEFT, body) + noise[0], scores, pixels(right, body) + noise[1], scores)
        )
    return pairs


class SolvePositionsTest(unittest.TestCase):
    def test_finds_both_cameras_heights_and_distance_apart(self):
        result = solve_positions(walk(), LEFT, RIGHT, HEIGHT_M)
        left, right = result.left.centre_m, result.right.centre_m
        self.assertAlmostEqual(left[2], 0.8, delta=0.04)  # height above the floor
        self.assertAlmostEqual(right[2], 0.8, delta=0.04)
        self.assertAlmostEqual(np.linalg.norm(right - left), 1.2, delta=0.04)
        self.assertLess(result.error_px, 2.0)

    def test_a_camera_further_back_is_further_from_the_walker(self):
        result = solve_positions(walk(RIGHT_FURTHER_BACK), LEFT, RIGHT_FURTHER_BACK, HEIGHT_M)
        left, right = result.left.centre_m, result.right.centre_m
        self.assertAlmostEqual(right[1] - left[1], 0.4, delta=0.05)  # Y runs walker to cameras
        # The walker faces the cameras (along -y here), so this LEFT camera (-x) is on their right.
        self.assertAlmostEqual(left[0] - right[0], 1.2, delta=0.05)  # X: walker's left to right
        self.assertAlmostEqual(np.linalg.det(result.left.rotation), 1.0, delta=1e-6)  # not mirrored

    def test_a_point_on_the_floor_stays_on_the_floor(self):
        result = solve_positions(walk(), LEFT, RIGHT, HEIGHT_M)
        floor_point = np.array([0.3, 0.2, 0.0])
        seen_left = pixels(LEFT, floor_point[None])[0]
        found = CameraConfig(
            CameraId.SIDE_LEFT,
            1296,
            972,
            LEFT.camera_matrix,
            np.zeros(5),
            result.left.rotation,
            result.left.translation_m,
        )
        ray = np.linalg.inv(found.camera_matrix) @ [*seen_left, 1.0]
        direction = found.rotation_matrix.T @ ray
        centre = result.left.centre_m
        on_floor = centre - direction * centre[2] / direction[2]
        self.assertAlmostEqual(on_floor[2], 0.0, delta=1e-9)
        # the floor point is 2.6 m from the left camera: within 4 cm of that distance
        self.assertAlmostEqual(
            np.linalg.norm(on_floor - centre),
            np.linalg.norm(floor_point - [-0.6, -2.2, 0.8]),
            delta=0.04,
        )

    def test_too_few_joints_says_so(self):
        with self.assertRaisesRegex(ValueError, "walk where both see you"):
            solve_positions(walk()[:5], LEFT, RIGHT, HEIGHT_M)
