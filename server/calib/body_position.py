"""Where the two cameras stand, found from one person walking in front of both (no board, no tape).

The same body joint seen by both cameras at the same moment is one matching point. A few hundred
of them give the right camera's rotation and direction from the left (the essential matrix). The
person's height gives the scale; their upright body gives "up"; their feet (or hips, when
the feet are out of view) give the floor.
World frame: Z up from the floor, origin on the floor where the person walked, Y from there towards
the middle of the two cameras, X to the walker's right as they face the cameras.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from lib.config import CameraConfig

SHOULDERS = (5, 6)  # COCO-17 joint numbers
SHOULDER_HEIGHT_SHARE = 0.818  # of standing height (anthropometric means)
# The lowest joints both cameras see, best first: ankles, or hips when the feet are out of view.
LOW_JOINTS = (((15, 16), 0.039), ((11, 12), 0.530))
UPRIGHT_PERCENTILE = 80  # walking bends the knees: the taller frames are the upright ones
MIN_JOINT_SCORE = 0.5
MIN_MATCHED_JOINTS = 200
MIN_UPRIGHT_FRAMES = 10
RANSAC_THRESHOLD_PX = 4.0  # skeleton joints jitter by a pixel or two; looser loses accuracy
# The same joint on the body's other side: one camera may see the walker's left as their right.
MIRRORED = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)


@dataclass(frozen=True)
class BodyPair:
    """One person's 17 joints in the left and the right picture at the same moment."""

    left_px: np.ndarray  # (17, 2)
    left_scores: np.ndarray  # (17,)
    right_px: np.ndarray
    right_scores: np.ndarray


@dataclass(frozen=True)
class CameraPosition:
    """One camera's pose: world point X maps to rotation @ X + translation_m in camera space."""

    rotation: np.ndarray
    translation_m: np.ndarray

    @property
    def centre_m(self) -> np.ndarray:
        """Where the camera is, in the floor frame."""
        return -self.rotation.T @ self.translation_m


@dataclass(frozen=True)
class PositionResult:
    left: CameraPosition
    right: CameraPosition
    error_px: float  # median distance between a seen joint and its solved 3D point
    matched_joints: int


@dataclass(frozen=True)
class MatchedJoints:
    """Joints seen by both cameras: normalised rays from each camera, and which pair and joint."""

    left_rays: np.ndarray  # (N, 2) undistorted, divided by focal length
    right_rays: np.ndarray
    pair_ids: np.ndarray  # (N,)
    joint_ids: np.ndarray  # (N,)


def solve_positions(
    pairs: list[BodyPair], left: CameraConfig, right: CameraConfig, height_m: float
) -> PositionResult:
    """Both cameras' poses in the floor frame; raises ValueError if the joints cannot fix them."""
    pairs = unswapped(pairs, left, right)
    matched = matched_joints(pairs, left, right)
    if len(matched.joint_ids) < MIN_MATCHED_JOINTS:
        raise ValueError(
            f"only {len(matched.joint_ids)} joints seen by both cameras: walk where both see you"
        )
    rotation, direction, inliers = relative_pose(matched, left.camera_matrix[0, 0])
    left_rays, right_rays = matched.left_rays[inliers], matched.right_rays[inliers]
    points = triangulated(left_rays, right_rays, rotation, direction)
    shoulders, lows, low_share = upright_body(pairs, left, right, rotation, direction)
    scale = (
        (SHOULDER_HEIGHT_SHARE - low_share)
        * height_m
        / np.percentile(np.linalg.norm(shoulders - lows, axis=1), UPRIGHT_PERCENTILE)
    )
    right_centre = -rotation.T @ direction * scale  # in left-camera space, metres
    axes, origin = floor_axes(shoulders * scale, lows * scale, right_centre, low_share * height_m)
    left_pose = CameraPosition(axes.T, origin)
    right_pose = CameraPosition(rotation @ axes.T, rotation @ origin + direction * scale)
    error = reprojection_error_px(left_rays, points, left.camera_matrix[0, 0])
    return PositionResult(left_pose, right_pose, error, int(inliers.sum()))


def mirrored(pair: BodyPair) -> BodyPair:
    """The pair with the right camera's left and right joints swapped."""
    mirror = list(MIRRORED)
    return BodyPair(
        pair.left_px, pair.left_scores, pair.right_px[mirror], pair.right_scores[mirror]
    )


def unswapped(pairs: list[BodyPair], left: CameraConfig, right: CameraConfig) -> list[BodyPair]:
    """Each pair as is or mirrored, whichever fits a rough layout solved from both versions.

    The skeleton model sometimes calls the walker's left side right in one camera only.
    """
    both_versions = pairs + [mirrored(pair) for pair in pairs]
    rough = matched_joints(both_versions, left, right)
    if len(rough.joint_ids) < MIN_MATCHED_JOINTS:
        return pairs
    rotation, direction, _ = relative_pose(rough, left.camera_matrix[0, 0])
    essential = np.cross(np.eye(3), direction) @ rotation  # [direction]x @ rotation
    return [
        min(
            (pair, mirrored(pair)),
            key=lambda version: epipolar_error(version, essential, left, right),
        )
        for pair in pairs
    ]


def epipolar_error(pair: BodyPair, essential, left: CameraConfig, right: CameraConfig) -> float:
    """Mean distance of the right camera's joints from where the left camera's say they lie."""
    matched = matched_joints([pair], left, right)
    if not len(matched.joint_ids):
        return 0.0
    left_points = np.column_stack([matched.left_rays, np.ones(len(matched.joint_ids))])
    right_points = np.column_stack([matched.right_rays, np.ones(len(matched.joint_ids))])
    lines = left_points @ essential.T
    distances = np.abs(np.sum(lines * right_points, axis=1)) / np.linalg.norm(lines[:, :2], axis=1)
    return float(distances.mean())


def matched_joints(pairs: list[BodyPair], left: CameraConfig, right: CameraConfig) -> MatchedJoints:
    """Every joint both cameras are sure of, as undistorted normalised rays."""
    rows = [
        (pair.left_px[joint], pair.right_px[joint], pair_id, joint)
        for pair_id, pair in enumerate(pairs)
        for joint in range(len(pair.left_px))
        if min(pair.left_scores[joint], pair.right_scores[joint]) >= MIN_JOINT_SCORE
    ]
    if not rows:
        return MatchedJoints(np.empty((0, 2)), np.empty((0, 2)), np.empty(0, int), np.empty(0, int))
    left_px, right_px, pair_ids, joint_ids = (
        np.array(column) for column in zip(*rows, strict=True)
    )
    return MatchedJoints(rays(left_px, left), rays(right_px, right), pair_ids, joint_ids)


def rays(pixels: np.ndarray, camera: CameraConfig) -> np.ndarray:
    """Pixels -> undistorted points on the plane one unit in front of the camera."""
    points = pixels.reshape(-1, 1, 2).astype(np.float64)
    undistorted = cv2.undistortPoints(points, camera.camera_matrix, camera.distortion_coefficients)
    return undistorted.reshape(-1, 2)


def relative_pose(matched: MatchedJoints, focal_px: float):
    """The right camera's rotation and unit direction from the left, and which joints agree."""
    threshold = RANSAC_THRESHOLD_PX / focal_px
    essential, mask = cv2.findEssentialMat(
        matched.left_rays, matched.right_rays, np.eye(3), cv2.RANSAC, 0.999, threshold
    )
    if essential is None or essential.shape != (3, 3):
        raise ValueError("the two cameras' joints do not fit one camera layout")
    _, rotation, direction, mask = cv2.recoverPose(
        essential, matched.left_rays, matched.right_rays, np.eye(3), mask=mask
    )
    return rotation, direction.ravel(), mask.ravel() > 0


def triangulated(left_rays, right_rays, rotation, direction) -> np.ndarray:
    """3D points in left-camera space, in units of the camera distance apart."""
    left_projection = np.hstack([np.eye(3), np.zeros((3, 1))])
    right_projection = np.hstack([rotation, direction.reshape(3, 1)])
    homogeneous = cv2.triangulatePoints(
        left_projection, right_projection, left_rays.T, right_rays.T
    )
    return (homogeneous[:3] / homogeneous[3]).T


def upright_body(pairs, left, right, rotation, direction):
    """Shoulder and low-joint midpoints per moment, and the low joints' share of height.

    Midpoints are triangulated from each picture's midpoint, which is the same whichever side
    the skeleton model calls left: a side swap cannot move them.
    """
    for low_joints, low_share in LOW_JOINTS:
        seen = [pair for pair in pairs if all_seen(pair, SHOULDERS + low_joints)]
        if len(seen) >= MIN_UPRIGHT_FRAMES:
            shoulders, lows = (
                midpoints_3d(seen, joints, left, right, rotation, direction)
                for joints in (SHOULDERS, low_joints)
            )
            return shoulders, lows, low_share
    raise ValueError(
        "shoulders and hips seen together too rarely: stand where both cameras see you"
    )


def all_seen(pair: BodyPair, joints) -> bool:
    """True when both cameras are sure of every one of the joints."""
    return all(
        min(pair.left_scores[joint], pair.right_scores[joint]) >= MIN_JOINT_SCORE
        for joint in joints
    )


def midpoints_3d(pairs, joint_pair, left, right, rotation, direction) -> np.ndarray:
    """The 3D midpoint of two joints at each moment, in left-camera space."""
    left_px = np.array([pair.left_px[list(joint_pair)].mean(axis=0) for pair in pairs])
    right_px = np.array([pair.right_px[list(joint_pair)].mean(axis=0) for pair in pairs])
    return triangulated(rays(left_px, left), rays(right_px, right), rotation, direction)


def floor_axes(shoulders_m, lows_m, right_centre_m, low_height_m):
    """World axes (rows: X, Y, Z up) in left-camera space, and the floor origin there."""
    upright = shoulders_m - lows_m
    up = np.median(upright / np.linalg.norm(upright, axis=1, keepdims=True), axis=0)
    up /= np.linalg.norm(up)
    floor_level = np.median(lows_m @ up) - low_height_m
    middle = np.median(lows_m, axis=0)
    origin = middle - (middle @ up - floor_level) * up
    # Y towards the cameras, not along the line between them, so a camera set further back shows.
    towards_cameras = right_centre_m / 2 - origin  # the left camera is at 0 in its own space
    towards_cameras -= (towards_cameras @ up) * up
    towards_cameras /= np.linalg.norm(towards_cameras)
    return np.array([np.cross(towards_cameras, up), towards_cameras, up]), origin


def reprojection_error_px(left_rays, points, focal_px) -> float:
    """Median distance, in left-camera pixels, between each joint and its solved point."""
    projected = points[:, :2] / points[:, 2:3]
    return float(np.median(np.linalg.norm(projected - left_rays, axis=1)) * focal_px)
