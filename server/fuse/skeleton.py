"""Stage 5 body: triangulates each joint from both cameras, then smooths it over time."""

import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np

from common.contracts import CameraId, Joint, Keypoints2D, Skeleton3D
from common.geometry import project, triangulate


def interpolate_keypoints(
    keypoints_sequence: Sequence[Keypoints2D], t_ns: int, max_frame_gap_ns: int
) -> Keypoints2D | None:
    """Return one camera's keypoints linearly interpolated to t_ns, or None if it has no frames
    around t_ns: outside the recording, or where frames were lost (a gap over max_frame_gap_ns).
    """
    frame_times_ns = [keypoints.t_ns for keypoints in keypoints_sequence]
    after_index = bisect_left(frame_times_ns, t_ns)
    if after_index < len(frame_times_ns) and frame_times_ns[after_index] == t_ns:
        return keypoints_sequence[after_index]
    if after_index in (0, len(frame_times_ns)):
        return None
    before = keypoints_sequence[after_index - 1]
    after = keypoints_sequence[after_index]
    if after.t_ns - before.t_ns > max_frame_gap_ns:
        return None
    fraction = (t_ns - before.t_ns) / (after.t_ns - before.t_ns)
    points = {}
    for joint, (before_u, before_v, before_confidence) in before.points.items():
        if joint not in after.points:
            continue
        after_u, after_v, after_confidence = after.points[joint]
        points[joint] = (
            before_u + fraction * (after_u - before_u),
            before_v + fraction * (after_v - before_v),
            min(before_confidence, after_confidence),
        )
    return Keypoints2D(camera_id=before.camera_id, t_ns=t_ns, points=points)


# Seen side-on from opposite sides, a pose model can label the whole body mirrored in one camera.
LEFT_RIGHT_PAIRS = (
    (Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER),
    (Joint.LEFT_ELBOW, Joint.RIGHT_ELBOW),
    (Joint.LEFT_WRIST, Joint.RIGHT_WRIST),
    (Joint.LEFT_HIP, Joint.RIGHT_HIP),
    (Joint.LEFT_KNEE, Joint.RIGHT_KNEE),
    (Joint.LEFT_ANKLE, Joint.RIGHT_ANKLE),
)
UP = np.array([0.0, 0.0, 1.0])
MIRRORED_JOINT = {
    **{left: right for left, right in LEFT_RIGHT_PAIRS},
    **{right: left for left, right in LEFT_RIGHT_PAIRS},
}


def swap_left_and_right(keypoints: Keypoints2D) -> Keypoints2D:
    """Return the keypoints with every left joint relabelled right, and every right joint left."""
    points = {MIRRORED_JOINT.get(joint, joint): point for joint, point in keypoints.points.items()}
    return replace(keypoints, points=points)


def reprojection_error_px(
    projections: Sequence[np.ndarray],
    pixels: Sequence[tuple[float, float]],
    world_point_m: np.ndarray,
) -> float:
    """Return the largest distance between a view's pixel and where the world point projects."""
    return max(
        math.dist(project(projection, world_point_m), pixel)
        for projection, pixel in zip(projections, pixels, strict=True)
    )


def fit_joints(
    camera_projections: Mapping[CameraId, np.ndarray],
    views: Sequence[Keypoints2D],
    min_joint_confidence: float,
) -> dict[Joint, tuple[np.ndarray, float]]:
    """Return each joint every view sees confidently, as (world position, reprojection error)."""
    fits = {}
    for joint in Joint:
        observations = [view.points.get(joint) for view in views]
        if any(point is None or point[2] < min_joint_confidence for point in observations):
            continue
        projections = [camera_projections[view.camera_id] for view in views]
        pixels = [(u, v) for u, v, _ in observations]
        world_point_m = triangulate(projections, pixels)
        fits[joint] = (world_point_m, reprojection_error_px(projections, pixels, world_point_m))
    return fits


def median_error_px(fits: Mapping[Joint, tuple[np.ndarray, float]]) -> float:
    """Return the median reprojection error of the fitted joints, or infinity if there are none."""
    if not fits:
        return math.inf
    return float(np.median([error_px for _, error_px in fits.values()]))


def nose_is_in_front(fits: Mapping[Joint, tuple[np.ndarray, float]]) -> bool:
    """Return whether the nose sits on the side of the hips the body faces.

    With the right hip to the right of the left hip, the body faces up x (left to right); a
    mirrored skeleton puts the nose behind the hips.
    """
    if any(joint not in fits for joint in (Joint.NOSE, Joint.LEFT_HIP, Joint.RIGHT_HIP)):
        return False
    left_hip_m, right_hip_m, nose_m = (
        fits[joint][0] for joint in (Joint.LEFT_HIP, Joint.RIGHT_HIP, Joint.NOSE)
    )
    facing = np.cross(UP, right_hip_m - left_hip_m)
    return float(np.dot(nose_m - (left_hip_m + right_hip_m) / 2, facing)) > 0


def labelling_rank(fits: Mapping[Joint, tuple[np.ndarray, float]]) -> tuple[bool, float]:
    """Return a sort key that prefers a forward-facing skeleton, then a lower median error."""
    return (not nose_is_in_front(fits), median_error_px(fits))


def triangulate_joints(
    camera_projections: Mapping[CameraId, np.ndarray],
    views: Sequence[Keypoints2D],
    min_joint_confidence: float,
    max_reprojection_error_px: float,
) -> dict[Joint, np.ndarray]:
    """Return the world position of every joint the views agree on.

    The facing side cameras cannot tell a left/right swap in one view from the truth by pixel
    error alone, since left and right lie along the line between them. So it tries the other
    views as labelled and mirrored, keeps the one whose nose is in front of the hips (then the
    lower error), and drops joints the views disagree on (for example, one camera on the partner).
    """
    reference_view, *other_views = views
    mirrored_views = [reference_view, *(swap_left_and_right(view) for view in other_views)]
    candidate_fits = [
        fit_joints(camera_projections, candidate_views, min_joint_confidence)
        for candidate_views in (views, mirrored_views)
    ]
    best_fits = min(candidate_fits, key=labelling_rank)
    return {
        joint: world_point_m
        for joint, (world_point_m, error_px) in best_fits.items()
        if error_px <= max_reprojection_error_px
    }


def triangulate_skeletons(
    camera_projections: Mapping[CameraId, np.ndarray],
    keypoints_by_camera: Mapping[CameraId, Sequence[Keypoints2D]],
    min_joint_confidence: float,
    max_reprojection_error_px: float,
    max_frame_gap_ns: int,
) -> list[Skeleton3D]:
    """Return one skeleton per frame of the first camera, at times every other camera covers.

    The other cameras' keypoints are interpolated to each of those times, so staggered
    or free-running cameras need no frame-by-frame alignment. Times where another camera lost
    frames are skipped rather than interpolated across.
    """
    reference_camera, *other_cameras = keypoints_by_camera
    skeletons = []
    for reference_view in keypoints_by_camera[reference_camera]:
        other_views = [
            interpolate_keypoints(
                keypoints_by_camera[camera_id], reference_view.t_ns, max_frame_gap_ns
            )
            for camera_id in other_cameras
        ]
        if None in other_views:
            continue
        joints = triangulate_joints(
            camera_projections,
            [reference_view, *other_views],
            min_joint_confidence,
            max_reprojection_error_px,
        )
        skeletons.append(Skeleton3D(t_ns=reference_view.t_ns, joints=joints))
    return skeletons


def continuous_runs(
    skeletons: Sequence[Skeleton3D], max_frame_gap_ns: int
) -> list[list[Skeleton3D]]:
    """Return the skeletons split wherever consecutive ones are more than max_frame_gap_ns apart."""
    runs = []
    for skeleton in skeletons:
        if not runs or skeleton.t_ns - runs[-1][-1].t_ns > max_frame_gap_ns:
            runs.append([])
        runs[-1].append(skeleton)
    return runs


def smooth_run(skeletons: Sequence[Skeleton3D], window_frames: int) -> list[Skeleton3D]:
    """Return one run of consecutive skeletons with each joint averaged over a centred window."""
    smoothed = []
    for index, skeleton in enumerate(skeletons):
        # Narrow the window near the ends so it stays centred; a one-sided window lags motion.
        half_window = min(window_frames // 2, index, len(skeletons) - 1 - index)
        neighbours = skeletons[index - half_window : index + half_window + 1]
        joints = {
            joint: np.mean(
                [neighbour.joints[joint] for neighbour in neighbours if joint in neighbour.joints],
                axis=0,
            )
            for joint in skeleton.joints
        }
        smoothed.append(Skeleton3D(t_ns=skeleton.t_ns, joints=joints))
    return smoothed


def smooth_skeletons(
    skeletons: Sequence[Skeleton3D], window_frames: int, max_frame_gap_ns: int
) -> list[Skeleton3D]:
    """Return the skeletons smoothed over a centred window that never reaches across lost frames."""
    return [
        smoothed
        for run in continuous_runs(skeletons, max_frame_gap_ns)
        for smoothed in smooth_run(run, window_frames)
    ]


def skeleton_at(
    skeletons: Sequence[Skeleton3D], t_ns: int, max_frame_gap_ns: int
) -> Skeleton3D | None:
    """Return the skeleton linearly interpolated to t_ns, for example the contact time.

    None outside the clip, or where frames were lost (a gap over max_frame_gap_ns).
    """
    frame_times_ns = [skeleton.t_ns for skeleton in skeletons]
    after_index = bisect_left(frame_times_ns, t_ns)
    if after_index < len(frame_times_ns) and frame_times_ns[after_index] == t_ns:
        return skeletons[after_index]
    if after_index in (0, len(frame_times_ns)):
        return None
    before, after = skeletons[after_index - 1], skeletons[after_index]
    if after.t_ns - before.t_ns > max_frame_gap_ns:
        return None
    fraction = (t_ns - before.t_ns) / (after.t_ns - before.t_ns)
    joints = {
        joint: position_m + fraction * (after.joints[joint] - position_m)
        for joint, position_m in before.joints.items()
        if joint in after.joints
    }
    return Skeleton3D(t_ns=t_ns, joints=joints)
