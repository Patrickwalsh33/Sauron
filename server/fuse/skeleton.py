"""Stage 5 body: triangulates each joint from both cameras, then smooths it over time."""

from bisect import bisect_left
from collections.abc import Mapping, Sequence

import numpy as np

from common.contracts import CameraId, Joint, Keypoints2D, Skeleton3D
from common.geometry import triangulate


def interpolate_keypoints(
    keypoints_sequence: Sequence[Keypoints2D], t_ns: int
) -> Keypoints2D | None:
    """Return one camera's keypoints linearly interpolated to t_ns, or None outside its frames."""
    frame_times_ns = [keypoints.t_ns for keypoints in keypoints_sequence]
    after_index = bisect_left(frame_times_ns, t_ns)
    if after_index < len(frame_times_ns) and frame_times_ns[after_index] == t_ns:
        return keypoints_sequence[after_index]
    if after_index in (0, len(frame_times_ns)):
        return None
    before = keypoints_sequence[after_index - 1]
    after = keypoints_sequence[after_index]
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


def triangulate_joints(
    camera_projections: Mapping[CameraId, np.ndarray],
    views: Sequence[Keypoints2D],
    min_joint_confidence: float,
) -> dict[Joint, np.ndarray]:
    """Return the world position of every joint that every view sees confidently."""
    joints = {}
    for joint in Joint:
        observations = [view.points.get(joint) for view in views]
        if any(point is None or point[2] < min_joint_confidence for point in observations):
            continue
        projections = [camera_projections[view.camera_id] for view in views]
        pixels = [(u, v) for u, v, _ in observations]
        joints[joint] = triangulate(projections, pixels)
    return joints


def triangulate_skeletons(
    camera_projections: Mapping[CameraId, np.ndarray],
    keypoints_by_camera: Mapping[CameraId, Sequence[Keypoints2D]],
    min_joint_confidence: float,
) -> list[Skeleton3D]:
    """Return one skeleton per frame of the first camera, at times every other camera covers.

    The other cameras' keypoints are interpolated to each of those times, so staggered
    or free-running cameras need no frame-by-frame alignment.
    """
    reference_camera, *other_cameras = keypoints_by_camera
    skeletons = []
    for reference_view in keypoints_by_camera[reference_camera]:
        other_views = [
            interpolate_keypoints(keypoints_by_camera[camera_id], reference_view.t_ns)
            for camera_id in other_cameras
        ]
        if None in other_views:
            continue
        views = [reference_view, *other_views]
        joints = triangulate_joints(camera_projections, views, min_joint_confidence)
        skeletons.append(Skeleton3D(t_ns=reference_view.t_ns, joints=joints))
    return skeletons


def smooth_skeletons(skeletons: Sequence[Skeleton3D], window_frames: int) -> list[Skeleton3D]:
    """Return the skeletons with each joint averaged over a centred window of frames."""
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
