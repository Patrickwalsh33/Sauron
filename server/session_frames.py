from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace

import numpy as np

from lib.camera import undistort
from lib.config import (
    CameraConfig,
    JudgeConfig,
)
from lib.contracts import BallDetection2D, CameraId, Frame, Keypoints2D, Skeleton3D
from server.detect.pose import PoseModel, estimate_keypoints
from server.fuse.skeleton import smooth_skeletons, triangulate_skeletons
from server.publish.store import (
    NANOSECONDS_PER_SECOND,
)
from server.sync.arrival import arrival_offsets_ns as arrival_offsets_ns
from server.sync.sync import detection_time_ns, frame_time_ns

Window = dict[CameraId, tuple[int, int]]


def serve_clips(frames: Iterator[Frame], windows: Sequence[Window]) -> Iterator[list[Frame]]:
    """Yield each window's frames in turn; a window closes once every camera has passed its end."""
    for window in windows:
        clip, cameras_past_end = [], set()
        for frame in frames:
            camera_id, t_ns = frame.header.camera_id, frame.header.sensor_timestamp_ns
            start_ns, end_ns = window[camera_id]
            if start_ns <= t_ns <= end_ns:
                clip.append(frame)
            elif t_ns > end_ns:
                cameras_past_end.add(camera_id)
                if cameras_past_end >= set(window):
                    break
        yield clip


def shared_time_ns(frame: Frame, offsets_ns: Mapping[CameraId, int]) -> int:
    """Return the frame's exposure midpoint on the shared clock."""
    return frame_time_ns(frame.header, offsets_ns[frame.header.camera_id])


def ball_detections_on_shared_clock(
    frames: Sequence[Frame],
    detections: Sequence[BallDetection2D | None],
    cameras: Mapping[CameraId, CameraConfig],
    offsets_ns: Mapping[CameraId, int],
    line_time_ns: float,
) -> list[BallDetection2D]:
    """Return the found detections with shared-clock times and undistorted pixels, as P needs.

    Each time is when the ball's own row was exposed: the rolling shutter reads the rows
    line_time_ns apart, so a ball low in the picture is seen up to ~20 ms after the top row."""
    converted = []
    for frame, detection in zip(frames, detections, strict=True):
        if detection is None:
            continue
        pixel = undistort(cameras[detection.camera_id], [detection.uv])[0]
        raw_row = detection.uv[1]  # the sensor reads raw rows: before undistortion
        offset_ns = offsets_ns[detection.camera_id]
        t_ns = detection_time_ns(frame.header, raw_row, offset_ns, line_time_ns)
        converted.append(replace(detection, t_ns=t_ns, uv=(float(pixel[0]), float(pixel[1]))))
    return converted


def undistorted_keypoints(keypoints: Keypoints2D, camera: CameraConfig) -> Keypoints2D:
    """Return the keypoints moved onto the ideal pinhole image, keeping their confidences."""
    joints = list(keypoints.points)
    raw_pixels = [keypoints.points[joint][:2] for joint in joints]
    pixels = undistort(camera, raw_pixels)
    points = {
        joint: (float(pixel[0]), float(pixel[1]), keypoints.points[joint][2])
        for joint, pixel in zip(joints, pixels, strict=True)
    }
    return replace(keypoints, points=points)


def keypoints_by_camera(
    frames: Sequence[Frame],
    pose_models: Mapping[CameraId, PoseModel],
    cameras: Mapping[CameraId, CameraConfig],
    offsets_ns: Mapping[CameraId, int],
) -> dict[CameraId, list[Keypoints2D]]:
    """Return each camera's undistorted keypoints, for every frame where the server is found."""
    found: dict[CameraId, list[Keypoints2D]] = {camera_id: [] for camera_id in pose_models}
    for frame in frames:
        camera_id = frame.header.camera_id
        if camera_id not in pose_models:
            continue
        t_ns = shared_time_ns(frame, offsets_ns)
        keypoints = estimate_keypoints(pose_models[camera_id], camera_id, t_ns, frame.image)
        if keypoints is not None:
            found[camera_id].append(undistorted_keypoints(keypoints, cameras[camera_id]))
    return found


def serve_skeletons(
    keypoints: Mapping[CameraId, Sequence[Keypoints2D]],
    camera_projections: Mapping[CameraId, np.ndarray],
    config: JudgeConfig,
) -> list[Skeleton3D]:
    """Return the server's smoothed 3D skeletons over the serve."""
    max_frame_gap_ns = round(config.skeleton.max_frame_gap_s * NANOSECONDS_PER_SECOND)
    skeletons = triangulate_skeletons(
        camera_projections,
        keypoints,
        config.skeleton.min_joint_confidence,
        config.skeleton.max_reprojection_error_px,
        max_frame_gap_ns,
    )
    return smooth_skeletons(skeletons, config.skeleton.smoothing_window_frames, max_frame_gap_ns)
