"""Offline runner (#25): one command turns a recorded session into per-serve verdict folders.

    python main.py run data/sessions/<session> --waist-offset-m 0.12 [--no-pose]

Stage 3 finds the serves; then, per serve: decode its frames, stage 4 ball detection and pose,
stage 5 skeleton, stages 5-7 (server.pipeline), and stage 8 saves serve.json and a replay clip.
"""

import argparse
import pathlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import replace

import numpy as np

from lib.camera import undistort
from lib.config import (
    CameraConfig,
    CourtConfig,
    JudgeConfig,
    load_camera_configs,
    load_court_config,
    load_judge_config,
)
from lib.contracts import BallDetection2D, CameraId, Frame, FrameHeader, Keypoints2D, Skeleton3D
from server.detect.ball import BallDetector, OpenCvBallDetector
from server.detect.pose import PoseModel, estimate_keypoints
from server.fuse.skeleton import smooth_skeletons, triangulate_skeletons
from server.ingest.ingest import frames_from, replay
from server.pipeline import run_serve
from server.publish.store import (
    NANOSECONDS_PER_SECOND,
    ServeRecord,
    load_serve,
    replay_window_ns,
    save_replay_clip,
    save_serve,
)
from server.segment.segment import find_serves
from server.sync.sync import frame_time_ns, projections

Window = dict[CameraId, tuple[int, int]]


def arrival_offsets_ns(
    headers: Iterable[FrameHeader], camera_ids: Sequence[CameraId]
) -> dict[CameraId, int]:
    """Return each camera's clock offset onto the first camera's clock, from arrival order.

    Frames that arrive together were captured within a few ms, so the median timestamp
    difference to the first camera's latest frame is the offset. ponytail: a server-recorded
    session has no Pi clock sample yet; once it does, use sync.clock_offset_ns instead.
    """
    reference_id = sorted(camera_ids)[0]
    latest_ns: dict[CameraId, int] = {}
    differences_ns: dict[CameraId, list[int]] = {camera_id: [] for camera_id in camera_ids}
    for header in headers:
        latest_ns[header.camera_id] = header.sensor_timestamp_ns
        if reference_id in latest_ns and header.camera_id in differences_ns:
            differences_ns[header.camera_id].append(
                latest_ns[reference_id] - header.sensor_timestamp_ns
            )
    return {
        camera_id: int(np.median(differences)) if differences else 0
        for camera_id, differences in differences_ns.items()
    }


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
) -> list[BallDetection2D]:
    """Return the found detections with shared-clock times and undistorted pixels, as P needs."""
    converted = []
    for frame, detection in zip(frames, detections, strict=True):
        if detection is None:
            continue
        pixel = undistort(cameras[detection.camera_id], [detection.uv])[0]
        t_ns = shared_time_ns(frame, offsets_ns)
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


def replay_window(window: Window, config: JudgeConfig) -> Window:
    """Return the longer replay-clip window around the same drop and service-line crossing."""
    before_ns = round(config.segmentation.seconds_before_drop * NANOSECONDS_PER_SECOND)
    after_ns = round(config.segmentation.seconds_after_service_line * NANOSECONDS_PER_SECOND)
    return {
        camera_id: replay_window_ns(start_ns + before_ns, end_ns - after_ns, config.storage)
        for camera_id, (start_ns, end_ns) in window.items()
    }


def judge_clip(
    serve_id: str,
    clip: Sequence[Frame],
    cameras: Mapping[CameraId, CameraConfig],
    offsets_ns: Mapping[CameraId, int],
    court: CourtConfig,
    config: JudgeConfig,
    detector: BallDetector,
    pose_models: Mapping[CameraId, PoseModel] | None,
    waist_offset_m: float,
) -> ServeRecord:
    """Return every stage's output and the verdict for one serve's frames."""
    camera_projections = projections(dict(cameras))
    raw_detections = detector.detect(list(clip))
    detections = ball_detections_on_shared_clock(clip, raw_detections, cameras, offsets_ns)
    skeletons = []
    if pose_models:
        keypoints = keypoints_by_camera(clip, pose_models, cameras, offsets_ns)
        skeletons = serve_skeletons(keypoints, camera_projections, config)
    frame_times = sorted(shared_time_ns(frame, offsets_ns) for frame in clip)
    return run_serve(
        serve_id,
        detections,
        skeletons,
        camera_projections,
        court,
        config,
        waist_offset_m,
        frame_times,
    )


def run_session(
    session: pathlib.Path,
    out: pathlib.Path,
    cameras: Mapping[CameraId, CameraConfig],
    court: CourtConfig,
    config: JudgeConfig,
    detector: BallDetector,
    pose_models: Mapping[CameraId, PoseModel] | None,
    waist_offset_m: float,
) -> list[pathlib.Path]:
    """Judge every serve in the session; return the serve folders written under out."""
    headers = (message.header for message in replay(session))
    offsets_ns = arrival_offsets_ns(headers, list(cameras))
    windows = find_serves(
        frames_from(session), cameras, court, config.ball_detection, config.segmentation, offsets_ns
    )
    folders = []
    clips = serve_clips(frames_from(session), windows)
    for serve_number, (window, clip) in enumerate(zip(windows, clips, strict=True), 1):
        serve_id = f"{session.name}_serve{serve_number:03d}"
        record = judge_clip(
            serve_id,
            clip,
            cameras,
            offsets_ns,
            court,
            config,
            detector,
            pose_models,
            waist_offset_m,
        )
        folder = out / serve_id
        save_serve(record, folder)
        save_replay_clip(session, folder / "replay", replay_window(window, config))
        folders.append(folder)
    return folders


def load_pose_models(
    camera_ids: list[CameraId], config: JudgeConfig, is_pose_skipped: bool
) -> dict[CameraId, PoseModel] | None:
    """Return one RTMPose model per camera, or None when pose is skipped."""
    if is_pose_skipped:
        return None
    from server.detect.rtmpose_model import rtmpose_models_for_cameras  # needs onnxruntime

    return rtmpose_models_for_cameras(camera_ids, config.pose)


def load_verdict_line(folder: pathlib.Path) -> str:
    """Return a one-line summary of the verdict saved in folder."""
    verdict = load_serve(folder).verdict
    return f"{verdict.result} ({verdict.reasons[-1] if verdict.reasons else 'no reasons'})"


def main() -> None:
    """Parse the command line, load the config and models, and judge every serve in a session."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session", type=pathlib.Path, help="a recorded session folder")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/serves"))
    parser.add_argument(
        "--waist-offset-m",
        type=float,
        required=True,
        help="the server's waist above their hip midpoint, measured at the start",
    )
    parser.add_argument("--no-pose", action="store_true", help="skip pose: verdicts lack a waist")
    arguments = parser.parse_args()
    config, cameras = load_judge_config(), load_camera_configs()
    folders = run_session(
        arguments.session,
        arguments.out,
        cameras,
        load_court_config(),
        config,
        OpenCvBallDetector(config.ball_detection),
        load_pose_models(list(cameras), config, arguments.no_pose),
        arguments.waist_offset_m,
    )
    for folder in folders:
        print(f"{folder.name}: {load_verdict_line(folder)}")
    print(f"{len(folders)} serve(s) judged into {arguments.out}")
