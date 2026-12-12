"""Offline runner (#25): one command turns a recorded session into per-serve verdict folders.

    python main.py run data/sessions/<session> --waist-offset-m 0.12 [--no-pose]

Stage 3 finds the serves; then, per serve: decode its frames, stage 4 ball detection and pose,
stage 5 skeleton, stages 5-7 (server.pipeline), and stage 8 saves serve.json and a replay clip.
"""

import argparse
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from lib.config import (
    CameraConfig,
    CourtConfig,
    JudgeConfig,
    load_camera_configs,
    load_court_config,
    load_judge_config,
)
from lib.contracts import CameraId, Frame
from server.detect.ball import BallDetector
from server.detect.pose import PoseModel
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
from server.session_frames import (
    arrival_offsets_ns,
    ball_detections_on_shared_clock,
    keypoints_by_camera,
    serve_clips,
    serve_skeletons,
    shared_time_ns,
)
from server.session_frames import undistorted_keypoints as undistorted_keypoints
from server.sync.sync import projections

Window = dict[CameraId, tuple[int, int]]


def replay_window(window: Window, config: JudgeConfig) -> Window:
    """Return the longer replay-clip window around the same drop and service-line crossing."""
    before_ns = round(config.segmentation.seconds_before_drop * NANOSECONDS_PER_SECOND)
    after_ns = round(config.segmentation.seconds_after_service_line * NANOSECONDS_PER_SECOND)
    return {
        camera_id: replay_window_ns(start_ns + before_ns, end_ns - after_ns, config.storage)
        for camera_id, (start_ns, end_ns) in window.items()
    }


@dataclass
class SessionJudge:
    cameras: Mapping[CameraId, CameraConfig]
    offsets_ns: Mapping[CameraId, int]
    court: CourtConfig
    config: JudgeConfig
    detector: BallDetector
    pose_models: Mapping[CameraId, PoseModel] | None
    waist_offset_m: float

    def judge_clip(self, serve_id: str, clip: Sequence[Frame]) -> ServeRecord:
        camera_projections = projections(dict(self.cameras))
        raw_detections = self.detector.detect(list(clip))
        detections = ball_detections_on_shared_clock(
            clip, raw_detections, self.cameras, self.offsets_ns
        )
        skeletons = []
        if self.pose_models:
            keypoints = keypoints_by_camera(clip, self.pose_models, self.cameras, self.offsets_ns)
            skeletons = serve_skeletons(keypoints, camera_projections, self.config)
        frame_times = sorted(shared_time_ns(frame, self.offsets_ns) for frame in clip)
        return run_serve(
            serve_id,
            detections,
            skeletons,
            camera_projections,
            self.court,
            self.config,
            self.waist_offset_m,
            frame_times,
        )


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
    judge = SessionJudge(cameras, offsets_ns, court, config, detector, pose_models, waist_offset_m)
    return judge.judge_clip(serve_id, clip)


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
    judge = SessionJudge(cameras, offsets_ns, court, config, detector, pose_models, waist_offset_m)
    folders = []
    clips = serve_clips(frames_from(session), windows)
    for serve_number, (window, clip) in enumerate(zip(windows, clips, strict=True), 1):
        serve_id = f"{session.name}_serve{serve_number:03d}"
        record = judge.judge_clip(serve_id, clip)
        folder = out / serve_id
        save_serve(record, folder)
        save_replay_clip(session, folder / "replay", replay_window(window, config))
        folders.append(folder)
    return folders


def load_ball_detector() -> BallDetector:
    """Return WASB with our fine-tuned weights, on the fastest device here."""
    from server.detect.wasb import fastest_torch_device, finetuned_detector  # needs torch

    return finetuned_detector(fastest_torch_device())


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
        load_ball_detector(),
        load_pose_models(list(cameras), config, arguments.no_pose),
        arguments.waist_offset_m,
    )
    for folder in folders:
        print(f"{folder.name}: {load_verdict_line(folder)}")
    print(f"{len(folders)} serve(s) judged into {arguments.out}")
