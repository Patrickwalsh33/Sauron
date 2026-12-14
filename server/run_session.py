"""Offline runner (#25): one command turns a recorded session into per-serve verdict folders.

    python main.py run data/sessions/<session> [--no-pose]

Stage 3 finds the serves; then, per serve: decode its frames, stage 4 ball detection and pose,
stage 5 skeleton, stages 5-7 (server.pipeline), and stage 8 saves serve.json and a replay clip.
"""

import argparse
import logging
import pathlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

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
from server.pipeline import run_serve, strike_time_ns
from server.publish.store import (
    NANOSECONDS_PER_SECOND,
    ServeRecord,
    load_serve,
    replay_window_ns,
    save_replay_clip,
    save_serve,
)
from server.segment.segment import find_serves
from server.segment.serve_machine import Player
from server.session_frames import (
    arrival_offsets_ns,
    ball_detections_on_shared_clock,
    keypoints_by_camera,
    serve_clips,
    serve_skeletons,
    shared_time_ns,
)
from server.session_frames import undistorted_keypoints as undistorted_keypoints
from server.sync.sync import load_line_time_ns, projections

log = logging.getLogger(__name__)

Window = dict[CameraId, tuple[int, int]]
# The skeleton is found only this close to the hit (seen live, or else found in the ball track):
# only the body at contact counts, and the skeleton model is the slowest stage. The ball model
# still sees every frame: the path splits at 2 missed frames in a row (track_split), so skipping
# frames would break every flight into scraps.
POSE_S = 0.5
# The state machine's running skeleton: every Nth frame of each camera over the whole clip,
# ~5 a second at 46 fps like the live one (held near a wrist, the floor from the ankles).
MACHINE_POSE_EVERY_N = 9
PROGRESS_FRAMES = 24  # judging reports progress this often


def replay_window(window: Window, config: JudgeConfig) -> Window:
    """Return the longer replay-clip window around the same drop and service-line crossing."""
    before_ns = round(config.segmentation.seconds_before_drop * NANOSECONDS_PER_SECOND)
    after_ns = round(config.segmentation.seconds_after_service_line * NANOSECONDS_PER_SECOND)
    return {
        camera_id: replay_window_ns(start_ns + before_ns, end_ns - after_ns, config.storage)
        for camera_id, (start_ns, end_ns) in window.items()
    }


def every_nth(clip: Sequence[Frame], n: int) -> list[Frame]:
    """Every nth frame of each camera, in clip order."""
    counts: dict = {}
    picked = []
    for frame in clip:
        camera_id = frame.header.camera_id
        if counts.get(camera_id, 0) % n == 0:
            picked.append(frame)
        counts[camera_id] = counts.get(camera_id, 0) + 1
    return picked


def log_sightings(serve_id: str, clip, detections, pose_frames: int) -> None:
    """Log how many frames each camera sent and in how many the ball was found."""
    for camera_id in sorted({frame.header.camera_id for frame in clip}):
        frames = sum(frame.header.camera_id == camera_id for frame in clip)
        found = sum(detection.camera_id == camera_id for detection in detections)
        log.info("%s: %s ball found in %d of %d frames", serve_id, camera_id, found, frames)
    log.info("%s: %d frames near the hit for the skeleton", serve_id, pose_frames)


@dataclass
class SessionJudge:
    cameras: Mapping[CameraId, CameraConfig]
    offsets_ns: Mapping[CameraId, int]
    config: JudgeConfig
    detector: BallDetector
    pose_models: Mapping[CameraId, PoseModel] | None
    line_time_ns: float = field(default_factory=load_line_time_ns)

    def judge_clip(
        self,
        serve_id: str,
        clip: Sequence[Frame],
        focus_ns: int | None = None,
        on_progress: Callable[[int, int], None] = lambda done, total: None,
    ) -> ServeRecord:
        """Judge one serve's frames; the skeleton is found only within POSE_S of the hit.

        focus_ns (shared clock) is the hit seen live; without it the hit is found in the ball
        track, and with no hit there is no skeleton to find. on_progress(frames done, frames to
        do) follows the ball model, then the skeleton.
        """
        camera_projections = projections(dict(self.cameras))
        total = len(clip)
        # Each camera in PROGRESS_FRAMES pieces, so progress shows. Each piece takes a frame either
        # side with it: WASB marks a frame from its neighbours, so a piece's ends would go unseen.
        raw_detections: list = [None] * len(clip)
        done = 0
        for camera_id in sorted({frame.header.camera_id for frame in clip}):
            indices = [i for i, frame in enumerate(clip) if frame.header.camera_id == camera_id]
            for start in range(0, len(indices), PROGRESS_FRAMES):
                piece = indices[max(start - 1, 0) : start + PROGRESS_FRAMES + 1]
                for index, found in zip(
                    piece, self.detector.detect([clip[i] for i in piece]), strict=True
                ):
                    if found is not None:
                        raw_detections[index] = found
                done += min(PROGRESS_FRAMES, len(indices) - start)
                on_progress(done, total)
        detections = ball_detections_on_shared_clock(
            clip, raw_detections, self.cameras, self.offsets_ns, self.line_time_ns
        )
        seen_hit_ns = focus_ns
        # The skeleton is wanted at the contact, so centre on the hit found in the pictures. The
        # live trigger's hit can be a second early (2026-12-14), which left no body at the contact.
        found_ns = strike_time_ns(detections, self.config)
        focus_ns = found_ns if found_ns is not None else seen_hit_ns
        near_hit = self.frames_near(clip, focus_ns)
        taken = {id(frame) for frame in near_hit}
        sparse = [f for f in every_nth(clip, MACHINE_POSE_EVERY_N) if id(f) not in taken]
        pose_frames = sorted(near_hit + sparse, key=lambda f: shared_time_ns(f, self.offsets_ns))
        log_sightings(serve_id, clip, detections, len(pose_frames))
        total = len(clip) + (len(pose_frames) if self.pose_models else 0)
        skeletons, players = [], {}
        if self.pose_models:
            keypoints = {camera_id: [] for camera_id in self.pose_models}
            for start in range(0, len(pose_frames), PROGRESS_FRAMES):
                piece = pose_frames[start : start + PROGRESS_FRAMES]
                found = keypoints_by_camera(piece, self.pose_models, self.cameras, self.offsets_ns)
                for camera_id, each in found.items():
                    keypoints[camera_id] += each
                on_progress(len(clip) + min(start + PROGRESS_FRAMES, len(pose_frames)), total)
            # 3D only from the dense frames round the hit: the sparse ones would break smoothing.
            near_ns = {shared_time_ns(f, self.offsets_ns) for f in near_hit}
            dense = {cam: [k for k in each if k.t_ns in near_ns] for cam, each in keypoints.items()}
            skeletons = serve_skeletons(dense, camera_projections, self.config)
            min_confidence = self.config.skeleton.min_joint_confidence
            players = {
                camera_id: [(k.t_ns, Player.from_joints(k.points, min_confidence)) for k in each]
                for camera_id, each in keypoints.items()
            }
        log.info("%s: %d skeleton frames triangulated", serve_id, len(skeletons))
        return run_serve(
            serve_id,
            detections,
            skeletons,
            camera_projections,
            self.config,
            seen_hit_ns,
            players,
        )

    def frames_near(self, clip: Sequence[Frame], focus_ns: int | None) -> list[Frame]:
        """The clip's frames within POSE_S of focus_ns on the shared clock; none without one."""
        if focus_ns is None:
            return []
        pose_ns = POSE_S * NANOSECONDS_PER_SECOND
        return [
            frame
            for frame in clip
            if abs(shared_time_ns(frame, self.offsets_ns) - focus_ns) <= pose_ns
        ]


def run_session(
    session: pathlib.Path,
    out: pathlib.Path,
    cameras: Mapping[CameraId, CameraConfig],
    court: CourtConfig,
    config: JudgeConfig,
    detector: BallDetector,
    pose_models: Mapping[CameraId, PoseModel] | None,
) -> list[pathlib.Path]:
    """Judge every serve in the session; return the serve folders written under out."""
    headers = (message.header for message in replay(session))
    offsets_ns = arrival_offsets_ns(headers, list(cameras))
    windows = find_serves(
        frames_from(session), cameras, court, config.ball_detection, config.segmentation, offsets_ns
    )
    judge = SessionJudge(cameras, offsets_ns, config, detector, pose_models)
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
    """Return WASB with our fine-tuned weights, on the fastest device here, marking every frame.

    The Neural Engine when there is one: a 339-frame serve took 9 s there against 21 s on the
    GPU, same sightings (2026-12-14); on the GPU it also fought the browser, 69 s in the server.
    """
    from server.detect.wasb import (  # needs torch
        fastest_torch_device,
        finetuned_detector,
        has_neural_engine,
    )

    device = "neural_engine" if has_neural_engine() else fastest_torch_device()
    return finetuned_detector(device, is_every_frame=True)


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
    )
    for folder in folders:
        print(f"{folder.name}: {load_verdict_line(folder)}")
    print(f"{len(folders)} serve(s) judged into {arguments.out}")
