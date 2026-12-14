"""Live judging: after Ready, record both cameras, find the serve from the live ball, judge it.

The raw video is only a buffer for judging the serve: its folder is deleted once the serve is
judged (or Ready is cancelled). The verdict and its replay clip stay in data/serves.
"""

import functools
import json
import logging
import pathlib
import shutil
import threading
import time
from collections.abc import Callable
from datetime import datetime

from lib.config import JudgeConfig, load_camera_configs
from lib.contracts import CameraId
from server.detect.live import LiveDetector
from server.ingest.feeds import SIDES, CameraFeeds
from server.ingest.ingest import frames_from, replay
from server.publish.clips import OFFSETS_FILE, preview_mp4
from server.publish.judging_view import judging_view_json
from server.publish.store import save_replay_clip, save_serve
from server.segment.live_serve import LiveServe
from server.session_frames import arrival_offsets_ns, serve_clips

log = logging.getLogger(__name__)

POLL_S = 0.01  # WASB finds a ball every ~85 ms per camera; look more often than that
POSE_EVERY_S = 0.2  # ask for the server's skeleton this often per camera (the model runs ~5/s)
SIGHTINGS_FILE = "moving_ball.json"  # not .jsonl: replay reads every .jsonl as a camera
LIVE_HIT_FILE = "live_hit.json"  # the hit the live trigger saw, shared clock: rejudge uses it


class LiveJudge:
    """Ready arms it for one serve; it disarms itself once that serve is judged and saved.

    start_ball() returns the running live WASB detector; make_judge(offsets_ns) returns a
    SessionJudge with those clock offsets. body(side, image) returns the server's skeleton in
    that camera's latest frame (a Player, from the last model run) or None; it feeds each
    camera's serve state machine while watching, as the hackathon's did.
    """

    def __init__(
        self,
        feeds: CameraFeeds,
        start_ball: Callable[[], LiveDetector],
        make_judge: Callable,
        config: JudgeConfig,
        sessions: pathlib.Path,
        serves: pathlib.Path,
        body: Callable | None = None,
    ):
        self.feeds, self.start_ball, self.make_judge = feeds, start_ball, make_judge
        self.body = body
        self.config, self.sessions, self.serves = config, sessions, serves
        self.is_armed = False
        self.stage = "off"  # off -> watching -> ball moving -> judging -> off, for the screens
        self.serve: LiveServe | None = None
        self.judged = (0, 0)  # frames judged, frames to judge
        self.judging_id: str | None = None  # the serve being judged, once its replay is saved
        self.lock = threading.Lock()

    def progress(self) -> dict:
        """What the umpire screen shows while Ready is on: the stage, and moving-ball sightings."""
        sightings = len(self.serve.moving) if self.serve and self.is_armed else 0
        ball = str(self.serve.ball_state()) if self.serve and self.is_armed else None
        judged, to_judge = self.judged
        return {
            "watching": self.is_armed,
            "stage": self.stage,
            "sightings": sightings,
            "ball": ball,  # the serve state machine: idle, held, dropped, bounced, struck
            "judged": judged,  # frames, while judging
            "to_judge": to_judge,
            "serve_id": self.judging_id,  # its replay plays while it is judged
        }

    def arm(self) -> None:
        """Start watching for the next serve, unless already watching."""
        with self.lock:
            if self.is_armed:
                return
            self.is_armed, self.stage, self.judged = True, "watching", (0, 0)
        threading.Thread(target=self.watch_one_serve, daemon=True).start()

    def disarm(self) -> None:
        """Stop watching; a serve not yet over is not judged, and one being judged is discarded."""
        self.is_armed = False

    def watch_one_serve(self) -> None:
        """Record until the serve is over or Ready is cancelled; then judge what was recorded."""
        folder = self.sessions / f"live_{datetime.now():%Y%m%d_%H%M%S}"
        serve = self.serve = LiveServe(self.config.live_serve, self.config.serve_machine)
        threading.Thread(target=self.make_judge, args=({},), daemon=True).start()  # load models now
        self.feeds.start_recording(folder)
        try:
            is_finished = self.follow_ball(serve)
        finally:
            self.feeds.stop_recording()
        save_sightings(serve, folder)
        try:
            if is_finished:
                self.stage = "judging"
                ball = self.start_ball()
                ball.paused = True  # the live ball overlay waits: the judge gets the GPU
                try:
                    self.judge(serve, folder)
                finally:
                    ball.paused = False
        except DiscardedError:
            log.info("%s: discarded while judging", folder.name)
            shutil.rmtree(self.serves / folder.name, ignore_errors=True)
        except Exception:  # a failed judgement must not leave Ready stuck on
            log.exception("judging failed")
        finally:
            shutil.rmtree(folder, ignore_errors=True)  # only the verdict and replay clip stay
            self.is_armed, self.stage, self.judging_id = False, "off", None

    def follow_ball(self, serve: LiveServe) -> bool:
        """Feed live sightings to `serve`; True once it is over, False if Ready was cancelled."""
        ball = self.start_ball()
        fed_ns = dict.fromkeys(SIDES, -1)  # each camera's newest sighting fed to the serve
        posed_at = dict.fromkeys(SIDES, 0.0)
        while self.is_armed:
            now_s = time.monotonic()
            for side in SIDES:
                if self.body is not None and now_s - posed_at[side] >= POSE_EVERY_S:
                    posed_at[side] = now_s
                    frames = self.feeds.latest_frames(side, 1)
                    if frames:
                        serve.see(CameraId(f"side_{side}"), self.body(side, frames[-1].image))
                ball.watched_at[side] = now_s  # keep WASB running with no screen open
                trail = ball.latest(side)  # the ball trail on screen: every frame's sighting
                for sighting in trail.sightings if trail else ():
                    if sighting.t_ns > fed_ns[side]:
                        serve.add(sighting, now_s)
                        fed_ns[side] = sighting.t_ns
            self.stage = "ball moving" if serve.moving else "watching"
            if serve.is_over(now_s):
                return True
            time.sleep(POLL_S)
        return False

    def judge(self, serve: LiveServe, folder: pathlib.Path) -> None:
        """Judge the serve's window of the recording; save its verdict and replay clip."""
        headers = [message.header for message in replay(folder)]
        camera_ids = sorted({header.camera_id for header in headers})
        offsets_ns = arrival_offsets_ns(headers, camera_ids)
        window = serve.window(offsets_ns)
        serve_id = folder.name
        started_s = time.monotonic()
        log.info("%s: judging (cameras %s)", serve_id, ", ".join(map(str, camera_ids)))
        # The replay clip first: it holds just the window (from the keyframe before), so only
        # that is decoded, not everything recorded since Ready.
        save_replay_clip(folder, self.serves / serve_id / "replay", window)
        self.judging_id = serve_id
        clip = next(serve_clips(frames_from(self.serves / serve_id / "replay"), [window]))
        focus_ns = serve.hit.t_ns + offsets_ns[serve.hit.camera_id]
        self.judged = (0, len(clip))

        def on_progress(done, total):
            self.judged = (done, total)
            if not self.is_armed:
                raise DiscardedError

        record = self.make_judge(offsets_ns).judge_clip(serve_id, clip, focus_ns, on_progress)
        if not self.is_armed:
            raise DiscardedError
        offsets = {str(camera_id): offset for camera_id, offset in offsets_ns.items()}
        (self.serves / serve_id / OFFSETS_FILE).write_text(json.dumps(offsets))  # for the clips
        (self.serves / serve_id / LIVE_HIT_FILE).write_text(json.dumps({"t_ns": focus_ns}))
        save_serve(record, self.serves / serve_id)  # last: the screens show it once it exists
        # The replay now, while the umpire reads the verdict, so Replay opens at once.
        threading.Thread(target=make_replay, args=(self.serves / serve_id,), daemon=True).start()
        took_s = time.monotonic() - started_s
        seen = "hit seen" if focus_ns is not None else "no hit seen"
        found = f"{len(clip)} frames, {seen}, {took_s:.1f} s"
        log.info("%s: %s (%s)", serve_id, record.verdict.result, found)
        for reason in record.verdict.reasons:
            log.info("%s:   %s", serve_id, reason)


class DiscardedError(Exception):
    """The umpire discarded the serve while it was being judged."""


def make_replay(serve_folder: pathlib.Path) -> None:
    """Make a judged serve's replay before anyone asks: each camera's pictures (already made if
    a screen watched the judging) and the judging drawn over them."""
    for side in SIDES:
        try:
            preview_mp4(serve_folder, side)
        except (OSError, KeyError, ValueError):  # a camera with no frames: Replay says so itself
            log.warning("%s: no %s replay pictures", serve_folder.name, side, exc_info=True)
    judging_view_json(serve_folder, load_camera_configs())


def save_sightings(serve: LiveServe, folder: pathlib.Path) -> None:
    """Write the moving-ball sightings next to the video, as a JSON list."""
    sightings = [sighting.as_dict() for sighting in serve.moving]
    (folder / SIGHTINGS_FILE).write_text(json.dumps(sightings, indent=1))


def session_judge_maker(config: JudgeConfig) -> Callable:
    """offsets_ns -> SessionJudge; WASB and RTMPose load at the first serve (slow, large)."""
    from server.run_session import SessionJudge, load_ball_detector, load_pose_models

    @functools.cache
    def models():
        return load_ball_detector(), load_pose_models(list(load_camera_configs()), config, False)

    def make(offsets_ns):
        detector, pose_models = models()
        cameras = (
            load_camera_configs()
        )  # read each serve: the camera position page may rewrite them
        return SessionJudge(cameras, offsets_ns, config, detector, pose_models)

    return make
