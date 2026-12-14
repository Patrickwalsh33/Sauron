"""Serve the umpire screen, verdict events and live camera controls.

/cameras/<side>/live.mjpg is the live picture; ?lens adds the lens guide, ?ball marks the ball
found by server/detect/live_ball.py, ?pose draws the player's skeleton; ?ball&pose draws both.
"""

import argparse
import json
import logging
import mimetypes
import pathlib
import re
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from lib.config import load_camera_configs, load_judge_config
from server.calib import ball_training
from server.calib.ball_labels import FRAMES_TO_LABEL, BallLabelling, checked_frames_to_label
from server.calib.live import Calibration
from server.calib.serve_clips import ServeClips
from server.detect import live_ball
from server.detect.live import LiveDetectors
from server.ingest import control
from server.ingest.feeds import small
from server.publish.clips import clip_mp4, preview_mp4
from server.publish.judging_view import judging_view_json
from server.publish.live_judge import LiveJudge, session_judge_maker
from server.publish.live_pose import pose_overlay, server_body
from server.publish.store import SERVE_FILE
from server.publish.verdicts import Verdicts as Verdicts

log = logging.getLogger(__name__)

ROOT = pathlib.Path(__file__).resolve().parents[2]
UI = ROOT / "ui"  # the umpire screens, served as they are
HEARTBEAT_S = 15  # a comment line now and then, so a closed screen is noticed and dropped


LIVE = re.compile(r"/cameras/(left|right)/live\.mjpg")
CLIP = re.compile(r"/serves/([\w-]+)/clip/(left|right)\.mp4")
PREVIEW = re.compile(r"/serves/([\w-]+)/preview/(left|right)\.mp4")  # while it is judged
JUDGING_VIEW = re.compile(r"/serves/([\w-]+)/judging\.json")  # what the replay draws
LENS = re.compile(r"/calibration/lens/(left|right)")
LENS_ACTIONS = {"start", "calibrate", "reset"}
LIVE_DETECTORS = {"ball": live_ball.start}
BALL_LABELS = re.compile(r"/calibration/ball/(left|right)")
BALL_FRAME = re.compile(r"/calibration/ball/(left|right)/frames/(\d+)\.jpg")
BALL_ACTION = re.compile(r"/calibration/ball/(left|right)/(record|upload|labels)")
SERVE_CLIP_VIDEO = re.compile(r"/serve-clips/([\w-]+)/(left|right)\.mp4")
SERVE_CLIP_LABEL = re.compile(r"/serve-clips/([\w-]+)/label")
# Pose first: it finds the player on the clean picture, before the others draw on it.
OVERLAYS = ("pose", *LIVE_DETECTORS, "lens")


class UmpireHandler(BaseHTTPRequestHandler):
    calibration: Calibration
    verdicts: Verdicts
    detectors: LiveDetectors
    live_judge: LiveJudge
    labelling: BallLabelling
    local_training: ball_training.LocalTraining
    serve_clips: ServeClips

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/events":
            return self.events()
        if path == "/calibration":
            return self.send_json({**self.calibration.snapshot(), "ball": self.labelling.summary()})
        if match := BALL_LABELS.fullmatch(path):
            return self.send_json(self.labelling.snapshot(match[1], self.query("clip")))
        if path == "/calibration/ball/training":
            summary = ball_training.training_summary(self.labelling.training_clips())
            return self.send_json({**summary, "local": self.local_training.snapshot()})
        if path == "/calibration/ball/training.zip":
            return self.training_zip()
        if match := BALL_FRAME.fullmatch(path):
            clip = self.query("clip")
            return self.send_file(self.labelling.frame_path(match[1], clip, int(match[2])))
        if path == "/status":
            return self.send_json(self.calibration.feeds.status())
        if match := LIVE.fullmatch(path):
            return self.live(match[1], self.path.partition("?")[2].split("&"))
        if path == "/cameras/mode":
            return self.send_json({"cameras": control.ask_all(self.calibration.feeds.streams)})
        if path == "/watching":  # armed by Ready: judging the next serve
            return self.send_json(self.live_judge.progress())
        if match := CLIP.fullmatch(path):
            return self.clip(*match.groups())
        if match := PREVIEW.fullmatch(path):
            return self.preview(*match.groups())
        if match := JUDGING_VIEW.fullmatch(path):
            return self.judging_view(match[1])
        if path == "/serve-clips":
            return self.send_json(self.serve_clips.snapshot())
        if match := SERVE_CLIP_VIDEO.fullmatch(path):
            video = self.serve_clips.video(*match.groups())
            return (
                self.send_video(video.read_bytes())
                if video and video.is_file()
                else self.send_error(404)
            )
        return self.ui_file()

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path == "/calibration/ball/training/local":  # the screen warns about the battery first
            self.local_training.start(self.labelling.training_clips())
            return self.send_json(self.local_training.snapshot())
        if path == "/calibration/ball/training/stop":
            self.local_training.stop()
            return self.send_json(self.local_training.snapshot())
        if match := BALL_ACTION.fullmatch(path):  # before the JSON: an upload is a video
            return self.ball_action(*match.groups())
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return self.send_error(400, "send a JSON object")
        if path == "/cameras/mode":  # every Pi: calibrate (auto exposure) or game (pinned)
            if body.get("mode") not in control.MODES:
                return self.send_error(400, f"mode must be one of {list(control.MODES)}")
            return self.send_json(
                {"cameras": control.ask_all(self.calibration.feeds.streams, body["mode"])}
            )
        if path == "/watching":
            if not isinstance(body.get("watching"), bool):
                return self.send_error(400, "watching must be true or false")
            log.info(
                "umpire: %s", "Ready (watching for a serve)" if body["watching"] else "Ready off"
            )
            if body["watching"]:
                self.live_judge.arm()
            else:
                self.live_judge.disarm()
            return self.send_json(self.live_judge.progress())
        if path == "/serve-clips/record":  # {action: start | stop}
            if body.get("action") == "start":
                self.serve_clips.start()
            else:
                self.serve_clips.stop()
            return self.send_json(self.serve_clips.snapshot())
        if match := SERVE_CLIP_LABEL.fullmatch(path):  # {label: LEGAL | FAULT | NOT_A_SERVE, note}
            try:
                return self.send_json(
                    self.serve_clips.label(match[1], body.get("label"), body.get("note", ""))
                )
            except ValueError as error:
                return self.send_error(400, str(error))
        if path == "/calibration/position":  # walk, check the proposed layout, save it
            self.calibration.position.act(body.get("action"), body.get("height_cm"))
            return self.send_json(self.calibration.position.snapshot())
        match = LENS.fullmatch(path)
        if not match:
            return self.send_error(404)
        action = body.get("action")
        if action not in LENS_ACTIONS:
            return self.send_error(400, f"action must be one of {sorted(LENS_ACTIONS)}")
        return self.send_json(self.calibration.act(match[1], action))

    def send_json(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def overlay(self, side, views):
        """The live picture with each overlay asked for, in OVERLAYS order; None for none."""
        layers = [self.layer(side, view) for view in OVERLAYS if view in views]

        def draw(image):
            picture = small(image)  # one resize; every overlay draws on this screen picture
            for layer in layers:
                picture = layer(image, picture)
            return picture

        return draw if layers else None

    def layer(self, side, view):
        """One overlay: the lens guide, a detector's findings or the skeleton."""
        if view == "lens":
            return self.calibration.sessions[side].overlay
        if view == "pose":
            return pose_overlay(side)
        return self.detectors.overlay(view, side)

    def live(self, side, views=()):
        """MJPEG: the browser shows each JPEG part in place of the last, in a plain <img>.
        404 until that camera has sent a picture, so the screen says what it waits for;
        503 when the detector asked for cannot start (its model or weights are missing)."""
        if not self.calibration.feeds.has_picture(side):
            return self.send_error(404)
        try:
            draw = self.overlay(side, views)
        except (OSError, ImportError, RuntimeError) as error:  # a model or its weights missing
            log.error("%s overlay cannot start: %s", side, error)
            return self.send_error(503, str(error))
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            for jpeg in self.calibration.feeds.jpegs(side, draw):
                if jpeg is None:  # no picture for a while: an empty write finds a closed screen
                    self.wfile.write(b"\r\n")
                else:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                    self.wfile.write(jpeg + b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # screen closed or moved to another page

    def clip(self, serve_id, side):
        """A judged serve's camera clip as MP4 (made on first ask, a few seconds); 404 if none."""
        folder = self.verdicts.serves / serve_id
        if not (folder / SERVE_FILE).is_file() or not (folder / "replay").is_dir():
            return self.send_error(404)
        try:
            body = clip_mp4(folder, side).read_bytes()
        except (OSError, KeyError, ValueError) as error:  # no frames, or a camera not set up
            log.warning("%s: no %s clip: %s", serve_id, side, error)
            return self.send_error(404, str(error))
        return self.send_video(body)

    def preview(self, serve_id, side):
        """A serve's camera clip while it is being judged, from its saved replay frames."""
        folder = self.verdicts.serves / serve_id
        if not (folder / "replay").is_dir():
            return self.send_error(404)
        try:
            body = preview_mp4(folder, side).read_bytes()
        except (OSError, KeyError, ValueError) as error:
            log.warning("%s: no %s preview: %s", serve_id, side, error)
            return self.send_error(404, str(error))
        return self.send_video(body)

    def judging_view(self, serve_id):
        """What the replay draws over a judged serve's pictures; 404 if it is not judged."""
        folder = self.verdicts.serves / serve_id
        if not (folder / SERVE_FILE).is_file() or not (folder / "replay").is_dir():
            return self.send_error(404)
        body = judging_view_json(folder, load_camera_configs())
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_video(self, body: bytes):
        """An MP4, with byte ranges so the browser can seek and loop it."""
        start, end = 0, len(body) - 1  # a byte range, so browsers can seek and loop the video
        ranged = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
        if ranged and ranged[1]:
            start, end = int(ranged[1]), min(int(ranged[2] or end), end)
        elif ranged and ranged[2]:  # bytes=-N: the last N bytes
            start = max(len(body) - int(ranged[2]), 0)
        if ranged and not ranged[1] and not ranged[2]:
            ranged = None
        self.send_response(206 if ranged else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        if ranged:
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        try:
            self.wfile.write(body[start : end + 1])
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser had enough and closed it
        return None

    def ball_action(self, side, action):
        """Ball labelling: record 30 s, take an uploaded video, or save the labels."""
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            frames = checked_frames_to_label(self.query("frames") or FRAMES_TO_LABEL)
            if action == "record":
                self.labelling.record(side, frames)
                return self.send_json(self.labelling.snapshot(side))
            if action == "upload":
                return self.send_json(self.labelling.upload(side, body, frames))
            labels = json.loads(body)["labels"]
            return self.send_json(self.labelling.save(side, self.query("clip"), labels))
        except (ValueError, KeyError, TypeError) as error:
            return self.send_error(400, str(error))

    def training_zip(self):
        """The Colab bundle as a download; 404 until a clip is labelled and saved."""
        clips = self.labelling.training_clips()
        if not clips:
            return self.send_error(404, "no labelled clip with a whole video yet")
        body = ball_training.training_zip(clips)
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", f'attachment; filename="{ball_training.ZIP_NAME}"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return None

    def query(self, name):
        """One value from the URL's query string, or None."""
        return urllib.parse.parse_qs(self.path.partition("?")[2]).get(name, [None])[0]

    def ui_file(self):
        name = self.path.split("?", 1)[0].lstrip("/") or "index.html"
        path = (UI / name).resolve()
        if not path.is_relative_to(UI):  # nothing outside ui/ is served
            return self.send_error(404)
        return self.send_file(path)

    def send_file(self, path):
        """Send a file as it is, or 404."""
        if path is None or not path.is_file():
            return self.send_error(404)
        body = path.read_bytes()
        self.send_response(200)
        kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")  # screens pick up a new version on reload
        self.end_headers()
        self.wfile.write(body)
        return None

    def events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with self.verdicts.changed:
            sent = max(0, len(self.verdicts.messages) - 1)  # start from the latest verdict
        try:
            while True:
                with self.verdicts.changed:
                    self.verdicts.changed.wait_for(
                        lambda n=sent: len(self.verdicts.messages) > n, timeout=HEARTBEAT_S
                    )
                    new = self.verdicts.messages[sent:]
                for message in new:
                    self.wfile.write(f"data: {json.dumps(message)}\n\n".encode())
                if not new:
                    self.wfile.write(b": heartbeat\n\n")
                self.wfile.flush()
                sent += len(new)
        except (BrokenPipeError, ConnectionResetError):
            pass  # screen closed or reloaded

    def log_message(self, *args):
        pass  # one line per request would bury the verdicts


def make_handler(verdicts: Verdicts, calibration: Calibration, sessions: pathlib.Path):
    class Handler(UmpireHandler):
        pass

    Handler.verdicts = verdicts
    Handler.calibration = calibration
    Handler.detectors = LiveDetectors(calibration.feeds, LIVE_DETECTORS)
    Handler.labelling = BallLabelling(calibration.feeds)
    Handler.local_training = ball_training.LocalTraining()
    Handler.serve_clips = ServeClips(calibration.feeds)
    config = load_judge_config()
    Handler.live_judge = LiveJudge(
        calibration.feeds,
        lambda: Handler.detectors.start("ball"),
        session_judge_maker(config),
        config,
        sessions,
        verdicts.serves,
        server_body,
    )
    return Handler


def serve(
    serves: pathlib.Path,
    port: int,
    poll_s: float = 0.25,
    calibration: Calibration | None = None,
    sessions: pathlib.Path = pathlib.Path("data/sessions"),
) -> ThreadingHTTPServer:
    """Start the umpire server in background threads; returns it (server_address has the port)."""
    verdicts = Verdicts(serves)
    threading.Thread(target=verdicts.watch, args=(poll_s,), daemon=True).start()
    calibration = calibration or Calibration()
    server = ThreadingHTTPServer(("", port), make_handler(verdicts, calibration, sessions))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    p = argparse.ArgumentParser(description="Stage 8: push each new verdict to the umpire screen")
    p.add_argument("--serves", type=pathlib.Path, default=pathlib.Path("data/serves"))
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--cameras",
        nargs="*",
        default=[],
        metavar="SOURCE",
        help="Pi streams (tcp://<pi>:5555) or recordings (<camera>.jsonl, looped)",
    )
    args = p.parse_args()
    server = serve(args.serves, args.port, calibration=Calibration(args.cameras))
    log.info(
        "umpire screen on http://<this machine>:%d  (Ctrl-C to stop)", server.server_address[1]
    )
    log.info("watching %s/*/%s", args.serves, SERVE_FILE)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
