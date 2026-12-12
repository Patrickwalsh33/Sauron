"""Live lens calibration on the umpire screen (architecture §8, issue #11).

The Pis stream as usual. The server decodes their frames and, on the lens page, draws a
GRID x GRID grid over the live picture. The person holding the ChArUco board moves it until every
square has had the board in it. A view is captured by itself whenever the still board covers a
square not yet covered (or any square, once all are). Once every square is covered and there are
MIN_VIEWS views, the session is ready. Calibrate runs lens.py on the views and, on a PASS, writes
config/cameras/<camera>.yaml. Nothing goes back to the Pis: only the server reads that file.

    python main.py umpire --cameras tcp://<left-pi>:5555 tcp://<right-pi>:5555
    python main.py umpire --cameras data/sessions/<session>/side_left.jsonl   # a recording, looped

then open http://<server>:8000/#lens/left
"""

import collections
import pathlib
import threading
import time

import cv2

from lib.config import CONFIG_DIR
from server.calib import lens
from server.calib.lens_session import MIN_VIEWS as MIN_VIEWS
from server.calib.lens_session import LensSession
from server.calib.lens_session import drift_px as drift_px
from server.calib.lens_session import squares_touched as squares_touched
from server.ingest.ingest import frames_from, ingest, live
from server.ingest.receiver import subscribe

SIDES = ("left", "right")
FPS_WINDOW = 46  # frames behind the measured frame rate: about the last second
STREAM_FPS = 10  # the screen only needs to follow the board, not every frame


class Calibration:
    """The live pictures from every camera source and one LensSession per camera."""

    def __init__(self, sources=(), cameras_dir=CONFIG_DIR / "cameras", settings=None):
        self.settings = settings or lens.load_settings()
        self.streams = [s for s in sources if "://" in s]  # live Pis, for their exposure mode
        self.sessions = {side: LensSession(side, self.settings, cameras_dir) for side in SIDES}
        self.latest = {}  # side -> (Frame, monotonic s it arrived)
        self.recent_ns = {side: collections.deque(maxlen=FPS_WINDOW) for side in SIDES}
        self.new_frame = threading.Condition()
        for source in sources:
            threading.Thread(target=self.receive, args=(source,), daemon=True).start()
        for side in SIDES:
            threading.Thread(target=self.detect, args=(side,), daemon=True).start()

    def receive(self, source: str):
        """Keep the newest decoded frame of each camera. One thread per Pi, so decoding one
        stream never holds up the other."""
        frames = ingest(live(subscribe([source]))) if "://" in source else looped(source)
        for frame in frames:
            side = str(frame.header.camera_id).removeprefix("side_")
            with self.new_frame:
                self.latest[side] = (frame, time.monotonic())
                self.recent_ns[side].append(frame.header.sensor_timestamp_ns)
                self.new_frame.notify_all()

    def next_frame(self, side, last, timeout):
        """The newest frame of `side` that is not `last`, or None after `timeout`."""
        with self.new_frame:
            self.new_frame.wait_for(
                lambda: side in self.latest and self.latest[side][0] is not last, timeout
            )
            frame = self.latest.get(side, (None,))[0]
        return None if frame is last else frame

    def detect(self, side):
        """Look for the board in the newest frame, as often as detection keeps up (frames that
        arrive meanwhile are skipped). Idle cameras cost nothing."""
        session, last = self.sessions[side], None
        while True:
            if session.state != "capturing":
                time.sleep(0.1)
                continue
            frame = self.next_frame(side, last, timeout=1.0)
            if frame is not None:
                last = frame
                session.process(frame)

    def has_picture(self, side):
        with self.new_frame:
            return side in self.latest

    def connected(self, side):
        with self.new_frame:
            return side in self.latest and time.monotonic() - self.latest[side][1] < 2.0

    def status(self):
        """GET /status: each camera's link, measured frame rate and exposure, from frame headers.
        cameras_apart_ms and serve_area_in_view stay None until sync and court poses run live."""
        cameras = {}
        for side in SIDES:
            with self.new_frame:
                times_ns, latest = list(self.recent_ns[side]), self.latest.get(side)
            fps = None
            if len(times_ns) > 1:
                fps = (len(times_ns) - 1) * 1e9 / (times_ns[-1] - times_ns[0])
            cameras[side] = {
                "connected": self.connected(side),
                "fps": round(fps, 1) if fps else None,
                "exposure_ms": round(latest[0].header.exposure_us / 1000, 2) if latest else None,
            }
        return {"cameras": cameras, "cameras_apart_ms": None, "serve_area_in_view": None}

    def snapshot(self):
        sessions = self.sessions.items()
        return {"lens": {side: s.snapshot(self.connected(side)) for side, s in sessions}}

    def act(self, side, action):
        self.sessions[side].act(action)
        return self.sessions[side].snapshot(self.connected(side))

    def jpegs(self, side, with_lens_guide=False, timeout=15.0):
        """JPEGs of the live picture at up to STREAM_FPS, with the lens overlay if asked."""
        last = None
        while True:
            frame = self.next_frame(side, last, timeout)
            if frame is None:
                yield None  # no picture lately: the caller checks the screen is still there
                continue
            last = frame
            image = self.sessions[side].overlay(frame.image) if with_lens_guide else frame.image
            yield cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            time.sleep(1 / STREAM_FPS)


def looped(jsonl):
    """A recording played back at its own frame rate, forever: try the page without a Pi."""
    while True:
        for frame in frames_from(pathlib.Path(jsonl)):
            time.sleep(frame.header.frame_duration_us / 1e6)
            yield frame
