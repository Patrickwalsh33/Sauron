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
import numpy as np

from lib.config import CONFIG_DIR
from server.calib import lens
from server.ingest.ingest import frames_from, ingest, live
from server.ingest.receiver import subscribe

SIDES = ("left", "right")
MIN_VIEWS = 10  # lens.main fails below this too
FRESH_S = 0.5  # a detection older than this is not "the board on screen now"
FPS_WINDOW = 46  # frames behind the measured frame rate: about the last second
STREAM_FPS = 10  # the screen only needs to follow the board, not every frame
STREAM_WIDTH = 960

GRID = 4  # the picture is split GRID x GRID squares; the board has to visit every one

# BGR
RED, GREEN, WHITE, DARK = (0, 26, 255), (40, 240, 200), (234, 242, 245), (92, 31, 11)


def squares_touched(image_points, image_size):
    """The GRID x GRID squares of the picture that the board's corners fall in."""
    touched = np.zeros((GRID, GRID), bool)
    cell = (image_points / image_size * GRID).astype(int).clip(0, GRID - 1)
    touched[cell[:, 1], cell[:, 0]] = True
    return touched


def drift_px(before, after):
    """Mean distance in pixels the corners seen in both (ids, image points) moved; None if too few
    in common. Measured against where the hold began, so per-frame corner noise does not add up."""
    before_ids, after_ids = before[0].ravel(), after[0].ravel()
    _, in_before, in_after = np.intersect1d(before_ids, after_ids, return_indices=True)
    if len(in_before) < 4:
        return None
    return float(np.linalg.norm(before[1][in_before] - after[1][in_after], axis=1).mean())


class LensSession:
    """One camera's lens calibration: the views so far, the squares they cover and the result."""

    def __init__(self, side, settings, cameras_dir):
        self.side, self.settings, self.cameras_dir = side, settings, pathlib.Path(cameras_dir)
        self.board = lens.make_board(settings["board"])
        self.detector = cv2.aruco.CharucoDetector(self.board)
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.state = "idle"  # idle -> capturing -> ready (every square, MIN_VIEWS views) -> done
        self.views = []
        self.image_size = None
        self.found = None  # (sensor s, ids, image points, object points, monotonic s)
        self.board_state = "none"  # none | covered (nothing new) | moving | holding
        self.anchor = None  # (sensor s, ids, image points) where the board was when this hold began
        self.hold = 0.0
        self.captured_at = -1.0
        self.result, self.message = None, ""

    # ---- frames ----

    def process(self, frame):
        """Detect the board in one frame; capture it once held still over a clear square."""
        image_size = (frame.image.shape[1], frame.image.shape[0])
        found = lens.detect(self.detector, self.board, frame.image)  # the slow part: unlocked
        t = frame.header.sensor_timestamp_ns / 1e9
        live = self.settings["live"]
        with self.lock:
            self.image_size = image_size
            self.found = None
            if found is None or len(found[0]) < self.settings["selection"]["min_corners"]:
                self.board_state, self.anchor, self.hold = "none", None, 0.0
                return
            ids, object_points, image_points = found
            self.found = (t, ids, image_points, object_points, time.monotonic())
            if self.state != "capturing":
                return
            seen = self.cells_seen()
            if not seen.all() and not (squares_touched(image_points, image_size) & ~seen).any():
                self.board_state, self.anchor, self.hold = "covered", None, 0.0
                return
            drift = self.anchor and drift_px(self.anchor[1:], (ids, image_points))
            if drift is None or drift > live["still_px"]:  # a new hold starts here
                self.board_state = "moving" if self.anchor else "holding"
                self.anchor, self.hold = (t, ids, image_points), 0.0
                return
            self.board_state = "holding"
            self.hold = min(1.0, (t - self.anchor[0]) / live["hold_s"])
            if self.hold >= 1.0:
                self._capture()

    def _capture(self):
        _, _, image_points, object_points, _ = self.found
        self.views.append((object_points.astype(np.float32), image_points.astype(np.float32)))
        self.captured_at = time.monotonic()
        self.anchor, self.hold, self.message = None, 0.0, ""
        if len(self.views) >= MIN_VIEWS and self.cells_seen().all():
            self.state = "ready"

    # ---- the umpire's buttons ----

    def act(self, action):
        if action == "reset":
            with self.lock:
                self.reset()
        elif action == "start":
            with self.lock:
                self.reset()
                self.state = "capturing"
        elif action == "calibrate":
            self.calibrate()
        return self.snapshot()

    def calibrate(self):
        with self.lock:
            views, size, state = list(self.views), self.image_size, self.state
        if len(views) < MIN_VIEWS:
            self.message = f"Need at least {MIN_VIEWS} views to calibrate, have {len(views)}"
            return
        s = self.settings
        result = lens.calibrate(views, size, s["accept"]["outlier_factor"], s["model"]["fix_k3"])
        cover = lens.coverage(views, size)
        failures = lens.failures(result, cover, s["accept"])
        camera_id = f"side_{self.side}"
        out = self.cameras_dir / f"{camera_id}.yaml"
        if not failures:  # a failed run never replaces a good lens already on disk
            pose, note = lens.existing_or_planned_pose(out, camera_id)
            lens.write_camera_yaml(out, camera_id, size, result, note, pose)
        k = result["camera_matrix"]
        with self.lock:
            self.state = "done" if not failures else state
            self.result = {
                "rms_px": round(float(result["rms_px"]), 3),
                "coverage": cover,
                "views_used": result["views"],
                "views_dropped": result["dropped"],
                "fx": round(float(k[0, 0]), 1),
                "fy": round(float(k[1, 1]), 1),
                "cx": round(float(k[0, 2]), 1),
                "cy": round(float(k[1, 2]), 1),
                "distortion": [round(float(x), 4) for x in result["distortion"]],
                "passed": not failures,
                "failures": failures,
                "wrote": None if failures else str(out),
            }
            self.message = "PASS" if not failures else "FAIL: " + "; ".join(failures)

    # ---- what the screen shows ----

    def cells_seen(self):
        seen = np.zeros((GRID, GRID), bool)
        for _, image_points in self.views:
            seen |= squares_touched(image_points, self.image_size)
        return seen

    def snapshot(self, connected=None):
        """The readings the lens page shows (GET /calibration → lens.<side>)."""
        with self.lock:
            capturing = self.state == "capturing"
            seen = self.cells_seen()
            return {
                "connected": connected,
                "state": self.state,
                "board": self.board_state if capturing else None,
                "hold": round(self.hold, 2),
                "views": len(self.views),
                "views_to_calibrate": MIN_VIEWS,
                "coverage": float(seen.mean()),
                "cells_seen": seen.ravel().tolist(),
                "squares_seen": int(seen.sum()),
                "squares": GRID * GRID,
                "rms_px": self.result["rms_px"] if self.result else None,
                "result": self.result,
                "message": self.message,
            }

    def overlay(self, image):
        """The live picture, smaller, with the squares covered, the board's corners and progress."""
        scale = STREAM_WIDTH / image.shape[1]
        out = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = out.shape[:2]
        with self.lock:
            if self.state not in ("capturing", "ready"):
                return out
            seen = self.cells_seen()
            tint = out.copy()
            for row, col in zip(*np.nonzero(seen), strict=True):
                x0, y0 = col * w // GRID, row * h // GRID
                cv2.rectangle(tint, (x0, y0), (x0 + w // GRID, y0 + h // GRID), GREEN, -1)
            out = cv2.addWeighted(tint, 0.35, out, 0.65, 0)
            for i in range(1, GRID):  # the squares to fill, so the person can see what is left
                cv2.line(out, (i * w // GRID, 0), (i * w // GRID, h), WHITE, 1, cv2.LINE_AA)
                cv2.line(out, (0, i * h // GRID), (w, i * h // GRID), WHITE, 1, cv2.LINE_AA)
            fresh = self.found and time.monotonic() - self.found[4] < FRESH_S
            if fresh:
                colour = GREEN if self.board_state == "holding" else RED
                for x, y in self.found[2] * scale:
                    cv2.circle(out, (int(x), int(y)), 4, colour, -1, cv2.LINE_AA)
            if self.state == "capturing":
                if self.hold > 0:
                    cv2.rectangle(out, (0, h - 56), (int(w * self.hold), h - 44), GREEN, -1)
                left = GRID * GRID - int(seen.sum())
                caption = (
                    f"Move the board over the {left} clear squares"
                    if left
                    else "All covered: tilt it a few ways"
                )
            else:
                caption = "Enough views: press Calibrate"
            if time.monotonic() - self.captured_at < 0.6:
                cv2.rectangle(out, (0, 0), (w - 1, h - 1), GREEN, 14)
                caption = "Captured"
        cv2.rectangle(out, (0, h - 44), (w, h), DARK, -1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(out, caption, (16, h - 14), font, 0.8, WHITE, 2, cv2.LINE_AA)
        return out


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
