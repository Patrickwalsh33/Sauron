"""Live lens calibration on the umpire screen (architecture §8, issue #11).

The Pis stream as usual. The server decodes their frames and draws a target box on each live
picture. The person holding the ChArUco board works through STEPS. A view is captured by itself
once the board sits inside the box and has stayed still for hold_s. The umpire can also capture
or skip a pose by hand. Calibrate runs lens.py on the captured views and, on a PASS,
writes config/cameras/<camera>.yaml. Nothing goes back to the Pis: only the server reads that file.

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

# Where the board's centre must be, as fractions of the picture: x0, y0, x1, y1.
MIDDLE = (0.33, 0.33, 0.67, 0.67)
TOP_LEFT, TOP, TOP_RIGHT = (0, 0, 0.33, 0.33), (0.33, 0, 0.67, 0.33), (0.67, 0, 1, 0.33)
LEFT, RIGHT = (0, 0.33, 0.33, 0.67), (0.67, 0.33, 1, 0.67)
BOTTOM_LEFT, BOTTOM, BOTTOM_RIGHT = (0, 0.67, 0.33, 1), (0.33, 0.67, 0.67, 1), (0.67, 0.67, 1, 1)
# Share of the picture the board's outline covers: near fills it, far is about 1 m away.
NEAR, FAR = (0.25, 1.0), (0.0, 0.06)

# kind, where, size, what the person is told. Corners and edges are where the distortion is;
# tilts pin down the focal length. ponytail: a tilt is asked for, not measured; the RMS and the
# coverage at the end say whether the views were good enough.
STEPS = [
    ("flat", MIDDLE, None, "Middle, flat, facing the camera"),
    ("corner", TOP_LEFT, None, "Top-left corner, pushed right into it"),
    ("corner", TOP_RIGHT, None, "Top-right corner, pushed right into it"),
    ("corner", BOTTOM_RIGHT, None, "Bottom-right corner, pushed right into it"),
    ("corner", BOTTOM_LEFT, None, "Bottom-left corner, pushed right into it"),
    ("edge", TOP, None, "Top edge, touching it"),
    ("edge", RIGHT, None, "Right edge, touching it"),
    ("edge", BOTTOM, None, "Bottom edge, touching it"),
    ("edge", LEFT, None, "Left edge, touching it"),
    ("tilt", MIDDLE, None, "Middle, turned 45° to the left"),
    ("tilt", MIDDLE, None, "Middle, turned 45° to the right"),
    ("tilt", MIDDLE, None, "Middle, top tipped 45° away from you"),
    ("tilt", MIDDLE, None, "Middle, bottom tipped 45° away from you"),
    ("tilt", TOP_LEFT, None, "Top-left, turned 45° to the right"),
    ("tilt", TOP_RIGHT, None, "Top-right, turned 45° to the left"),
    ("tilt", BOTTOM_RIGHT, None, "Bottom-right, top tipped away"),
    ("tilt", BOTTOM_LEFT, None, "Bottom-left, bottom tipped away"),
    ("near", MIDDLE, NEAR, "Close up, filling most of the picture"),
    ("far", MIDDLE, FAR, "About 1 m away, in the middle"),
    ("far", TOP_RIGHT, FAR, "About 1 m away, top-right"),
]

# BGR
RED, GREEN, WHITE, DARK = (0, 26, 255), (40, 240, 200), (234, 242, 245), (92, 31, 11)


def outline(image_points, image_size):
    """The board's bounding box as fractions of the picture: x0, y0, x1, y1."""
    scale = np.array(image_size * 2, dtype=float)
    return np.concatenate([image_points.min(0), image_points.max(0)]) / scale


def fits(image_points, image_size, where, size):
    """Is the board's centre inside `where`, and (for near and far) its outline the right size?"""
    x0, y0, x1, y1 = outline(image_points, image_size)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    inside = where[0] <= cx <= where[2] and where[1] <= cy <= where[3]
    return inside and (size is None or size[0] <= (x1 - x0) * (y1 - y0) <= size[1])


class LensSession:
    """One camera's guided calibration: which pose is next, the views so far and the result."""

    def __init__(self, side, settings, cameras_dir):
        self.side, self.settings, self.cameras_dir = side, settings, pathlib.Path(cameras_dir)
        self.board = lens.make_board(settings["board"])
        self.detector = cv2.aruco.CharucoDetector(self.board)
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.state = "idle"  # idle -> capturing -> ready (every pose done) -> done (calibrated)
        self.step = 0
        self.views, self.kinds = [], []
        self.image_size = None
        self.found = None  # (sensor s, ids, image points, object points, monotonic s)
        self.board_state = "none"  # none | outside | moving | holding
        self.hold_since, self.hold = None, 0.0
        self.captured_at = -1.0
        self.result, self.message = None, ""

    # ---- frames ----

    def process(self, frame):
        """Detect the board in one frame; capture the pose once it has been held in the box."""
        image_size = (frame.image.shape[1], frame.image.shape[0])
        found = lens.detect(self.detector, self.board, frame.image)  # the slow part: unlocked
        t = frame.header.sensor_timestamp_ns / 1e9
        live = self.settings["live"]
        with self.lock:
            self.image_size = image_size
            previous, self.found = self.found, None
            if found is None or len(found[0]) < self.settings["selection"]["min_corners"]:
                self.board_state, self.hold_since, self.hold = "none", None, 0.0
                return
            ids, object_points, image_points = found
            self.found = (t, ids, image_points, object_points, time.monotonic())
            if self.state != "capturing":
                return
            dt = t - previous[0] if previous else 0
            still = (
                dt > 0
                and np.array_equal(previous[1], ids)
                and np.linalg.norm(previous[2] - image_points, axis=1).mean() / dt
                < live["still_px_per_s"]
            )
            _, where, size, _ = STEPS[self.step]
            if not fits(image_points, image_size, where, size):
                self.board_state, self.hold_since, self.hold = "outside", None, 0.0
            elif not still:
                self.board_state, self.hold_since, self.hold = "moving", None, 0.0
            else:
                self.board_state = "holding"
                self.hold_since = self.hold_since or t
                self.hold = min(1.0, (t - self.hold_since) / live["hold_s"])
                if self.hold >= 1.0:
                    self._capture()

    def _capture(self):
        _, _, image_points, object_points, _ = self.found
        self.views.append((object_points.astype(np.float32), image_points.astype(np.float32)))
        self.kinds.append(STEPS[self.step][0])
        self.captured_at = time.monotonic()
        self.hold_since, self.hold, self.message = None, 0.0, ""
        self._next()

    def _next(self):
        self.step += 1
        if self.step >= len(STEPS):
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
        elif action == "capture":
            with self.lock:
                fresh = self.found and time.monotonic() - self.found[4] < FRESH_S
                if self.state != "capturing":
                    self.message = "Press Start first"
                elif not fresh:
                    self.message = "No board in view to capture"
                else:
                    self._capture()
        elif action == "skip":
            with self.lock:
                if self.state == "capturing":
                    self.hold_since, self.hold, self.message = None, 0.0, ""
                    self._next()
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

    def cells_seen(self, cells=4):
        seen = np.zeros((cells, cells), bool)
        if self.image_size:
            for _, image_points in self.views:
                cell = (image_points / self.image_size * cells).astype(int).clip(0, cells - 1)
                seen[cell[:, 1], cell[:, 0]] = True
        return seen

    def snapshot(self, connected=None):
        """The readings the lens page shows (GET /calibration → lens.<side>)."""
        with self.lock:
            step = STEPS[self.step] if self.state == "capturing" else None
            seen = self.cells_seen()
            need = {k: sum(s[0] == k for s in STEPS) for k in ("tilt", "near", "far")}
            done = {k: self.kinds.count(k) for k in need}
            todo_tilts = [s[3] for s in STEPS[self.step :] if s[0] == "tilt"] if step else []
            return {
                "connected": connected,
                "state": self.state,
                "step": self.step,
                "steps": len(STEPS),
                "instruction": step[3] if step else None,
                "where": step[1] if step else None,
                "board": self.board_state if step else None,
                "hold": round(self.hold, 2),
                "views": len(self.views),
                "views_needed": len(STEPS),
                "views_to_calibrate": MIN_VIEWS,
                "coverage": float(seen.mean()),
                "cells_seen": seen.ravel().tolist(),
                "tilts_done": done["tilt"],
                "tilts_needed": need["tilt"],
                "still_need": f"{len(todo_tilts)} tilted" if todo_tilts else "",
                "distances_done": done["near"] + done["far"],
                "distances_needed": need["near"] + need["far"],
                "rms_px": self.result["rms_px"] if self.result else None,
                "result": self.result,
                "message": self.message,
            }

    def overlay(self, image):
        """The live picture, smaller, with the target box, the board's corners and progress."""
        scale = STREAM_WIDTH / image.shape[1]
        out = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = out.shape[:2]
        with self.lock:
            if self.state not in ("capturing", "ready"):
                return out
            seen = self.cells_seen()
            tint = out.copy()
            for row, col in zip(*np.nonzero(seen), strict=True):
                x0, y0 = col * w // 4, row * h // 4
                cv2.rectangle(tint, (x0, y0), (x0 + w // 4, y0 + h // 4), GREEN, -1)
            out = cv2.addWeighted(tint, 0.18, out, 0.82, 0)
            fresh = self.found and time.monotonic() - self.found[4] < FRESH_S
            if fresh:
                colour = GREEN if self.board_state == "holding" else RED
                for x, y in self.found[2] * scale:
                    cv2.circle(out, (int(x), int(y)), 4, colour, -1, cv2.LINE_AA)
            if self.state == "capturing":
                x0, y0, x1, y1 = STEPS[self.step][1]
                p0, p1 = (int(x0 * w) + 3, int(y0 * h) + 3), (int(x1 * w) - 3, int(y1 * h) - 3)
                holding = self.board_state == "holding"
                cv2.rectangle(out, p0, p1, GREEN if holding else RED, 4, cv2.LINE_AA)
                if self.hold > 0:
                    bar = int(p0[0] + (p1[0] - p0[0]) * self.hold)
                    cv2.rectangle(out, (p0[0], p1[1] - 12), (bar, p1[1]), GREEN, -1)
                caption = f"{self.step + 1}/{len(STEPS)}  {STEPS[self.step][3]}"
            else:
                caption = "Every pose captured: press Calibrate"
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
        self.sessions = {side: LensSession(side, self.settings, cameras_dir) for side in SIDES}
        self.latest = {}  # side -> (Frame, monotonic s it arrived)
        self.recent_ns = {side: collections.deque(maxlen=FPS_WINDOW) for side in SIDES}  # sensor times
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
        """GET /status: each camera's link, measured frame rate and exposure, from its frame headers.
        cameras_apart_ms and serve_area_in_view stay None until clock sync and court poses run live."""
        cameras = {}
        for side in SIDES:
            with self.new_frame:
                times_ns, latest = list(self.recent_ns[side]), self.latest.get(side)
            fps = (len(times_ns) - 1) * 1e9 / (times_ns[-1] - times_ns[0]) if len(times_ns) > 1 else None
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
        """JPEGs of the live picture at up to STREAM_FPS; the lens page asks for the calibration overlay too."""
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
