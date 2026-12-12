"""One camera's live lens calibration: board views, covered squares, the result and the overlay."""

import pathlib
import re
import threading
import time

import cv2
import numpy as np

from server.calib import lens
from server.calib.board_tracking import GRID, Sighting, drift_px, squares_touched

MIN_VIEWS = 10  # lens.main fails below this too
FRESH_S = 0.5  # a sighting older than this is not "the board on screen now"
CAPTURED_FLASH_S = 0.6  # how long the green frame shows after a capture
TINT = 0.35  # how strongly a covered square is painted green

# The first line write_camera_yaml puts in config/cameras/<camera>.yaml
SAVED_LINE = re.compile(r"lens from ChArUco calibration (\S+), RMS ([\d.]+) px over (\d+) views")

# BGR
RED, GREEN, WHITE, DARK = (0, 26, 255), (40, 240, 200), (234, 242, 245), (92, 31, 11)


def lens_result(result, coverage, failures, wrote):
    """The calibration result as the lens page shows it."""
    camera_matrix = result["camera_matrix"]
    return {
        "rms_px": round(float(result["rms_px"]), 3),
        "coverage": coverage,
        "views_used": result["views"],
        "views_dropped": result["dropped"],
        "fx": round(float(camera_matrix[0, 0]), 1),
        "fy": round(float(camera_matrix[1, 1]), 1),
        "cx": round(float(camera_matrix[0, 2]), 1),
        "cy": round(float(camera_matrix[1, 2]), 1),
        "distortion": [round(float(value), 4) for value in result["distortion"]],
        "passed": not failures,
        "failures": failures,
        "wrote": wrote,
    }


def saved_lens(camera_file):
    """The lens calibration already in the camera file: date, RMS and views; None without one."""
    if not camera_file.exists():
        return None
    found = SAVED_LINE.search(camera_file.read_text().partition("\n")[0])
    if not found:
        return None
    return {"date": found[1], "rms_px": float(found[2]), "views": int(found[3])}


class LensSession:
    """One camera's lens calibration: the views so far, the squares they cover and the result."""

    def __init__(self, side, settings, cameras_dir):
        self.side, self.settings, self.cameras_dir = side, settings, pathlib.Path(cameras_dir)
        self.board = lens.make_board(settings["board"])
        self.detector = cv2.aruco.CharucoDetector(self.board)
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        """Back to idle with no views and no result."""
        self.state = "idle"  # idle -> capturing -> ready (every square, MIN_VIEWS views) -> done
        self.views = []
        self.image_size = None
        self.sighting = None  # the board in the latest frame, or None
        self.board_state = "none"  # none | covered (nothing new) | moving | holding
        self.hold_start = None  # the sighting where the board was when this hold began
        self.hold = 0.0
        self.captured_at = -1.0
        self.result, self.message = None, ""

    def process(self, frame):
        """Detect the board in one frame; capture it once held still over a clear square."""
        image_size = (frame.image.shape[1], frame.image.shape[0])
        found = lens.detect(self.detector, self.board, frame.image)  # the slow part: unlocked
        with self.lock:
            self.image_size = image_size
            self.sighting = None
            if found is None or len(found[0]) < self.settings["selection"]["min_corners"]:
                self._stop_hold("none")
                return
            ids, object_points, image_points = found
            sensor_s = frame.header.sensor_timestamp_ns / 1e9
            self.sighting = Sighting(sensor_s, ids, image_points, object_points, time.monotonic())
            if self.state == "capturing":
                self._follow_hold(self.sighting)

    def _stop_hold(self, board_state):
        self.board_state, self.hold_start, self.hold = board_state, None, 0.0

    def _follow_hold(self, sighting):
        """Start, continue or restart the hold; capture once the board has been still hold_s."""
        seen = self.cells_seen()
        is_new_square = (squares_touched(sighting.image_points, self.image_size) & ~seen).any()
        if not seen.all() and not is_new_square:
            self._stop_hold("covered")
            return
        drift = self.hold_start and drift_px(self.hold_start, sighting)
        if drift is None or drift > self.settings["live"]["still_px"]:  # a new hold starts here
            self.board_state = "moving" if self.hold_start else "holding"
            self.hold_start, self.hold = sighting, 0.0
            return
        self.board_state = "holding"
        held_s = sighting.sensor_s - self.hold_start.sensor_s
        self.hold = min(1.0, held_s / self.settings["live"]["hold_s"])
        if self.hold >= 1.0:
            self._capture(sighting)

    def _capture(self, sighting):
        self.views.append(
            (sighting.object_points.astype(np.float32), sighting.image_points.astype(np.float32))
        )
        self.captured_at = time.monotonic()
        self.hold_start, self.hold, self.message = None, 0.0, ""
        if len(self.views) >= MIN_VIEWS and self.cells_seen().all():
            self.state = "ready"

    def act(self, action):
        """Carry out one of the umpire's buttons: start, reset or calibrate; the new readings."""
        if action == "calibrate":
            self.calibrate()
        else:
            with self.lock:
                self.reset()
                if action == "start":
                    self.state = "capturing"
        return self.snapshot()

    def calibrate(self):
        """Solve the lens from the views; on a PASS write config/cameras/<camera>.yaml."""
        with self.lock:
            views, size, state = list(self.views), self.image_size, self.state
        if len(views) < MIN_VIEWS:
            self.message = f"Need at least {MIN_VIEWS} views to calibrate, have {len(views)}"
            return
        accept, model = self.settings["accept"], self.settings["model"]
        result = lens.calibrate(views, size, accept["outlier_factor"], model["fix_k3"])
        coverage = lens.coverage(views, size)
        failures = lens.failures(result, coverage, accept)
        camera_id = f"side_{self.side}"
        camera_file = self.cameras_dir / f"{camera_id}.yaml"
        if not failures:  # a failed run never replaces a good lens already on disk
            pose, note = lens.existing_or_planned_pose(camera_file, camera_id)
            lens.write_camera_yaml(camera_file, camera_id, size, result, note, pose)
        wrote = None if failures else str(camera_file)
        with self.lock:
            self.state = "done" if not failures else state
            self.result = lens_result(result, coverage, failures, wrote)
            self.message = "PASS" if not failures else "FAIL: " + "; ".join(failures)

    def cells_seen(self):
        """The GRID x GRID squares that some captured view covers."""
        seen = np.zeros((GRID, GRID), bool)
        for _, image_points in self.views:
            seen |= squares_touched(image_points, self.image_size)
        return seen

    def snapshot(self, connected=None):
        """The readings the lens page shows (GET /calibration → lens.<side>)."""
        with self.lock:
            seen = self.cells_seen()
            return {
                "connected": connected,
                "state": self.state,
                "board": self.board_state if self.state == "capturing" else None,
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
                "saved": saved_lens(self.cameras_dir / f"side_{self.side}.yaml"),
            }

    def overlay(self, image, picture):
        """`picture`, the screen-sized `image`, with the squares covered, corners and progress."""
        scale = picture.shape[1] / image.shape[1]
        with self.lock:
            if self.state not in ("capturing", "ready"):
                return picture
            seen = self.cells_seen()
            picture = draw_squares(picture, seen)
            if self.sighting and time.monotonic() - self.sighting.seen_at < FRESH_S:
                colour = GREEN if self.board_state == "holding" else RED
                for x, y in self.sighting.image_points * scale:
                    cv2.circle(picture, (int(x), int(y)), 4, colour, -1, cv2.LINE_AA)
            caption = self._caption(seen, picture)
        draw_caption(picture, caption)
        return picture

    def _caption(self, seen, picture):
        """What to tell the person holding the board; draws the hold bar and capture flash."""
        height, width = picture.shape[:2]
        if time.monotonic() - self.captured_at < CAPTURED_FLASH_S:
            cv2.rectangle(picture, (0, 0), (width - 1, height - 1), GREEN, 14)
            return "Captured"
        if self.state != "capturing":
            return "Enough views: press Calibrate"
        if self.hold > 0:
            cv2.rectangle(
                picture, (0, height - 56), (int(width * self.hold), height - 44), GREEN, -1
            )
        squares_left = GRID * GRID - int(seen.sum())
        if squares_left:
            return f"Move the board over the {squares_left} clear squares"
        return "All covered: tilt it a few ways"


def draw_squares(picture, seen):
    """The picture with covered squares tinted green and the grid lines drawn over it."""
    height, width = picture.shape[:2]
    square_w, square_h = width // GRID, height // GRID
    tinted = picture.copy()
    for row, column in zip(*np.nonzero(seen), strict=True):
        left, top = column * width // GRID, row * height // GRID
        cv2.rectangle(tinted, (left, top), (left + square_w, top + square_h), GREEN, -1)
    picture = cv2.addWeighted(tinted, TINT, picture, 1 - TINT, 0)
    for i in range(1, GRID):  # the squares to fill, so the person can see what is left
        cv2.line(
            picture, (i * width // GRID, 0), (i * width // GRID, height), WHITE, 1, cv2.LINE_AA
        )
        cv2.line(
            picture, (0, i * height // GRID), (width, i * height // GRID), WHITE, 1, cv2.LINE_AA
        )
    return picture


def draw_caption(picture, caption):
    """A dark bar along the bottom of the picture with the caption on it."""
    height, width = picture.shape[:2]
    cv2.rectangle(picture, (0, height - 44), (width, height), DARK, -1)
    cv2.putText(
        picture, caption, (16, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA
    )
