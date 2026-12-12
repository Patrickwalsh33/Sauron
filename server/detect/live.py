"""Run a detector on the live camera pictures and draw what it finds, for the live screens.

One thread per camera runs the detector on the newest frames, as often as it keeps up (frames
that arrive meanwhile are skipped), and only while a screen is watching that camera.
"""

import threading
import time
from collections.abc import Callable

from server.ingest.feeds import SIDES, CameraFeeds

WATCHED_S = 2.0  # a camera no screen has asked for in this long is left alone
FRESH_S = 0.5  # a finding older than this is not drawn: it no longer matches the picture


class LiveDetector:
    """The latest finding on each camera, kept up to date while someone watches.

    make_finder(side) builds that camera's finder, frames -> finding or None, on its own thread
    (models such as RTMPose keep per-camera state). draw_finding(picture, finding, scale) draws a
    finding made on the full-size frame onto the smaller screen picture.
    """

    def __init__(
        self, feeds: CameraFeeds, make_finder: Callable, draw_finding: Callable, frames_in=1
    ):
        self.feeds, self.draw_finding, self.frames_in = feeds, draw_finding, frames_in
        self.findings = {}  # side -> (finding, monotonic s it was made)
        self.watched_at = dict.fromkeys(SIDES, 0.0)
        self.lock = threading.Lock()
        for side in SIDES:
            threading.Thread(target=self.run, args=(side, make_finder), daemon=True).start()

    def run(self, side, make_finder):
        """Find on the newest frames of `side`, forever; idle while no screen watches it."""
        find, last = make_finder(side), None
        while True:
            if time.monotonic() - self.watched_at[side] > WATCHED_S:
                time.sleep(0.1)
                continue
            frame = self.feeds.next_frame(side, last, timeout=1.0)
            frames = self.feeds.latest_frames(side, self.frames_in)
            if frame is None or len(frames) < self.frames_in:
                continue
            last = frames[-1]
            finding = find(frames)
            with self.lock:
                self.findings[side] = (finding, time.monotonic())

    def latest(self, side):
        """The camera's latest finding, or None if there is none or it is stale."""
        with self.lock:
            finding, made_at = self.findings.get(side, (None, 0.0))
        return finding if time.monotonic() - made_at < FRESH_S else None

    def overlay(self, side):
        """(image, screen picture) -> the picture with the latest finding; marks `side` watched."""

        def draw(image, picture):
            """`picture`, the screen-sized `image`, with the latest finding on it."""
            self.watched_at[side] = time.monotonic()
            finding = self.latest(side)
            if finding is not None:
                self.draw_finding(picture, finding, picture.shape[1] / image.shape[1])
            return picture

        return draw


class LiveDetectors:
    """The live detectors by name (live.mjpg?<name>), each started the first time it is asked for.

    starters maps a name to start(feeds) -> LiveDetector; starting loads its model, which is slow.
    """

    def __init__(self, feeds: CameraFeeds, starters: dict[str, Callable]):
        self.feeds, self.starters = feeds, starters
        self.started = {}
        self.lock = threading.Lock()

    def start(self, name) -> LiveDetector:
        """The named detector, started the first time it is asked for."""
        with self.lock:
            if name not in self.started:
                self.started[name] = self.starters[name](self.feeds)
            return self.started[name]

    def overlay(self, name, side):
        """The named detector's overlay for one camera, starting the detector if need be."""
        return self.start(name).overlay(side)
