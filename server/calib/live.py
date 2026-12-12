"""Live lens calibration on the umpire screen (architecture §8, issue #11).

The Pis stream as usual (server/ingest/feeds.py). On the lens page the server draws a GRID x GRID
grid over the live picture. The person holding the ChArUco board moves it until every square has
had the board in it. A view is captured by itself whenever the still board covers a square not yet
covered (or any square, once all are). Once every square is covered and there are MIN_VIEWS
views, the session is ready. Calibrate runs lens.py on the views and, on a PASS, writes
config/cameras/<camera>.yaml. Nothing goes back to the Pis: only the server reads that file.

    python main.py umpire --cameras tcp://<left-pi>:5555 tcp://<right-pi>:5555
    python main.py umpire --cameras data/sessions/<session>/side_left.jsonl   # a recording, looped

then open http://<server>:8000/#lens/left
"""

import threading
import time

from lib.config import CONFIG_DIR
from server.calib import lens
from server.calib.lens_session import LensSession
from server.ingest.feeds import SIDES, CameraFeeds


class Calibration:
    """One LensSession per camera, fed from the live camera pictures."""

    def __init__(self, sources=(), cameras_dir=CONFIG_DIR / "cameras", settings=None):
        self.settings = settings or lens.load_settings()
        self.feeds = CameraFeeds(sources)
        self.sessions = {side: LensSession(side, self.settings, cameras_dir) for side in SIDES}
        for side in SIDES:
            threading.Thread(target=self.detect, args=(side,), daemon=True).start()

    def detect(self, side):
        """Look for the board in the newest frame, as often as detection keeps up (frames that
        arrive meanwhile are skipped). Idle cameras cost nothing."""
        session, last = self.sessions[side], None
        while True:
            if session.state != "capturing":
                time.sleep(0.1)
                continue
            frame = self.feeds.next_frame(side, last, timeout=1.0)
            if frame is not None:
                last = frame
                session.process(frame)

    def snapshot(self):
        """GET /calibration: every camera's lens readings."""
        return {
            "lens": {
                side: session.snapshot(self.feeds.connected(side))
                for side, session in self.sessions.items()
            }
        }

    def act(self, side, action):
        """Press a lens button for one camera; its new readings."""
        self.sessions[side].act(action)
        return self.sessions[side].snapshot(self.feeds.connected(side))

    def jpegs(self, side, with_lens_guide=False):
        """The live picture as JPEGs; the lens page asks for the calibration overlay too."""
        return self.feeds.jpegs(side, self.sessions[side].overlay if with_lens_guide else None)
