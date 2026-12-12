"""Live judging: Ready records one serve, keeps it on disk as training data and disarms itself."""

import json
import pathlib
import tempfile
import threading
import time
import unittest

from lib.config import load_judge_config
from lib.contracts import BallDetection2D, CameraId
from server.ingest.feeds import CameraFeeds
from server.publish.live_judge import SIGHTINGS_FILE, LiveJudge

FRAME_NS = 21_739_130


class MovingBall:
    """Stands in for live WASB: the left camera sees a ball moving 20 px every call."""

    def __init__(self, moving_calls: int):
        self.watched_at = {}
        self.calls, self.moving_calls = 0, moving_calls

    def latest(self, side):
        if side != "left" or self.calls >= self.moving_calls:
            return None
        self.calls += 1
        uv = (100.0 + 20.0 * self.calls, 300.0)
        return BallDetection2D(CameraId.SIDE_LEFT, self.calls * FRAME_NS, uv, 0.95, None)


def live_judge(folder: pathlib.Path, ball, judged: list) -> LiveJudge:
    """A live judge on cameras that send nothing; judge(...) only notes that it was called."""
    config = load_judge_config()
    judge = LiveJudge(CameraFeeds(), lambda: ball, None, config, folder, folder / "serves")
    judge.judge = lambda serve, session: judged.append(session)
    return judge


def wait_until_disarmed(judge: LiveJudge, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while judge.is_armed and time.monotonic() < deadline:
        time.sleep(0.01)


class LiveJudgeTest(unittest.TestCase):
    def test_a_serve_is_judged_saved_and_ready_turns_off(self):
        with tempfile.TemporaryDirectory() as folder:
            judged = []
            judge = live_judge(pathlib.Path(folder), MovingBall(moving_calls=10), judged)
            judge.arm()
            self.assertTrue(judge.is_armed)
            wait_until_disarmed(judge)
            self.assertFalse(judge.is_armed)
            self.assertEqual(len(judged), 1)
            sightings = json.loads((judged[0] / SIGHTINGS_FILE).read_text())
            self.assertEqual(len(sightings), 9)  # the first sighting has nothing to move from
            self.assertEqual(sightings[0]["camera_id"], "side_left")

    def test_cancel_keeps_the_recording_but_judges_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            judged = []
            judge = live_judge(pathlib.Path(folder), MovingBall(moving_calls=0), judged)
            judge.arm()
            threading.Timer(0.1, judge.disarm).start()
            wait_until_disarmed(judge)
            time.sleep(0.05)  # let the watch thread write its files
            self.assertEqual(judged, [])
            self.assertEqual(len(list(pathlib.Path(folder).glob(f"live_*/{SIGHTINGS_FILE}"))), 1)
