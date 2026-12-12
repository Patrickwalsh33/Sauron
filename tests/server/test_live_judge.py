"""Live judging: Ready records one serve, keeps it on disk as training data and disarms itself."""

import pathlib
import tempfile
import threading
import time
import unittest

from lib.config import load_judge_config
from lib.contracts import BallDetection2D, CameraId
from server.detect.live_ball import Trail
from server.ingest.feeds import CameraFeeds
from server.publish.live_judge import LiveJudge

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
        sighting = BallDetection2D(CameraId.SIDE_LEFT, self.calls * FRAME_NS, uv, 0.95, None)
        return Trail((sighting,), sighting.t_ns)


def live_judge(folder: pathlib.Path, ball, judged: list) -> LiveJudge:
    """A live judge on cameras that send nothing; judge(...) only notes that it was called."""
    config = load_judge_config()
    judge = LiveJudge(CameraFeeds(), lambda: ball, None, config, folder, folder / "serves")
    judge.judge = lambda serve, session: judged.append((serve, session, session.exists()))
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
            serve, session, existed = judged[0]
            self.assertTrue(existed)  # the video is there while the serve is judged
            self.assertEqual(len(serve.moving), 9)  # the first sighting has nothing to move from
            self.assertFalse(session.exists())  # then binned: only the verdict stays

    def test_cancel_judges_nothing_and_keeps_no_video(self):
        with tempfile.TemporaryDirectory() as folder:
            judged = []
            judge = live_judge(pathlib.Path(folder), MovingBall(moving_calls=0), judged)
            judge.arm()
            threading.Timer(0.1, judge.disarm).start()
            wait_until_disarmed(judge)
            time.sleep(0.05)  # let the watch thread write its files
            self.assertEqual(judged, [])
            self.assertEqual(list(pathlib.Path(folder).glob("live_*")), [])
