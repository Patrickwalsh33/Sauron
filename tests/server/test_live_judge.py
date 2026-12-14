"""Live judging: Ready records one serve, keeps it on disk as training data and disarms itself."""

import pathlib
import tempfile
import threading
import time
import unittest
from unittest import mock

from lib.config import load_judge_config
from lib.contracts import BallDetection2D, CameraId
from server.detect.live_ball import Trail
from server.ingest.feeds import CameraFeeds
from server.publish.live_judge import DiscardedError, LiveJudge, session_judge_maker

FRAME_NS = 21_739_130


class MovingBall:
    """Stands in for live WASB: left sees a ball dropped, then bounced and hit (if asked)."""

    def __init__(self, moving_calls: int, is_hit: bool = True):
        self.watched_at = {}
        self.calls, self.moving_calls = 0, moving_calls
        self.path = [(100.0, 100.0 + 20.0 * call) for call in range(1, moving_calls + 1)]
        if is_hit and moving_calls:
            bottom = self.path[-1][1]
            # bounced up, slowing, for long enough to fit its flight before the hit
            rise = [bottom - 40.0 * step + 2.0 * step * step for step in range(1, 9)]
            self.path += [(100.0, v) for v in rise]
            self.path += [(100.0 + 120.0 * step, rise[-1]) for step in (1, 2, 3, 4, 5)]  # hit

    def latest(self, side):
        if side != "left" or self.calls >= len(self.path):
            return None
        uv = self.path[self.calls]
        self.calls += 1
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
            self.assertEqual(len(serve.moving), 22)  # the first sighting has nothing to move from
            self.assertFalse(session.exists())  # then binned: only the verdict stays

    def test_a_ball_moved_but_never_hit_is_not_judged(self):
        with tempfile.TemporaryDirectory() as folder:
            judged = []
            judge = live_judge(pathlib.Path(folder), MovingBall(10, is_hit=False), judged)
            judge.arm()
            time.sleep(1.5)  # longer than quiet_s: the moving ball is forgotten
            self.assertTrue(judge.is_armed)  # still watching for the serve
            judge.disarm()
            wait_until_disarmed(judge)
            time.sleep(0.05)  # let the watch thread write its files
            self.assertEqual(judged, [])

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

    def test_discard_while_judging_keeps_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            judge = live_judge(pathlib.Path(folder), MovingBall(moving_calls=10), [])

            def judging(serve, session):  # the umpire presses Discard part way through
                (judge.serves / session.name / "replay").mkdir(parents=True)
                judge.disarm()
                raise DiscardedError

            judge.judge = judging
            judge.arm()
            wait_until_disarmed(judge)
            time.sleep(0.05)
            self.assertEqual(list(judge.serves.glob("*")), [])
            self.assertIsNone(judge.progress()["serve_id"])


class CameraPositionsTest(unittest.TestCase):
    def test_each_serve_is_judged_with_the_camera_positions_saved_now(self):
        """The camera position page rewrites config/cameras while the umpire runs."""
        on_disk = {"walk": 1}
        with (
            mock.patch("server.publish.live_judge.load_camera_configs", lambda: dict(on_disk)),
            mock.patch("server.run_session.load_ball_detector"),
            mock.patch("server.run_session.load_pose_models"),
            mock.patch("server.run_session.SessionJudge", side_effect=lambda cameras, *_: cameras),
        ):
            make_judge = session_judge_maker(load_judge_config())
            first_serve = make_judge({})
            on_disk["walk"] = 2  # a body walk between serves
            self.assertEqual([first_serve, make_judge({})], [{"walk": 1}, {"walk": 2}])
