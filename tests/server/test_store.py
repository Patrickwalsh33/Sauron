"""Checks stage 8 storage: the serve record round trip and the replay clip cut from a session."""

import pathlib
import tempfile
import unittest

from lib.config import StorageSettings
from lib.contracts import CameraId
from server.ingest.ingest import SessionRecorder, ingest, replay
from server.publish.store import load_serve, replay_window_ns, save_replay_clip, save_serve
from tests.server.test_ingest import STEP_NS, brightness_matches_number, messages
from tests.server.test_pipeline import run

SETTINGS = StorageSettings(replay_seconds_before_drop=3.0, replay_seconds_after_service_line=3.0)
FIRST_FRAME_NS = 10**12


class ServeRecordTest(unittest.TestCase):
    def test_a_saved_serve_loads_back_unchanged(self):
        _, record = run()
        with tempfile.TemporaryDirectory() as folder:
            save_serve(record, pathlib.Path(folder))
            loaded = load_serve(pathlib.Path(folder))
        self.assertEqual(loaded.as_dict(), record.as_dict())


class ReplayWindowTest(unittest.TestCase):
    def test_runs_from_before_the_drop_to_after_the_service_line(self):
        start_ns, end_ns = replay_window_ns(10 * 10**9, 11 * 10**9, SETTINGS)
        self.assertEqual((start_ns, end_ns), (7 * 10**9, 14 * 10**9))


class ReplayClipTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.session = pathlib.Path(self.folder.name) / "session"
        recorder = SessionRecorder(self.session)
        left = messages(CameraId.SIDE_LEFT)
        right = messages(CameraId.SIDE_RIGHT, offset_ns=STEP_NS // 2)
        for left_message, right_message in zip(left, right, strict=True):
            recorder.write(left_message)
            recorder.write(right_message)
        recorder.close({})

    def tearDown(self):
        self.folder.cleanup()

    def test_clip_starts_at_the_keyframe_before_the_window_and_decodes(self):
        window_ns = (FIRST_FRAME_NS + 13 * STEP_NS, FIRST_FRAME_NS + 17 * STEP_NS)
        clip = pathlib.Path(self.folder.name) / "serve" / "replay"
        save_replay_clip(self.session, clip, {camera: window_ns for camera in CameraId})
        clip_left = [m for m in replay(clip) if m.header.camera_id == CameraId.SIDE_LEFT]
        self.assertEqual([m.header.frame_number for m in clip_left], list(range(10, 18)))
        frames = list(ingest(replay(clip)))
        self.assertTrue(all(brightness_matches_number(frame) for frame in frames))
        self.assertEqual({frame.header.camera_id for frame in frames}, set(CameraId))
