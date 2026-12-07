"""Checks the labeller reads the right camera's frames from a staggered two-camera session."""

import pathlib
import tempfile
import unittest
from dataclasses import replace

from lib.contracts import CameraId
from server.ingest.ingest import SessionRecorder
from tests.server.test_ingest import STEP_NS, brightness_matches_number, messages
from tools.label_ball import session_frames

# Each Pi counts its own frames and has its own kernel clock, so both start elsewhere.
RIGHT_FRAME_NUMBER_OFFSET = 500
RIGHT_CLOCK_OFFSET_NS = 3_600 * 10**9


def record_two_camera_session(folder: pathlib.Path) -> None:
    """Record 30 frames per camera; the right one is half a frame later, on its own numbering
    and clock."""
    recorder = SessionRecorder(folder)
    left = list(messages(CameraId.SIDE_LEFT))
    right = [
        replace(
            message,
            header=replace(
                message.header,
                frame_number=message.header.frame_number + RIGHT_FRAME_NUMBER_OFFSET,
            ),
        )
        for message in messages(CameraId.SIDE_RIGHT, offset_ns=RIGHT_CLOCK_OFFSET_NS + STEP_NS // 2)
    ]
    for left_message, right_message in zip(left, right, strict=True):
        recorder.write(left_message)
        recorder.write(right_message)
    recorder.close({})


class SessionFramesTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.session = pathlib.Path(self.folder.name)
        record_two_camera_session(self.session)

    def tearDown(self):
        self.folder.cleanup()

    def test_returns_only_the_chosen_cameras_frames_in_range_starting_between_keyframes(self):
        frames = session_frames(self.session, CameraId.SIDE_LEFT, 13, 17)
        self.assertEqual([frame.header.frame_number for frame in frames], [13, 14, 15, 16, 17])
        self.assertTrue(all(frame.header.camera_id == CameraId.SIDE_LEFT for frame in frames))
        self.assertTrue(all(brightness_matches_number(frame) for frame in frames))

    def test_the_other_camera_uses_its_own_frame_numbers(self):
        frames = session_frames(self.session, CameraId.SIDE_RIGHT, 513, 514)
        self.assertEqual([frame.header.frame_number for frame in frames], [513, 514])
        self.assertTrue(all(frame.header.camera_id == CameraId.SIDE_RIGHT for frame in frames))
