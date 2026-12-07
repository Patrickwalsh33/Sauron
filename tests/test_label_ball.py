"""Checks the labeller reads the right camera's frames from a staggered two-camera session."""

import pathlib
import tempfile
import unittest
from dataclasses import replace

from common.contracts import CameraId
from server.ingest.ingest import SessionRecorder
from tests.test_ingest import STEP_NS, brightness_matches_number, messages
from tools.label_ball import frame_range_between, session_frames

# Each Pi counts its own frames, so the right camera's numbers start elsewhere.
RIGHT_FRAME_NUMBER_OFFSET = 500


def record_two_camera_session(folder: pathlib.Path) -> None:
    """Record 30 frames per camera, the right camera half a frame later and numbered from 500."""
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
        for message in messages(CameraId.SIDE_RIGHT, offset_ns=STEP_NS // 2)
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

    def test_the_left_cameras_labelled_time_finds_the_right_cameras_frames(self):
        left_frames = session_frames(self.session, CameraId.SIDE_LEFT, 13, 17)
        start_ns = left_frames[0].header.sensor_timestamp_ns
        end_ns = left_frames[-1].header.sensor_timestamp_ns
        right_range = frame_range_between(self.session, CameraId.SIDE_RIGHT, start_ns, end_ns)
        # Half a frame later, so the right camera's frames 512-517 cover left frames 13-17.
        self.assertEqual(right_range, (512, 517))
