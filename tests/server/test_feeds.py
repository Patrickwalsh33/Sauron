"""Live camera pictures: every screen watching a camera shares one small JPEG of it."""

import pathlib
import tempfile
import unittest

import cv2
import numpy as np

from lib.contracts import CameraId, Frame, FrameHeader, FrameMessage
from server.ingest.feeds import STREAM_WIDTH, CameraFeeds
from server.ingest.recording import replay


class SharedPictureTest(unittest.TestCase):
    def test_every_screen_gets_the_same_small_jpeg(self):
        feeds = CameraFeeds()
        header = FrameHeader(
            CameraId.SIDE_LEFT, 1, 10**12, exposure_us=1993, frame_duration_us=21712
        )
        feeds.put(Frame(header=header, image=np.full((972, 1296, 3), 128, np.uint8)))
        first_screen, second_screen = feeds.jpegs("left"), feeds.jpegs("left")
        jpeg = next(first_screen)
        self.assertIs(next(second_screen), jpeg)  # made once, not once per screen
        picture = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(picture.shape[1], STREAM_WIDTH)


class RecordingTest(unittest.TestCase):
    def test_messages_go_to_the_session_only_while_recording(self):
        feeds = CameraFeeds()
        messages = [message_numbered(number) for number in range(4)]
        feeds.record(messages[0])  # before recording starts
        with tempfile.TemporaryDirectory() as folder:
            feeds.start_recording(pathlib.Path(folder))
            feeds.record(messages[1]), feeds.record(messages[2])
            feeds.stop_recording()
            feeds.record(messages[3])  # after it stops
            recorded = [message.header.frame_number for message in replay(pathlib.Path(folder))]
        self.assertEqual(recorded, [1, 2])


def message_numbered(frame_number: int) -> FrameMessage:
    """Return a left-camera message with a few bytes of payload."""
    header = FrameHeader(
        CameraId.SIDE_LEFT,
        frame_number,
        10**12 + frame_number,
        exposure_us=1993,
        frame_duration_us=21712,
    )
    return FrameMessage(header=header, payload=b"\x00\x00\x00\x01")
