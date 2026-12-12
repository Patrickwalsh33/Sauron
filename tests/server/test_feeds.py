"""Live camera pictures: every screen watching a camera shares one small JPEG of it."""

import unittest

import cv2
import numpy as np

from lib.contracts import CameraId, Frame, FrameHeader
from server.ingest.feeds import STREAM_WIDTH, CameraFeeds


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
