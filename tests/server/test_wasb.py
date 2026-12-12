"""WASB ball network (#65): it imports, runs on camera-sized frames and returns one answer per
frame. Skipped where torch is not installed (CI); install it with pip install -e ".[ball]"."""

import unittest

import numpy as np

from lib.contracts import CameraId, Frame, FrameHeader

try:
    from server.detect.wasb import (
        INPUT_HEIGHT_PX,
        INPUT_WIDTH_PX,
        WasbBallDetector,
        input_transform,
    )
    from server.detect.wasb_network import WasbNetwork
except ModuleNotFoundError:  # torch is an optional extra
    WasbBallDetector = None


@unittest.skipIf(WasbBallDetector is None, "torch not installed")
class WasbDetectorTest(unittest.TestCase):
    def test_one_answer_per_frame_for_each_camera(self):
        detector = WasbBallDetector(WasbNetwork().eval(), min_score=0.5, device="cpu")
        frames = [
            Frame(
                header=FrameHeader(camera, number, number * 21_712_000, 1993, 21712),
                image=np.zeros((972, 1296, 3), np.uint8),
            )
            for camera in (CameraId.SIDE_LEFT, CameraId.SIDE_RIGHT)
            for number in range(4)
        ]
        detections = detector.detect(frames)
        self.assertEqual(len(detections), len(frames))

    def test_whole_4_by_3_picture_fits_in_the_network_input(self):
        transform = input_transform(1296, 972)
        for corner in ((0, 0), (1296, 0), (0, 972), (1296, 972)):
            u, v = transform @ np.array([*corner, 1.0])
            self.assertTrue(
                -0.01 <= u <= INPUT_WIDTH_PX + 0.01 and -0.01 <= v <= INPUT_HEIGHT_PX + 0.01
            )
