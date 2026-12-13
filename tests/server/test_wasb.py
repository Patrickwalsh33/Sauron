"""WASB ball network (#65): it imports, runs on camera-sized frames and returns one answer per
frame. Skipped where torch is not installed (CI); uv sync installs it."""

import unittest

import numpy as np

from lib.contracts import CameraId, Frame, FrameHeader

try:
    import torch

    from server.detect.wasb import WasbBallDetector, input_transform
    from server.detect.wasb_network import WasbNetwork
except ModuleNotFoundError:  # torch is an optional extra
    WasbBallDetector = torch = None


class BallEverywhere(torch.nn.Module if torch else object):
    """Stand-in network: a ball in the same place in all 3 heatmaps."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, inputs):
        logits = torch.full((inputs.shape[0], 3, 288, 512), -10.0)
        logits[:, :, 140:148, 250:258] = 10.0
        return logits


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

    def test_live_marks_every_frame_and_judging_centres_each(self):
        detector = WasbBallDetector(BallEverywhere(), min_score=0.5, device="cpu")
        frames = [
            Frame(
                header=FrameHeader(CameraId.SIDE_LEFT, number, number * 21_712_000, 1993, 21712),
                image=np.zeros((972, 1296, 3), np.uint8),
            )
            for number in range(6)
        ]
        found = [detection is not None for detection in detector.detect(frames)]
        self.assertEqual(found, [True] * 6)  # live: all 3 of each run
        detector.is_every_frame = True  # the judge: every frame but the first and last
        found = [detection is not None for detection in detector.detect(frames)]
        self.assertEqual(found, [False, True, True, True, True, False])

    def test_whole_4_by_3_picture_fills_the_input_height_centred(self):
        transform = input_transform(1296, 972)
        corners = np.array([[0, 0, 1], [1296, 972, 1]], dtype=float)
        np.testing.assert_allclose(corners @ transform.T, [[64, 0], [448, 288]], atol=1e-3)

    def test_neural_engine_finds_what_torch_finds(self):
        from server.detect import wasb

        if not (wasb.has_neural_engine() and wasb.FINETUNED_WEIGHTS.exists()):
            self.skipTest("no Neural Engine or no WASB weights here")
        images = [
            np.random.default_rng(n).integers(0, 255, (972, 1296, 3), np.uint8) for n in range(3)
        ]
        transform = input_transform(1296, 972)
        on_cpu = wasb.finetuned_detector("cpu").heatmaps(images, transform)
        on_engine = wasb.finetuned_detector("neural_engine").heatmaps(images, transform)
        self.assertLess(float(np.abs(on_engine - on_cpu).max()), 0.02)
