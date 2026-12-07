"""Camera-free checks for node/capture.py: config -> controls, and the --check timing report."""

import unittest

from node.capture import camera_controls, check_failures, frame_stats, load_config

CFG = load_config()
FPS = CFG["sensor"]["fps"]
GAP = CFG["check"]["gap_factor"]
STEP_NS = round(1e9 / FPS)


def timestamps(n, drop=None):
    """n perfect frames at the configured fps, optionally with frame index `drop` missing."""
    sensor = [10**12 + i * STEP_NS for i in range(n) if i != drop]
    encoder = [(s - sensor[0]) // 1000 for s in sensor]
    return sensor, encoder


class ControlsTest(unittest.TestCase):
    def test_all_automatic_settings_are_pinned(self):
        c = camera_controls(CFG)
        self.assertFalse(c["AeEnable"])
        self.assertFalse(c["AwbEnable"])
        self.assertEqual(c["FrameDurationLimits"], (21739, 21739))  # 1/46 s
        self.assertEqual(c["ExposureTime"], CFG["controls"]["exposure_us"])


class FrameStatsTest(unittest.TestCase):
    def test_clean_run_passes(self):
        stats = frame_stats(*timestamps(60 * FPS), FPS, GAP)
        self.assertAlmostEqual(stats["fps"], FPS, places=2)
        self.assertEqual(stats["gaps"], 0)
        self.assertEqual(check_failures(stats, CFG), [])

    def test_dropped_frame_is_caught(self):
        stats = frame_stats(*timestamps(100, drop=50), FPS, GAP)
        self.assertEqual(stats["gaps"], 1)
        self.assertTrue(any("dropped" in f for f in check_failures(stats, CFG)))

    def test_wrong_frame_rate_is_caught(self):
        sensor = [i * round(1e9 / 30) for i in range(300)]
        encoder = [s // 1000 for s in sensor]
        failures = check_failures(frame_stats(sensor, encoder, FPS, GAP), CFG)
        self.assertTrue(any("fps" in f for f in failures))

    def test_pairing_slip_mid_stream_is_caught(self):
        sensor, _ = timestamps(100, drop=50)  # sensor skipped a frame...
        _, encoder = timestamps(99)  # ...but the encoder timestamps did not
        failures = check_failures(frame_stats(sensor, encoder, FPS, GAP), CFG)
        self.assertTrue(any("pairing" in f for f in failures))

    def test_frame_never_encoded_is_caught(self):
        stats = frame_stats(*timestamps(100), FPS, GAP)
        failures = check_failures(stats, CFG, leftover=1)
        self.assertTrue(any("never encoded" in f for f in failures))

    def test_unmatched_frames_fail(self):
        stats = frame_stats(*timestamps(100), FPS, GAP)
        self.assertTrue(check_failures(stats, CFG, unmatched=2))
