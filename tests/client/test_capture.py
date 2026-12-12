"""Camera-free checks for client/capture.py: config -> controls, and the --check timing report."""

import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from client.capture import (
    FrameRecorder,
    ModeControl,
    camera_controls,
    check_failures,
    frame_stats,
    load_config,
    mode_controls,
    supported,
)

CFG = load_config(camera_id="side_left")
GAP = CFG["check"]["gap_factor"]
OV5647_US = 21712  # what the sensor actually runs at when asked for 46 fps (measured on the Pi)


def run(n, step_us=OV5647_US, drop=None):
    """n steady frames at step_us, optionally with frame index `drop` missing.

    Returns (sensor_ts_ns, encoder_ts_us, durations_us) as FrameRecorder collects them.
    """
    sensor = [10**12 + i * step_us * 1000 for i in range(n) if i != drop]
    encoder = [(s - sensor[0]) // 1000 for s in sensor]
    return sensor, encoder, [step_us] * len(sensor)


class ControlsTest(unittest.TestCase):
    def test_all_automatic_settings_are_pinned(self):
        c = camera_controls(CFG)
        self.assertFalse(c["AeEnable"])
        self.assertFalse(c["AwbEnable"])
        self.assertEqual(c["FrameDurationLimits"], (21739, 21739))  # 1/46 s
        self.assertEqual(c["ExposureTime"], CFG["controls"]["exposure_us"])

    def test_each_camera_gets_its_own_colour_gains(self):
        left = camera_controls(load_config(camera_id="side_left"))
        right = camera_controls(load_config(camera_id="side_right"))
        self.assertEqual(left["ColourGains"], (1.318, 1.753))
        self.assertEqual(right["ColourGains"], (1.247, 1.770))
        self.assertEqual(left["ExposureTime"], right["ExposureTime"])  # shared settings stay shared


class FakeCamera:
    def __init__(self):
        self.applied = []

    def set_controls(self, controls):
        self.applied.append(controls)


class ModeTest(unittest.TestCase):
    def test_game_is_the_pinned_controls(self):
        self.assertEqual(mode_controls(CFG, "game"), camera_controls(CFG))

    def test_calibrate_is_auto_exposure_at_the_same_frame_rate_without_flicker(self):
        c = mode_controls(CFG, "calibrate")
        self.assertTrue(c["AeEnable"])
        self.assertTrue(c["AwbEnable"])
        self.assertEqual(c["AeFlickerPeriod"], 10000)  # 100 Hz flicker of 50 Hz mains lights
        self.assertEqual(c["FrameDurationLimits"], camera_controls(CFG)["FrameDurationLimits"])
        self.assertNotIn("ExposureTime", c)  # left to the auto exposure

    def test_controls_the_camera_lacks_are_dropped(self):
        available = {"AeEnable": 0, "AwbEnable": 0, "FrameDurationLimits": 0}
        self.assertEqual(set(supported(mode_controls(CFG, "calibrate"), available)), set(available))

    def test_switching_applies_controls_and_a_bad_mode_changes_nothing(self):
        camera = FakeCamera()
        everything = {
            name: 0
            for name in [
                *mode_controls(CFG, "calibrate"),
                "ExposureTime",
                "AnalogueGain",
                "ColourGains",
            ]
        }
        modes = ModeControl(camera, CFG, "side_left", "game", everything)
        self.assertEqual(modes.handle({}), {"camera_id": "side_left", "mode": "game"})
        self.assertEqual(modes.handle({"mode": "calibrate"})["mode"], "calibrate")
        self.assertTrue(camera.applied[-1]["AeEnable"])
        reply = modes.handle({"mode": "sunny"})
        self.assertIn("error", reply)
        self.assertEqual(reply["mode"], "calibrate")
        self.assertEqual(len(camera.applied), 1)
        modes.handle({"mode": "game"})
        self.assertFalse(camera.applied[-1]["AeEnable"])


class FrameStatsTest(unittest.TestCase):
    def test_real_ov5647_run_passes(self):
        """The 2026-12-07 Pi run: 46.057 fps, steady, no drops. Must pass."""
        stats = frame_stats(*run(2756), GAP)
        self.assertAlmostEqual(stats["fps"], 46.057, places=2)
        self.assertEqual(check_failures(stats, CFG), [])

    def test_dropped_frame_is_caught(self):
        stats = frame_stats(*run(100, drop=50), GAP)
        self.assertEqual(stats["gaps"], 1)
        self.assertTrue(any("dropped" in f for f in check_failures(stats, CFG)))

    def test_wrong_sensor_mode_is_caught(self):
        failures = check_failures(frame_stats(*run(300, step_us=33333), GAP), CFG)
        self.assertTrue(any("wrong sensor mode" in f for f in failures))

    def test_frames_slower_than_sensor_reports_is_caught(self):
        sensor, encoder, _ = run(300, step_us=22000)  # frames arrive late...
        durations = [OV5647_US] * len(sensor)  # ...but the sensor claims 46.057 fps
        failures = check_failures(frame_stats(sensor, encoder, durations, GAP), CFG)
        self.assertTrue(any("sensor reports" in f for f in failures))

    def test_pairing_slip_mid_stream_is_caught(self):
        sensor, _, durations = run(100, drop=50)  # sensor skipped a frame...
        _, encoder, _ = run(99)  # ...but the encoder timestamps did not
        failures = check_failures(frame_stats(sensor, encoder, durations, GAP), CFG)
        self.assertTrue(any("pairing" in f for f in failures))

    def test_frames_never_encoded_beyond_stop_tail_are_caught(self):
        stats = frame_stats(*run(100), GAP)
        self.assertEqual(check_failures(stats, CFG, leftover=1), [])  # tail frame at stop: ok
        failures = check_failures(stats, CFG, leftover=2)
        self.assertTrue(any("never encoded" in f for f in failures))

    def test_unmatched_frames_fail(self):
        stats = frame_stats(*run(100), GAP)
        self.assertTrue(check_failures(stats, CFG, unmatched=2))


class FakeRequest:
    def __init__(self, ts):
        self.ts = ts

    def get_metadata(self):
        return {"SensorTimestamp": self.ts, "ExposureTime": 1993, "FrameDuration": OV5647_US}


class StallingFile:
    """Stands in for an SD card that pauses on the first write."""

    def __init__(self, stall_s):
        self.stall_s, self.chunks = stall_s, []

    def write(self, data):
        if not self.chunks:
            time.sleep(self.stall_s)
        self.chunks.append(data)

    def close(self):
        pass


class FrameRecorderTest(unittest.TestCase):
    def test_disk_stall_does_not_block_encoder_and_loses_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            rec = FrameRecorder(pathlib.Path(d) / "cam", "side_left")
            rec.h264.close()
            rec.h264 = StallingFile(stall_s=0.5)
            start = time.monotonic()
            for i in range(50):
                rec.on_request(FakeRequest(10**12 + i * OV5647_US * 1000))
                rec.outputframe(bytes([i]) * 10, keyframe=i == 0, timestamp=i * OV5647_US)
            self.assertLess(time.monotonic() - start, 0.25)  # encoder side never waited
            rec.stop()
            self.assertEqual(rec.h264.chunks, [bytes([i]) * 10 for i in range(50)])
            lines = (pathlib.Path(d) / "cam_0001.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(x)["frame_number"] for x in lines], list(range(50)))
            self.assertGreater(rec.max_backlog, 1)

    def test_segments_cut_at_keyframes_and_oldest_deleted(self):
        with tempfile.TemporaryDirectory() as d:
            stem = pathlib.Path(d) / "cam"
            rec = FrameRecorder(stem, "side_left", segment_frames=10, keep_segments=2)
            for i in range(50):  # keyframe every 4 frames: cuts land on 12, 24, 36, 48
                rec.on_request(FakeRequest(10**12 + i * OV5647_US * 1000))
                rec.outputframe(bytes([i]), keyframe=i % 4 == 0, timestamp=i * OV5647_US)
            rec.stop()
            left = sorted(p.name for p in pathlib.Path(d).iterdir())
            self.assertEqual(
                left, ["cam_0004.h264", "cam_0004.jsonl", "cam_0005.h264", "cam_0005.jsonl"]
            )
            numbers = []
            for seg in ("cam_0004", "cam_0005"):
                lines = [
                    json.loads(x) for x in (stem.parent / f"{seg}.jsonl").read_text().splitlines()
                ]
                self.assertTrue(lines[0]["keyframe"])  # each segment decodes on its own
                h264 = (stem.parent / f"{seg}.h264").read_bytes()
                self.assertEqual(len(h264), sum(x["size"] for x in lines))
                numbers += [x["frame_number"] for x in lines]
            self.assertEqual(numbers, list(range(36, 50)))  # no frame lost across the cut

    def test_streaming_only_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            rec = FrameRecorder(None, "side_left", segment_frames=10, keep_segments=2)
            for i in range(20):
                rec.on_request(FakeRequest(10**12 + i * OV5647_US * 1000))
                rec.outputframe(bytes([i]), keyframe=i % 4 == 0, timestamp=i * OV5647_US)
            rec.stop()
            self.assertEqual(list(pathlib.Path(d).iterdir()), [])
            self.assertEqual(len(rec.sensor_ts), 20)  # timing still collected for --check


# Mirrors main(): signals installed, frames recorded until interrupted, recorder stopped in finally.
CHILD = """
import pathlib, sys, time
from client.capture import FrameRecorder, stop_on_signals
stop_on_signals()
rec = FrameRecorder(pathlib.Path(sys.argv[1]) / "cam", "side_left")
print("ready", flush=True)
try:
    i = 0
    while True:
        rec.outputframe(bytes([i % 256]) * 100, keyframe=i == 0, timestamp=i)
        i += 1
        time.sleep(0.001)
except KeyboardInterrupt:
    pass
finally:
    rec.stop()
"""


class StopOnSignalsTest(unittest.TestCase):
    """Every way the capture gets stopped must leave .h264 and .jsonl in step (step 2 check)."""

    def stop_with(self, sig, ignore_sigint=False):
        with tempfile.TemporaryDirectory() as d:
            # A background job from a script inherits SIGINT ignored: reproduce that.
            pre = (lambda: signal.signal(signal.SIGINT, signal.SIG_IGN)) if ignore_sigint else None
            child = subprocess.Popen(
                [sys.executable, "-c", CHILD, d],
                stdout=subprocess.PIPE,
                text=True,
                preexec_fn=pre,
                cwd=pathlib.Path(__file__).resolve().parents[2],
            )
            self.assertEqual(child.stdout.readline().strip(), "ready")
            time.sleep(0.3)
            os.kill(child.pid, sig)
            self.assertEqual(child.wait(timeout=10), 0)
            lines = [
                json.loads(x) for x in pathlib.Path(d, "cam_0001.jsonl").read_text().splitlines()
            ]
            self.assertGreater(len(lines), 10)
            self.assertEqual(
                sum(x["size"] for x in lines), pathlib.Path(d, "cam_0001.h264").stat().st_size
            )

    def test_sigterm(self):
        self.stop_with(signal.SIGTERM)

    def test_sighup(self):
        self.stop_with(signal.SIGHUP)

    def test_sigint_when_inherited_ignored(self):
        self.stop_with(signal.SIGINT, ignore_sigint=True)
