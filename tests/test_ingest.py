"""Stage 1 ingest (#9): record -> replay round trip, decoding, gaps and the frame buffer.

Uses real H.264 from libx264, set up like the Pi's encoder (no B-frames, repeated SPS/PPS,
keyframe every 10 frames). Frame n is a flat image of brightness 8 * n, so a decoded image
proves which header it was paired with.
"""

import json
import pathlib
import tempfile
import unittest
from fractions import Fraction

import av
import numpy as np

from common.contracts import CameraId, FrameHeader, FrameMessage
from server.ingest.ingest import (
    FrameBuffer,
    SessionRecorder,
    ingest,
    is_keyframe,
    replay,
)

STEP_NS = 21_712_000
KEYFRAME_EVERY = 10


def encode(n):
    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height, codec.pix_fmt = 64, 48, "yuv420p"
    codec.time_base, codec.framerate = Fraction(1, 46), 46
    codec.options = {
        "bf": "0",
        "g": str(KEYFRAME_EVERY),
        "tune": "zerolatency",
        "x264-params": "repeat-headers=1:scenecut=0",
    }
    packets = []
    for i in range(n):
        image = np.full((48, 64, 3), 8 * i, np.uint8)
        frame = av.VideoFrame.from_ndarray(image, format="bgr24").reformat(format="yuv420p")
        frame.pts = i
        packets += [bytes(p) for p in codec.encode(frame)]
    packets += [bytes(p) for p in codec.encode(None)]
    return packets


PACKETS = encode(30)


def messages(camera=CameraId.SIDE_LEFT, offset_ns=0, skip=()):
    for n, payload in enumerate(PACKETS):
        if n not in skip:
            header = FrameHeader(
                camera_id=camera,
                frame_number=n,
                sensor_timestamp_ns=10**12 + offset_ns + n * STEP_NS,
                exposure_us=1993,
                frame_duration_us=21712,
            )
            yield FrameMessage(header=header, payload=payload)


def brightness_matches_number(frame):
    return abs(float(frame.image.mean()) - 8 * frame.header.frame_number) < 4


class KeyframeTest(unittest.TestCase):
    def test_keyframes_found_every_10_frames(self):
        found = [n for n, p in enumerate(PACKETS) if is_keyframe(p)]
        self.assertEqual(found, [0, 10, 20])


class RecordReplayTest(unittest.TestCase):
    def test_round_trip_both_cameras_in_time_order(self):
        with tempfile.TemporaryDirectory() as d:
            recorder = SessionRecorder(pathlib.Path(d))
            left = list(messages(CameraId.SIDE_LEFT))
            right = list(messages(CameraId.SIDE_RIGHT, offset_ns=STEP_NS // 2))  # staggered
            for message in [m for pair in zip(left, right, strict=True) for m in pair]:
                recorder.write(message)
            recorder.close({"note": "test"})
            replayed = list(replay(pathlib.Path(d)))
            self.assertTrue((pathlib.Path(d) / "session.json").exists())
        self.assertEqual(len(replayed), 60)
        times = [m.header.sensor_timestamp_ns for m in replayed]
        self.assertEqual(times, sorted(times))
        self.assertEqual(
            [m.payload for m in replayed if m.header.camera_id == "side_left"], PACKETS
        )
        self.assertEqual(replayed[1].header, right[0].header)

    def test_replay_keeps_the_arrival_order_when_the_pis_clocks_differ(self):
        with tempfile.TemporaryDirectory() as d:
            recorder = SessionRecorder(pathlib.Path(d))
            left = list(messages(CameraId.SIDE_LEFT))
            # Each Pi's sensor clock is its own kernel clock; here the right one is an hour ahead.
            right = list(messages(CameraId.SIDE_RIGHT, offset_ns=3_600 * 10**9))
            for message in [m for pair in zip(left, right, strict=True) for m in pair]:
                recorder.write(message)
            recorder.close({})
            cameras = [m.header.camera_id for m in replay(pathlib.Path(d))]
        self.assertEqual(cameras, [CameraId.SIDE_LEFT, CameraId.SIDE_RIGHT] * 30)

    def test_pi_recording_replays_skipping_frames_without_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            stem = pathlib.Path(d) / "side_left_20261207_142146"
            with open(f"{stem}.h264", "wb") as h264, open(f"{stem}.jsonl", "w") as jsonl:
                for m in messages():
                    h264.write(m.payload)
                    line = {**m.header.as_dict(), "keyframe": False, "size": len(m.payload)}
                    if m.header.frame_number == 5:  # unmatched frame, as node/capture.py logs it
                        line.update(sensor_timestamp_ns=None, exposure_us=None)
                    jsonl.write(json.dumps(line) + "\n")
            replayed = list(replay(pathlib.Path(d)))
        self.assertEqual(
            [m.header.frame_number for m in replayed], [n for n in range(30) if n != 5]
        )
        self.assertEqual(replayed[5].payload, PACKETS[6])  # byte offsets stay right after a skip


class IngestTest(unittest.TestCase):
    def test_every_frame_decoded_and_paired_with_its_header(self):
        counts = {}
        frames = list(ingest(messages(), counts=counts))
        self.assertEqual([f.header.frame_number for f in frames], list(range(30)))
        self.assertTrue(all(brightness_matches_number(f) for f in frames))
        self.assertEqual(frames[0].image.shape, (48, 64, 3))
        c = counts["side_left"]
        self.assertEqual((c.received, c.lost, c.skipped, c.decoded), (30, 0, 0, 30))

    def test_gap_waits_for_next_keyframe_so_no_corrupt_images(self):
        counts = {}
        frames = list(ingest(messages(skip={3, 4}), counts=counts))
        numbers = [f.header.frame_number for f in frames]
        self.assertEqual(numbers, [0, 1, 2, *range(10, 30)])  # 5-9 refer to the lost frames
        self.assertTrue(all(brightness_matches_number(f) for f in frames))
        c = counts["side_left"]
        self.assertEqual((c.received, c.lost, c.skipped, c.decoded), (28, 2, 5, 23))

    def test_joining_mid_stream_starts_at_first_keyframe(self):
        counts = {}
        frames = list(ingest(messages(skip=set(range(7))), counts=counts))
        self.assertEqual(frames[0].header.frame_number, 10)
        self.assertEqual(counts["side_left"].lost, 0)  # joining late is not a gap
        self.assertEqual(counts["side_left"].skipped, 3)

    def test_live_and_replay_give_the_same_frames(self):
        with tempfile.TemporaryDirectory() as d:
            recorder = SessionRecorder(pathlib.Path(d))
            live_frames = list(ingest(messages(), recorder=recorder))
            recorder.close({})
            replay_frames = list(ingest(replay(pathlib.Path(d))))
        self.assertEqual([f.header for f in live_frames], [f.header for f in replay_frames])
        for a, b in zip(live_frames, replay_frames, strict=True):
            np.testing.assert_array_equal(a.image, b.image)


class FrameBufferTest(unittest.TestCase):
    def test_keeps_last_seconds_and_returns_windows(self):
        buffer = FrameBuffer(seconds=0.2)  # about 9 frames at 46 fps
        for frame in ingest(messages()):
            buffer.add(frame)
        kept = [f.header.frame_number for f in buffer.frames["side_left"]]
        self.assertEqual(kept, list(range(20, 30)))
        t = lambda n: 10**12 + n * STEP_NS  # noqa: E731
        window = buffer.between("side_left", t(22), t(25))
        self.assertEqual([f.header.frame_number for f in window], [22, 23, 24, 25])
