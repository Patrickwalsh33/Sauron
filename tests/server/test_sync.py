"""Stage 2 (#13): server-clock frame times, the rolling-shutter LED flash check, undistortion."""

import pathlib
import unittest
from dataclasses import replace

import numpy as np

from lib.camera import planned_camera, project, undistort
from lib.config import CONFIG_DIR, CameraConfig, read_yaml
from lib.contracts import CameraId, Frame, FrameHeader
from lib.geometry import project as pinhole_project
from server.sync.sync import (
    FrameClock,
    clock_offset_ns,
    corrections_ns,
    detection_time_ns,
    exact_flashes,
    flash_onsets_ns,
    frame_time_ns,
    projections,
    session_path,
    spreads_ns,
)

ROWS, LINE_NS, EXPOSURE_US, PERIOD_NS = 972, 21_000, 1993, 21_733_000


def header(cam, n, ts):
    return FrameHeader(CameraId(cam), n, ts, EXPOSURE_US, PERIOD_NS // 1000)


def rolling_shutter_frames(cam, first_ts, flashes_ns, count=200):
    """Frames on a Pi clock; row r sees light if its exposure overlaps a flash (on, off)."""
    frames = []
    rows = np.arange(ROWS)
    for n in range(count):
        ts = first_ts + n * PERIOD_NS
        start = ts + rows * LINE_NS
        end = start + EXPOSURE_US * 1000
        lit = np.zeros(ROWS, bool)
        for on, off in flashes_ns:
            lit |= (end > on) & (start < off)
        image = np.full((ROWS, 8, 3), 30, np.uint8)
        image[lit] = 220
        frames.append(Frame(header(cam, n, ts), image))
    return frames


class ClockTest(unittest.TestCase):
    def test_frame_time_is_exposure_midpoint_on_server_clock(self):
        offset = clock_offset_ns({"clocks": {"monotonic_ns": 1_000, "realtime_ns": 5_000_000}})
        self.assertEqual(offset, 4_999_000)
        t = frame_time_ns(header("side_left", 0, 10_000_000), offset, correction_ns=-7)
        self.assertEqual(t, 10_000_000 + 4_999_000 + 996_500 - 7)

    def test_detection_time_adds_one_line_time_per_row(self):
        frame_header = header("side_left", 0, 10_000_000)
        first_row_ns = frame_time_ns(frame_header, 4_999_000, correction_ns=-7)

        def at_row(row):
            return detection_time_ns(frame_header, row, 4_999_000, LINE_NS, -7)

        self.assertEqual(at_row(0.0), first_row_ns)
        self.assertEqual(at_row(900.0), first_row_ns + 18_900_000)
        self.assertEqual(at_row(0.5), first_row_ns + 10_500)

    def test_frame_clock_uses_each_cameras_offset_and_correction(self):
        clock = FrameClock(
            {CameraId.SIDE_LEFT: 1_000, CameraId.SIDE_RIGHT: 2_000},
            LINE_NS,
            {CameraId.SIDE_RIGHT: 50},
        )
        left, right = header("side_left", 0, 0), header("side_right", 0, 0)
        mid = EXPOSURE_US * 1000 // 2
        self.assertEqual(clock.time_ns(left), 1_000 + mid)  # no correction given: 0
        self.assertEqual(clock.time_ns(right, 10.0), 2_000 + mid + 50 + 10 * LINE_NS)

    def test_session_path_from_segment(self):
        seg = pathlib.Path("data/raw/side_right_20261207_164345_0009.jsonl")
        want = pathlib.Path("data/raw/side_right_20261207_164345.session.json")
        self.assertEqual(session_path(seg), want)


class FlashTest(unittest.TestCase):
    def test_two_cameras_on_different_clocks_agree_within_1ms(self):
        # server-clock flashes; each Pi clock has its own offset and the cameras run out of phase
        ons = [2_500_000_000, 3_207_000_000, 3_911_000_000, 4_602_000_000]  # land on varied rows
        flashes = [(on, on + 200_000_000) for on in ons]
        offsets = {"side_left": 1_700_000_000_000, "side_right": 2_900_000_000_123}
        phase = {"side_left": 0, "side_right": 10_866_000}  # half a frame behind
        onsets = {}
        for cam, offset in offsets.items():
            pi_flashes = [(on - offset, off - offset) for on, off in flashes]
            frames = rolling_shutter_frames(
                cam, 2_000_000_000 - offset + phase[cam], pi_flashes, 140
            )
            onsets[CameraId(cam)] = flash_onsets_ns(frames, offset, LINE_NS, jump=40)
        self.assertEqual([len(t) for t in onsets.values()], [4, 4])
        for (t, exact), (on, _) in zip(onsets[CameraId.SIDE_LEFT], flashes, strict=True):
            if exact:
                self.assertLess(abs(t - on), LINE_NS)  # timed to one row, not one frame
        shared = exact_flashes(onsets)
        self.assertGreaterEqual(len(shared), 2)
        spreads = spreads_ns(shared, corrections_ns(shared))
        self.assertLess(max(spreads), 1_000_000)

    def test_flash_between_frames_is_marked_inexact(self):
        gap_start = 100 * PERIOD_NS + (ROWS - 1) * LINE_NS + EXPOSURE_US * 1000
        frames = rolling_shutter_frames("side_left", 0, [(gap_start + 200_000, gap_start + 10**8)])
        self.assertEqual([e for _, e in flash_onsets_ns(frames, 0, LINE_NS, jump=40)], [False])

    def test_steady_light_and_noise_are_not_flashes(self):
        frames = rolling_shutter_frames("side_left", 0, [])
        rng = np.random.default_rng(0)
        for f in frames:
            f.image[:] = np.clip(f.image + rng.integers(-10, 10, f.image.shape), 0, 255)
        self.assertEqual(flash_onsets_ns(frames, 0, LINE_NS, jump=40), [])


class GeometryTest(unittest.TestCase):
    def test_undistort_matches_pinhole_out_to_the_corners(self):
        lens = CameraConfig.from_dict(read_yaml(CONFIG_DIR / "cameras" / "side_right.yaml"))
        # The real lens, at the planned pose: the points below are laid out in front of it.
        planned = planned_camera(CameraId.SIDE_RIGHT)
        lens = replace(
            lens, rotation_matrix=planned.rotation_matrix, translation_m=planned.translation_m
        )
        rng = np.random.default_rng(1)
        world = np.column_stack([rng.uniform(-4, 4, 200), rng.uniform(0.5, 9, 200), np.zeros(200)])
        raw = project(lens, world)
        w, h = lens.image_width_px, lens.image_height_px
        keep = (raw[:, 0] > 0) & (raw[:, 0] < w) & (raw[:, 1] > 0) & (raw[:, 1] < h)
        from lib.camera import in_view

        keep &= in_view(lens, world)
        self.assertGreater(keep.sum(), 30)
        ideal = np.array([pinhole_project(lens.projection_matrix, p) for p in world[keep]])
        np.testing.assert_allclose(undistort(lens, raw[keep]), ideal, atol=0.05)

    def test_projections_per_camera(self):
        cams = {c: planned_camera(c) for c in CameraId}
        p = projections(cams)
        self.assertEqual(set(p), set(CameraId))
        np.testing.assert_allclose(
            p[CameraId.SIDE_LEFT], cams[CameraId.SIDE_LEFT].projection_matrix
        )


if __name__ == "__main__":
    unittest.main()
