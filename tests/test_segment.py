"""Stage 3 (#18): a rendered serve triggers once in both cameras; decoys don't trigger."""

import dataclasses
import unittest

import cv2
import numpy as np

from calib.pose import in_view, project
from common.config import CONFIG_DIR, CameraConfig, load_court_config, load_judge_config, read_yaml
from common.contracts import CameraId, Frame, FrameHeader
from server.segment.segment import NS_PER_S, find_serves, merge
from tools.synthetic_serve import planned_camera

LENS = CameraConfig.from_dict(read_yaml(CONFIG_DIR / "cameras" / "side_right.yaml"))
CAMERAS = {
    cam: dataclasses.replace(
        LENS,
        camera_id=cam,
        rotation_matrix=planned_camera(cam).rotation_matrix,
        translation_m=planned_camera(cam).translation_m,
    )
    for cam in CameraId
}
CONFIG = load_judge_config()
SEG = CONFIG.segmentation
COURT = load_court_config()
DT = 21_733_000
G = 9.81
CLOCK = {CameraId.SIDE_LEFT: 5 * NS_PER_S, CameraId.SIDE_RIGHT: 3600 * NS_PER_S}  # Pi boot clocks

RELEASE_S, HELD = 0.6, np.array([1.0, 1.5, 1.0])
FALL_S = np.sqrt(2 * (HELD[2] - 0.033) / G)
BOUNCE_V = 0.75 * G * FALL_S
HIT_S = RELEASE_S + FALL_S + BOUNCE_V / G  # struck at the top of the bounce
CROSS_S = HIT_S + (COURT.service_line_y_m - HELD[1]) / 15.0


def serve(t):
    """Held, dropped, bounced, then hit toward the net at 15 m/s."""
    if t < RELEASE_S:
        return HELD
    if t < RELEASE_S + FALL_S:
        return HELD - [0, 0, 0.5 * G * (t - RELEASE_S) ** 2]
    if t < HIT_S:
        tau = t - RELEASE_S - FALL_S
        return np.array([HELD[0], HELD[1], 0.033 + BOUNCE_V * tau - 0.5 * G * tau**2])
    top = 0.033 + BOUNCE_V**2 / (2 * G)
    return np.array([HELD[0], HELD[1], top]) + (t - HIT_S) * np.array([0, 15.0, 1.0])


def carried(t):
    """Walked across behind the service line at hand height, bobbing 2 cm at 2 Hz."""
    return np.array([-3 + 3 * t, 1.5, 1.0 + 0.02 * np.sin(2 * np.pi * 2 * t)])


def tossed(t):
    """Tossed up 40 cm and caught at the same height: no bounce."""
    up = np.sqrt(2 * G * 0.4)
    tau = min(max(t - 0.5, 0.0), 2 * up / G)
    return HELD + [0, 0, up * tau - 0.5 * G * tau**2]


def frames(path, seconds):
    """Both cameras' frames interleaved in arrival order, each on its own Pi clock."""
    for n in range(round(seconds * NS_PER_S / DT)):
        xyz = path(n * DT / NS_PER_S)
        for cam, camera in CAMERAS.items():
            image = np.full((camera.image_height_px, camera.image_width_px, 3), 90, np.uint8)
            if in_view(camera, xyz)[0]:
                u, v = project(camera, xyz[None])[0]
                cv2.circle(image, (round(u * 16), round(v * 16)), 7 * 16, (30, 220, 230), -1, 8, 4)
            yield Frame(FrameHeader(cam, n, CLOCK[cam] + n * DT, 1993, DT // 1000), image)


def windows(path, seconds):
    return find_serves(frames(path, seconds), CAMERAS, COURT, CONFIG.ball_detection, SEG)


class SegmentTest(unittest.TestCase):
    def test_serve_found_once_with_window_on_each_camera_clock(self):
        found = windows(serve, 2.5)
        self.assertEqual(len(found), 1)
        for cam, (start, end) in found[0].items():
            local = lambda s, cam=cam: CLOCK[cam] + s * NS_PER_S  # noqa: E731
            # The drop is seen ~4 frames late (the held ball fades into the background, and the
            # first fall frames still overlap it), so the clip must keep >= 0.35 s before it.
            self.assertLess(start, local(RELEASE_S - 0.35))
            self.assertGreater(start, local(RELEASE_S - SEG.seconds_before_drop - 0.05))
            self.assertAlmostEqual(
                end, local(CROSS_S + SEG.seconds_after_service_line), delta=0.1 * NS_PER_S
            )

    def test_carried_ball_does_not_trigger(self):
        self.assertEqual(windows(carried, 2.0), [])

    def test_tossed_and_caught_does_not_trigger(self):
        self.assertEqual(windows(tossed, 2.0), [])

    def test_merge_joins_cameras_and_pads(self):
        offsets = {CameraId.SIDE_LEFT: 0, CameraId.SIDE_RIGHT: -100 * NS_PER_S}
        serves = {
            CameraId.SIDE_LEFT: [(10 * NS_PER_S, 11 * NS_PER_S), (30 * NS_PER_S, 31 * NS_PER_S)],
            CameraId.SIDE_RIGHT: [(110_200_000_000, 111_500_000_000)],  # same first serve
        }
        out = merge(serves, offsets, SEG)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0][CameraId.SIDE_LEFT], (9_500_000_000, 12_000_000_000))
        self.assertEqual(out[0][CameraId.SIDE_RIGHT], (109_500_000_000, 112_000_000_000))


if __name__ == "__main__":
    unittest.main()
