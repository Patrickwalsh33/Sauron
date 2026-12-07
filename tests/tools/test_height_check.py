"""Height check (#14): a ball rendered through the real lens into both cameras, detected, held,
undistorted and triangulated back to its height."""

import dataclasses
import unittest

import cv2
import numpy as np

from lib.camera import project
from lib.config import CONFIG_DIR, CameraConfig, load_judge_config, read_yaml
from lib.contracts import CameraId, Frame, FrameHeader
from lib.testing.synthetic_serve import planned_camera
from tools.calib.height import ball_track, holds, triangulate_holds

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
BALL = load_judge_config().ball_detection
HEIGHTS = [0.3, 0.9, 1.5]
POLE = np.array([0.0, 2.5, 0.0])  # a pole on the court, seen by both side cameras


def ball_positions():
    """Held 60 frames at each height, 10 frames moving between, then gone."""
    out = []
    for i, h in enumerate(HEIGHTS):
        out += [POLE + [0, 0, h]] * 60
        if i + 1 < len(HEIGHTS):
            out += [POLE + [0, 0, h + (HEIGHTS[i + 1] - h) * k / 10] for k in range(1, 10)]
    return out + [None] * 5


def render(cam):
    camera = CAMERAS[cam]
    for n, xyz in enumerate(ball_positions()):
        image = np.full((camera.image_height_px, camera.image_width_px, 3), 90, np.uint8)
        if xyz is not None:
            u, v = project(camera, xyz[None])[0]
            # subpixel centre (shift=4): a whole-pixel circle would add ~2 mm of rounding error
            centre = (round(u * 16), round(v * 16))
            cv2.circle(image, centre, 7 * 16, (30, 220, 230), -1, cv2.LINE_8, 4)
        yield Frame(FrameHeader(cam, n, n * 21_733_000, 1993, 21733), image)


class HeightCheckTest(unittest.TestCase):
    def test_triangulated_heights_within_1cm(self):
        held = {cam: holds(ball_track(render(cam), BALL), 1.5, 46) for cam in CameraId}
        self.assertEqual([len(h) for h in held.values()], [3, 3])
        points = triangulate_holds(CAMERAS, held)
        for (_x, y, z), want in zip(points, HEIGHTS, strict=True):
            self.assertAlmostEqual(z, want, delta=0.01)
            self.assertAlmostEqual(y, POLE[1], delta=0.02)

    def test_without_undistortion_it_would_fail(self):
        # guards that undistort() is really in the chain: raw pixels are off by centimetres
        held = {cam: holds(ball_track(render(cam), BALL), 1.5, 46) for cam in CameraId}
        pinhole = {
            c: dataclasses.replace(k, distortion_coefficients=np.zeros(5))
            for c, k in CAMERAS.items()
        }
        z = [p[2] for p in triangulate_holds(pinhole, held)]
        self.assertGreater(max(abs(a - b) for a, b in zip(z, HEIGHTS, strict=True)), 0.01)

    def test_holds_split_on_movement_and_gaps(self):
        still = [(100.0, 200.0)] * 50
        moved = [(100.0, 260.0)] * 50
        jitter = [(100.0 + 0.5 * (i % 2), 200.0) for i in range(50)]
        track = still + [None] + moved + [(150.0, 300.0)] * 10 + jitter
        found = holds(track, still_px=1.5, min_frames=46)
        self.assertEqual(len(found), 3)  # the 10-frame run is too short to count
        np.testing.assert_allclose(found[1], [100.0, 260.0])

    def test_unequal_holds_fail(self):
        a = [np.array([1.0, 2.0])]
        with self.assertRaises(SystemExit):
            triangulate_holds(CAMERAS, {CameraId.SIDE_LEFT: a, CameraId.SIDE_RIGHT: a * 2})


if __name__ == "__main__":
    unittest.main()
