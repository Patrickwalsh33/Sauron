"""Lens calibration (#11) on synthetic views of the board seen by a camera with known intrinsics."""

import pathlib
import tempfile
import unittest

import cv2
import numpy as np

from lib.config import load_camera_configs
from lib.contracts import CameraId, Frame, FrameHeader
from server.calib.lens import (
    calibrate,
    coverage,
    existing_or_planned_pose,
    load_settings,
    make_board,
    print_board,
    select_views,
    write_camera_yaml,
)

SETTINGS = load_settings()
BOARD_CFG = SETTINGS["board"]
SIZE = (1296, 972)
K = np.array([[1286.0, 0.0, 652.0], [0.0, 1286.0, 481.0], [0.0, 0.0, 1.0]])
PX_PER_SQUARE = 120
MARGIN = 20


def board_image():
    columns, rows = BOARD_CFG["squares"]
    size = (columns * PX_PER_SQUARE + 2 * MARGIN, rows * PX_PER_SQUARE + 2 * MARGIN)
    return make_board(BOARD_CFG).generateImage(size, marginSize=MARGIN)


def render(rvec, tvec):
    """The board as the camera K sees it from pose (rvec, tvec): board plane z = 0, metres."""
    rotation = cv2.Rodrigues(np.array(rvec, float))[0]
    plane_to_image = K @ np.column_stack([rotation[:, 0], rotation[:, 1], tvec])
    metres_per_px = BOARD_CFG["square_m"] / PX_PER_SQUARE
    board_px_to_plane = np.array(
        [
            [metres_per_px, 0, -MARGIN * metres_per_px],
            [0, metres_per_px, -MARGIN * metres_per_px],
            [0, 0, 1],
        ]
    )
    gray = cv2.warpPerspective(
        board_image(), plane_to_image @ board_px_to_plane, SIZE, borderValue=150
    )
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def make_poses():
    """Board centred on a 3 x 4 grid over the image, tilted a different way at each point."""
    columns, rows = BOARD_CFG["squares"]
    centre = np.array([columns, rows, 0]) * BOARD_CFG["square_m"] / 2
    tilts = [(0.3, 0.2), (-0.3, 0.25), (0.25, -0.35), (-0.25, -0.2), (0.4, 0.0), (0.0, 0.4)]
    poses = []
    for i, (u, v) in enumerate((u, v) for v in (0.3, 0.5, 0.7) for u in (0.28, 0.43, 0.57, 0.72)):
        rvec = (*tilts[i % len(tilts)], 0.1 * (i % 3 - 1))
        rotation = cv2.Rodrigues(np.array(rvec))[0]
        depth = 0.5 + 0.05 * (i % 3)
        ray = np.linalg.inv(K) @ [u * SIZE[0], v * SIZE[1], 1]
        poses.append((rvec, depth * ray - rotation @ centre))
    return poses


POSES = make_poses()


def frames_holding_each_pose(repeats=4):
    """Like a recording: each pose held still for a few frames (every_nth_frame apart)."""
    n = 0
    for rvec, tvec in POSES:
        image = render(rvec, tvec)
        for _ in range(repeats * SETTINGS["selection"]["every_nth_frame"]):
            header = FrameHeader(CameraId.SIDE_LEFT, n, 10**12 + n * 21_712_000, 1993, 21712)
            yield Frame(header=header, image=image)
            n += 1


class LensCalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        board = make_board(BOARD_CFG)
        cls.views = select_views(frames_holding_each_pose(), board, SETTINGS["selection"], SIZE)
        cls.result = calibrate(cls.views, SIZE, SETTINGS["accept"]["outlier_factor"])

    def test_one_view_per_held_pose(self):
        self.assertEqual(len(self.views), len(POSES))

    def test_recovers_known_intrinsics(self):
        k = self.result["camera_matrix"]
        self.assertLess(self.result["rms_px"], SETTINGS["accept"]["max_rms_px"])
        self.assertAlmostEqual(k[0, 0] / K[0, 0], 1, delta=0.01)
        self.assertAlmostEqual(k[1, 1] / K[1, 1], 1, delta=0.01)
        self.assertAlmostEqual(k[0, 2], K[0, 2], delta=6)
        self.assertAlmostEqual(k[1, 2], K[1, 2], delta=6)

    def test_coverage_is_measured(self):
        self.assertGreater(coverage(self.views, SIZE), 0.5)
        self.assertLess(coverage(self.views[:1], SIZE), 0.5)

    def test_moving_board_is_not_a_view(self):
        board = make_board(BOARD_CFG)
        moving = [  # a new pose every frame: never still
            Frame(FrameHeader(CameraId.SIDE_LEFT, n, n, 1993, 21712), render(r, t))
            for n, (r, t) in enumerate(POSES[:6])
        ]
        selection = {**SETTINGS["selection"], "every_nth_frame": 1}
        self.assertEqual(select_views(moving, board, selection, SIZE), [])

    def test_yaml_loads_with_planned_pose_then_keeps_it(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "side_left.yaml"
            pose, note = existing_or_planned_pose(path, "side_left")
            self.assertIn("PLANNED", note)
            write_camera_yaml(path, "side_left", SIZE, self.result, note, pose)
            camera = load_camera_configs(pathlib.Path(d))[CameraId.SIDE_LEFT]
            np.testing.assert_allclose(camera.camera_matrix, self.result["camera_matrix"])
            self.assertEqual(camera.projection_matrix.shape, (3, 4))

            kept_pose, kept_note = existing_or_planned_pose(path, "side_left")  # recalibrate
            np.testing.assert_allclose(kept_pose[0], pose[0])
            self.assertEqual(kept_note, note)


class PrintBoardTest(unittest.TestCase):
    def test_png_declares_300_dpi_and_still_decodes(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "board.png"
            print_board(BOARD_CFG, path, dpi=300)
            png = path.read_bytes()
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        at = png.index(b"pHYs")
        px_per_m = int.from_bytes(png[at + 4 : at + 8], "big")
        self.assertAlmostEqual(px_per_m * 0.0254, 300, delta=0.1)
        columns, _ = BOARD_CFG["squares"]
        printed_m = (image.shape[1] - 2 * round(0.01 * px_per_m)) / px_per_m
        self.assertAlmostEqual(printed_m, columns * BOARD_CFG["square_m"], delta=0.0005)
