"""Pose calibration (#12): recover a known pose from floor points, real side_right lens."""

import dataclasses
import pathlib
import shutil
import tempfile
import unittest

import numpy as np

from lib.camera import in_view, project
from lib.config import CONFIG_DIR, CameraConfig, load_court_config, read_yaml
from lib.contracts import CameraId
from lib.testing.synthetic_serve import planned_camera
from tools.calib.pose import (
    camera_position,
    draw_overlay,
    load_points,
    solve_pose,
    write_pose,
)

LENS = CameraConfig.from_dict(read_yaml(CONFIG_DIR / "cameras" / "side_right.yaml"))
PLANNED = planned_camera(CameraId.SIDE_RIGHT)
TRUE = dataclasses.replace(
    LENS, rotation_matrix=PLANNED.rotation_matrix, translation_m=PLANNED.translation_m
)


def visible_floor_points(camera):
    """A 1 m floor grid plus one raised point, keeping what lands inside the image."""
    grid = [(x, y, 0.0) for x in range(-4, 5) for y in range(1, 10)] + [(0.0, 3.05, 0.8)]
    world = np.array(grid, float)
    px = project(camera, world)
    keep = in_view(camera, world, margin=-0.03)
    names = [f"p{i}" for i in range(int(keep.sum()))]
    return dict(zip(names, world[keep], strict=True)), dict(zip(names, px[keep], strict=True))


class PoseTest(unittest.TestCase):
    def test_recovers_known_pose_from_noisy_clicks(self):
        world, pixels = visible_floor_points(TRUE)
        self.assertGreaterEqual(len(world), 8)
        rng = np.random.default_rng(0)
        noisy = {n: p + rng.normal(0, 0.5, 2) for n, p in pixels.items()}  # half-pixel clicks
        start = dataclasses.replace(TRUE, rotation_matrix=np.eye(3), translation_m=np.zeros(3))
        posed, errors = solve_pose(start, world, noisy)
        self.assertLess(max(errors.values()), 2.0)
        offset = np.linalg.norm(camera_position(posed) - camera_position(TRUE))
        self.assertLess(offset, 0.02)  # camera found within 2 cm

    def test_bad_measurement_shows_in_its_own_error(self):
        world, pixels = visible_floor_points(TRUE)
        bad = next(iter(world))
        world[bad] = world[bad] + [0.3, 0.0, 0.0]  # tape measured 30 cm wrong
        _, errors = solve_pose(TRUE, world, pixels)
        self.assertEqual(max(errors, key=errors.get), bad)
        self.assertGreater(errors[bad], 2.0)

    def test_needs_four_points(self):
        world, pixels = visible_floor_points(TRUE)
        few = dict(list(pixels.items())[:3])
        with self.assertRaises(SystemExit):
            solve_pose(TRUE, world, few)

    def test_write_pose_keeps_lens(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "side_right.yaml"
            shutil.copy(CONFIG_DIR / "cameras" / "side_right.yaml", path)
            write_pose(path, TRUE, "test")
            lines = path.read_text().splitlines()
            self.assertIn("lens from ChArUco", lines[0])
            self.assertEqual(lines[1], "# pose: test")
            saved = CameraConfig.from_dict(read_yaml(path))
            np.testing.assert_allclose(saved.camera_matrix, LENS.camera_matrix)
            np.testing.assert_allclose(saved.rotation_matrix, TRUE.rotation_matrix)

    def test_overlay_and_example_points_load(self):
        world = load_points(CONFIG_DIR / "pose_points.yaml")
        self.assertGreaterEqual(len(world), 6)
        image = np.zeros((972, 1296, 3), np.uint8)
        out = draw_overlay(image, TRUE, world, {}, load_court_config())
        self.assertGreater(out.any(axis=2).sum(), 1000)  # lines and markers were drawn


if __name__ == "__main__":
    unittest.main()
