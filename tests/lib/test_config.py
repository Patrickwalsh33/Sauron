"""Checks that the committed config files load and that camera files give the right P."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lib.config import (
    CONFIG_DIR,
    load_camera_configs,
    load_court_config,
    load_judge_config,
)
from lib.contracts import CameraId

CAMERA_YAML = """\
camera_id: side_left
image_width_px: 1296
image_height_px: 972
camera_matrix:
  - [1000.0, 0.0, 648.0]
  - [0.0, 1000.0, 486.0]
  - [0.0, 0.0, 1.0]
distortion_coefficients: [0.1, -0.05, 0.0, 0.0, 0.0]
rotation_matrix:
  - [1.0, 0.0, 0.0]
  - [0.0, 0.0, -1.0]
  - [0.0, 1.0, 0.0]
translation_m: [0.0, 1.0, 0.0]
"""


class CommittedConfigTest(unittest.TestCase):
    def test_court_service_line_is_measured_from_the_back_wall(self):
        court = load_court_config(CONFIG_DIR / "court.yaml")
        self.assertAlmostEqual(court.service_line_y_m, 3.05)

    def test_court_structure_matches_the_fip_rules(self):
        court = load_court_config(CONFIG_DIR / "court.yaml")
        self.assertEqual(court.length_m, 20.0)
        self.assertEqual(court.line_width_m, 0.05)
        self.assertEqual(court.centre_line_past_service_line_m, 0.20)
        self.assertEqual((court.net_centre_height_m, court.net_end_height_m), (0.88, 0.92))
        self.assertEqual(court.back_wall.glass_height_m + court.back_wall.mesh_height_m, 4.0)
        steps = [(step.length_m, step.height_m) for step in court.side_glass_steps]
        self.assertEqual(steps, [(2.0, 3.0), (2.0, 2.0)])
        self.assertEqual(court.side_mesh_height_m, 3.0)
        self.assertGreaterEqual(court.door.width_m, 1.05)
        self.assertLessEqual(court.door.width_m, 2.20)

    def test_judge_thresholds_match_the_architecture(self):
        judge = load_judge_config(CONFIG_DIR / "judge.yaml")
        self.assertEqual(judge.verdict.uncertainty_multiplier_k, 2.0)
        self.assertEqual(judge.ball_detection.min_diameter_px, 7)
        self.assertEqual(judge.ball_detection.max_diameter_px, 17)
        self.assertLess(judge.hit_rules.min_wrist_distance_m, judge.hit_rules.max_wrist_distance_m)


class CameraConfigTest(unittest.TestCase):
    def setUp(self):
        self.temporary_dir = tempfile.TemporaryDirectory()
        self.cameras_dir = Path(self.temporary_dir.name)
        (self.cameras_dir / "side_left.yaml").write_text(CAMERA_YAML)

    def tearDown(self):
        self.temporary_dir.cleanup()

    def test_cameras_are_keyed_by_id(self):
        cameras = load_camera_configs(self.cameras_dir)
        self.assertEqual(list(cameras), [CameraId.SIDE_LEFT])

    def test_projection_matrix_is_intrinsics_times_pose(self):
        camera = load_camera_configs(self.cameras_dir)[CameraId.SIDE_LEFT]
        expected = camera.camera_matrix @ np.hstack(
            [camera.rotation_matrix, camera.translation_m.reshape(3, 1)]
        )
        np.testing.assert_allclose(camera.projection_matrix, expected)

    def test_file_name_must_match_camera_id(self):
        (self.cameras_dir / "side_left.yaml").rename(self.cameras_dir / "side_right.yaml")
        with self.assertRaises(ValueError):
            load_camera_configs(self.cameras_dir)
