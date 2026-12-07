"""Checks projection and triangulation against hand-built cameras."""

import unittest

import numpy as np

from common.geometry import project, projection_matrix, triangulate

FOCAL_LENGTH_PX = 1000.0
CAMERA_MATRIX = np.array(
    [[FOCAL_LENGTH_PX, 0.0, 640.0], [0.0, FOCAL_LENGTH_PX, 480.0], [0.0, 0.0, 1.0]]
)


def camera_looking_along_world_y(camera_centre_m):
    """Return P for a level camera at the given world position, looking toward the net (+Y)."""
    # Camera axes: x right = world +X, y down = world -Z, z forward = world +Y.
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    translation_m = -rotation @ np.asarray(camera_centre_m)
    return projection_matrix(CAMERA_MATRIX, rotation, translation_m)


def camera_looking_along_world_x(camera_centre_m):
    """Return P for a level camera at the given world position, looking across the court (+X)."""
    rotation = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    translation_m = -rotation @ np.asarray(camera_centre_m)
    return projection_matrix(CAMERA_MATRIX, rotation, translation_m)


class ProjectTest(unittest.TestCase):
    def test_point_at_camera_height_lands_on_principal_row(self):
        camera = camera_looking_along_world_y([0.0, 0.0, 1.0])
        u, v = project(camera, np.array([0.0, 4.0, 1.0]))
        self.assertAlmostEqual(u, 640.0)
        self.assertAlmostEqual(v, 480.0)

    def test_higher_point_appears_higher_in_image(self):
        camera = camera_looking_along_world_y([0.0, 0.0, 1.0])
        _, v = project(camera, np.array([0.0, 4.0, 1.2]))
        self.assertAlmostEqual(v, 480.0 - FOCAL_LENGTH_PX * 0.2 / 4.0)


class TriangulateTest(unittest.TestCase):
    def setUp(self):
        self.cameras = [
            camera_looking_along_world_y([0.0, 0.0, 1.0]),
            camera_looking_along_world_x([-5.0, 3.0, 1.0]),
        ]
        self.ball_m = np.array([0.6, 2.5, 0.95])

    def test_exact_pixels_recover_the_point(self):
        pixels = [project(camera, self.ball_m) for camera in self.cameras]
        np.testing.assert_allclose(triangulate(self.cameras, pixels), self.ball_m, atol=1e-9)

    def test_one_pixel_error_moves_the_point_by_millimetres(self):
        pixels = [project(camera, self.ball_m) for camera in self.cameras]
        noisy_pixels = [(u + 1.0, v - 1.0) for u, v in pixels]
        error_m = np.linalg.norm(triangulate(self.cameras, noisy_pixels) - self.ball_m)
        self.assertLess(error_m, 0.01)

    def test_needs_two_views(self):
        with self.assertRaises(ValueError):
            triangulate(self.cameras[:1], [(640.0, 480.0)])
