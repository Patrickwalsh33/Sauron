"""The ball's height where the cameras saw the hit: the measure when 3D shows no velocity jump."""

import unittest

import numpy as np

from lib.camera import planned_cameras, project
from lib.config import load_judge_config
from lib.contracts import BallDetection2D, ContactMethod
from server.contact.seen_hit import FRAME_NS, contact_at_seen_hit


class ContactAtSeenHitTest(unittest.TestCase):
    def setUp(self):
        self.cameras = planned_cameras()
        self.projections = {camera_id: c.projection_matrix for camera_id, c in self.cameras.items()}
        self.settings = load_judge_config().contact

    def sightings(self, height_at, frames, skip=()):
        found = []
        for frame in frames:
            if frame in skip:
                continue
            world = np.array([[1.0, 0.5, height_at(frame)]])
            for camera_id, camera in self.cameras.items():
                uv = project(camera, world)[0]
                found.append(BallDetection2D(camera_id, frame * FRAME_NS, tuple(uv), 0.9, None))
        return found

    def test_measures_the_height_at_the_hit(self):
        detections = self.sightings(lambda frame: 0.7 + 0.01 * frame, range(-5, 6))
        contact = contact_at_seen_hit(detections, self.projections, 0, self.settings)
        self.assertAlmostEqual(contact.height_m, 0.7, places=3)
        self.assertAlmostEqual(contact.height_sigma_m, 0.01 + 0.02, places=3)

    def test_none_when_both_cameras_lost_the_ball_at_the_hit(self):
        detections = self.sightings(lambda frame: 0.7, range(-8, 9), skip=range(-4, 5))
        self.assertIsNone(contact_at_seen_hit(detections, self.projections, 0, self.settings))

    def test_one_camera_measures_the_height_when_the_other_lost_the_ball(self):
        detections = self.sightings(lambda frame: 0.7 + 0.01 * frame, range(-5, 6))
        lost = min(self.cameras)
        detections = [
            d for d in detections if not (d.camera_id == lost and -2 <= d.t_ns // FRAME_NS <= 4)
        ]
        contact = contact_at_seen_hit(detections, self.projections, 0, self.settings)
        self.assertEqual(contact.method, ContactMethod.ONE_CAMERA)
        self.assertAlmostEqual(contact.height_m, 0.7, places=3)  # the ball has not moved sideways
        self.assertLess(contact.height_sigma_m, 0.15)

    def test_no_one_camera_height_without_a_recent_frame_both_saw(self):
        detections = self.sightings(lambda frame: 0.7, range(-12, 6))
        lost = min(self.cameras)
        detections = [
            d for d in detections if not (d.camera_id == lost and d.t_ns // FRAME_NS >= -8)
        ]
        self.assertIsNone(contact_at_seen_hit(detections, self.projections, 0, self.settings))


if __name__ == "__main__":
    unittest.main()
