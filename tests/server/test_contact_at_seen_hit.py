"""The ball's height where the cameras saw the hit: the measure when 3D shows no velocity jump."""

import unittest

import numpy as np

from lib.camera import planned_cameras, project
from lib.config import load_judge_config
from lib.contracts import BallDetection2D
from server.contact.velocity_jump import FRAME_NS, contact_at_seen_hit


class ContactAtSeenHitTest(unittest.TestCase):
    def setUp(self):
        self.cameras = planned_cameras()
        self.projections = {camera_id: c.projection_matrix for camera_id, c in self.cameras.items()}
        self.settings = load_judge_config().velocity_jump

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

    def test_none_when_a_camera_lost_the_ball_at_the_hit(self):
        detections = self.sightings(lambda frame: 0.7, range(-8, 9), skip=range(-4, 5))
        self.assertIsNone(contact_at_seen_hit(detections, self.projections, 0, self.settings))


if __name__ == "__main__":
    unittest.main()
