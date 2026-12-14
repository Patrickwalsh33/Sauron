import pathlib
import shutil
import tempfile
import unittest

import cv2
import numpy as np

from server.calib.ball_labels import CAMERA_SIZE, BallLabelling


def video_bytes(folder: pathlib.Path, size: tuple[int, int], frame_count: int) -> bytes:
    """A small made-up video: each frame a flat grey of its own shade."""
    path = folder / "made.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 46, size)
    for index in range(frame_count):
        writer.write(np.full((size[1], size[0], 3), index * 10, np.uint8))
    writer.release()
    return path.read_bytes()


class BallLabellingTest(unittest.TestCase):
    def setUp(self):
        self.folder = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)
        self.labelling = BallLabelling(feeds=None, clips_folder=self.folder / "ball-clips")

    def test_an_uploaded_clip_is_labelled_saved_and_ready_to_train(self):
        reading = self.labelling.upload("left", video_bytes(self.folder, CAMERA_SIZE, 12), 4)
        name = reading["clip"]

        self.assertEqual(reading["frames"], 4)  # every 3rd of 12 frames
        self.labelling.save("left", name, {"0": [100.0, 200.0, 12.0], "1": None})

        reading = self.labelling.snapshot("left", name)
        self.assertEqual(reading["labels"], {0: [100.0, 200.0, 12.0], 1: None})
        self.assertEqual(reading["clips"], [{"name": name, "frames": 4, "labelled": 2}])
        self.assertEqual([clip.name for clip in self.labelling.training_clips()], [name])

    def test_after_a_pull_the_frames_to_click_on_are_cut_from_the_video_again(self):
        name = self.labelling.upload("left", video_bytes(self.folder, CAMERA_SIZE, 12), 4)["clip"]
        shutil.rmtree(self.folder / "ball-clips" / name / "frames")  # not in git

        self.assertTrue(self.labelling.frame_path("left", name, 3).is_file())

    def test_a_video_not_from_a_court_camera_is_refused_and_leaves_nothing(self):
        with self.assertRaises(ValueError):
            self.labelling.upload("left", video_bytes(self.folder, (640, 360), 12), 4)

        self.assertEqual(list((self.folder / "ball-clips").iterdir()), [])

    def test_another_cameras_clip_cannot_be_picked_by_name(self):
        name = self.labelling.upload("left", video_bytes(self.folder, CAMERA_SIZE, 12), 4)["clip"]

        self.assertIsNone(self.labelling.clip("right", name))
        self.assertIsNone(self.labelling.clip("left", "../escape"))


if __name__ == "__main__":
    unittest.main()
