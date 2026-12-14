import pathlib
import tempfile
import unittest

from server.calib.ball_labels import checked_frames_to_label, keep_every
from server.calib.ball_training import colab_cells, training_clips


class TrainingClipsTest(unittest.TestCase):
    def test_only_clips_with_a_whole_video_and_saved_labels_go_to_training(self):
        with tempfile.TemporaryDirectory() as folder:
            clips = pathlib.Path(folder)
            for name in ("left_1", "left_2", "right_1"):
                (clips / name).mkdir()
            (clips / "left_1" / "video.mp4").write_bytes(b"")
            (clips / "left_1" / "labels.json").write_text("{}")
            (clips / "left_2" / "labels.json").write_text("{}")  # no video
            (clips / "right_1" / "video.mp4").write_bytes(b"")  # not labelled yet

            self.assertEqual([clip.name for clip in training_clips(clips)], ["left_1"])

    def test_the_training_cell_lists_every_clip_and_continues_from_the_live_model(self):
        with tempfile.TemporaryDirectory() as folder:
            clips = pathlib.Path(folder)
            (clips / "left_1").mkdir()
            (clips / "left_1" / "video.mp4").write_bytes(b"")
            (clips / "left_1" / "labels.json").write_text("{}")

            train = colab_cells(training_clips(clips), "20261214")[1]

        self.assertIn("wasb_20261214.pth.tar clips/left_1.mp4 clips/left_1.json", train)
        self.assertIn("--start wasb_finetuned.pth.tar", train)


class FramesToLabelTest(unittest.TestCase):
    def test_keeps_every_nth_frame_to_leave_about_the_chosen_count(self):
        self.assertEqual(keep_every(1380, 150), 9)
        self.assertEqual(keep_every(1380, 300), 5)
        self.assertEqual(keep_every(40, 150), 1)

    def test_a_choice_out_of_range_or_not_a_number_is_refused(self):
        self.assertEqual(checked_frames_to_label("200"), 200)
        for bad in ("5", "5000", "lots"):
            with self.assertRaises(ValueError):
                checked_frames_to_label(bad)


if __name__ == "__main__":
    unittest.main()
