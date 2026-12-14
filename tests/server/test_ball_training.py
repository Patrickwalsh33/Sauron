import io
import pathlib
import tempfile
import unittest
import zipfile

from server.calib.ball_labels import checked_frames_to_label, keep_every
from server.calib.ball_training import colab_cells, import_clips, training_clips


class TrainingClipsTest(unittest.TestCase):
    def test_only_clips_with_a_whole_video_and_saved_labels_go_to_colab(self):
        with tempfile.TemporaryDirectory() as folder:
            clips, labels = pathlib.Path(folder, "labelling"), pathlib.Path(folder, "labels")
            for name in ("left_1", "left_2", "right_1"):
                (clips / name).mkdir(parents=True)
            (clips / "left_1" / "video.mp4").write_bytes(b"")
            (clips / "right_1" / "video.mp4").write_bytes(b"")
            labels.mkdir()
            (labels / "ball-left_1.json").write_text("{}")
            (labels / "ball-left_2.json").write_text("{}")  # saved before videos were kept

            self.assertEqual([clip.name for clip in training_clips(clips, labels)], ["left_1"])

    def test_the_training_cell_lists_every_clip_and_continues_from_the_live_model(self):
        with tempfile.TemporaryDirectory() as folder:
            clips, labels = pathlib.Path(folder, "labelling"), pathlib.Path(folder, "labels")
            (clips / "left_1").mkdir(parents=True)
            (clips / "left_1" / "video.mp4").write_bytes(b"")
            labels.mkdir()
            (labels / "ball-left_1.json").write_text("{}")

            train = colab_cells(training_clips(clips, labels), "20261214")[1]

        self.assertIn("wasb_20261214.pth.tar clips/left_1.mp4 clips/left_1.json", train)
        self.assertIn("--start wasb_finetuned.pth.tar", train)


def teammate_zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, body in members.items():
            bundle.writestr(name, body)
    return buffer.getvalue()


class ImportClipsTest(unittest.TestCase):
    def test_adds_each_whole_clip_and_writes_nothing_else_from_the_zip(self):
        bundle = teammate_zip(
            {
                "repo/clips/left_9.mp4": b"video",
                "repo/clips/left_9.json": b"{}",
                "repo/clips/only_video.mp4": b"video",  # no labels: skipped
                "repo/lib/labels.py": b"code",
                "repo/clips/../../escape.json": b"{}",
            }
        )
        with tempfile.TemporaryDirectory() as folder:
            clips, labels = pathlib.Path(folder, "labelling"), pathlib.Path(folder, "labels")

            added = import_clips(bundle, clips, labels)

            self.assertEqual(added, ["left_9"])
            self.assertEqual((clips / "left_9" / "video.mp4").read_bytes(), b"video")
            self.assertTrue((labels / "ball-left_9.json").is_file())
            self.assertEqual(
                sorted(path.name for path in pathlib.Path(folder).iterdir()),
                ["labelling", "labels"],
            )
            self.assertEqual(import_clips(bundle, clips, labels), [])  # already here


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
