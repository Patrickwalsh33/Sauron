"""Checks the hand-label format: what a labelled serve saves as, and that it loads back."""

import json
import tempfile
import unittest
from pathlib import Path

from common.contracts import CameraId, VerdictResult
from common.labels import (
    BallLabel,
    ServeLabel,
    labelled_time_span_ns,
    load_serve_label,
    save_serve_label,
    with_camera_labels,
)

SERVE_LABEL = ServeLabel(
    serve_id="2026-12-07_14-05-31_serve-003",
    session="2026-12-07_14-05-31",
    verdict=VerdictResult.FAULT,
    contact_height_m=1.12,
    ball_labels=[
        BallLabel(CameraId.SIDE_LEFT, 412, 1_000_000_000, (640.5, 410.0)),
        BallLabel(CameraId.SIDE_RIGHT, 398, 1_010_856_000, (702.0, 388.25)),
        BallLabel(CameraId.SIDE_LEFT, 413, 1_021_712_000, None),
    ],
)


class SaveAndLoadTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "serve.json"

    def tearDown(self):
        self.folder.cleanup()

    def test_a_saved_serve_loads_back_unchanged(self):
        save_serve_label(SERVE_LABEL, self.path)
        self.assertEqual(load_serve_label(self.path), SERVE_LABEL)

    def test_unknown_contact_height_loads_back_as_none(self):
        unmeasured = ServeLabel(
            serve_id="serve-004",
            session="2026-12-07_14-05-31",
            verdict=VerdictResult.LEGAL,
            contact_height_m=None,
            ball_labels=[],
        )
        save_serve_label(unmeasured, self.path)
        self.assertEqual(load_serve_label(self.path), unmeasured)

    def test_the_file_is_plain_json_with_the_agreed_fields(self):
        save_serve_label(SERVE_LABEL, self.path)
        saved = json.loads(self.path.read_text())
        self.assertEqual(saved["verdict"], "FAULT")
        self.assertEqual(
            saved["ball_labels"][0],
            {
                "camera_id": "side_left",
                "frame_number": 412,
                "sensor_timestamp_ns": 1_000_000_000,
                "uv": [640.5, 410.0],
            },
        )
        self.assertIsNone(saved["ball_labels"][2]["uv"])


class BallLabelsForCameraTest(unittest.TestCase):
    def test_returns_one_cameras_labels_keyed_by_frame_number(self):
        self.assertEqual(
            SERVE_LABEL.ball_labels_for(CameraId.SIDE_LEFT),
            {412: (640.5, 410.0), 413: None},
        )


class WithCameraLabelsTest(unittest.TestCase):
    def test_replaces_one_cameras_labels_in_frame_order_and_keeps_the_other_camera(self):
        new_left_labels = [
            BallLabel(CameraId.SIDE_LEFT, 414, 1_043_424_000, (650.0, 400.0)),
            BallLabel(CameraId.SIDE_LEFT, 412, 1_000_000_000, None),
        ]
        relabelled = with_camera_labels(SERVE_LABEL, CameraId.SIDE_LEFT, new_left_labels)
        self.assertEqual(
            relabelled.ball_labels_for(CameraId.SIDE_LEFT), {412: None, 414: (650.0, 400.0)}
        )
        self.assertEqual(
            relabelled.ball_labels_for(CameraId.SIDE_RIGHT),
            SERVE_LABEL.ball_labels_for(CameraId.SIDE_RIGHT),
        )
        left_frames = [
            label.frame_number
            for label in relabelled.ball_labels
            if label.camera_id == CameraId.SIDE_LEFT
        ]
        self.assertEqual(left_frames, [412, 414])


class LabelledTimeSpanTest(unittest.TestCase):
    def test_spans_the_first_to_last_labelled_frame_of_one_camera(self):
        span_ns = labelled_time_span_ns(SERVE_LABEL, CameraId.SIDE_LEFT)
        self.assertEqual(span_ns, (1_000_000_000, 1_021_712_000))

    def test_is_none_when_the_camera_has_no_labels(self):
        no_labels = with_camera_labels(SERVE_LABEL, CameraId.SIDE_RIGHT, [])
        self.assertIsNone(labelled_time_span_ns(no_labels, CameraId.SIDE_RIGHT))
