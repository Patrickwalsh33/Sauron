"""Checks that every data contract survives a round trip through JSON unchanged."""

import json
import unittest

import numpy as np

from common.contracts import (
    BallDetection2D,
    BallSegment3D,
    CameraId,
    Contact,
    ContactMethod,
    FrameHeader,
    FrameMessage,
    Joint,
    Keypoints2D,
    SegmentKind,
    Skeleton3D,
    Verdict,
    VerdictResult,
)

HEADER = FrameHeader(
    camera_id=CameraId.SIDE_LEFT,
    frame_number=412,
    sensor_timestamp_ns=1_796_649_000_123_456_789,
    exposure_us=1800,
    frame_duration_us=21739,
)


def round_trip(record):
    """Return the record rebuilt from its JSON text."""
    json_text = json.dumps(record.as_dict())
    return type(record).from_dict(json.loads(json_text))


class FrameRoundTripTest(unittest.TestCase):
    def test_frame_header(self):
        self.assertEqual(round_trip(HEADER), HEADER)

    def test_frame_message_keeps_payload_bytes(self):
        message = FrameMessage(header=HEADER, payload=b"\x00\x00\x00\x01\x67\xff")
        self.assertEqual(round_trip(message), message)


class DetectionRoundTripTest(unittest.TestCase):
    def test_ball_detection_with_blur(self):
        detection = BallDetection2D(
            camera_id=CameraId.SIDE_RIGHT,
            t_ns=1_000_000_500,
            uv=(640.25, 480.5),
            confidence=0.93,
            blur_vec=(3.5, -1.25),
        )
        self.assertEqual(round_trip(detection), detection)

    def test_ball_detection_without_blur(self):
        detection = BallDetection2D(
            camera_id=CameraId.SIDE_LEFT, t_ns=7, uv=(1.0, 2.0), confidence=0.5, blur_vec=None
        )
        self.assertEqual(round_trip(detection), detection)

    def test_keypoints(self):
        keypoints = Keypoints2D(
            camera_id=CameraId.SIDE_LEFT,
            t_ns=42,
            points={Joint.LEFT_HIP: (300.0, 410.5, 0.9), Joint.RIGHT_WRIST: (350.0, 380.0, 0.7)},
        )
        self.assertEqual(round_trip(keypoints), keypoints)


class FusedRoundTripTest(unittest.TestCase):
    def test_ball_segment_keeps_arrays(self):
        segment = BallSegment3D(
            kind=SegmentKind.POST_BOUNCE,
            t_start_ns=100,
            t_end_ns=200,
            params=np.array([0.5, 2.0, 0.1, 0.0, 0.3, 2.4]),
            covariance=np.eye(6) * 1e-4,
            residual_px=0.8,
        )
        rebuilt = round_trip(segment)
        self.assertEqual(rebuilt.as_dict(), segment.as_dict())
        np.testing.assert_array_equal(rebuilt.covariance, segment.covariance)

    def test_skeleton(self):
        skeleton = Skeleton3D(
            t_ns=55,
            joints={Joint.LEFT_ANKLE: np.array([0.4, 2.1, 0.08]), Joint.NOSE: np.zeros(3)},
        )
        rebuilt = round_trip(skeleton)
        self.assertEqual(rebuilt.as_dict(), skeleton.as_dict())
        self.assertIsInstance(rebuilt.joints[Joint.LEFT_ANKLE], np.ndarray)

    def test_contact(self):
        contact = Contact(
            t_ns=123,
            position=np.array([0.6, 2.2, 0.91]),
            height_m=0.91,
            height_sigma_m=0.004,
            method=ContactMethod.PATH_INTERSECTION,
        )
        rebuilt = round_trip(contact)
        self.assertEqual(rebuilt.as_dict(), contact.as_dict())
        self.assertIs(rebuilt.method, ContactMethod.PATH_INTERSECTION)


class VerdictRoundTripTest(unittest.TestCase):
    def test_full_verdict(self):
        verdict = Verdict(
            serve_id="2026-12-07_session1_serve003",
            result=VerdictResult.LEGAL,
            contact_height_m=0.91,
            waist_height_m=0.98,
            margin_m=0.07,
            uncertainty_m=0.008,
            foot_on_ground=True,
            reasons=["hit rules passed", "contact below waist by 7 cm"],
        )
        self.assertEqual(round_trip(verdict), verdict)

    def test_not_a_serve_has_empty_measurements(self):
        verdict = Verdict(
            serve_id="s1",
            result=VerdictResult.NOT_A_SERVE,
            contact_height_m=None,
            waist_height_m=None,
            margin_m=None,
            uncertainty_m=None,
            foot_on_ground=None,
            reasons=["no break on the post_bounce curve"],
        )
        self.assertEqual(round_trip(verdict), verdict)

    def test_saved_values_are_plain_strings(self):
        verdict = Verdict("s1", VerdictResult.FAULT, 1.1, 1.0, -0.1, 0.01, True, [])
        saved = json.loads(json.dumps(verdict.as_dict()))
        self.assertEqual(saved["result"], "FAULT")


class UnknownFieldTest(unittest.TestCase):
    def test_unknown_field_is_rejected(self):
        saved = HEADER.as_dict() | {"gain": 2.0}
        with self.assertRaises(TypeError):
            FrameHeader.from_dict(saved)
