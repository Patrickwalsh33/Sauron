"""Checks the session runner: one command from a recorded session to per-serve verdict folders."""

import pathlib
import tempfile
import unittest
from dataclasses import replace

import numpy as np

from lib.camera import project, undistort
from lib.config import load_court_config, load_judge_config
from lib.contracts import (
    BallDetection2D,
    CameraId,
    Frame,
    FrameHeader,
    Joint,
    SegmentKind,
    VerdictResult,
)
from server.detect.ball import OpenCvBallDetector
from server.detect.pose import COCO_17_JOINT_INDEX
from server.ingest.ingest import frames_from, replay
from server.publish.store import load_serve
from server.run_session import (
    SessionJudge,
    arrival_offsets_ns,
    ball_detections_on_shared_clock,
    run_session,
    serve_clips,
)
from tests.generators.synthetic_serve import (
    CaptureSettings,
    ServeScenario,
    make_synthetic_serve,
    planned_cameras,
)
from tests.generators.synthetic_session import EXPOSURE_US, write_synthetic_session

WIDE_LENS = CaptureSettings(focal_length_px=525.0)
CONFIG = load_judge_config()
COURT = load_court_config()
# The planned lenses make the ball 7-25 px across, so widen the default 7-17 px size filter.
SMALL_BALL = replace(CONFIG.ball_detection, min_diameter_px=4, max_diameter_px=30)
TEST_CONFIG = replace(CONFIG, ball_detection=SMALL_BALL)
# The stock OV5647 lens as calibrated on side_right (#11).
CALIBRATED_STOCK_FOCAL_LENGTH_PX = 1117.0


def header(camera_id, frame_number, sensor_timestamp_ns):
    """Return a frame header with the synthetic exposure."""
    return FrameHeader(camera_id, frame_number, sensor_timestamp_ns, EXPOSURE_US, 21739)


def blank_frame(camera_id, frame_number, sensor_timestamp_ns):
    """Return a tiny black frame, for tests that only look at headers."""
    image = np.zeros((4, 4, 3), np.uint8)
    return Frame(header(camera_id, frame_number, sensor_timestamp_ns), image)


class ArrivalOffsetsTest(unittest.TestCase):
    def test_each_camera_is_put_on_the_first_cameras_clock(self):
        right_clock_ahead_ns = 4_000_000_000_000
        headers = []
        for frame_number in range(20):
            t_ns = frame_number * 21_739_130
            headers.append(header(CameraId.SIDE_LEFT, frame_number, t_ns))
            headers.append(header(CameraId.SIDE_RIGHT, frame_number, t_ns + right_clock_ahead_ns))
        offsets_ns = arrival_offsets_ns(headers, list(CameraId))
        self.assertEqual(offsets_ns[CameraId.SIDE_LEFT], 0)
        self.assertEqual(offsets_ns[CameraId.SIDE_RIGHT], -right_clock_ahead_ns)


class ServeClipsTest(unittest.TestCase):
    def test_frames_are_grouped_by_each_cameras_window(self):
        frames = [
            blank_frame(camera_id, frame_number, frame_number * 10)
            for frame_number in range(10)
            for camera_id in CameraId
        ]
        windows = [
            {CameraId.SIDE_LEFT: (10, 30), CameraId.SIDE_RIGHT: (20, 40)},
            {CameraId.SIDE_LEFT: (70, 80), CameraId.SIDE_RIGHT: (70, 90)},
        ]
        clips = list(serve_clips(iter(frames), windows))
        clip_contents = [
            sorted((frame.header.camera_id, frame.header.sensor_timestamp_ns) for frame in clip)
            for clip in clips
        ]
        self.assertEqual(
            clip_contents,
            [
                sorted(
                    [(CameraId.SIDE_LEFT, t) for t in (10, 20, 30)]
                    + [(CameraId.SIDE_RIGHT, t) for t in (20, 30, 40)]
                ),
                sorted(
                    [(CameraId.SIDE_LEFT, t) for t in (70, 80)]
                    + [(CameraId.SIDE_RIGHT, t) for t in (70, 80, 90)]
                ),
            ],
        )


class SharedClockTest(unittest.TestCase):
    def test_detections_get_their_rows_exposure_midpoint_and_undistorted_pixels(self):
        camera = replace(
            planned_cameras()[CameraId.SIDE_LEFT],
            distortion_coefficients=np.array([-0.42, 0.2, 0.0, 0.0, 0.0]),
        )
        frame = blank_frame(CameraId.SIDE_LEFT, 0, 1_000_000)
        raw_detection = BallDetection2D(CameraId.SIDE_LEFT, 1_000_000, (1100.0, 150.0), 0.9, None)
        offsets_ns = {CameraId.SIDE_LEFT: 500}

        line_time_ns = 21_000.0

        (detection,) = ball_detections_on_shared_clock(
            [frame], [raw_detection], {CameraId.SIDE_LEFT: camera}, offsets_ns, line_time_ns
        )

        row_150_ns = round(150 * line_time_ns)  # the raw row, not the undistorted one
        self.assertEqual(detection.t_ns, 1_000_000 + 500 + EXPOSURE_US * 1000 // 2 + row_150_ns)
        np.testing.assert_allclose(detection.uv, undistort(camera, [raw_detection.uv])[0])


class SkeletonFramesTest(unittest.TestCase):
    """The skeleton model is the slowest stage, so it only sees the frames around the hit."""

    def judge(self):
        return SessionJudge(planned_cameras(), {CameraId.SIDE_LEFT: 0}, CONFIG, None, None)

    def test_only_frames_within_half_a_second_of_the_hit(self):
        frame_ns = 21_739_000
        clip = [blank_frame(CameraId.SIDE_LEFT, i, i * frame_ns) for i in range(460)]  # 10 s
        hit_ns = 230 * frame_ns

        near = self.judge().frames_near(clip, hit_ns)

        self.assertTrue(45 <= len(near) <= 47)  # one second at 46 fps
        self.assertTrue(all(abs(frame.header.sensor_timestamp_ns - hit_ns) < 6e8 for frame in near))

    def test_no_hit_means_no_skeleton_frames(self):
        clip = [blank_frame(CameraId.SIDE_LEFT, i, i * 21_739_000) for i in range(460)]
        self.assertEqual(self.judge().frames_near(clip, None), [])


class StandingServerPose:
    """Stand-in pose model: one camera's view of a server standing still at the contact point."""

    def __init__(self, camera, joints_m):
        self.points = np.array([project(camera, position)[0] for position in joints_m.values()])
        self.indices = list(joints_m)

    def estimate(self, image):
        pixels = np.zeros((17, 2))
        scores = np.zeros(17)
        for joint_index, pixel in zip(self.indices, self.points, strict=True):
            pixels[joint_index], scores[joint_index] = pixel, 0.9
        return pixels, scores


def standing_server_joints(contact_m):
    """Return COCO joint index -> world position for a server whose right wrist is near the ball."""
    hip_x, hip_y = contact_m[0] - 0.35, contact_m[1] - 0.45
    heights_m = {
        Joint.NOSE: 1.65,
        Joint.LEFT_SHOULDER: 1.45,
        Joint.RIGHT_SHOULDER: 1.45,
        Joint.LEFT_ELBOW: 1.15,
        Joint.RIGHT_ELBOW: 1.15,
        Joint.LEFT_WRIST: 0.9,
        Joint.LEFT_HIP: 0.95,
        Joint.RIGHT_HIP: 0.95,
        Joint.LEFT_KNEE: 0.5,
        Joint.RIGHT_KNEE: 0.5,
        Joint.LEFT_ANKLE: 0.08,
        Joint.RIGHT_ANKLE: 0.08,
    }
    sideways_m = {"LEFT": -0.18, "RIGHT": 0.18}
    joints_m = {}
    for joint, height_m in heights_m.items():
        side = joint.name.split("_")[0]
        x_m = hip_x + sideways_m.get(side, 0.0)
        y_m = hip_y + (0.12 if joint is Joint.NOSE else 0.0)
        joints_m[COCO_17_JOINT_INDEX[joint]] = np.array([x_m, y_m, height_m])
    joints_m[COCO_17_JOINT_INDEX[Joint.RIGHT_WRIST]] = contact_m - np.array([0.0, 0.0, 0.55])
    return joints_m


class EndToEndTest(unittest.TestCase):
    """Renders a synthetic serve as H.264 for both cameras and runs the whole offline pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.temporary_dir = tempfile.TemporaryDirectory()
        cls.root = pathlib.Path(cls.temporary_dir.name)
        cls.session = write_synthetic_session(cls.root / "wide", ServeScenario(), WIDE_LENS)
        cls.cameras = planned_cameras(WIDE_LENS.focal_length_px)
        cls.true_serve = make_synthetic_serve(ServeScenario(), replace(WIDE_LENS, seed=0))

    @classmethod
    def tearDownClass(cls):
        cls.temporary_dir.cleanup()

    def run_pipeline(self, out_name, pose_models=None, cameras=None, session=None):
        return run_session(
            session or self.session,
            self.root / out_name,
            cameras or self.cameras,
            COURT,
            TEST_CONFIG,
            OpenCvBallDetector(SMALL_BALL),
            pose_models,
        )

    def test_one_command_turns_a_session_into_a_serve_folder_with_a_contact(self):
        (folder,) = self.run_pipeline("no_pose")
        record = load_serve(folder)
        kinds = [segment.kind for segment in record.segments]
        self.assertIn(SegmentKind.POST_BOUNCE, kinds)
        self.assertIn(SegmentKind.OUTGOING, kinds)
        self.assertAlmostEqual(record.contact.height_m, 0.7, delta=0.02)
        self.assertIs(record.verdict.result, VerdictResult.UNCERTAIN)
        self.assertIn("UNCERTAIN waist height not measured", record.verdict.reasons)
        self.assertTrue((folder / "replay" / "side_left.h264").exists())

    def test_with_pose_the_serve_is_judged_legal(self):
        contact_m = self.true_serve.contact_position
        pose_models = {
            camera_id: StandingServerPose(camera, standing_server_joints(contact_m))
            for camera_id, camera in self.cameras.items()
        }
        (folder,) = self.run_pipeline("with_pose", pose_models)
        verdict = load_serve(folder).verdict
        self.assertIs(verdict.result, VerdictResult.LEGAL, verdict.reasons)
        waist_share = CONFIG.skeleton.waist_share_of_hip_to_shoulder
        expected_waist_m = 0.95 + waist_share * (1.45 - 0.95)  # hips to shoulders
        self.assertAlmostEqual(verdict.waist_height_m, expected_waist_m, delta=0.03)
        self.assertTrue(verdict.foot_on_ground)

    def test_a_live_hit_a_second_early_still_finds_the_body_at_contact(self):
        contact_m = self.true_serve.contact_position
        pose_models = {
            camera_id: StandingServerPose(camera, standing_server_joints(contact_m))
            for camera_id, camera in self.cameras.items()
        }
        headers = (message.header for message in replay(self.session))
        offsets_ns = arrival_offsets_ns(headers, list(self.cameras))
        clip = list(frames_from(self.session))
        judge = SessionJudge(
            self.cameras, offsets_ns, TEST_CONFIG, OpenCvBallDetector(SMALL_BALL), pose_models
        )
        contact_ns = judge.judge_clip("found", clip).contact.t_ns

        record = judge.judge_clip("early", clip, focus_ns=contact_ns - 1_100_000_000)

        self.assertIsNotNone(record.verdict.waist_height_m, record.verdict.reasons)

    def test_stock_lens_session_is_judged_up_to_contact_from_both_cameras(self):
        stock_lens = CaptureSettings(focal_length_px=CALIBRATED_STOCK_FOCAL_LENGTH_PX)
        session = write_synthetic_session(self.root / "stock", ServeScenario(), stock_lens)
        cameras = planned_cameras(stock_lens.focal_length_px)
        (folder,) = self.run_pipeline("stock", cameras=cameras, session=session)
        record = load_serve(folder)
        self.assertIs(record.verdict.result, VerdictResult.UNCERTAIN, record.verdict.reasons)
        self.assertIn("UNCERTAIN waist height not measured", record.verdict.reasons)
        self.assertAlmostEqual(record.contact.height_m, 0.7, delta=0.04)  # rendered: blurred ball
