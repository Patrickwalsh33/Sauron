"""Checks the OpenCV ball detector on drawn frames where the ball's true centre is known."""

import unittest
from dataclasses import replace

import cv2
import numpy as np

from lib.config import BallDetectionSettings
from lib.contracts import CameraId, Frame, FrameHeader
from server.detect.ball import OpenCvBallDetector
from server.sync.sync import FrameClock

SETTINGS = BallDetectionSettings(
    hsv_lower=(25, 80, 80),
    hsv_upper=(45, 255, 255),
    min_diameter_px=7,
    max_diameter_px=17,
    min_roundness=0.6,
    min_background_change=25,
)
IMAGE_SHAPE = (240, 320, 3)
FRAME_COUNT = 12
FRAME_PERIOD_NS = 21_739_130
BALL_YELLOW_BGR = (40, 230, 230)
GREY_BGR = (120, 120, 120)
BALL_DIAMETER_PX = 10
MAX_CENTRE_ERROR_PX = 1.0


def background(seed: int = 0) -> np.ndarray:
    """Return a dull, noisy court-coloured image with a still yellow sign in one corner."""
    rng = np.random.default_rng(seed)
    image = rng.integers(60, 100, IMAGE_SHAPE, dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (22, 22), BALL_YELLOW_BGR, -1)
    return image


def ball_centre(frame_number: int) -> tuple[float, float]:
    """Return where the drawn ball is in a frame: moving right and down across the image."""
    return 60.0 + 15 * frame_number, 50.0 + 8 * frame_number


def frames_with(draw) -> list[Frame]:
    """Return FRAME_COUNT frames, each the background with draw(image, frame_number) applied."""
    frames = []
    for frame_number in range(FRAME_COUNT):
        image = background(seed=frame_number)
        draw(image, frame_number)
        header = FrameHeader(
            CameraId.SIDE_LEFT, frame_number, frame_number * FRAME_PERIOD_NS, 1993, 21712
        )
        frames.append(Frame(header=header, image=image))
    return frames


def draw_ball(image, frame_number, axes_px=(BALL_DIAMETER_PX // 2, BALL_DIAMETER_PX // 2)):
    """Draw a filled yellow ellipse (a ball, or its blur streak) at the frame's ball centre."""
    u, v = ball_centre(frame_number)
    cv2.ellipse(image, (round(u), round(v)), axes_px, 0, 0, 360, BALL_YELLOW_BGR, -1)


class FindsTheBallTest(unittest.TestCase):
    def test_finds_a_moving_ball_at_its_centre_in_every_frame(self):
        detections = OpenCvBallDetector(SETTINGS).detect(frames_with(draw_ball))
        for frame_number, detection in enumerate(detections):
            with self.subTest(frame_number=frame_number):
                self.assertIsNotNone(detection)
                error_px = np.hypot(*np.subtract(detection.uv, ball_centre(frame_number)))
                self.assertLess(error_px, MAX_CENTRE_ERROR_PX)

    def test_detection_carries_the_frames_camera_and_time(self):
        frames = frames_with(draw_ball)
        detection = OpenCvBallDetector(SETTINGS).detect(frames)[3]
        self.assertEqual(detection.camera_id, CameraId.SIDE_LEFT)
        self.assertEqual(detection.t_ns, frames[3].header.sensor_timestamp_ns)

    def test_finds_the_centre_of_a_short_blur_streak(self):
        def draw_streak(image, frame_number):
            draw_ball(image, frame_number, axes_px=(8, 5))

        detections = OpenCvBallDetector(SETTINGS).detect(frames_with(draw_streak))
        error_px = np.hypot(*np.subtract(detections[5].uv, ball_centre(5)))
        self.assertLess(error_px, MAX_CENTRE_ERROR_PX)

    def test_keeps_each_cameras_frames_apart(self):
        left = frames_with(draw_ball)
        right = [
            replace(frame, header=replace(frame.header, camera_id=CameraId.SIDE_RIGHT))
            for frame in frames_with(lambda image, frame_number: None)
        ]
        detections = OpenCvBallDetector(SETTINGS).detect(left + right)
        self.assertTrue(all(detection is not None for detection in detections[:FRAME_COUNT]))
        self.assertTrue(all(detection is None for detection in detections[FRAME_COUNT:]))


class IgnoresWhatIsNotTheBallTest(unittest.TestCase):
    def detections(self, draw):
        return OpenCvBallDetector(SETTINGS).detect(frames_with(draw))

    def test_nothing_moving_gives_no_ball_even_with_a_still_yellow_sign(self):
        self.assertEqual(self.detections(lambda image, frame_number: None), [None] * FRAME_COUNT)

    def test_a_moving_grey_object_is_not_the_ball(self):
        def draw_grey(image, frame_number):
            u, v = ball_centre(frame_number)
            cv2.circle(image, (round(u), round(v)), BALL_DIAMETER_PX // 2, GREY_BGR, -1)

        self.assertEqual(self.detections(draw_grey), [None] * FRAME_COUNT)

    def test_a_yellow_object_too_big_for_the_ball_is_ignored(self):
        def draw_big(image, frame_number):
            draw_ball(image, frame_number, axes_px=(15, 15))

        self.assertEqual(self.detections(draw_big), [None] * FRAME_COUNT)

    def test_a_long_thin_yellow_streak_is_not_round_enough(self):
        def draw_line(image, frame_number):
            draw_ball(image, frame_number, axes_px=(20, 4))

        self.assertEqual(self.detections(draw_line), [None] * FRAME_COUNT)


class RowTimeTest(unittest.TestCase):
    """#72: with a FrameClock, each ball is timed by its own row on the server clock."""

    def test_without_a_clock_the_time_is_the_sensor_timestamp(self):
        detection = OpenCvBallDetector(SETTINGS).detect(frames_with(draw_ball))[3]
        self.assertEqual(detection.t_ns, 3 * FRAME_PERIOD_NS)

    def test_with_a_clock_the_time_follows_the_balls_row(self):
        line_ns, offset_ns = 21_000, 5_000
        clock = FrameClock({CameraId.SIDE_LEFT: offset_ns}, line_ns)
        detections = OpenCvBallDetector(SETTINGS, clock).detect(frames_with(draw_ball))
        for frame_number in (2, 5, 8):
            detection = detections[frame_number]
            first_row_ns = frame_number * FRAME_PERIOD_NS + offset_ns + 1993 * 1000 // 2
            expected_ns = first_row_ns + detection.uv[1] * line_ns
            with self.subTest(frame=frame_number):
                self.assertAlmostEqual(detection.t_ns, expected_ns, delta=1)
                # and the row is where the ball was drawn
                self.assertAlmostEqual(detection.uv[1], ball_centre(frame_number)[1], delta=1)
