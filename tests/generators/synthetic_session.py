"""Synthetic recorded session: a synthetic serve drawn as a yellow ball and saved as real H.264.

The folder has the same layout ingest records, so the whole offline pipeline can run on it.
"""

import pathlib
from dataclasses import dataclass

import av
import cv2
import numpy as np

from lib.camera import project
from lib.config import CameraConfig
from lib.contracts import CameraId, FrameHeader, FrameMessage
from server.ingest.ingest import SessionRecorder
from tests.generators.synthetic_serve import (
    CaptureSettings,
    ServeScenario,
    frame_times_ns,
    planned_cameras,
    position_on_path,
    true_path,
)

BALL_RADIUS_M = 0.0325
BALL_HSV = (32, 220, 230)
COURT_BGR = (120, 90, 40)
EXPOSURE_US = 1800
FRAME_DURATION_US = 21739
SUBPIXEL_BITS = 4
NANOSECONDS_PER_MICROSECOND = 1000
# Each Pi's sensor clock counts from its own boot, so the two cameras start far apart.
PI_CLOCK_START_NS = {CameraId.SIDE_LEFT: 5_000_000_000_000, CameraId.SIDE_RIGHT: 9_123_000_000_000}


@dataclass(frozen=True)
class SessionTiming:
    """How long the still ball is shown before the serve, and how long the video runs after."""

    seconds_before_release: float = 1.0
    seconds_after_serve: float = 0.6


DEFAULT_TIMING = SessionTiming()


def ball_bgr() -> tuple[int, int, int]:
    """Return the padel-ball yellow in OpenCV's BGR order."""
    hsv_pixel = np.uint8([[BALL_HSV]])
    return tuple(int(channel) for channel in cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0, 0])


def draw_ball(image: np.ndarray, camera: CameraConfig, ball_m: np.ndarray) -> None:
    """Draw the ball at its projected size and position, if it is in front of the camera."""
    depth_m = (camera.rotation_matrix @ ball_m + camera.translation_m)[2]
    if depth_m <= 0.1:
        return
    u, v = project(camera, ball_m)[0]
    radius_px = camera.camera_matrix[0, 0] * BALL_RADIUS_M / depth_m
    scale = 2**SUBPIXEL_BITS
    centre = (round(u * scale), round(v * scale))
    cv2.circle(image, centre, round(radius_px * scale), ball_bgr(), -1, cv2.LINE_AA, SUBPIXEL_BITS)


def h264_encoder(camera: CameraConfig) -> av.CodecContext:
    """Return an H.264 encoder that gives exactly one packet per frame, as the Pi does."""
    encoder = av.CodecContext.create("libx264", "w")
    encoder.width, encoder.height = camera.image_width_px, camera.image_height_px
    encoder.pix_fmt = "yuv420p"
    encoder.options = {"tune": "zerolatency", "preset": "ultrafast", "bframes": "0", "g": "46"}
    return encoder


def camera_messages(
    camera: CameraConfig, frame_times: list[int], ball_at
) -> list[tuple[int, FrameMessage]]:
    """Return each frame of one camera as (true time, encoded message) with Pi-clock headers."""
    encoder = h264_encoder(camera)
    background = np.full((camera.image_height_px, camera.image_width_px, 3), COURT_BGR, np.uint8)
    messages = []
    for frame_number, t_ns in enumerate(frame_times):
        image = background.copy()
        ball_m = ball_at(t_ns)
        if ball_m is not None:
            draw_ball(image, camera, ball_m)
        packets = encoder.encode(av.VideoFrame.from_ndarray(image, format="bgr24"))
        exposure_start_ns = t_ns - EXPOSURE_US * NANOSECONDS_PER_MICROSECOND // 2
        header = FrameHeader(
            camera.camera_id,
            frame_number,
            exposure_start_ns + PI_CLOCK_START_NS[camera.camera_id],
            EXPOSURE_US,
            FRAME_DURATION_US,
        )
        messages.append((t_ns, FrameMessage(header, b"".join(bytes(packet) for packet in packets))))
    return messages


def write_synthetic_session(
    folder: pathlib.Path,
    scenario: ServeScenario,
    settings: CaptureSettings,
    timing: SessionTiming = DEFAULT_TIMING,
) -> pathlib.Path:
    """Record the serve from both planned cameras into folder, in live arrival order."""
    segments, held_pieces = true_path(scenario)
    serve_start_ns, serve_end_ns = segments[0].t_start_ns, segments[-1].t_end_ns
    release_m = np.array(scenario.release_position_m)

    def ball_at(t_ns: int) -> np.ndarray | None:
        if t_ns < serve_start_ns:
            return release_m
        if t_ns > serve_end_ns:
            return None
        return position_on_path(segments, held_pieces, t_ns)

    first_ns = serve_start_ns - round(timing.seconds_before_release * 1e9)
    last_ns = serve_end_ns + round(timing.seconds_after_serve * 1e9)
    offsets_frames = {CameraId.SIDE_LEFT: 0.0, CameraId.SIDE_RIGHT: 0.5}
    messages = []
    for camera_id, camera in planned_cameras(settings.focal_length_px).items():
        frame_times = frame_times_ns(first_ns, last_ns, settings, offsets_frames[camera_id])
        messages += camera_messages(camera, frame_times, ball_at)
    recorder = SessionRecorder(folder)
    for _, message in sorted(messages, key=lambda timed: timed[0]):
        recorder.write(message)
    recorder.close({})
    return folder
