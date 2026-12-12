"""Stage 4 ball: find the ball in each camera frame, behind one interface (architecture §7).

OpenCvBallDetector: pixels that differ from the clip's median background AND are ball yellow,
grouped into blobs; a blob counts if its width is a ball's diameter and it is round enough (a
short blur streak passes, a long one doesn't). The biggest such blob is the ball.
"""

import collections
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from lib.config import BallDetectionSettings
from lib.contracts import BallDetection2D, CameraId, Frame
from server.sync.sync import FrameClock

FOREGROUND = 255


class BallDetector(Protocol):
    """Finds the ball in each frame; OpenCV and WASB detectors are interchangeable."""

    def detect(self, frames: list[Frame]) -> list[BallDetection2D | None]:
        """Return one detection per frame, in the same order, or None where there is no ball."""
        ...


@dataclass(frozen=True)
class Blob:
    """One group of moving ball-coloured pixels."""

    centre_uv: tuple[float, float]
    width_px: int
    length_px: int
    pixel_count: int

    @property
    def roundness(self) -> float:
        """Return the pixel count over a circle as wide as the blob is long: 1 round, low long."""
        return self.pixel_count / (math.pi / 4 * self.length_px**2)


def median_background(images: Sequence[np.ndarray]) -> np.ndarray:
    """Return each pixel's median over the clip: the scene with anything moving removed."""
    return np.median(np.stack(images), axis=0).astype(np.uint8)


def ball_mask(
    image: np.ndarray, background: np.ndarray, settings: BallDetectionSettings
) -> np.ndarray:
    """Return a mask of pixels that changed from the background and are ball yellow."""
    change = cv2.absdiff(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    )
    is_moving = change >= settings.min_background_change
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    is_yellow = cv2.inRange(hsv, np.array(settings.hsv_lower), np.array(settings.hsv_upper)) > 0
    return np.where(is_moving & is_yellow, FOREGROUND, 0).astype(np.uint8)


def blobs_in(mask: np.ndarray) -> list[Blob]:
    """Return every connected group of foreground pixels."""
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    blobs = []
    for label in range(1, count):  # label 0 is the background
        width = stats[label, cv2.CC_STAT_WIDTH]
        height = stats[label, cv2.CC_STAT_HEIGHT]
        blobs.append(
            Blob(
                centre_uv=(float(centroids[label][0]), float(centroids[label][1])),
                width_px=int(min(width, height)),
                length_px=int(max(width, height)),
                pixel_count=int(stats[label, cv2.CC_STAT_AREA]),
            )
        )
    return blobs


def is_ball_shaped(blob: Blob, settings: BallDetectionSettings) -> bool:
    """Return whether the blob is as wide as a ball and round enough to be one."""
    is_ball_wide = settings.min_diameter_px <= blob.width_px <= settings.max_diameter_px
    return is_ball_wide and blob.roundness >= settings.min_roundness


def find_ball(
    frame: Frame,
    background: np.ndarray,
    settings: BallDetectionSettings,
    clock: FrameClock | None = None,
) -> BallDetection2D | None:
    """Return the ball in one frame, or None if no blob is ball-shaped.

    With a clock, t_ns is the server-clock time of the ball's own row (rolling shutter, #72).
    """
    mask = ball_mask(frame.image, background, settings)
    candidates = [blob for blob in blobs_in(mask) if is_ball_shaped(blob, settings)]
    if not candidates:
        return None
    ball = max(candidates, key=lambda blob: blob.pixel_count)
    if clock is None:
        # shortcut: Pi sensor time of the first row; pass a FrameClock for server-clock times.
        t_ns = frame.header.sensor_timestamp_ns
    else:
        t_ns = clock.time_ns(frame.header, ball.centre_uv[1])
    return BallDetection2D(
        camera_id=frame.header.camera_id,
        t_ns=t_ns,
        uv=ball.centre_uv,
        confidence=min(ball.roundness, 1.0),
        blur_vec=None,
    )


class OpenCvBallDetector:
    """BallDetector using background subtraction, a yellow threshold and a size/shape filter."""

    def __init__(self, settings: BallDetectionSettings, clock: FrameClock | None = None):
        self.settings = settings
        self.clock = clock

    def detect(self, frames: list[Frame]) -> list[BallDetection2D | None]:
        """Return the ball in each frame; each camera's clip gets its own median background."""
        images_by_camera: dict[CameraId, list[np.ndarray]] = collections.defaultdict(list)
        for frame in frames:
            images_by_camera[frame.header.camera_id].append(frame.image)
        backgrounds = {
            camera_id: median_background(images) for camera_id, images in images_by_camera.items()
        }
        return [
            find_ball(frame, backgrounds[frame.header.camera_id], self.settings, self.clock)
            for frame in frames
        ]
