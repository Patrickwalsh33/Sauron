import dataclasses
import math

import cv2
import numpy as np

from lib.camera import in_view, project
from lib.config import (
    BallDetectionSettings,
    CameraConfig,
    CourtConfig,
    SegmentationSettings,
)
from lib.contracts import Frame
from server.detect.ball import blobs_in, is_ball_shaped

NS_PER_S = 1_000_000_000


def roi_mask(camera: CameraConfig, court: CourtConfig, height_m: float, scale: int) -> np.ndarray:
    """Image mask (downscaled) of the box behind the service line, floor to height_m."""
    half, svc = court.width_m / 2, court.service_line_y_m
    grid = np.stack(
        np.meshgrid(
            np.linspace(-half, half, 41), np.linspace(0, svc, 21), np.linspace(0, height_m, 11)
        ),
        axis=-1,
    ).reshape(-1, 3)
    grid = grid[in_view(camera, grid, margin=0.02)]  # distorted projection folds far points back
    shape = (camera.image_height_px // scale, camera.image_width_px // scale)
    mask = np.zeros(shape, np.uint8)
    if len(grid) >= 3:
        pts = (project(camera, grid) / scale).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    return mask


def scaled(ball: BallDetectionSettings, scale: int) -> BallDetectionSettings:
    return dataclasses.replace(
        ball,
        min_diameter_px=max(1, math.floor(ball.min_diameter_px / scale)),
        max_diameter_px=math.ceil(ball.max_diameter_px / scale),
    )


class ServeWatcher:
    """One camera's trigger. feed() each frame; finished serves collect in .serves as
    (drop_ns, end_ns) on that camera's own sensor clock."""

    def __init__(self, mask, ball: BallDetectionSettings, settings: SegmentationSettings):
        self.mask, self.settings = mask, settings
        self.ball = scaled(ball, settings.downscale)
        self.background = None
        self.serves: list[tuple[int, int]] = []
        self.track: list[tuple[int, float]] = []  # (t_ns, v) of consecutive sightings
        self.drop_ns = None  # set while a serve is in progress
        self.last_seen_ns = None
        self.missing = 0

    def ball_v(self, image) -> float | None:
        s = self.settings
        small = cv2.resize(
            image, (self.mask.shape[1], self.mask.shape[0]), interpolation=cv2.INTER_AREA
        )
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self.background is None:
            self.background = grey.copy()
        moving = cv2.absdiff(grey, self.background) >= self.ball.min_background_change
        cv2.accumulateWeighted(grey, self.background, s.background_rate)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, np.array(self.ball.hsv_lower), np.array(self.ball.hsv_upper)) > 0
        fg = np.where(moving & yellow & (self.mask > 0), 255, 0).astype(np.uint8)
        blobs = [b for b in blobs_in(fg) if is_ball_shaped(b, self.ball)]
        return max(blobs, key=lambda b: b.pixel_count).centre_uv[1] if blobs else None

    def feed(self, frame: Frame):
        s = self.settings
        t = frame.header.sensor_timestamp_ns
        v = self.ball_v(frame.image)
        if self.drop_ns is not None:  # serve in progress: wait for the ball to leave the box
            self.missing = 0 if v is not None else self.missing + 1
            if v is not None:
                self.last_seen_ns = t
            if self.missing >= s.end_missing_frames or t - self.drop_ns > s.max_serve_s * NS_PER_S:
                self.serves.append((self.drop_ns, self.last_seen_ns))
                self.drop_ns, self.track = None, []
            return
        if v is None:
            self.track = []
            return
        self.track.append((t, v))
        if self.bounced():
            self.drop_ns, self.last_seen_ns, self.missing = self.drop_start(), t, 0

    def bounced(self) -> bool:
        """The last min_rise_frames moved up, after at least min_fall_frames moving down."""
        s = self.settings
        steps = np.diff([v for _, v in self.track])
        rise, fall = (
            steps[len(steps) - s.min_rise_frames :],
            steps[: len(steps) - s.min_rise_frames],
        )
        if len(rise) < s.min_rise_frames or not (rise < 0).all():
            return False
        falling = 0
        for d in fall[::-1]:  # count the falling run just before the rise
            if d < s.min_fall_px:
                break
            falling += 1
        return falling >= s.min_fall_frames

    def drop_start(self) -> int:
        """Time the ball started falling: back through every downward step, since the first
        frames after the release move less than min_fall_px. Still ~4 frames late: a ball held
        still fades into the background and isn't seen as moving until it clears its own ghost.
        seconds_before_drop covers that."""
        steps = np.diff([v for _, v in self.track])[: -self.settings.min_rise_frames]
        i = len(steps)
        while i > 0 and steps[i - 1] > 0:
            i -= 1
        return self.track[i][0]

    def finish(self):
        """End of the stream: close a serve still in progress."""
        if self.drop_ns is not None:
            self.serves.append((self.drop_ns, self.last_seen_ns))
            self.drop_ns = None
