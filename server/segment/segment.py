"""Stage 3: find each serve in the stream and cut a clip around it (architecture §7, #18).

A cheap watcher, so the heavy stages (ball detector, pose, fit) only run on 1-2 s per serve:

1. Only the box behind the service line is watched (floor up to roi_height_m), projected into
   each camera's image with its pose, on frames shrunk by `downscale`.
2. Each frame, the ball is the biggest ball-shaped yellow blob that differs from a running
   background (stage 4's colour/shape filter), so a ball lying still doesn't count.
3. A serve starts with a drop then a bounce: the ball moves down the image min_fall_frames
   running, then up min_rise_frames running. Carrying or rolling a ball rarely does that.
4. It ends when the ball has left the box (crossed the service line after the hit) for
   end_missing_frames, or max_serve_s after the drop.

Either camera can trigger; triggers within merge_s are one serve. Each serve's clip runs from
seconds_before_drop before the drop to seconds_after_service_line after the end, from both
cameras:
    python main.py segment data/sessions/<session> --out data/serves
"""

import argparse
import dataclasses
import math
import pathlib
from collections.abc import Iterable

import cv2
import numpy as np

from calib.pose import in_view, project
from common.config import (
    BallDetectionSettings,
    CameraConfig,
    CourtConfig,
    SegmentationSettings,
    load_camera_configs,
    load_court_config,
    load_judge_config,
)
from common.contracts import CameraId, Frame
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


def merge(
    serves: dict[CameraId, list[tuple[int, int]]],
    offsets_ns: dict[CameraId, int],
    settings: SegmentationSettings,
) -> list[dict[CameraId, tuple[int, int]]]:
    """One clip window per serve, per camera on its own clock, from every camera's triggers.

    Triggers go onto the server clock (offsets from stage 2), merge when within merge_s, and the
    window is padded by seconds_before_drop / seconds_after_service_line.
    """
    events = sorted(
        (d + offsets_ns[c], e + offsets_ns[c]) for c, ss in serves.items() for d, e in ss
    )
    merged: list[list[int]] = []
    for d, e in events:
        if merged and d - merged[-1][1] <= settings.merge_s * NS_PER_S:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([d, e])
    before = round(settings.seconds_before_drop * NS_PER_S)
    after = round(settings.seconds_after_service_line * NS_PER_S)
    return [
        {c: (d - before - offsets_ns[c], e + after - offsets_ns[c]) for c in offsets_ns}
        for d, e in merged
    ]


def find_serves(
    frames: Iterable[Frame],
    cameras: dict[CameraId, CameraConfig],
    court: CourtConfig,
    ball: BallDetectionSettings,
    settings: SegmentationSettings,
    offsets_ns: dict[CameraId, int] | None = None,
) -> list[dict[CameraId, tuple[int, int]]]:
    """Run a watcher per camera over the stream; return one clip window per serve.

    Each Pi's sensor clock counts from its own boot, so cameras can be hours apart. Without
    offsets (stage 2's need a Pi clock sample a server session doesn't have yet) they are
    estimated from arrival order: frames arriving together were captured within a few ms, so
    the median timestamp difference to the reference camera's latest frame is the offset.
    ponytail: tens of ms accurate, plenty for merge_s and 0.5 s padding; not for 3D sync.
    """
    last_ns: dict[CameraId, int] = {}
    differences: dict[CameraId, list[int]] = {cam: [] for cam in cameras}
    ref = sorted(cameras)[0]
    watchers = {
        cam: ServeWatcher(
            roi_mask(c, court, settings.roi_height_m, settings.downscale), ball, settings
        )
        for cam, c in cameras.items()
    }
    for frame in frames:
        cam, t = frame.header.camera_id, frame.header.sensor_timestamp_ns
        if cam not in watchers:
            continue
        watchers[cam].feed(frame)
        last_ns[cam] = t
        if ref in last_ns:
            differences[cam].append(last_ns[ref] - t)
    for w in watchers.values():
        w.finish()
    if offsets_ns is None:
        offsets_ns = {c: int(np.median(d)) if d else 0 for c, d in differences.items()}
    return merge({c: w.serves for c, w in watchers.items()}, offsets_ns, settings)


def main():
    p = argparse.ArgumentParser(description="Stage 3: find serves and cut a clip for each")
    p.add_argument("session", type=pathlib.Path, help="a recorded session folder (ingest output)")
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/serves"))
    args = p.parse_args()
    config = load_judge_config()

    from calib.lens import frames_from  # pulls in ingest/PyAV only when run
    from server.publish.store import save_replay_clip

    windows = find_serves(
        frames_from(args.session),
        load_camera_configs(),
        load_court_config(),
        config.ball_detection,
        config.segmentation,
    )
    for i, window in enumerate(windows, 1):
        folder = args.out / f"{args.session.name}_serve{i:03d}"
        save_replay_clip(args.session, folder, window)
        spans = ", ".join(f"{c} {(e - s) / NS_PER_S:.2f} s" for c, (s, e) in window.items())
        print(f"serve {i}: {folder} ({spans})")
    print(f"{len(windows)} serve(s) found")


if __name__ == "__main__":
    main()
