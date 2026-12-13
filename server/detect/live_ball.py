"""The ball on the live camera pictures: WASB on every frame it can, drawn as a fading trail.

The trail is the last TRAIL_S of sightings, coloured by speed (blue slow, red fast) and fading
with age; a ring and score mark the newest. The live judge reads the same sightings.
Needs torch: uv sync installs it.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from lib.contracts import BallDetection2D
from server.detect.live import LiveDetector
from server.ingest.feeds import CameraFeeds

YELLOW = (40, 240, 200)  # BGR
MARK_RADIUS_PX = 16
NS_PER_S = 1_000_000_000
TRAIL_S = 0.75
GAP_S = 0.25  # no sighting for this long breaks the line (a lost ball); runs are ~0.17 s apart
TOO_FAST_PX_S = 8000.0  # a jump faster than this is a false sighting, not the ball: no line
FASTEST_PX_S = 3000.0  # full-size frame pixels a second drawn red; tune to the serve speeds seen


@dataclass(frozen=True)
class Trail:
    """One camera's ball sightings of the last TRAIL_S, oldest first."""

    sightings: tuple[BallDetection2D, ...]
    now_ns: int  # sensor time of the newest frame looked at


def grown(trail: list[BallDetection2D], found, now_ns: int) -> list[BallDetection2D]:
    """`trail` plus the new sightings in `found` (None where no ball), minus those over TRAIL_S.

    A sighting after now_ns is from before the camera's clock restarted (its Pi rebooted): kept,
    every new sighting looked older than it and was dropped, and drawing it failed (2026-12-13).
    """

    def recent(sightings):
        return [each for each in sightings if 0 <= now_ns - each.t_ns <= TRAIL_S * NS_PER_S]

    trail = recent(trail)
    last_ns = trail[-1].t_ns if trail else -1
    return recent(trail + [each for each in found if each is not None and each.t_ns > last_ns])


def speed_colour(px_per_s: float) -> tuple[int, int, int]:
    """BGR from blue (still) through green and yellow to red (FASTEST_PX_S or more)."""
    hue = round(120 * (1 - min(px_per_s / FASTEST_PX_S, 1.0)))  # OpenCV hue: 120 blue, 0 red
    bgr = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(each) for each in bgr)


def blend_line(picture, a, b, colour, thickness, opacity):
    """A see-through line from a to b; blends only the line's own box, so it costs microseconds."""
    height, width = picture.shape[:2]
    x0, y0 = max(min(a[0], b[0]) - thickness, 0), max(min(a[1], b[1]) - thickness, 0)
    x1 = min(max(a[0], b[0]) + thickness + 1, width)
    y1 = min(max(a[1], b[1]) + thickness + 1, height)
    if x0 >= x1 or y0 >= y1:
        return
    box = picture[y0:y1, x0:x1]
    line = box.copy()
    cv2.line(line, (a[0] - x0, a[1] - y0), (b[0] - x0, b[1] - y0), colour, thickness, cv2.LINE_AA)
    box[:] = cv2.addWeighted(line, opacity, box, 1 - opacity, 0)


def draw_ball(picture, trail: Trail, scale):
    """The trail and a ring round the newest ball, on a picture `scale` times the frame size."""

    def at(sighting):
        return (round(sighting.uv[0] * scale), round(sighting.uv[1] * scale))

    for older, newer in zip(trail.sightings, trail.sightings[1:], strict=False):
        gap_s = (newer.t_ns - older.t_ns) / NS_PER_S
        a, b = at(older), at(newer)
        speed = math.dist(older.uv, newer.uv) / gap_s
        if gap_s > GAP_S or speed > TOO_FAST_PX_S or math.dist(a, b) < 2:  # gap, jump or still
            continue
        fade = max(1 - (trail.now_ns - newer.t_ns) / (TRAIL_S * NS_PER_S), 0.0)
        colour = speed_colour(speed)
        blend_line(picture, a, b, colour, 2 + round(4 * fade), 0.2 + 0.8 * fade)
    newest = trail.sightings[-1]
    if trail.now_ns - newest.t_ns > GAP_S * NS_PER_S:
        return  # the ball is not in the picture now: only its trail
    centre = at(newest)
    cv2.circle(picture, centre, MARK_RADIUS_PX, YELLOW, 2, cv2.LINE_AA)
    label = (centre[0] + MARK_RADIUS_PX + 4, centre[1] + 6)
    cv2.putText(
        picture, f"{newest.confidence:.2f}", label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2
    )


def start(feeds: CameraFeeds) -> LiveDetector:
    """WASB watching every camera, one network per camera thread."""
    # torch is an optional extra, so it loads only when a screen asks for the ball.
    from server.detect.wasb import (
        FINETUNED_WEIGHTS,
        fastest_torch_device,
        finetuned_detector,
        has_neural_engine,
    )
    from server.detect.wasb_network import FRAMES_IN

    if not FINETUNED_WEIGHTS.exists():  # fail on the first request, before any thread starts
        raise FileNotFoundError(f"WASB weights not found at {FINETUNED_WEIGHTS}")
    device = "neural_engine" if has_neural_engine() else fastest_torch_device()

    def make_finder(side):
        """This camera's WASB: the frames since its last run -> the camera's Trail, or None."""
        detector, trail = finetuned_detector(device), []

        def find(frames):
            nonlocal trail
            trail = grown(trail, detector.detect(frames), frames[-1].header.sensor_timestamp_ns)
            return Trail(tuple(trail), frames[-1].header.sensor_timestamp_ns) if trail else None

        return find

    return LiveDetector(feeds, make_finder, draw_ball, frames_in=FRAMES_IN)
