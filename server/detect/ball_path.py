"""Keeps the ball model's marks that can be the ball in play: yellow, and on one moving path.

The model also marks hands, faces and lights once the ball has left the picture. A mark is kept
when it carries on the path so far; a new path starts only after START_MARKS marks in a row move
like a ball, so with the ball gone there is no ball rather than the next best thing.
"""

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

FRAMES_PER_S = 46
NS_PER_S = 1_000_000_000
YELLOW_HSV_LOWER, YELLOW_HSV_UPPER = (22, 60, 80), (48, 255, 255)  # OpenCV hue 0-179
YELLOW_REACH_PX = 12  # looked at this far either side of the mark
MIN_YELLOW_PIXELS = 10  # 94% of 963 hand-labelled balls have this many (2026-12-15)
NEAR_PX = 45.0  # a mark this close to where the ball was heading is the ball...
NEAR_SHARE_OF_SPEED = 0.6  # ...plus this share of how far it was moving
MAX_LOST_FRAMES = 5.5  # the path ends once the ball is unseen for longer
MAX_STEP_PX = 250.0  # the ball moves less than this a frame
START_MARKS = 3
MAX_START_GAP_FRAMES = 3.5  # a path being started may miss a frame or two
MIN_START_PX = 12.0  # ...and must get this far: a face or a lamp does not
MAX_STARTS = 12  # possible new paths remembered
EARLIER_RUN = -1


@dataclass(frozen=True)
class Mark:
    """One place the model marked as the ball, in camera-image pixels."""

    uv: tuple[float, float]
    confidence: float


@dataclass(frozen=True)
class PathPoint:
    """A mark, when it was seen (in frames), and its place in the run being looked at."""

    frame: float
    index: int
    mark: Mark


def is_yellow(image: np.ndarray, uv: tuple[float, float]) -> bool:
    """Return True if enough of the picture round uv is tennis-ball yellow."""
    u, v = round(uv[0]), round(uv[1])
    rows = slice(max(v - YELLOW_REACH_PX, 0), max(v + YELLOW_REACH_PX + 1, 0))
    columns = slice(max(u - YELLOW_REACH_PX, 0), max(u + YELLOW_REACH_PX + 1, 0))
    patch = image[rows, columns]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, YELLOW_HSV_LOWER, YELLOW_HSV_UPPER)
    return cv2.countNonZero(yellow) >= MIN_YELLOW_PIXELS


class BallPath:
    """One camera's ball path, carried from one run of frames to the next."""

    def __init__(self):
        self.path: list[PathPoint] = []
        self.starts: list[list[PathPoint]] = []  # possible new paths, e.g. after a hit
        self.last_frame = -math.inf

    def follow(self, times_ns: list[int], marks: list[list[Mark]]) -> list[Mark | None]:
        """Return each frame's ball, or None where no mark is on a ball's path.

        Live runs overlap: a frame followed in an earlier run is not followed again, but is
        answered for here if a new path turns out to have started on it.
        """
        chosen: list[Mark | None] = [None] * len(marks)
        frames = [t_ns * FRAMES_PER_S / NS_PER_S for t_ns in times_ns]
        if frames and frames[-1] < self.last_frame:  # another clip, or the camera's clock restarted
            self.path, self.starts, self.last_frame = [], [], -math.inf
        places = {frame: index for index, frame in enumerate(frames)}
        self.path = placed_in_run(self.path[-2:], places)
        self.starts = [placed_in_run(start, places) for start in self.starts]
        for index, (frame, candidates) in enumerate(zip(frames, marks, strict=True)):
            if frame <= self.last_frame:
                continue
            self.last_frame = frame
            points = [PathPoint(frame, index, mark) for mark in candidates]
            carried_on = self.carry_on(frame, points)
            others = [point for point in points if point is not carried_on]
            on_path = [carried_on] if carried_on else []
            for point in on_path + self.start_again(frame, others):
                if point.index != EARLIER_RUN:
                    chosen[point.index] = point.mark
        return chosen

    def carry_on(self, frame: float, points: list[PathPoint]) -> PathPoint | None:
        """Return the point nearest to where the path was heading, now part of it, or None."""
        if not self.path:
            return None
        expected, speed = heading(self.path, frame)
        ahead = frame - self.path[-1].frame
        nearest = min(points, key=lambda each: math.dist(each.mark.uv, expected), default=None)
        reach = NEAR_PX + NEAR_SHARE_OF_SPEED * speed * ahead
        if nearest is not None and math.dist(nearest.mark.uv, expected) <= reach:
            self.path.append(nearest)
            self.starts = []
            return nearest
        if ahead > MAX_LOST_FRAMES:
            self.path = []
        return None

    def start_again(self, frame: float, points: list[PathPoint]) -> list[PathPoint]:
        """Return the points of a new path once one moves like a ball (a hit turned it), else []."""
        alive = [start for start in self.starts if frame - start[-1].frame <= MAX_START_GAP_FRAMES]
        grown = []
        for point in points:
            grown += [[*start, point] for start in alive if leads_to(start, point)] or [[point]]
        self.starts = sorted(grown + alive, key=len, reverse=True)[:MAX_STARTS]
        for start in self.starts:
            if start[-1].frame == frame and moves_like_a_ball(start):
                self.path, self.starts = start, []
                return start
        return []


def placed_in_run(points: list[PathPoint], places: dict[float, int]) -> list[PathPoint]:
    """Return the points with their frames' places in this run, EARLIER_RUN if not in it."""
    return [replace(point, index=places.get(point.frame, EARLIER_RUN)) for point in points]


def heading(path: list[PathPoint], frame: float) -> tuple[tuple[float, float], float]:
    """Return where the path would be at `frame` going straight on, and its pixels a frame."""
    last = path[-1]
    if len(path) < 2:
        return last.mark.uv, 0.0
    frames = last.frame - path[-2].frame
    du = (last.mark.uv[0] - path[-2].mark.uv[0]) / frames
    dv = (last.mark.uv[1] - path[-2].mark.uv[1]) / frames
    ahead = frame - last.frame
    return (last.mark.uv[0] + du * ahead, last.mark.uv[1] + dv * ahead), math.hypot(du, dv)


def leads_to(start: list[PathPoint], point: PathPoint) -> bool:
    """Return True if the ball could have gone on from `start` to `point`."""
    expected, speed = heading(start, point.frame)
    is_second = len(start) == 1
    step_reach = MAX_STEP_PX * (point.frame - start[-1].frame)
    reach = step_reach if is_second else NEAR_PX + NEAR_SHARE_OF_SPEED * speed
    return math.dist(point.mark.uv, expected) <= reach


def moves_like_a_ball(start: list[PathPoint]) -> bool:
    """Return True once the last START_MARKS marks each moved on, MIN_START_PX in all."""
    last = start[-START_MARKS:]
    if len(last) < START_MARKS:
        return False
    slowest = min(
        math.dist(earlier.mark.uv, later.mark.uv) / (later.frame - earlier.frame)
        for earlier, later in zip(last, last[1:], strict=False)
    )
    gone_px = math.dist(last[0].mark.uv, last[-1].mark.uv)
    return slowest >= MIN_START_PX / (START_MARKS - 1) and gone_px >= MIN_START_PX
