"""Finds the racket hit as the ball's velocity jumping after the bounce: the 3D path is split
where two gravity curves fit far better than one. A hit changes the ball's speed by several m/s
and the sightings are only a few cm off, so no sighting needs a precise fit."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from lib.ballistics import NANOSECONDS_PER_SECOND
from lib.config import VelocityJumpSettings
from lib.contracts import BallDetection2D, CameraId, Contact, ContactMethod
from lib.geometry import triangulate
from server.fuse.track_split import Z_AXIS

GRAVITY_M_PER_S2 = np.array([0.0, 0.0, -9.81])
MEETING_STEPS = 41  # times tried between the sightings either side of the hit


@dataclass(frozen=True, eq=False)
class BallPath:
    """The ball in 3D at each moment both cameras saw it, in time order."""

    times_ns: np.ndarray  # n
    positions_m: np.ndarray  # n x 3


@dataclass(frozen=True, eq=False)
class VelocityJump:
    """The hit: where the path splits, and how sharply the velocity changes there."""

    t_ns: int
    position_m: np.ndarray
    jump_m_per_s: float
    fit_gain: float  # how many times better two gravity curves fit than one
    position_sigma_m: float


def max_miss_px(cameras: list[np.ndarray], point_m: np.ndarray, pixels: list) -> float:
    """Return how far the 3D point lands from the farther of the pixels it was triangulated from."""
    projected = [camera @ np.append(point_m, 1.0) for camera in cameras]
    misses = [
        np.hypot(*(each[:2] / each[2] - np.asarray(pixel)))
        for each, pixel in zip(projected, pixels, strict=True)
    ]
    return float(max(misses))


def pixel_at(sightings: Sequence[BallDetection2D], t_ns: int, max_gap_ns: int):
    """Return the camera's ball pixel at t_ns, between its sightings either side; None if none."""
    times = [sighting.t_ns for sighting in sightings]
    after = int(np.searchsorted(times, t_ns))
    if after == 0 or after == len(sightings):
        return None
    before_sighting, after_sighting = sightings[after - 1], sightings[after]
    if after_sighting.t_ns - before_sighting.t_ns > max_gap_ns:
        return None
    share = (t_ns - before_sighting.t_ns) / (after_sighting.t_ns - before_sighting.t_ns)
    return np.asarray(before_sighting.uv) * (1 - share) + np.asarray(after_sighting.uv) * share


def ball_path(
    detections: Sequence[BallDetection2D],
    projections: Mapping[CameraId, np.ndarray],
    settings: VelocityJumpSettings,
) -> BallPath:
    """Return the ball in 3D at each of the first camera's sightings the other camera also saw;
    a pair that lands far from either pixel is two different things and is left out."""
    by_camera = {camera_id: [] for camera_id in sorted(projections)}
    for detection in sorted(detections, key=lambda each: each.t_ns):
        by_camera.setdefault(detection.camera_id, []).append(detection)
    (first_id, first), (second_id, second) = list(by_camera.items())[:2]
    max_gap_ns = round(settings.max_pair_gap_s * NANOSECONDS_PER_SECOND)
    times, positions = [], []
    for sighting in first:
        other_pixel = pixel_at(second, sighting.t_ns, max_gap_ns)
        if other_pixel is None:
            continue
        cameras = [projections[first_id], projections[second_id]]
        point_m = triangulate(cameras, [sighting.uv, tuple(other_pixel)])
        if max_miss_px(cameras, point_m, [sighting.uv, other_pixel]) <= settings.max_pair_miss_px:
            times.append(sighting.t_ns)
            positions.append(point_m)
    path = BallPath(np.array(times, dtype=np.int64), np.array(positions).reshape(-1, 3))
    return without_impossible_jumps(path, settings.max_ball_speed_m_per_s)


def without_impossible_jumps(path: BallPath, max_speed_m_per_s: float) -> BallPath:
    """Drop each point the ball would need to outrun max_speed_m_per_s to reach from both its
    neighbours: a wrong pair. A real point always has one neighbour it is close to."""
    if len(path.times_ns) < 2:
        return path
    seconds = np.diff(path.times_ns) / NANOSECONDS_PER_SECOND
    speeds = np.linalg.norm(np.diff(path.positions_m, axis=0), axis=1) / seconds
    too_fast = speeds > max_speed_m_per_s
    from_before = np.concatenate([[True], too_fast])  # nothing before the first point
    to_after = np.concatenate([too_fast, [True]])
    keep = ~(from_before & to_after)
    return BallPath(path.times_ns[keep], path.positions_m[keep])


def bounce_index(path: BallPath, settings: VelocityJumpSettings) -> int | None:
    """Return the first lowest point the ball fell at least min_fall_m to; None without one."""
    heights = path.positions_m[:, Z_AXIS]
    for index in range(1, len(heights) - 1):
        is_lowest = heights[index - 1] > heights[index] < heights[index + 1]
        if is_lowest and heights[:index].max() - heights[index] >= settings.min_fall_m:
            return index
    return None


@dataclass(frozen=True, eq=False)
class GravityCurve:
    """The best free flight (gravity only) through some points, and how far they sit off it."""

    start_ns: int
    start_m: np.ndarray
    velocity_m_per_s: np.ndarray  # at start_ns
    squared_error: float

    def position_at(self, t_ns: float) -> np.ndarray:
        """Return where the curve has the ball at t_ns."""
        seconds = (t_ns - self.start_ns) / NANOSECONDS_PER_SECOND
        return self.start_m + self.velocity_m_per_s * seconds + 0.5 * GRAVITY_M_PER_S2 * seconds**2

    def velocity_at(self, t_ns: float) -> np.ndarray:
        """Return the ball's velocity on the curve at t_ns."""
        seconds = (t_ns - self.start_ns) / NANOSECONDS_PER_SECOND
        return self.velocity_m_per_s + GRAVITY_M_PER_S2 * seconds


@dataclass(frozen=True, eq=False)
class Split:
    """The path cut in two flights at one sighting."""

    index: int
    before: GravityCurve
    after: GravityCurve
    fit_gain: float


def gravity_fit(times_ns: np.ndarray, positions_m: np.ndarray) -> GravityCurve:
    """Return the gravity curve closest to the points (least squares)."""
    seconds = (times_ns - times_ns[0]) / NANOSECONDS_PER_SECOND
    without_gravity = positions_m - 0.5 * GRAVITY_M_PER_S2 * seconds[:, None] ** 2
    design = np.stack([np.ones_like(seconds), seconds], axis=1)
    (start_m, velocity_m_per_s), *_ = np.linalg.lstsq(design, without_gravity, rcond=None)
    fitted = design @ np.stack([start_m, velocity_m_per_s])
    squared_error = float(((fitted - without_gravity) ** 2).sum())
    return GravityCurve(int(times_ns[0]), start_m, velocity_m_per_s, squared_error)


def best_split(
    path: BallPath, settings: VelocityJumpSettings, near_ns: int | None = None, window_ns: int = 0
) -> Split | None:
    """Return the split where two gravity curves fit the path best; None if too short to split.
    With near_ns, only splits within window_ns of it are tried."""
    edge = settings.min_points_each_side
    if len(path.times_ns) < 2 * edge:
        return None
    one_curve = gravity_fit(path.times_ns, path.positions_m).squared_error
    splits = [
        Split(
            index,
            gravity_fit(path.times_ns[: index + 1], path.positions_m[: index + 1]),
            gravity_fit(path.times_ns[index:], path.positions_m[index:]),
            0.0,
        )
        for index in range(edge - 1, len(path.times_ns) - edge + 1)
        if near_ns is None or abs(int(path.times_ns[index]) - near_ns) <= window_ns
    ]
    if not splits:
        return None
    best = min(splits, key=lambda split: split.before.squared_error + split.after.squared_error)
    two_curves = best.before.squared_error + best.after.squared_error
    return replace(best, fit_gain=one_curve / max(two_curves, 1e-12))


def meeting_ns(split: Split, path: BallPath) -> float:
    """Return when the two curves pass closest, between the sightings either side of the split."""
    earliest = path.times_ns[max(split.index - 1, 0)]
    latest = path.times_ns[min(split.index + 1, len(path.times_ns) - 1)]
    candidates = np.linspace(earliest, latest, MEETING_STEPS)
    gaps = [
        np.linalg.norm(split.before.position_at(t_ns) - split.after.position_at(t_ns))
        for t_ns in candidates
    ]
    return float(candidates[int(np.argmin(gaps))])


def find_velocity_jump(
    detections: Sequence[BallDetection2D],
    projections: Mapping[CameraId, np.ndarray],
    settings: VelocityJumpSettings,
    bounce_ns: int | None = None,
    near_ns: int | None = None,
    window_ns: int = 0,
) -> VelocityJump | None:
    """Return the hit after the bounce, or None without a bounce or a sharp enough jump.

    bounce_ns and near_ns come from the serve state machine (in the pictures): the path is taken
    from the bounce it saw, and the split looked for within window_ns of its contact, so the
    bounce itself can't be taken for the hit. Without them, the lowest point is the bounce.
    """
    path = ball_path(detections, projections, settings)
    if bounce_ns is None:
        bounce = bounce_index(path, settings)
    else:
        bounce = int(np.searchsorted(path.times_ns, bounce_ns))
    if bounce is None:
        return None
    after_bounce = BallPath(path.times_ns[bounce:], path.positions_m[bounce:])
    split = best_split(after_bounce, settings, near_ns, window_ns)
    if split is None:
        return None
    t_ns = meeting_ns(split, after_bounce)
    jump = split.after.velocity_at(t_ns) - split.before.velocity_at(t_ns)
    jump_m_per_s = float(np.linalg.norm(jump))
    if jump_m_per_s < settings.min_jump_m_per_s or split.fit_gain < settings.min_fit_gain:
        return None
    position_m = (split.before.position_at(t_ns) + split.after.position_at(t_ns)) / 2
    two_curves = split.before.squared_error + split.after.squared_error
    sigma_m = float(np.sqrt(two_curves / after_bounce.positions_m.size))  # rms per coordinate
    return VelocityJump(round(t_ns), position_m, jump_m_per_s, split.fit_gain, sigma_m)


def contact_at_jump(jump: VelocityJump) -> Contact:
    """Return the contact the velocity jump marks: where the flights before and after meet."""
    return Contact(
        t_ns=jump.t_ns,
        position=jump.position_m,
        height_m=float(jump.position_m[Z_AXIS]),
        height_sigma_m=jump.position_sigma_m,
        method=ContactMethod.VELOCITY_JUMP,
    )


FRAME_NS = 21_712_000  # one frame at 46 fps
SEEN_HIT_MAX_GAP_NS = 3 * FRAME_NS  # the ball is blurred at the hit: a frame or two may lack it
TRIANGULATION_SIGMA_M = 0.02  # the cameras' sight lines meet within ~5 cm (2026-12-13)


def contact_at_seen_hit(
    detections: Sequence[BallDetection2D],
    projections: Mapping[CameraId, np.ndarray],
    t_ns: int,
    settings: VelocityJumpSettings,
) -> Contact | None:
    """Return the ball triangulated where the serve state machines put the hit, or None if a
    camera lacks it then. The measure when 3D shows no clear velocity jump (2026-12-13: both
    cameras saw the serve in time, but the 3D path was too flat to show one). Its sigma is how
    far the height moves in the frame before the hit, plus the triangulation's: the ball is
    where it was a moment before, while the frame after has it flying off at speed."""
    by_camera = {camera_id: [] for camera_id in sorted(projections)}
    for detection in sorted(detections, key=lambda each: each.t_ns):
        by_camera.setdefault(detection.camera_id, []).append(detection)
    camera_ids = sorted(projections)[:2]
    cameras = [projections[camera_id] for camera_id in camera_ids]
    points = []
    for offset_ns in (-FRAME_NS, 0):
        pixels = [
            pixel_at(by_camera[camera_id], t_ns + offset_ns, SEEN_HIT_MAX_GAP_NS)
            for camera_id in camera_ids
        ]
        if any(pixel is None for pixel in pixels):
            return None
        point_m = triangulate(cameras, [tuple(pixel) for pixel in pixels])
        if max_miss_px(cameras, point_m, pixels) > settings.max_pair_miss_px:
            return None  # the cameras saw two different things
        points.append(point_m)
    heights = [float(point[Z_AXIS]) for point in points]
    return Contact(
        t_ns=t_ns,
        position=points[1],
        height_m=heights[1],
        height_sigma_m=abs(heights[1] - heights[0]) + TRIANGULATION_SIGMA_M,
        method=ContactMethod.SEEN_HIT,
    )
