from dataclasses import dataclass

import numpy as np

from lib.ballistics import NANOSECONDS_PER_SECOND, position_at, velocity_at
from lib.config import HitRuleSettings
from lib.contracts import BallDetection2D, CameraId, SegmentKind
from lib.geometry import distance_to_sight_line_m
from server.fuse.ballistic_fit import BallFit
from server.fuse.track_split import (
    Z_AXIS,
    BreakKind,
    TrackBreak,
    TrackSplit,
    horizontal_speed_gain_m_per_s,
)


@dataclass(frozen=True, eq=False)
class Strike:
    """A post-bounce flight that ends with the ball leaving its path sharply, as a racket does."""

    post_bounce_index: int
    hit_break: TrackBreak
    first_detection_after_ns: int
    speed_change_m_per_s: float


def detections_after(track: TrackSplit, t_ns: int) -> list[BallDetection2D]:
    """Return every detection after t_ns, fitted into a later flight or not, in time order."""
    later = [detection for detection in track.unfitted_detections if detection.t_ns > t_ns]
    for fit in track.segments:
        later += [detection for detection in fit.inliers + fit.outliers if detection.t_ns > t_ns]
    return sorted(later, key=lambda detection: detection.t_ns)


def outgoing_flight(track: TrackSplit, post_bounce_index: int) -> BallFit | None:
    """Return the flight after the hit if both cameras saw enough of it to fit, else None."""
    next_index = post_bounce_index + 1
    if next_index < len(track.segments):
        candidate = track.segments[next_index]
        if candidate.segment.kind is SegmentKind.OUTGOING:
            return candidate
    return None


def first_two_sightings_by_camera(
    later: list[BallDetection2D], settings: HitRuleSettings
) -> dict[CameraId, list[BallDetection2D]]:
    """Return up to the first two detections per camera soon after the post-bounce flight."""
    window_end_ns = later[0].t_ns + settings.strike_window_s * NANOSECONDS_PER_SECOND
    sightings: dict[CameraId, list[BallDetection2D]] = {}
    for detection in later:
        camera_sightings = sightings.setdefault(detection.camera_id, [])
        if detection.t_ns <= window_end_ns and len(camera_sightings) < 2:
            camera_sightings.append(detection)
    return sightings


def separation_speed_m_per_s(
    post_bounce: BallFit,
    later: list[BallDetection2D],
    projections: dict[CameraId, np.ndarray],
    settings: HitRuleSettings,
) -> float | None:
    """Return how fast the ball moves away from the post-bounce curve just after it ends.

    Each sighting puts the ball on its camera's line of sight; between a camera's first two
    sightings, the growth of that line's distance from the curve over the time between them is
    how fast the ball leaves the curve, whenever the change happened. None without two sightings
    from any camera.
    """
    speeds = []
    for camera_id, sightings in first_two_sightings_by_camera(later, settings).items():
        if len(sightings) < 2:
            continue
        distances_m = [
            distance_to_sight_line_m(
                projections[camera_id], sighting.uv, position_at(post_bounce.segment, sighting.t_ns)
            )
            for sighting in sightings
        ]
        seconds_between = (sightings[1].t_ns - sightings[0].t_ns) / NANOSECONDS_PER_SECOND
        speeds.append((distances_m[1] - distances_m[0]) / seconds_between)
    return max(speeds) if speeds else None


def speed_gain_m_per_s(earlier: BallFit, later: BallFit) -> float:
    """Return the speed across the floor gained from the end of one flight to the next."""
    return horizontal_speed_gain_m_per_s(
        velocity_at(earlier.segment, earlier.segment.t_end_ns),
        velocity_at(later.segment, later.segment.t_start_ns),
    )


def ends_on_the_floor(track: TrackSplit, index: int, max_bounce_height_m: float) -> bool:
    """Return whether the flight at index ends in a bounce rather than in the air."""
    if index < len(track.breaks):
        return track.breaks[index].kind is BreakKind.BOUNCE
    end = track.segments[index].segment
    return position_at(end, end.t_end_ns)[Z_AXIS] <= max_bounce_height_m


def strike_speed_m_per_s(
    track: TrackSplit,
    index: int,
    projections: dict[CameraId, np.ndarray],
    settings: HitRuleSettings,
) -> float | None:
    """Return how sharply the ball's motion changed at the end of the flight at index.

    The larger of two measures: two sightings in one camera, and the outgoing flight when both
    cameras saw enough of it to fit. The first sightings sit on the racket, still leaving the
    path slowly, so they alone can miss a real strike. None when neither is available.
    """
    post_bounce = track.segments[index]
    later = detections_after(track, post_bounce.segment.t_end_ns)
    if not later:
        return None
    outgoing = outgoing_flight(track, index)
    speeds = [
        separation_speed_m_per_s(post_bounce, later, projections, settings),
        None if outgoing is None else speed_gain_m_per_s(post_bounce, outgoing),
    ]
    measured = [speed for speed in speeds if speed is not None]
    return max(measured) if measured else None


def find_strike(
    track: TrackSplit,
    projections: dict[CameraId, np.ndarray],
    settings: HitRuleSettings,
    max_bounce_height_m: float,
) -> Strike | None:
    """Return the post-bounce flight that ends in the sharpest strike, or None if none does.
    The sharpest, not the first: after the bounce the ball is often seen in scraps, and a few bad
    sightings mid-flight also bend the path a little."""
    strikes = []
    for index, fit in enumerate(track.segments):
        is_post_bounce = fit.segment.kind is SegmentKind.POST_BOUNCE
        if not is_post_bounce or ends_on_the_floor(track, index, max_bounce_height_m):
            continue
        speed = strike_speed_m_per_s(track, index, projections, settings)
        if speed is not None and speed >= settings.min_strike_speed_change_m_per_s:
            first_after_ns = detections_after(track, fit.segment.t_end_ns)[0].t_ns
            t_ns = (fit.segment.t_end_ns + first_after_ns) // 2
            hit_break = TrackBreak(BreakKind.HIT, t_ns, position_at(fit.segment, t_ns))
            strikes.append(Strike(index, hit_break, first_after_ns, speed))
    return max(strikes, key=lambda strike: strike.speed_change_m_per_s, default=None)
