"""Stage 5: split a ball track into free flights at every break, and label each break.

A flight grows one detection at a time while the ballistic curve still explains each new one;
consecutive misses end it. Each break is labelled by what the ball does next: a bounce (falling
near the floor, then rising), a hit (leaving much faster across the floor) or other (a catch, a
release, a wall rebound). Stage 6 picks the serve out of these: the bounce and hit it needs.
"""

from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np

from lib.ballistics import position_at, velocity_at
from lib.config import BallFitSettings, TrackSplitSettings
from lib.contracts import BallDetection2D, BallSegment3D, CameraId, SegmentKind
from lib.geometry import project
from server.fuse.ballistic_fit import BallFit, fit_ballistic_segment, has_enough_views

Z_AXIS = 2
# A break with the ball carrying on along the last real flight's curve is bad sightings, not a
# new flight: this soon after, and its velocity this close to that curve's. A real flight has at
# least this many sightings; fewer is a scrap of bad sightings fitted on its own.
SAME_FLIGHT_MIN_INLIERS = 12
SAME_FLIGHT_GAP_NS = 150_000_000
SAME_FLIGHT_SPEED_CHANGE_M_PER_S = 3.0


class BreakKind(StrEnum):
    BOUNCE = "bounce"
    HIT = "hit"
    OTHER = "other"


FLIGHT_KIND_AFTER_BREAK = {
    BreakKind.BOUNCE: SegmentKind.POST_BOUNCE,
    BreakKind.HIT: SegmentKind.OUTGOING,
    BreakKind.OTHER: SegmentKind.DROP,
}


@dataclass(frozen=True, eq=False)
class TrackBreak:
    """Where one flight ends and the next begins: the earlier curve at the middle of the gap."""

    kind: BreakKind
    t_ns: int
    position: np.ndarray


@dataclass(frozen=True, eq=False)
class TrackSplit:
    """The flights in order, the break between each pair, and detections in no flight."""

    segments: list[BallFit]
    breaks: list[TrackBreak]
    unfitted_detections: list[BallDetection2D]


def distance_from_curve_px(
    segment: BallSegment3D, detection: BallDetection2D, projections: dict[CameraId, np.ndarray]
) -> float:
    """Return how far a detection sits from where the segment's curve predicts it, in pixels."""
    predicted_pixel = project(
        projections[detection.camera_id], position_at(segment, detection.t_ns)
    )
    return float(np.linalg.norm(np.subtract(detection.uv, predicted_pixel)))


def starting_count(detections: list[BallDetection2D], settings: TrackSplitSettings) -> int:
    """Return how many leading detections are needed before a segment can first be fitted."""
    for count in range(settings.min_detections_to_start_segment, len(detections) + 1):
        if has_enough_views(detections[:count]):
            return count
    raise ValueError("not enough detections from two cameras to start a segment")


def grow_segment(
    detections: list[BallDetection2D],
    projections: dict[CameraId, np.ndarray],
    fit_settings: BallFitSettings,
    split_settings: TrackSplitSettings,
) -> tuple[BallFit, list[BallDetection2D]]:
    """Return the longest flight fitted from the first detections, and the detections after it."""
    accepted_count = starting_count(detections, split_settings)
    fit = fit_ballistic_segment(
        SegmentKind.DROP, detections[:accepted_count], projections, fit_settings
    )
    misses = 0
    for index in range(accepted_count, len(detections)):
        if misses == split_settings.consecutive_misses_for_break:
            break
        distance_px = distance_from_curve_px(fit.segment, detections[index], projections)
        if distance_px > fit_settings.max_reprojection_error_px:
            misses += 1
            continue
        misses = 0
        accepted_count = index + 1
        fit = fit_ballistic_segment(
            SegmentKind.DROP, detections[:accepted_count], projections, fit_settings
        )
    return without_trailing_outliers(fit, detections[accepted_count:])


def without_trailing_outliers(
    fit: BallFit, later_detections: list[BallDetection2D]
) -> tuple[BallFit, list[BallDetection2D]]:
    """Move outliers that come after the fit's last inlier on to the next flight."""
    trailing = [detection for detection in fit.outliers if detection.t_ns > fit.segment.t_end_ns]
    kept_outliers = [
        detection for detection in fit.outliers if detection.t_ns <= fit.segment.t_end_ns
    ]
    fit = replace(fit, outliers=kept_outliers)
    return fit, sorted(trailing + later_detections, key=lambda detection: detection.t_ns)


def horizontal_speed_gain_m_per_s(
    earlier_velocity: np.ndarray, later_velocity: np.ndarray
) -> float:
    """Return how much faster the ball moves across the floor afterwards, in any direction.

    A floor bounce keeps the speed and a wall rebound loses some; only a hit adds a lot.
    """
    earlier_speed = np.linalg.norm(earlier_velocity[:Z_AXIS])
    return float(np.linalg.norm(later_velocity[:Z_AXIS]) - earlier_speed)


def classify_break(
    earlier: BallSegment3D, later: BallSegment3D, settings: TrackSplitSettings
) -> TrackBreak:
    """Return the break between two flights, labelled by how the ball's direction changes.

    A hit is a gain of at least min_hit_speed_gain_m_per_s across the floor, so a fast flight
    that is merely split in two is not mistaken for a second hit.
    """
    t_ns = (earlier.t_end_ns + later.t_start_ns) // 2
    position = position_at(earlier, t_ns)
    earlier_velocity = velocity_at(earlier, t_ns)
    later_velocity = velocity_at(later, later.t_start_ns)
    is_bounce = (
        position[Z_AXIS] <= settings.max_bounce_height_m
        and earlier_velocity[Z_AXIS] < 0
        and later_velocity[Z_AXIS] > 0
    )
    if is_bounce:
        kind = BreakKind.BOUNCE
    elif (
        horizontal_speed_gain_m_per_s(earlier_velocity, later_velocity)
        >= settings.min_hit_speed_gain_m_per_s
    ):
        kind = BreakKind.HIT
    else:
        kind = BreakKind.OTHER
    return TrackBreak(kind=kind, t_ns=t_ns, position=position)


def is_same_flight(earlier: BallFit, later: BallFit) -> bool:
    """True when the later flight carries straight on from the earlier curve's path."""
    start_ns = later.segment.t_start_ns
    if start_ns - earlier.segment.t_end_ns > SAME_FLIGHT_GAP_NS:
        return False
    change = velocity_at(later.segment, start_ns) - velocity_at(earlier.segment, start_ns)
    return float(np.linalg.norm(change)) <= SAME_FLIGHT_SPEED_CHANGE_M_PER_S


def flight_kind(segments: list[BallFit], fit: BallFit, track_break: TrackBreak) -> SegmentKind:
    """Label a new flight by the break before it. An unexplained break keeps the earlier label
    after the bounce (until a hit or bounce: the post-bounce ball is often seen in scraps), or
    when the ball carries straight on along the last real flight."""
    kind = FLIGHT_KIND_AFTER_BREAK[track_break.kind]
    if track_break.kind is not BreakKind.OTHER:
        return kind
    if segments[-1].segment.kind is SegmentKind.POST_BOUNCE:
        return SegmentKind.POST_BOUNCE
    real = [each for each in segments if len(each.inliers) >= SAME_FLIGHT_MIN_INLIERS]
    return real[-1].segment.kind if real and is_same_flight(real[-1], fit) else kind


def split_track(
    detections: list[BallDetection2D],
    projections: dict[CameraId, np.ndarray],
    fit_settings: BallFitSettings,
    split_settings: TrackSplitSettings,
) -> TrackSplit:
    """Return every free flight in the track, the labelled breaks between them, and the rest.

    The first flight, and any after an "other" break, is labelled DROP: a flight that did not
    start with a bounce or a hit.
    """
    remaining = sorted(detections, key=lambda detection: detection.t_ns)
    segments, breaks, unfitted = [], [], []
    while has_enough_views(remaining):
        try:
            fit, remaining = grow_segment(remaining, projections, fit_settings, split_settings)
        except ValueError:
            # No free flight starts here (the ball is in the hand, say): skip one detection.
            unfitted.append(remaining.pop(0))
            continue
        if segments:
            track_break = classify_break(segments[-1].segment, fit.segment, split_settings)
            breaks.append(track_break)
            kind = flight_kind(segments, fit, track_break)
            fit = replace(fit, segment=replace(fit.segment, kind=kind))
        segments.append(fit)
    return TrackSplit(segments=segments, breaks=breaks, unfitted_detections=unfitted + remaining)
