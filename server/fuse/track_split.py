"""Stage 5: split a serve's ball track at the bounce and the hit into drop, post_bounce, outgoing.

A segment grows one detection at a time while the ballistic curve still explains each new one.
Consecutive misses end it; the break is then labelled a bounce or a hit from the ball's height.
Whether a hit break really is the racket is decided later by the hit rules (stage 6).
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from common.ballistics import position_at, velocity_at
from common.config import BallFitSettings, TrackSplitSettings
from common.contracts import BallDetection2D, BallSegment3D, CameraId, SegmentKind
from common.geometry import project
from server.fuse.ballistic_fit import BallFit, fit_ballistic_segment, has_enough_views


class BreakKind(StrEnum):
    BOUNCE = "bounce"
    HIT = "hit"


# The segment that follows each (segment, break) pair; pairs not listed end the serve.
NEXT_SEGMENT_KIND = {
    (SegmentKind.DROP, BreakKind.BOUNCE): SegmentKind.POST_BOUNCE,
    (SegmentKind.DROP, BreakKind.HIT): SegmentKind.OUTGOING,
    (SegmentKind.POST_BOUNCE, BreakKind.HIT): SegmentKind.OUTGOING,
}


@dataclass(frozen=True, eq=False)
class TrackBreak:
    """Where one segment ends and the next begins: the earlier curve at the middle of the gap."""

    kind: BreakKind
    t_ns: int
    position: np.ndarray


@dataclass(frozen=True, eq=False)
class TrackSplit:
    """The fitted segments in order, the breaks between them, and detections left after them."""

    segments: list[BallFit]
    breaks: list[TrackBreak]
    trailing_detections: list[BallDetection2D]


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
    kind: SegmentKind,
    detections: list[BallDetection2D],
    projections: dict[CameraId, np.ndarray],
    fit_settings: BallFitSettings,
    split_settings: TrackSplitSettings,
) -> tuple[BallFit, list[BallDetection2D]]:
    """Return the longest segment fitted from the first detections, and the detections after it."""
    accepted_count = starting_count(detections, split_settings)
    fit = fit_ballistic_segment(kind, detections[:accepted_count], projections, fit_settings)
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
        fit = fit_ballistic_segment(kind, detections[:accepted_count], projections, fit_settings)
    return without_trailing_outliers(fit, detections[accepted_count:])


def without_trailing_outliers(
    fit: BallFit, later_detections: list[BallDetection2D]
) -> tuple[BallFit, list[BallDetection2D]]:
    """Move outliers that come after the fit's last inlier on to the next segment."""
    trailing = [detection for detection in fit.outliers if detection.t_ns > fit.segment.t_end_ns]
    kept_outliers = [
        detection for detection in fit.outliers if detection.t_ns <= fit.segment.t_end_ns
    ]
    fit = BallFit(segment=fit.segment, inliers=fit.inliers, outliers=kept_outliers)
    return fit, sorted(trailing + later_detections, key=lambda detection: detection.t_ns)


def classify_break(
    segment: BallSegment3D, next_detection: BallDetection2D, settings: TrackSplitSettings
) -> TrackBreak:
    """Return the break after segment: a bounce if the ball falls near the floor, else a hit."""
    t_ns = (segment.t_end_ns + next_detection.t_ns) // 2
    position = position_at(segment, t_ns)
    is_falling = velocity_at(segment, t_ns)[2] < 0
    is_near_floor = position[2] <= settings.max_bounce_height_m
    kind = BreakKind.BOUNCE if is_falling and is_near_floor else BreakKind.HIT
    return TrackBreak(kind=kind, t_ns=t_ns, position=position)


def split_track(
    detections: list[BallDetection2D],
    projections: dict[CameraId, np.ndarray],
    fit_settings: BallFitSettings,
    split_settings: TrackSplitSettings,
) -> TrackSplit:
    """Return the serve's segments in order, ending at the outgoing segment or a second bounce."""
    remaining = sorted(detections, key=lambda detection: detection.t_ns)
    segments, breaks = [], []
    kind = SegmentKind.DROP
    while kind is not None and has_enough_views(remaining):
        fit, remaining = grow_segment(kind, remaining, projections, fit_settings, split_settings)
        segments.append(fit)
        if not remaining or kind is SegmentKind.OUTGOING:
            break
        track_break = classify_break(fit.segment, remaining[0], split_settings)
        breaks.append(track_break)
        kind = NEXT_SEGMENT_KIND.get((kind, track_break.kind))
    return TrackSplit(segments=segments, breaks=breaks, trailing_detections=remaining)
