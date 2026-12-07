"""Stage 6 hit rules: find the serve's racket hit in the split track, or say why there is none.

The hit is the first break after which the ball leaves fast toward the net. Only the bounce and
flight just before it count, so a bounce-and-catch routine before the serve is ignored.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise

import numpy as np

from common.ballistics import NANOSECONDS_PER_SECOND, velocity_at
from common.config import CourtConfig, HitRuleSettings
from common.contracts import Joint, Skeleton3D
from server.fuse.ballistic_fit import BallFit
from server.fuse.track_split import Y_AXIS, Z_AXIS, BreakKind, TrackBreak, TrackSplit

MILLISECONDS_PER_SECOND = 1000
WRIST_JOINTS = (Joint.LEFT_WRIST, Joint.RIGHT_WRIST)


class RuleStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass(frozen=True)
class RuleResult:
    """One rule's outcome and a sentence explaining it."""

    status: RuleStatus
    explanation: str

    def as_reason(self) -> str:
        """Return the line written into the verdict's reasons."""
        return f"{self.status} {self.explanation}"


@dataclass(frozen=True, eq=False)
class HitDecision:
    """Whether the serve has a valid racket hit, the flights around it, and every rule's reason."""

    is_hit: bool
    drop: BallFit | None
    post_bounce: BallFit | None
    outgoing: BallFit | None
    hit_break: TrackBreak | None
    reasons: list[str]


def first_hit_index(track: TrackSplit) -> int | None:
    """Return the index of the first hit break, or None if the ball never leaves toward the net."""
    for index, track_break in enumerate(track.breaks):
        if track_break.kind is BreakKind.HIT:
            return index
    return None


def no_hit_result(track: TrackSplit) -> RuleResult:
    """Return why no hit was found, naming the one-camera case that needs the fallback fit."""
    last_flight_end_ns = track.segments[-1].segment.t_end_ns if track.segments else 0
    cameras_after_last_flight = {
        detection.camera_id
        for detection in track.unfitted_detections
        if detection.t_ns > last_flight_end_ns
    }
    if len(cameras_after_last_flight) == 1:
        return RuleResult(
            RuleStatus.FAIL,
            "no flight leaves toward the net: the ball after the last flight was seen by one "
            "camera only, so its direction needs the single-camera fit (#20)",
        )
    return RuleResult(
        RuleStatus.FAIL, "no flight leaves toward the net (missed swing, catch or lost track)"
    )


def bounce_rule(bounce: TrackBreak | None, court: CourtConfig) -> RuleResult:
    """Return whether the hit follows a bounce behind the service line."""
    if bounce is None or bounce.kind is not BreakKind.BOUNCE:
        return RuleResult(RuleStatus.FAIL, "the flight before the hit did not start with a bounce")
    bounce_y_m = bounce.position[Y_AXIS]
    if bounce_y_m >= court.service_line_y_m:
        return RuleResult(
            RuleStatus.FAIL,
            f"bounce at y = {bounce_y_m:.2f} m is not behind the service line "
            f"(y = {court.service_line_y_m:.2f} m)",
        )
    return RuleResult(RuleStatus.PASS, f"bounce behind the service line at y = {bounce_y_m:.2f} m")


def has_lost_frames(
    frame_times_ns: Sequence[int], start_ns: int, end_ns: int, max_spacing_s: float
) -> bool:
    """Return whether no frame was decoded for longer than max_spacing_s from start to end."""
    times_ns = [start_ns, *sorted(t for t in frame_times_ns if start_ns < t < end_ns), end_ns]
    max_spacing_ns = max_spacing_s * NANOSECONDS_PER_SECOND
    return any(later - earlier > max_spacing_ns for earlier, later in pairwise(times_ns))


def free_flight_rule(
    post_bounce: BallFit,
    outgoing: BallFit,
    settings: HitRuleSettings,
    frame_times_ns: Sequence[int] | None,
) -> RuleResult:
    """Return whether the ball goes straight from free flight to the outgoing flight.

    A long gap is a carry only if frames kept arriving through it. Frames lost on the network
    (ingest then waits for the next keyframe) leave a gap too, and that is skipped instead.
    """
    gap_start_ns, gap_end_ns = post_bounce.segment.t_end_ns, outgoing.segment.t_start_ns
    gap_s = (gap_end_ns - gap_start_ns) / NANOSECONDS_PER_SECOND
    gap_ms = gap_s * MILLISECONDS_PER_SECOND
    max_gap_s = settings.max_gap_between_flights_s
    if (
        gap_s > max_gap_s
        and frame_times_ns is not None
        and has_lost_frames(frame_times_ns, gap_start_ns, gap_end_ns, max_gap_s)
    ):
        return RuleResult(
            RuleStatus.SKIP,
            f"{gap_ms:.0f} ms between the flights, but frames were lost there: "
            "a carry can't be told from a strike",
        )
    if gap_s > max_gap_s:
        return RuleResult(
            RuleStatus.FAIL,
            f"{gap_ms:.0f} ms between the post-bounce and outgoing flights: "
            "the ball was carried, not struck",
        )
    return RuleResult(RuleStatus.PASS, f"ball in free flight up to the hit ({gap_ms:.0f} ms gap)")


def height_rule(hit_break: TrackBreak, settings: HitRuleSettings) -> RuleResult:
    """Return whether the hit is high enough above the floor to be a racket strike."""
    height_m = hit_break.position[Z_AXIS]
    if height_m < settings.min_break_height_m:
        return RuleResult(
            RuleStatus.FAIL,
            f"hit height {height_m:.2f} m is below {settings.min_break_height_m:.2f} m",
        )
    return RuleResult(RuleStatus.PASS, f"hit height {height_m:.2f} m")


def outgoing_direction_result(outgoing: BallFit) -> RuleResult:
    """Return the speed toward the net; the split only labels a break a hit when it is fast."""
    speed_toward_net = velocity_at(outgoing.segment, outgoing.segment.t_start_ns)[Y_AXIS]
    return RuleResult(RuleStatus.PASS, f"ball leaves toward the net at {speed_toward_net:.1f} m/s")


def single_strike_rule(track: TrackSplit, hit_index: int, settings: HitRuleSettings) -> RuleResult:
    """Return whether the ball stays in free flight after the hit instead of speeding up again."""
    if hit_index + 2 >= len(track.segments):
        return RuleResult(RuleStatus.PASS, "ball stays in free flight after the hit")
    outgoing = track.segments[hit_index + 1].segment
    following = track.segments[hit_index + 2].segment
    speed_gain = (
        velocity_at(following, following.t_start_ns)[Y_AXIS]
        - velocity_at(outgoing, outgoing.t_end_ns)[Y_AXIS]
    )
    if speed_gain > settings.max_speed_gain_after_hit_m_per_s:
        return RuleResult(
            RuleStatus.FAIL,
            f"the ball gained {speed_gain:.1f} m/s toward the net just after the hit: "
            "it was carried, not struck",
        )
    return RuleResult(RuleStatus.PASS, "ball stays in free flight after the hit")


def wrist_rule(
    hit_break: TrackBreak, skeleton: Skeleton3D | None, settings: HitRuleSettings
) -> RuleResult:
    """Return whether the nearest wrist is a racket's length from the hit."""
    if skeleton is None:
        return RuleResult(RuleStatus.SKIP, "wrist distance not checked: no skeleton yet")
    wrists = [skeleton.joints[joint] for joint in WRIST_JOINTS if joint in skeleton.joints]
    if not wrists:
        return RuleResult(RuleStatus.SKIP, "wrist distance not checked: no wrist in the skeleton")
    distance_m = min(float(np.linalg.norm(wrist - hit_break.position)) for wrist in wrists)
    allowed = f"{settings.min_wrist_distance_m:.2f}-{settings.max_wrist_distance_m:.2f} m"
    if not settings.min_wrist_distance_m <= distance_m <= settings.max_wrist_distance_m:
        return RuleResult(
            RuleStatus.FAIL, f"hitting wrist is {distance_m:.2f} m from the hit, not {allowed}"
        )
    return RuleResult(RuleStatus.PASS, f"hitting wrist is {distance_m:.2f} m from the hit")


def check_hit(
    track: TrackSplit,
    court: CourtConfig,
    settings: HitRuleSettings,
    skeleton: Skeleton3D | None = None,
    frame_times_ns: Sequence[int] | None = None,
) -> HitDecision:
    """Return whether the track holds a valid racket hit, with a reason for every rule.

    frame_times_ns are the times of every frame decoded from either camera; without them,
    frames lost at the hit can't be told from a carried ball.
    """
    hit_index = first_hit_index(track)
    if hit_index is None:
        return HitDecision(False, None, None, None, None, [no_hit_result(track).as_reason()])
    post_bounce, outgoing = track.segments[hit_index], track.segments[hit_index + 1]
    hit_break = track.breaks[hit_index]
    bounce = track.breaks[hit_index - 1] if hit_index > 0 else None
    drop = track.segments[hit_index - 1] if hit_index > 0 else None
    results = [
        bounce_rule(bounce, court),
        free_flight_rule(post_bounce, outgoing, settings, frame_times_ns),
        single_strike_rule(track, hit_index, settings),
        height_rule(hit_break, settings),
        outgoing_direction_result(outgoing),
        wrist_rule(hit_break, skeleton, settings),
    ]
    is_hit = all(result.status is not RuleStatus.FAIL for result in results)
    reasons = [result.as_reason() for result in results]
    return HitDecision(is_hit, drop, post_bounce, outgoing, hit_break, reasons)
