"""Stage 6 hit rules: find the serve's racket hit in the split track, or say why there is none.

The hit is the first post-bounce flight that ends in a strike: the ball's velocity changes
sharply at the break. Both cameras fit the post-bounce flight up to contact; the strike only
needs the first detection after it in whichever camera still sees the ball, so the ball can
leave the frame straight after. A bounce-and-catch routine before the serve fails the strike
test and is skipped.
"""

from collections.abc import Sequence

import numpy as np

from lib.ballistics import NANOSECONDS_PER_SECOND
from lib.config import CourtConfig, HitRuleSettings
from lib.contracts import CameraId, Joint, Skeleton3D
from server.contact.flight_rules import free_flight_rule, height_rule
from server.contact.flight_rules import has_lost_frames as has_lost_frames
from server.contact.rule_results import HitDecision, RuleResult, RuleStatus
from server.contact.strike import (
    Strike,
    detections_after,
    find_strike,
    outgoing_flight,
    separation_speed_m_per_s,
    speed_gain_toward_net_m_per_s,
)
from server.contact.strike import ends_on_the_floor as ends_on_the_floor
from server.contact.strike import first_two_sightings_by_camera as first_two_sightings_by_camera
from server.contact.strike import strike_speed_m_per_s as strike_speed_m_per_s
from server.fuse.track_split import Y_AXIS, BreakKind, TrackBreak, TrackSplit

MILLISECONDS_PER_SECOND = 1000
WRIST_JOINTS = (Joint.LEFT_WRIST, Joint.RIGHT_WRIST)


def no_hit_result() -> RuleResult:
    """Return why no hit was found."""
    return RuleResult(
        RuleStatus.FAIL,
        "no strike after a bounce: no post-bounce flight ends with the ball leaving its path "
        "sharply (missed swing, catch or lost track)",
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


def strike_result(strike: Strike) -> RuleResult:
    """Return the velocity change found at the hit; find_strike only accepts a sharp one."""
    return RuleResult(
        RuleStatus.PASS,
        f"ball left its post-bounce path at {strike.speed_change_m_per_s:.1f} m/s at the hit",
    )


def carried_after_outgoing(track: TrackSplit, post_bounce_index: int) -> float | None:
    """Return the speed gained toward the net by a fitted flight after the outgoing one, if any."""
    following_index = post_bounce_index + 2
    if following_index >= len(track.segments):
        return None
    return speed_gain_toward_net_m_per_s(
        track.segments[post_bounce_index + 1], track.segments[following_index]
    )


def carried_after_slow_flight(
    track: TrackSplit,
    post_bounce_index: int,
    projections: dict[CameraId, np.ndarray],
    settings: HitRuleSettings,
) -> float | None:
    """Return how fast the ball leaves the path of the flight after the hit, soon after it ends."""
    flight_index = post_bounce_index + 1
    if flight_index >= len(track.segments):
        return None
    flight_after_hit = track.segments[flight_index]
    end_ns = flight_after_hit.segment.t_end_ns
    later = detections_after(track, end_ns)
    max_gap_ns = settings.max_gap_between_flights_s * NANOSECONDS_PER_SECOND
    if not later or later[0].t_ns - end_ns > max_gap_ns:
        return None
    return separation_speed_m_per_s(flight_after_hit, later, projections, settings)


def single_strike_rule(
    track: TrackSplit,
    post_bounce_index: int,
    projections: dict[CameraId, np.ndarray],
    settings: HitRuleSettings,
) -> RuleResult:
    """Return whether the ball flies free after the hit instead of being sped up again.

    A carried ball keeps speeding up. After a fast outgoing flight fitted from both cameras,
    that shows as a later flight gaining speed toward the net; after anything slower (the
    middle of a hand carry, say), as the ball soon leaving that flight's path.
    """
    if outgoing_flight(track, post_bounce_index) is not None:
        speed_gain = carried_after_outgoing(track, post_bounce_index)
    else:
        speed_gain = carried_after_slow_flight(track, post_bounce_index, projections, settings)
    if speed_gain is not None and speed_gain > settings.max_speed_gain_after_hit_m_per_s:
        return RuleResult(
            RuleStatus.FAIL,
            f"the ball sped up again by {speed_gain:.1f} m/s just after the hit: "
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


def hit_rule_results(
    track: TrackSplit,
    strike: Strike,
    projections: dict[CameraId, np.ndarray],
    court: CourtConfig,
    settings: HitRuleSettings,
    skeleton: Skeleton3D | None,
    frame_times_ns: Sequence[int] | None,
) -> list[RuleResult]:
    """Return every hit rule's result for the strike found in the track."""
    index = strike.post_bounce_index
    post_bounce_end_ns = track.segments[index].segment.t_end_ns
    return [
        bounce_rule(track.breaks[index - 1], court),
        free_flight_rule(
            post_bounce_end_ns, strike.first_detection_after_ns, settings, frame_times_ns
        ),
        single_strike_rule(track, index, projections, settings),
        height_rule(strike.hit_break, settings),
        strike_result(strike),
        wrist_rule(strike.hit_break, skeleton, settings),
    ]


def check_hit(
    track: TrackSplit,
    projections: dict[CameraId, np.ndarray],
    court: CourtConfig,
    settings: HitRuleSettings,
    max_bounce_height_m: float,
    skeleton: Skeleton3D | None = None,
    frame_times_ns: Sequence[int] | None = None,
) -> HitDecision:
    """Return whether the track holds a valid racket hit, with a reason for every rule.

    frame_times_ns are the times of every frame decoded from either camera; without them,
    frames lost at the hit can't be told from a carried ball.
    """
    strike = find_strike(track, projections, settings, max_bounce_height_m)
    if strike is None:
        return HitDecision(False, None, None, None, None, [no_hit_result().as_reason()])
    results = hit_rule_results(
        track, strike, projections, court, settings, skeleton, frame_times_ns
    )
    index = strike.post_bounce_index
    return HitDecision(
        is_hit=all(result.status is not RuleStatus.FAIL for result in results),
        drop=track.segments[index - 1],
        post_bounce=track.segments[index],
        outgoing=outgoing_flight(track, index),
        hit_break=strike.hit_break,
        reasons=[result.as_reason() for result in results],
        first_detection_after_hit_ns=strike.first_detection_after_ns,
    )
