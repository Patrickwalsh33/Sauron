from collections.abc import Sequence
from itertools import pairwise

from lib.ballistics import NANOSECONDS_PER_SECOND
from lib.config import HitRuleSettings
from server.contact.rule_results import HitDecision as HitDecision
from server.contact.rule_results import RuleResult as RuleResult
from server.contact.rule_results import RuleStatus as RuleStatus
from server.contact.strike import Strike as Strike
from server.contact.strike import detections_after as detections_after
from server.contact.strike import ends_on_the_floor as ends_on_the_floor
from server.contact.strike import find_strike as find_strike
from server.contact.strike import first_two_sightings_by_camera as first_two_sightings_by_camera
from server.contact.strike import outgoing_flight as outgoing_flight
from server.contact.strike import separation_speed_m_per_s as separation_speed_m_per_s
from server.contact.strike import speed_gain_toward_net_m_per_s as speed_gain_toward_net_m_per_s
from server.contact.strike import strike_speed_m_per_s as strike_speed_m_per_s
from server.fuse.track_split import Z_AXIS, TrackBreak

MILLISECONDS_PER_SECOND = 1000


def has_lost_frames(
    frame_times_ns: Sequence[int], start_ns: int, end_ns: int, max_spacing_s: float
) -> bool:
    """Return whether no frame was decoded for longer than max_spacing_s from start to end."""
    times_ns = [start_ns, *sorted(t for t in frame_times_ns if start_ns < t < end_ns), end_ns]
    max_spacing_ns = max_spacing_s * NANOSECONDS_PER_SECOND
    return any(later - earlier > max_spacing_ns for earlier, later in pairwise(times_ns))


def free_flight_rule(
    gap_start_ns: int,
    gap_end_ns: int,
    settings: HitRuleSettings,
    frame_times_ns: Sequence[int] | None,
) -> RuleResult:
    """Return whether the ball goes straight from free flight to being struck.

    A long gap is a carry only if frames kept arriving through it. Frames lost on the network
    (ingest then waits for the next keyframe) leave a gap too, and that is skipped instead.
    """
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
            f"{gap_ms:.0f} ms between the post-bounce flight and the next sighting: "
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
