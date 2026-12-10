"""Stage 6 hit rules: find the serve's racket hit in the split track, or say why there is none.

The hit is the first post-bounce flight that ends in a strike: the ball's velocity changes
sharply at the break. Both cameras fit the post-bounce flight up to contact; the strike only
needs the first detection after it in whichever camera still sees the ball, so the ball can
leave the frame straight after. A bounce-and-catch routine before the serve fails the strike
test and is skipped.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise

import numpy as np

from lib.ballistics import NANOSECONDS_PER_SECOND, position_at, velocity_at
from lib.config import CourtConfig, HitRuleSettings
from lib.contracts import BallDetection2D, CameraId, Joint, SegmentKind, Skeleton3D
from lib.geometry import distance_to_sight_line_m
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
    first_detection_after_hit_ns: int | None = None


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


def speed_gain_toward_net_m_per_s(earlier: BallFit, later: BallFit) -> float:
    """Return the speed toward the net (+Y) gained from the end of one flight to the next."""
    return float(
        velocity_at(later.segment, later.segment.t_start_ns)[Y_AXIS]
        - velocity_at(earlier.segment, earlier.segment.t_end_ns)[Y_AXIS]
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

    From two sightings in one camera when there are any; otherwise from the outgoing flight,
    when both cameras saw enough of it to fit. None when neither is available.
    """
    post_bounce = track.segments[index]
    later = detections_after(track, post_bounce.segment.t_end_ns)
    if not later:
        return None
    separation_speed = separation_speed_m_per_s(post_bounce, later, projections, settings)
    if separation_speed is not None:
        return separation_speed
    outgoing = outgoing_flight(track, index)
    return None if outgoing is None else speed_gain_toward_net_m_per_s(post_bounce, outgoing)


def find_strike(
    track: TrackSplit,
    projections: dict[CameraId, np.ndarray],
    settings: HitRuleSettings,
    max_bounce_height_m: float,
) -> Strike | None:
    """Return the first post-bounce flight that ends in a strike, or None if none does."""
    for index, fit in enumerate(track.segments):
        is_post_bounce = fit.segment.kind is SegmentKind.POST_BOUNCE
        if not is_post_bounce or ends_on_the_floor(track, index, max_bounce_height_m):
            continue
        speed = strike_speed_m_per_s(track, index, projections, settings)
        if speed is not None and speed >= settings.min_strike_speed_change_m_per_s:
            first_after_ns = detections_after(track, fit.segment.t_end_ns)[0].t_ns
            t_ns = (fit.segment.t_end_ns + first_after_ns) // 2
            hit_break = TrackBreak(BreakKind.HIT, t_ns, position_at(fit.segment, t_ns))
            return Strike(index, hit_break, first_after_ns, speed)
    return None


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
