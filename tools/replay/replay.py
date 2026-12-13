"""Samples a stored serve onto one timeline, ready to draw.

Nothing is re-estimated: the ball comes from the judge's fitted curves (position_at), the body from
its interpolation (skeleton_at), and times are seconds from the first ball time.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from lib.ballistics import position_at
from lib.config import CourtConfig, load_court_config, load_judge_config
from lib.contracts import BallSegment3D, Joint, Skeleton3D, Verdict
from server.fuse.skeleton import skeleton_at
from server.publish.store import NANOSECONDS_PER_SECOND, ServeRecord, load_serve
from tools.replay.court_geometry import CourtGeometry, court_geometry
from tools.replay.full_body import completed_body
from tools.replay.placement import court_placement

# 2 ms keeps the ball smooth while the video slows into the contact.
SAMPLE_STEP_S = 0.002


MOST_UNSURE_START_M = 0.15


@dataclass(frozen=True, eq=False)
class ReplayContact:
    """The contact, with its place on the replay timeline."""

    index: int
    time_s: float
    position: np.ndarray


@dataclass(frozen=True, eq=False)
class Replay:
    """Everything the video draws for one serve, sampled on one timeline."""

    serve_id: str
    times_s: list[float]
    ball: list[np.ndarray | None]
    body: list[dict[Joint, np.ndarray] | None]
    contact: ReplayContact | None
    verdict: Verdict
    court: CourtGeometry


def replay_times_ns(record: ServeRecord, step_ns: int) -> list[int]:
    """Return a regular timeline over the ball's flights, with the contact time exactly on it."""
    if not record.segments:
        return []
    start_ns, end_ns = record.segments[0].t_start_ns, record.segments[-1].t_end_ns
    times_ns = set(range(start_ns, end_ns, step_ns)) | {end_ns}
    if record.contact is not None:
        times_ns.add(record.contact.t_ns)
    return sorted(times_ns)


def is_sure(segment: BallSegment3D) -> bool:
    """Whether a flight's start is known to within MOST_UNSURE_START_M: a flight seen mostly by
    one camera has an unsure depth and would be drawn in the wrong place."""
    start_variances = np.diag(np.asarray(segment.covariance))[:3]
    return bool(np.sqrt(start_variances.max()) <= MOST_UNSURE_START_M)


def ball_track(
    segments: Sequence[BallSegment3D], times_ns: Sequence[int]
) -> list[np.ndarray | None]:
    """Return the ball on whichever fitted flight covers each time, or None between flights."""
    track = []
    for t_ns in times_ns:
        covering = [
            segment for segment in segments if segment.t_start_ns <= t_ns <= segment.t_end_ns
        ]
        track.append(position_at(covering[0], t_ns) if covering else None)
    return track


def body_track(
    skeletons: Sequence[Skeleton3D], times_ns: Sequence[int], max_frame_gap_ns: int
) -> list[dict[Joint, np.ndarray] | None]:
    """Return the body's joints at each time, or None outside the clip or across lost frames."""
    track = []
    for t_ns in times_ns:
        body = skeleton_at(skeletons, t_ns, max_frame_gap_ns) if skeletons else None
        track.append(None if body is None else body.joints)
    return track


def replay_contact(record: ServeRecord, times_ns: list[int]) -> ReplayContact | None:
    """Return the contact placed on the timeline, or None if there was no contact."""
    contact = record.contact
    if contact is None:
        return None
    index = times_ns.index(contact.t_ns)
    time_s = (contact.t_ns - times_ns[0]) / NANOSECONDS_PER_SECOND
    return ReplayContact(index, time_s, contact.position)


def build_replay(
    record: ServeRecord,
    court: CourtConfig,
    step_ns: int,
    max_frame_gap_ns: int,
) -> Replay:
    """Return everything the video needs to replay one serve, placed on the drawn court."""
    times_ns = replay_times_ns(record, step_ns)
    start_ns = times_ns[0] if times_ns else 0
    ball = ball_track([each for each in record.segments if is_sure(each)], times_ns)
    body = body_track(record.skeletons, times_ns, max_frame_gap_ns)
    contact = replay_contact(record, times_ns)
    placement = court_placement(ball, body, court.service_line_y_m)
    if contact is not None:
        contact = replace(contact, position=placement.place(contact.position))
    return Replay(
        serve_id=record.serve_id,
        times_s=[(t_ns - start_ns) / NANOSECONDS_PER_SECOND for t_ns in times_ns],
        ball=[placement.place(point) for point in ball],
        body=[
            None if joints is None else {joint: placement.place(at) for joint, at in joints.items()}
            for joints in map(completed_body, body)
        ],
        contact=contact,
        verdict=record.verdict,
        court=court_geometry(court),
    )


def load_replay(folder: Path) -> Replay:
    """Return the replay of the serve saved in folder, sampled with the committed config."""
    config = load_judge_config()
    step_ns = round(SAMPLE_STEP_S * NANOSECONDS_PER_SECOND)
    max_gap_ns = round(config.skeleton.max_frame_gap_s * NANOSECONDS_PER_SECOND)
    return build_replay(load_serve(folder), load_court_config(), step_ns, max_gap_ns)
