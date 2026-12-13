"""Stages 5-7 for one serve: ball track and skeleton in, every stage's output and verdict out.

Stage 4 (ball detection and pose) and stage 5's skeleton triangulation run before this, per
camera; stage 8 saves what this returns.
"""

import logging
from collections.abc import Sequence

import numpy as np

from lib.config import JudgeConfig
from lib.contracts import BallDetection2D, CameraId, Skeleton3D
from server.contact.contact import find_contact
from server.contact.hit_rules import assess_strike, find_strike
from server.contact.rule_results import HitDecision
from server.fuse.skeleton import skeleton_at
from server.fuse.track_split import split_track
from server.fuse.waist import waist_height_m
from server.judge.decision_log import log_contact, log_strike, log_track
from server.judge.judge import foot_on_ground, judge_serve
from server.publish.store import NANOSECONDS_PER_SECOND, ServeRecord

log = logging.getLogger(__name__)


def strike_time_ns(
    detections: list[BallDetection2D], projections: dict[CameraId, np.ndarray], config: JudgeConfig
) -> int | None:
    """When the ball track shows a racket strike after a bounce, on the shared clock; else None."""
    track = split_track(detections, projections, config.ball_fit, config.track_split)
    bounce_height_m = config.track_split.max_bounce_height_m
    strike = find_strike(track, projections, config.hit_rules, bounce_height_m)
    return None if strike is None else strike.hit_break.t_ns


def hit_seen_only_in_pictures() -> HitDecision:
    """A hit the live trigger saw (bounce, then strike) that the 3D ball track missed: one camera
    lost the ball around the bounce, so the hit is real but its height goes to the umpire."""
    reason = "PASS bounce then strike seen in the cameras; not seen by both, so not measured in 3D"
    return HitDecision(True, None, None, None, None, [reason])


def run_serve(
    serve_id: str,
    detections: list[BallDetection2D],
    skeletons: Sequence[Skeleton3D],
    projections: dict[CameraId, np.ndarray],
    config: JudgeConfig,
    frame_times_ns: Sequence[int] | None = None,
    seen_hit_ns: int | None = None,
) -> ServeRecord:
    """Return every stage's output for one serve, ending in its verdict.

    frame_times_ns are the decoded frames' times, so lost frames at the hit aren't called a carry.
    seen_hit_ns is the hit the live trigger saw in the camera pictures (a bounce, then a strike).
    """
    max_frame_gap_ns = round(config.skeleton.max_frame_gap_s * NANOSECONDS_PER_SECOND)
    track = split_track(detections, projections, config.ball_fit, config.track_split)
    log_track(serve_id, track)
    bounce_height_m = config.track_split.max_bounce_height_m
    strike = find_strike(track, projections, config.hit_rules, bounce_height_m)
    log_strike(serve_id, strike, seen_hit_ns)
    body_at_hit = None
    if strike is not None:
        body_at_hit = skeleton_at(skeletons, strike.hit_break.t_ns, max_frame_gap_ns)
    hit = assess_strike(track, strike, projections, config.hit_rules, body_at_hit, frame_times_ns)
    if strike is None and seen_hit_ns is not None:
        log.warning(
            "%s: the live trigger saw a hit the 3D track missed: height to the umpire", serve_id
        )
        hit = hit_seen_only_in_pictures()
    contact = None
    if hit.is_hit and hit.post_bounce is not None:
        min_frames = config.hit_rules.min_outgoing_frames_for_intersection
        contact = find_contact(
            hit.post_bounce, hit.outgoing, hit.first_detection_after_hit_ns, min_frames
        )
    body_at_contact = None
    if contact is not None:
        body_at_contact = skeleton_at(skeletons, contact.t_ns, max_frame_gap_ns)
    log_contact(serve_id, hit, contact, body_at_contact is not None, len(skeletons))
    waist_m, is_foot_on_ground = None, None
    if body_at_contact is not None:
        waist_m = waist_height_m(body_at_contact, config.skeleton.waist_share_of_hip_to_shoulder)
        is_foot_on_ground = foot_on_ground(
            body_at_contact, config.verdict.max_ankle_height_on_ground_m
        )
    verdict = judge_serve(serve_id, hit, contact, waist_m, is_foot_on_ground, config.verdict)
    segments = [fit.segment for fit in track.segments]
    return ServeRecord(serve_id, detections, segments, list(skeletons), contact, verdict)
