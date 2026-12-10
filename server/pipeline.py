"""Stages 5-7 for one serve: ball track and skeleton in, every stage's output and verdict out.

Stage 4 (ball detection and pose) and stage 5's skeleton triangulation run before this, per
camera; stage 8 saves what this returns.
"""

from collections.abc import Sequence

import numpy as np

from lib.config import CourtConfig, JudgeConfig
from lib.contracts import BallDetection2D, CameraId, Skeleton3D
from server.contact.contact import find_contact
from server.contact.hit_rules import check_hit, find_strike
from server.fuse.skeleton import skeleton_at
from server.fuse.track_split import split_track
from server.fuse.waist import waist_height_m
from server.judge.judge import foot_on_ground, judge_serve
from server.publish.store import NANOSECONDS_PER_SECOND, ServeRecord


def run_serve(
    serve_id: str,
    detections: list[BallDetection2D],
    skeletons: Sequence[Skeleton3D],
    projections: dict[CameraId, np.ndarray],
    court: CourtConfig,
    config: JudgeConfig,
    waist_offset_m: float,
    frame_times_ns: Sequence[int] | None = None,
) -> ServeRecord:
    """Return every stage's output for one serve, ending in its verdict.

    frame_times_ns are the decoded frames' times, so lost frames at the hit aren't called a carry.
    """
    max_frame_gap_ns = round(config.skeleton.max_frame_gap_s * NANOSECONDS_PER_SECOND)
    track = split_track(detections, projections, config.ball_fit, config.track_split)
    bounce_height_m = config.track_split.max_bounce_height_m
    strike = find_strike(track, projections, config.hit_rules, bounce_height_m)
    body_at_hit = None
    if strike is not None:
        body_at_hit = skeleton_at(skeletons, strike.hit_break.t_ns, max_frame_gap_ns)
    hit = check_hit(
        track, projections, court, config.hit_rules, bounce_height_m, body_at_hit, frame_times_ns
    )
    contact = None
    if hit.is_hit:
        min_frames = config.hit_rules.min_outgoing_frames_for_intersection
        contact = find_contact(
            hit.post_bounce, hit.outgoing, hit.first_detection_after_hit_ns, min_frames
        )
    body_at_contact = None
    if contact is not None:
        body_at_contact = skeleton_at(skeletons, contact.t_ns, max_frame_gap_ns)
    waist_m, is_foot_on_ground = None, None
    if body_at_contact is not None:
        waist_m = waist_height_m(body_at_contact, waist_offset_m)
        is_foot_on_ground = foot_on_ground(
            body_at_contact, config.verdict.max_ankle_height_on_ground_m
        )
    verdict = judge_serve(serve_id, hit, contact, waist_m, is_foot_on_ground, config.verdict)
    segments = [fit.segment for fit in track.segments]
    return ServeRecord(serve_id, detections, segments, list(skeletons), contact, verdict)
