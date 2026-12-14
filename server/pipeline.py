"""Stages 5-7 for one serve: ball track and skeleton in, every stage's output and verdict out.

Stage 4 (ball detection and pose) and stage 5's skeleton triangulation run before this, per
camera; stage 8 saves what this returns.
"""

import logging
from collections.abc import Mapping, Sequence

import numpy as np

from lib.config import JudgeConfig
from lib.contracts import BallDetection2D, CameraId, Contact, Skeleton3D
from server.contact.rule_results import HitDecision
from server.contact.velocity_jump import (
    VelocityJump,
    contact_at_jump,
    contact_at_seen_hit,
    find_velocity_jump,
)
from server.fuse.skeleton import skeleton_at
from server.fuse.track_split import split_track
from server.fuse.waist import clip_waist_height_m
from server.judge.decision_log import log_contact, log_jump, log_track
from server.judge.judge import foot_on_ground, judge_serve
from server.publish.store import NANOSECONDS_PER_SECOND, ServeRecord
from server.segment.serve_machine import Player, ServeSeen, watch_serve

log = logging.getLogger(__name__)


def strike_time_ns(detections: list[BallDetection2D], config: JudgeConfig) -> int | None:
    """When the serve state machine saw the hit in the pictures, on the shared clock; else None."""
    return watch_serve(detections, config.serve_machine).contact_ns()


# A racket can't meet the ball this low: a "hit" here is a bounce read as one (0.07 m, called
# LEGAL, 2026-12-13), so its height goes to the umpire.
MIN_CONTACT_HEIGHT_M = 0.2


def hit_decision(
    seen: ServeSeen,
    jump: VelocityJump | None,
    seen_hit_ns: int | None,
    agree_ns: int,
    at_seen_hit: Contact | None = None,
) -> tuple[HitDecision, Contact | None]:
    """Return whether there was a serve, and the contact measured, if any.

    The serve state machine decides (held, dropped, bounced, struck in a camera's picture); the
    3D velocity jump measures, or failing it the ball where the machines saw the hit
    (at_seen_hit). A hit the live trigger saw but the machines missed still counts, with its
    height left to the umpire.
    """
    if seen.hits:
        cameras = ", ".join(
            f"{camera_id} ({'+'.join(hit.evidence)})" for camera_id, hit in seen.hits.items()
        )
        reasons = [f"PASS bounce then hit seen by {cameras}"]
        if seen.disagreement_ns() > agree_ns:
            ms = seen.disagreement_ns() / 1e6
            reasons.append(f"UNCERTAIN the cameras put the hit {ms:.0f} ms apart")
            return HitDecision(True, reasons), None
        drifted = jump is not None and abs(jump.t_ns - seen.contact_ns()) > agree_ns
        if drifted and at_seen_hit is not None:
            # After the hit the ball is fast and the cameras' shutters ~10 ms apart, so its 3D
            # points scatter and the two-curve split slides late onto them (+130 ms, 2026-12-14).
            # The pictures time the hit to a frame; the slow ball before it triangulates well.
            ms = (jump.t_ns - seen.contact_ns()) / 1e6
            reasons.append(f"PASS height where the cameras saw the hit (3D split {ms:+.0f} ms off)")
            return HitDecision(True, reasons), at_seen_hit
        if jump is not None:
            jumped = f"PASS the ball's velocity jumped {jump.jump_m_per_s:.1f} m/s there in 3D"
            return HitDecision(True, [*reasons, jumped]), contact_at_jump(jump)
        if at_seen_hit is not None:
            reasons.append("PASS height measured where the cameras saw the hit (no 3D jump)")
            return HitDecision(True, reasons), at_seen_hit
        reasons.append("UNCERTAIN no clear velocity jump in 3D, and a camera lost the ball then")
        return HitDecision(True, reasons), None
    if seen_hit_ns is not None:
        reason = "PASS bounce then hit seen live; not seen again in the clip, so not measured"
        return HitDecision(True, [reason]), None
    furthest = ", ".join(f"{camera} got to {state}" for camera, state in seen.furthest.items())
    return HitDecision(False, [f"FAIL no bounce then hit: {furthest or 'no ball seen'}"]), None


def run_serve(
    serve_id: str,
    detections: list[BallDetection2D],
    skeletons: Sequence[Skeleton3D],
    projections: dict[CameraId, np.ndarray],
    config: JudgeConfig,
    seen_hit_ns: int | None = None,
    players: Mapping[CameraId, Sequence[tuple[int, Player]]] | None = None,
) -> ServeRecord:
    """Return every stage's output for one serve, ending in its verdict.

    seen_hit_ns is the hit the live trigger saw in the camera pictures (a bounce, then a strike).
    players: each camera's 2D skeletons over the serve, (t_ns, Player), for the state machine.
    """
    max_frame_gap_ns = round(config.skeleton.max_frame_gap_s * NANOSECONDS_PER_SECOND)
    track = split_track(detections, projections, config.ball_fit, config.track_split)
    log_track(serve_id, track)
    seen = watch_serve(detections, config.serve_machine, seen_hit_ns, players)
    jump, at_seen_hit = None, None
    if seen.hits:
        window_ns = round(config.serve_machine.height_window_s * NANOSECONDS_PER_SECOND)
        jump = find_velocity_jump(
            detections,
            projections,
            config.velocity_jump,
            bounce_ns=seen.bounce_ns(),
            near_ns=seen.contact_ns(),
            window_ns=window_ns + seen.disagreement_ns() // 2,
        )
        at_seen_hit = contact_at_seen_hit(
            detections, projections, seen.contact_ns(), config.velocity_jump
        )
    log_jump(serve_id, jump, seen_hit_ns)
    agree_ns = round(config.serve_machine.contact_agree_s * NANOSECONDS_PER_SECOND)
    hit, contact = hit_decision(seen, jump, seen_hit_ns, agree_ns, at_seen_hit)
    if contact is not None and contact.height_m < MIN_CONTACT_HEIGHT_M:
        reason = f"UNCERTAIN the hit is at {contact.height_m:.2f} m, floor height: a bounce?"
        hit, contact = HitDecision(hit.is_hit, [*hit.reasons, reason]), None
    body_at_contact = None
    if contact is not None:
        body_at_contact = skeleton_at(skeletons, contact.t_ns, max_frame_gap_ns)
    log_contact(serve_id, hit, contact, body_at_contact is not None, len(skeletons))
    waist_m, is_foot_on_ground = None, None
    if contact is not None:
        waist_m = clip_waist_height_m(skeletons, config.skeleton.waist_share_of_hip_to_shoulder)
    if body_at_contact is not None:
        is_foot_on_ground = foot_on_ground(
            body_at_contact, config.verdict.max_ankle_height_on_ground_m
        )
    verdict = judge_serve(serve_id, hit, contact, waist_m, is_foot_on_ground, config.verdict)
    segments = [fit.segment for fit in track.segments]
    return ServeRecord(serve_id, detections, segments, list(skeletons), contact, verdict)
