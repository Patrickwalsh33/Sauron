"""Stages 5-7 for one serve: ball track and skeleton in, every stage's output and verdict out.

Stage 4 (ball detection and pose) and stage 5's skeleton triangulation run before this, per
camera; stage 8 saves what this returns.
"""

import logging
from collections.abc import Sequence

import numpy as np

from lib.config import JudgeConfig
from lib.contracts import BallDetection2D, CameraId, Skeleton3D
from server.contact.rule_results import HitDecision
from server.contact.velocity_jump import VelocityJump, contact_at_jump, find_velocity_jump
from server.fuse.skeleton import skeleton_at
from server.fuse.track_split import split_track
from server.fuse.waist import waist_height_m
from server.judge.decision_log import log_contact, log_jump, log_track
from server.judge.judge import foot_on_ground, judge_serve
from server.publish.store import NANOSECONDS_PER_SECOND, ServeRecord
from server.segment.serve_machine import ServeSeen, watch_serve

log = logging.getLogger(__name__)


def strike_time_ns(detections: list[BallDetection2D], config: JudgeConfig) -> int | None:
    """When the serve state machine saw the hit in the pictures, on the shared clock; else None."""
    return watch_serve(detections, config.serve_machine).contact_ns()


def hit_decision(
    seen: ServeSeen, jump: VelocityJump | None, seen_hit_ns: int | None, agree_ns: int
) -> tuple[HitDecision, bool]:
    """Return whether there was a serve, and whether its height can be measured.

    The serve state machine decides (held, dropped, bounced, struck in a camera's picture); the
    3D velocity jump only measures. A hit the live trigger saw but the machines missed still
    counts, with its height left to the umpire.
    """
    if seen.hits:
        cameras = ", ".join(
            f"{camera_id} ({'+'.join(hit.evidence)})" for camera_id, hit in seen.hits.items()
        )
        reasons = [f"PASS bounce then hit seen by {cameras}"]
        if seen.disagreement_ns() > agree_ns:
            ms = seen.disagreement_ns() / 1e6
            reasons.append(f"UNCERTAIN the cameras put the hit {ms:.0f} ms apart")
            return HitDecision(True, reasons), False
        if jump is None:
            reasons.append("UNCERTAIN no clear velocity jump in 3D at that moment")
            return HitDecision(True, reasons), False
        reasons.append(f"PASS the ball's velocity jumped {jump.jump_m_per_s:.1f} m/s there in 3D")
        return HitDecision(True, reasons), True
    if seen_hit_ns is not None:
        reason = "PASS bounce then hit seen live; not seen again in the clip, so not measured"
        return HitDecision(True, [reason]), False
    furthest = ", ".join(f"{camera} got to {state}" for camera, state in seen.furthest.items())
    return HitDecision(False, [f"FAIL no bounce then hit: {furthest or 'no ball seen'}"]), False


def run_serve(
    serve_id: str,
    detections: list[BallDetection2D],
    skeletons: Sequence[Skeleton3D],
    projections: dict[CameraId, np.ndarray],
    config: JudgeConfig,
    seen_hit_ns: int | None = None,
) -> ServeRecord:
    """Return every stage's output for one serve, ending in its verdict.

    seen_hit_ns is the hit the live trigger saw in the camera pictures (a bounce, then a strike).
    """
    max_frame_gap_ns = round(config.skeleton.max_frame_gap_s * NANOSECONDS_PER_SECOND)
    track = split_track(detections, projections, config.ball_fit, config.track_split)
    log_track(serve_id, track)
    seen = watch_serve(detections, config.serve_machine, seen_hit_ns)
    jump = None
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
    log_jump(serve_id, jump, seen_hit_ns)
    agree_ns = round(config.serve_machine.contact_agree_s * NANOSECONDS_PER_SECOND)
    hit, is_measured = hit_decision(seen, jump, seen_hit_ns, agree_ns)
    contact = contact_at_jump(jump) if is_measured else None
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
