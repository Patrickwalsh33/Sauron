"""Logs each step of judging one serve (flights, strike, hit rules, contact), so a verdict can
be traced back to what led to it. Read the log in data/logs/sauron.log."""

import logging

from lib.ballistics import position_at
from lib.contracts import Contact
from server.contact.rule_results import HitDecision
from server.contact.velocity_jump import VelocityJump
from server.fuse.track_split import Z_AXIS, TrackSplit

log = logging.getLogger(__name__)
NANOSECONDS_PER_MILLISECOND = 1_000_000


def log_track(serve_id: str, track: TrackSplit) -> None:
    """Log every flight the ball track was split into, and what was left unfitted."""
    start_ns = min((fit.segment.t_start_ns for fit in track.segments), default=0)
    for index, fit in enumerate(track.segments):
        segment = fit.segment
        log.debug(
            "%s: flight %d %s %.0f-%.0f ms, %d sightings fitted, %d not, ends at z %.2f m",
            serve_id,
            index,
            segment.kind,
            (segment.t_start_ns - start_ns) / NANOSECONDS_PER_MILLISECOND,
            (segment.t_end_ns - start_ns) / NANOSECONDS_PER_MILLISECOND,
            len(fit.inliers),
            len(fit.outliers),
            position_at(segment, segment.t_end_ns)[Z_AXIS],
        )
    kinds = ", ".join(str(fit.segment.kind) for fit in track.segments)
    unfitted = len(track.unfitted_detections)
    log.info(
        "%s: %d flights (%s), %d sightings unfitted", serve_id, len(track.segments), kinds, unfitted
    )


def log_jump(serve_id: str, jump: VelocityJump | None, seen_hit_ns: int | None) -> None:
    """Log the hit the ball's velocity jump shows, or that there is none."""
    seen = "seen live" if seen_hit_ns is not None else "not seen live"
    if jump is None:
        log.info("%s: no velocity jump after a bounce in 3D (hit %s)", serve_id, seen)
        return
    log.info(
        "%s: hit at %.2f m: velocity jumped %.1f m/s, two curves fit %.0fx better (hit %s)",
        serve_id,
        jump.position_m[Z_AXIS],
        jump.jump_m_per_s,
        jump.fit_gain,
        seen,
    )


def log_contact(
    serve_id: str, hit: HitDecision, contact: Contact | None, has_body: bool, skeleton_frames: int
) -> None:
    """Log the hit rules, then where the contact was measured and whether a body was there."""
    for reason in hit.reasons:
        log.info("%s: %s", serve_id, reason)
    if not hit.is_hit:
        return
    if contact is None:
        log.info("%s: contact not measured (the hit was not seen in 3D)", serve_id)
        return
    log.info(
        "%s: contact %.3f ± %.3f m by %s; body at contact: %s (%d skeleton frames)",
        serve_id,
        contact.height_m,
        contact.height_sigma_m,
        contact.method,
        "yes" if has_body else "no",
        skeleton_frames,
    )
