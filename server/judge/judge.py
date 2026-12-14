"""Stage 7 judge: compare the contact height with the waist height and give the verdict.

LEGAL if contact + k sigma <= waist, FAULT if contact - k sigma > waist, otherwise UNCERTAIN
(architecture §7 stage 7). A serve whose hit rules failed is NOT_A_SERVE. With no foot on the
ground at contact the serve is a FAULT whatever the height (FIP Rule 6.4), when the settings call
foot faults; with them off only the height is judged.
"""

from lib.config import VerdictSettings
from lib.contracts import Contact, Joint, Skeleton3D, Verdict, VerdictResult
from server.contact.rule_results import HitDecision
from server.fuse.track_split import Z_AXIS

ANKLE_JOINTS = (Joint.LEFT_ANKLE, Joint.RIGHT_ANKLE)


def foot_on_ground(skeleton: Skeleton3D, max_ankle_height_m: float) -> bool | None:
    """Return whether at least one ankle is near the floor, or None if no ankle was found."""
    ankle_heights_m = [
        skeleton.joints[joint][Z_AXIS] for joint in ANKLE_JOINTS if joint in skeleton.joints
    ]
    if not ankle_heights_m:
        return None
    return bool(min(ankle_heights_m) <= max_ankle_height_m)


def call_from_heights(
    contact_height_m: float, uncertainty_m: float, waist_height_m: float
) -> VerdictResult:
    """Return LEGAL or FAULT when the whole uncertainty band is on one side of the waist."""
    lowest_m = contact_height_m - uncertainty_m
    highest_m = contact_height_m + uncertainty_m
    if highest_m <= waist_height_m:
        return VerdictResult.LEGAL
    if lowest_m > waist_height_m:
        return VerdictResult.FAULT
    return VerdictResult.UNCERTAIN


def unmeasured_verdict(serve_id: str, hit: HitDecision, missing: str) -> Verdict:
    """Return UNCERTAIN for a valid hit whose contact or waist could not be measured."""
    reasons = [*hit.reasons, f"UNCERTAIN {missing} not measured"]
    return Verdict(serve_id, VerdictResult.UNCERTAIN, None, None, None, None, None, reasons)


def judge_serve(
    serve_id: str,
    hit: HitDecision,
    contact: Contact | None,
    waist_height_m: float | None,
    is_foot_on_ground: bool | None,
    settings: VerdictSettings,
) -> Verdict:
    """Return the verdict for one serve, with the hit rules' reasons and the call's reason."""
    if not hit.is_hit:
        return Verdict(
            serve_id, VerdictResult.NOT_A_SERVE, None, None, None, None, None, hit.reasons
        )
    if contact is None:
        return unmeasured_verdict(serve_id, hit, "contact point (too few outgoing frames)")
    if waist_height_m is None:
        return unmeasured_verdict(serve_id, hit, "waist height")
    # A fixed band, not the measured spread: 2 sigma (±0.15-0.3 m) called most serves UNCERTAIN.
    uncertainty_m = settings.uncertainty_band_m
    result = call_from_heights(contact.height_m, uncertainty_m, waist_height_m)
    margin_m = waist_height_m - contact.height_m
    call_reason = (
        f"{result} contact {contact.height_m:.3f} ± {uncertainty_m:.3f} m, "
        f"waist {waist_height_m:.3f} m, margin {margin_m:+.3f} m"
    )
    if settings.calls_foot_faults and is_foot_on_ground is False:
        result = VerdictResult.FAULT
        call_reason = f"FAULT no foot on the ground at contact; height: {call_reason}"
    return Verdict(
        serve_id=serve_id,
        result=result,
        contact_height_m=contact.height_m,
        waist_height_m=waist_height_m,
        margin_m=margin_m,
        uncertainty_m=uncertainty_m,
        foot_on_ground=is_foot_on_ground,
        reasons=[*hit.reasons, call_reason],
    )
