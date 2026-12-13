"""Fills in the joints the judge dropped, so the replay always draws a whole stickman.

For the picture only: each missing joint is put where a standing body would have it, from the
joints that were measured (ankles on the floor under the hips, knees between hips and ankles).
The judge never sees these.
"""

import numpy as np

from lib.contracts import Joint

ANKLE_HEIGHT_M = 0.08
HIP_HEIGHT_M = 0.95  # with no joint measured at all below the shoulders
HIPS_BELOW_SHOULDERS_M = 0.5
NOSE_ABOVE_SHOULDERS_M = 0.2
WRISTS_BELOW_SHOULDERS_M = 0.55
HALF_SHOULDERS_M, HALF_HIPS_M = 0.18, 0.12
UP = np.array([0.0, 0.0, 1.0])
ACROSS = np.array([1.0, 0.0, 0.0])  # left to right when no pair of joints shows the way
SIDES = {"LEFT": -1.0, "RIGHT": 1.0}
PAIRS = {
    "SHOULDER": HALF_SHOULDERS_M,
    "ELBOW": HALF_SHOULDERS_M,
    "WRIST": HALF_SHOULDERS_M,
    "HIP": HALF_HIPS_M,
    "KNEE": HALF_HIPS_M,
    "ANKLE": HALF_HIPS_M,
}


def body_across(joints: dict[Joint, np.ndarray]) -> np.ndarray:
    """Return the floor direction from the body's left to its right."""
    for part in ("HIP", "SHOULDER"):
        left, right = Joint[f"LEFT_{part}"], Joint[f"RIGHT_{part}"]
        if left in joints and right in joints:
            across = (joints[right] - joints[left]) * np.array([1.0, 1.0, 0.0])
            if np.linalg.norm(across) > 1e-6:
                return across / np.linalg.norm(across)
    return ACROSS


def middle(joints: dict[Joint, np.ndarray], part: str) -> np.ndarray | None:
    """Return the middle of a left/right pair from whichever of the two was measured."""
    found = [joints[Joint[f"{side}_{part}"]] for side in SIDES if Joint[f"{side}_{part}"] in joints]
    return np.mean(found, axis=0) if found else None


def centres(joints: dict[Joint, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the middle of each pair, measured or put where a standing body has it."""
    shoulders, hips = middle(joints, "SHOULDER"), middle(joints, "HIP")
    if hips is None and shoulders is None:
        anchor = np.mean(list(joints.values()), axis=0)
        hips = np.array([anchor[0], anchor[1], HIP_HEIGHT_M])
    if hips is None:
        hips = shoulders - HIPS_BELOW_SHOULDERS_M * UP
    if shoulders is None:
        shoulders = hips + HIPS_BELOW_SHOULDERS_M * UP
    ankles = middle(joints, "ANKLE")
    if ankles is None:
        ankles = np.array([hips[0], hips[1], ANKLE_HEIGHT_M])
    wrists = middle(joints, "WRIST")
    if wrists is None:
        wrists = shoulders - WRISTS_BELOW_SHOULDERS_M * UP
    knees, elbows = middle(joints, "KNEE"), middle(joints, "ELBOW")
    return {
        "SHOULDER": shoulders,
        "HIP": hips,
        "ANKLE": ankles,
        "KNEE": (hips + ankles) / 2 if knees is None else knees,
        "WRIST": wrists,
        "ELBOW": (shoulders + wrists) / 2 if elbows is None else elbows,
    }


def completed_body(joints: dict[Joint, np.ndarray] | None) -> dict[Joint, np.ndarray] | None:
    """Return every joint: the measured ones as they are, the rest filled in; None stays None."""
    if not joints:
        return joints
    across, pair_centres = body_across(joints), centres(joints)
    whole = dict(joints)
    for part, half_width_m in PAIRS.items():
        for side, sign in SIDES.items():
            whole.setdefault(
                Joint[f"{side}_{part}"], pair_centres[part] + sign * half_width_m * across
            )
    whole.setdefault(Joint.NOSE, pair_centres["SHOULDER"] + NOSE_ABOVE_SHOULDERS_M * UP)
    return whole
