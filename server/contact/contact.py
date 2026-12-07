"""Stage 6 contact: where and when the racket met the ball, from the flights either side of the hit.

Path intersection (architecture §7 stage 6): the contact is where the post-bounce and outgoing
curves meet within the frame gap. No fallback: without enough outgoing frames there is no
contact, and the judge says the serve is uncertain.
"""

from dataclasses import replace

import numpy as np

from common.ballistics import NANOSECONDS_PER_SECOND, position_at, velocity_at
from common.contracts import BallSegment3D, Contact, ContactMethod
from server.fuse.ballistic_fit import PARAMETER_COUNT, BallFit
from server.fuse.track_split import Z_AXIS

# Finite-difference step for the height's sensitivity to each curve parameter (m or m/s).
PARAMETER_STEP = 1e-6


def meeting_time_ns(post_bounce: BallSegment3D, outgoing: BallSegment3D) -> float:
    """Return the time in the frame gap when the two curves are closest.

    Both curves fall under the same gravity, so the gap between them changes linearly with
    time and the least-squares meeting time has a closed form.
    """
    gap_start_ns, gap_end_ns = sorted((post_bounce.t_end_ns, outgoing.t_start_ns))
    separation_m = position_at(post_bounce, gap_start_ns) - position_at(outgoing, gap_start_ns)
    closing_velocity_m_per_s = velocity_at(post_bounce, gap_start_ns) - velocity_at(
        outgoing, gap_start_ns
    )
    offset_s = -(separation_m @ closing_velocity_m_per_s) / (
        closing_velocity_m_per_s @ closing_velocity_m_per_s
    )
    return float(
        np.clip(gap_start_ns + offset_s * NANOSECONDS_PER_SECOND, gap_start_ns, gap_end_ns)
    )


def contact_height_m(post_bounce: BallSegment3D, outgoing: BallSegment3D) -> float:
    """Return the height of the post-bounce curve at the meeting time."""
    return float(position_at(post_bounce, meeting_time_ns(post_bounce, outgoing))[Z_AXIS])


def contact_height_sigma_m(post_bounce: BallSegment3D, outgoing: BallSegment3D) -> float:
    """Return the height's standard deviation, carried through from both curves' fits."""

    def height_for(all_params: np.ndarray) -> float:
        post_params, outgoing_params = np.split(all_params, [PARAMETER_COUNT])
        return contact_height_m(
            replace(post_bounce, params=post_params), replace(outgoing, params=outgoing_params)
        )

    all_params = np.concatenate([post_bounce.params, outgoing.params])
    base_height_m = height_for(all_params)
    sensitivity = np.array(
        [
            (
                height_for(all_params + PARAMETER_STEP * np.eye(len(all_params))[index])
                - base_height_m
            )
            / PARAMETER_STEP
            for index in range(len(all_params))
        ]
    )
    # The two flights are fitted separately, so their parameters are independent.
    no_correlation = np.zeros((PARAMETER_COUNT, PARAMETER_COUNT))
    covariance = np.block(
        [[post_bounce.covariance, no_correlation], [no_correlation, outgoing.covariance]]
    )
    return float(np.sqrt(sensitivity @ covariance @ sensitivity))


def usable_frame_count(fit: BallFit) -> int:
    """Return how many distinct frame times the fit's kept detections come from."""
    return len({detection.t_ns for detection in fit.inliers})


def find_contact(
    post_bounce: BallFit, outgoing: BallFit, min_outgoing_frames: int
) -> Contact | None:
    """Return where the two flights meet, or None if the outgoing flight has too few frames."""
    if usable_frame_count(outgoing) < min_outgoing_frames:
        return None
    t_ns = meeting_time_ns(post_bounce.segment, outgoing.segment)
    position_m = position_at(post_bounce.segment, t_ns)
    return Contact(
        t_ns=round(t_ns),
        position=position_m,
        height_m=float(position_m[Z_AXIS]),
        height_sigma_m=contact_height_sigma_m(post_bounce.segment, outgoing.segment),
        method=ContactMethod.PATH_INTERSECTION,
    )
