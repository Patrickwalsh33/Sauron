"""Stage 6 contact: where and when the racket met the ball (architecture §7 stage 6).

Path intersection: where the post-bounce and outgoing curves meet in the frame gap, when both
cameras saw enough of the outgoing ball to fit it. Frame window otherwise: the contact lies
between the post-bounce flight's last detection and the first detection after the hit, so its
height is read off the post-bounce curve (fitted from both cameras) across that gap.
"""

from dataclasses import replace

import numpy as np

from lib.ballistics import NANOSECONDS_PER_SECOND, position_at, velocity_at
from lib.contracts import BallSegment3D, Contact, ContactMethod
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


def height_variance_on_curve_m2(segment: BallSegment3D, t_ns: float) -> float:
    """Return the variance of the curve's height at t_ns from its fit covariance."""
    t = (t_ns - segment.t_start_ns) / NANOSECONDS_PER_SECOND
    # Height is p0_z + v0_z t - g t^2 / 2, so it depends on p0_z with weight 1 and v0_z with t.
    sensitivity = np.zeros(PARAMETER_COUNT)
    sensitivity[Z_AXIS], sensitivity[3 + Z_AXIS] = 1.0, t
    return float(sensitivity @ segment.covariance @ sensitivity)


def frame_window_contact(post_bounce: BallSegment3D, first_after_hit_ns: int) -> Contact:
    """Return the contact at the middle of the gap, uncertain by the heights the gap spans."""
    start_ns, end_ns = post_bounce.t_end_ns, first_after_hit_ns
    t_ns = (start_ns + end_ns) / 2
    position_m = position_at(post_bounce, t_ns)
    height_range_m = abs(
        position_at(post_bounce, end_ns)[Z_AXIS] - position_at(post_bounce, start_ns)[Z_AXIS]
    )
    # A contact anywhere in the gap is equally likely: a uniform spread has sd = range / sqrt(12).
    window_variance_m2 = height_range_m**2 / 12
    return Contact(
        t_ns=round(t_ns),
        position=position_m,
        height_m=float(position_m[Z_AXIS]),
        height_sigma_m=float(
            np.sqrt(window_variance_m2 + height_variance_on_curve_m2(post_bounce, t_ns))
        ),
        method=ContactMethod.FRAME_WINDOW,
    )


def find_contact(
    post_bounce: BallFit,
    outgoing: BallFit | None,
    first_after_hit_ns: int,
    min_outgoing_frames: int,
) -> Contact:
    """Return where the two flights meet, or the frame-window contact without a usable outgoing."""
    if outgoing is None or usable_frame_count(outgoing) < min_outgoing_frames:
        return frame_window_contact(post_bounce.segment, first_after_hit_ns)
    t_ns = meeting_time_ns(post_bounce.segment, outgoing.segment)
    position_m = position_at(post_bounce.segment, t_ns)
    return Contact(
        t_ns=round(t_ns),
        position=position_m,
        height_m=float(position_m[Z_AXIS]),
        height_sigma_m=contact_height_sigma_m(post_bounce.segment, outgoing.segment),
        method=ContactMethod.PATH_INTERSECTION,
    )
