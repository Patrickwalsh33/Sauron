"""Ballistic flight: where the ball on a segment is, and how fast it moves, at a given time."""

import numpy as np

from common.contracts import BallSegment3D
from common.geometry import GRAVITY_M_PER_S2

NANOSECONDS_PER_SECOND = 1_000_000_000


def seconds_since_start(segment: BallSegment3D, t_ns: int) -> float:
    """Return the time from the start of the segment to t_ns, in seconds."""
    return (t_ns - segment.t_start_ns) / NANOSECONDS_PER_SECOND


def position_at(segment: BallSegment3D, t_ns: int) -> np.ndarray:
    """Return p(t) = p0 + v0 t + g t^2 / 2 for a ballistic segment."""
    t = seconds_since_start(segment, t_ns)
    start_position, start_velocity = segment.params[:3], segment.params[3:6]
    return start_position + start_velocity * t + 0.5 * GRAVITY_M_PER_S2 * t**2


def velocity_at(segment: BallSegment3D, t_ns: int) -> np.ndarray:
    """Return v(t) = v0 + g t for a ballistic segment."""
    return segment.params[3:6] + GRAVITY_M_PER_S2 * seconds_since_start(segment, t_ns)
