"""Places a measured serve on the drawn court: the server just behind the service line, facing the
net, with the floor where the ball bounced.

The judge measures in the frame the camera walk sets (origin where the person walked), which is not
the court's; the replay only needs the serve to look right on the same court every time.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lib.contracts import Joint

BALL_RADIUS_M = 0.033
SERVER_X_M = 2.5  # the middle of the right-hand service box
BEHIND_SERVICE_LINE_M = 1.0
HIPS = (Joint.LEFT_HIP, Joint.RIGHT_HIP)


@dataclass(frozen=True, eq=False)
class Placement:
    """Turn about the vertical, then move: measured world -> drawn court."""

    rotation: np.ndarray  # 3 x 3
    anchor: np.ndarray  # the measured point that lands on `spot`
    spot: np.ndarray

    def place(self, point):
        """Return the point on the drawn court, or None for None."""
        if point is None:
            return None
        return self.rotation @ (np.asarray(point) - self.anchor) + self.spot


def turn_about_vertical(angle_rad: float) -> np.ndarray:
    """Return the rotation turning the floor by angle_rad, counter-clockwise from above."""
    cos, sin = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def serve_heading_rad(ball: Sequence) -> float:
    """Return how far to turn so the ball leaves towards the net (+y): from its lowest point to its
    last; 0 when it does not travel across the floor."""
    seen = [np.asarray(point) for point in ball if point is not None]
    if len(seen) < 2:
        return 0.0
    lowest = min(seen, key=lambda point: point[2])
    travel = seen[-1][:2] - lowest[:2]
    if np.linalg.norm(travel) < 0.2:
        return 0.0
    return np.pi / 2 - float(np.arctan2(travel[1], travel[0]))


def court_placement(ball: Sequence, body: Sequence, service_line_y_m: float) -> Placement:
    """Return where to draw the serve: hips (else the ball) on the server's spot, lowest ball on
    the floor, ball leaving towards the net."""
    hips = [
        np.mean([joints[joint] for joint in HIPS], axis=0)
        for joints in body
        if joints and all(joint in joints for joint in HIPS)
    ]
    seen = [np.asarray(point) for point in ball if point is not None]
    standing = np.mean(hips, axis=0) if hips else (seen[0] if seen else np.zeros(3))
    floor_z = min(point[2] for point in seen) - BALL_RADIUS_M if seen else 0.0
    anchor = np.array([standing[0], standing[1], floor_z])
    spot = np.array([SERVER_X_M, service_line_y_m - BEHIND_SERVICE_LINE_M, 0.0])
    return Placement(turn_about_vertical(serve_heading_rad(ball)), anchor, spot)
