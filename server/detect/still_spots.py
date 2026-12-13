"""Remembers ball-like spots that never move (a lit window pane, fruit on a table), so the ball
detector passes over them to the ball in play: a ball in play moves, these sit still."""

import collections
import math

from lib.contracts import CameraId

RECENT_FRAMES = 46  # about a second of frames looked at
STILL_SHARE = 0.6  # a spot seen in this share of them, never moving, is not the ball in play
SAME_SPOT_PX = 4.0  # heatmap pixels (the network's 512 x 288 picture)

Spot = tuple[float, float]


class StillSpots:
    """Per camera, the ball-like spots seen in recent frames, and which of them never move."""

    def __init__(self):
        self.recent: dict[CameraId, collections.deque] = collections.defaultdict(
            lambda: collections.deque(maxlen=RECENT_FRAMES)
        )

    def is_still(self, camera_id: CameraId, spot: Spot) -> bool:
        """True if the spot was seen in at least STILL_SHARE of a full set of recent frames."""
        recent = self.recent[camera_id]
        if len(recent) < RECENT_FRAMES:
            return False
        frames_with_it = sum(
            any(math.dist(spot, seen) <= SAME_SPOT_PX for seen in spots) for spots in recent
        )
        return frames_with_it >= STILL_SHARE * RECENT_FRAMES

    def moving_spots(self, camera_id: CameraId, spots: list[Spot]) -> list[Spot]:
        """Remember this frame's spots; return those not still, in the order given."""
        moving = [spot for spot in spots if not self.is_still(camera_id, spot)]
        self.recent[camera_id].append(spots)
        return moving
