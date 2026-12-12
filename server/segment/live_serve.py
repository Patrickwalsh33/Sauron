"""Stage 3, live: once the umpire presses Ready, when the serve happens, from live ball sightings.

The serve starts once min_start_sightings moving balls come with no gap of quiet_s between them
(a ball lying still never moves; a lone false sighting is forgotten). It ends seconds_after_hit
after the hit: the ball suddenly hit_speedup times faster, two sightings in a row heading the
same way (a bounce comes off slower; a false sighting jumps about). With no hit seen it ends once
no moving ball has been seen for quiet_s, or max_serve_s after it started. Its video window, on
each camera's own sensor clock, then goes to the judge.
"""

import collections
import math
from collections.abc import Mapping

from lib.config import LiveServeSettings
from lib.contracts import BallDetection2D, CameraId

NANOSECONDS_PER_SECOND = 1_000_000_000
HIT_MAX_GAP_S = 0.25  # sightings further apart than this say nothing about a hit

Window = dict[CameraId, tuple[int, int]]


class LiveServe:
    """The moving-ball sightings of one serve, fed in as they are found."""

    def __init__(self, settings: LiveServeSettings):
        self.settings = settings
        self.last_by_camera: dict[CameraId, BallDetection2D] = {}
        self.recent_by_camera = collections.defaultdict(lambda: collections.deque(maxlen=4))
        self.hit: BallDetection2D | None = None  # the last sighting before the hit
        self.hit_at_s: float | None = None
        self.moving: list[BallDetection2D] = []
        self.started_at_s: float | None = None
        self.last_moving_at_s: float | None = None

    def add(self, sighting: BallDetection2D, now_s: float) -> None:
        """Keep the sighting if the ball moved since its camera's last one; now_s is monotonic."""
        previous = self.last_by_camera.get(sighting.camera_id)
        self.last_by_camera[sighting.camera_id] = sighting
        if previous is None or previous.t_ns == sighting.t_ns:
            return
        recent = self.recent_by_camera[sighting.camera_id]
        recent.append(sighting)
        if self.hit is None and len(recent) == 4 and self.is_hit(*recent):
            self.hit, self.hit_at_s = recent[1], now_s
        if math.dist(previous.uv, sighting.uv) < self.settings.min_move_px:
            return
        if self.started_at_s is None and self.is_quiet(now_s):
            self.moving.clear()  # stray sightings long before: not the start of this serve
        self.moving.append(sighting)
        self.last_moving_at_s = now_s
        if self.started_at_s is None and len(self.moving) >= self.settings.min_start_sightings:
            self.started_at_s = now_s

    def is_hit(self, before, at, after, later) -> bool:
        """True if the ball left `at` hit: far faster than it came, then heading one way."""
        pairs = [(before, at), (at, after), (after, later)]
        gaps_s = [(b.t_ns - a.t_ns) / NANOSECONDS_PER_SECOND for a, b in pairs]
        if max(gaps_s) > HIT_MAX_GAP_S or len(self.moving) < self.settings.min_start_sightings:
            return False
        came, left, then = (
            math.dist(a.uv, b.uv) / s for (a, b), s in zip(pairs, gaps_s, strict=True)
        )
        fast = self.settings.hit_min_px_s
        if left < max(fast, self.settings.hit_speedup * came) or then < fast:
            return False
        if not 0.5 <= then / left <= 2.0:  # a real ball keeps its speed; false sightings do not
            return False
        turn = math.degrees(
            abs(
                math.atan2(later.uv[1] - after.uv[1], later.uv[0] - after.uv[0])
                - math.atan2(after.uv[1] - at.uv[1], after.uv[0] - at.uv[0])
            )
        )
        return min(turn, 360 - turn) <= self.settings.hit_max_turn_deg

    def is_quiet(self, now_s: float) -> bool:
        """True when no moving ball has been seen for quiet_s."""
        if self.last_moving_at_s is None:
            return True
        return now_s - self.last_moving_at_s >= self.settings.quiet_s

    def is_over(self, now_s: float) -> bool:
        """True once the serve has started and the ball has been still or gone for quiet_s."""
        if self.hit_at_s is not None:
            return now_s - self.hit_at_s >= self.settings.seconds_after_hit
        if self.started_at_s is None:
            return False
        return self.is_quiet(now_s) or now_s - self.started_at_s >= self.settings.max_serve_s

    def window(self, offsets_ns: Mapping[CameraId, int]) -> Window:
        """Each camera's video window around the moving sightings, on its own sensor clock.

        offsets_ns turn each camera's sensor time into shared time, so a camera that never saw
        the ball still gets the same stretch of the serve.
        """
        hit_ns = self.hit_ns(offsets_ns)
        if hit_ns is not None:  # only around the hit: the drop, the bounce and the strike
            start_ns = hit_ns - round(self.settings.seconds_before_hit * NANOSECONDS_PER_SECOND)
            end_ns = hit_ns + round(self.settings.seconds_after_hit * NANOSECONDS_PER_SECOND)
        else:
            shared_ns = [each.t_ns + offsets_ns[each.camera_id] for each in self.moving]
            before_ns = round(self.settings.seconds_before_first_sighting * NANOSECONDS_PER_SECOND)
            after_ns = round(self.settings.seconds_after_last_sighting * NANOSECONDS_PER_SECOND)
            start_ns, end_ns = min(shared_ns) - before_ns, max(shared_ns) + after_ns
        return {
            camera_id: (start_ns - offset_ns, end_ns - offset_ns)
            for camera_id, offset_ns in offsets_ns.items()
        }

    def hit_ns(self, offsets_ns: Mapping[CameraId, int]) -> int | None:
        """When the hit was seen, on the shared clock; None if no hit was seen."""
        if self.hit is None:
            return None
        return self.hit.t_ns + offsets_ns[self.hit.camera_id]
