"""Stage 3, live: once the umpire presses Ready, when the serve happens, from live ball sightings.

The serve starts once min_start_sightings moving balls come with no gap of quiet_s between them
(a ball lying still never moves; a lone false sighting is forgotten). It ends seconds_after_hit
after the hit: the ball suddenly hit_speedup times faster, two sightings in a row heading the
same way (a bounce comes off slower; a false sighting jumps about). A hit only counts once the
bounce is seen: the ball falling at least bounce_drop_px, then turning up (the
top of the toss turns the other way, and a ball speeding up as it falls is not hit). A ball that
moves and goes still again, or keeps moving for max_serve_s, with no hit (carried back, bounced
before serving) is forgotten and watching goes on: only a hit is judged. The video window
around the hit, on each camera's own sensor clock, then goes to the judge.
"""

import collections
import logging
import math
from collections.abc import Mapping

from lib.config import LiveServeSettings
from lib.contracts import BallDetection2D, CameraId

log = logging.getLogger(__name__)

NANOSECONDS_PER_SECOND = 1_000_000_000
HIT_MAX_GAP_S = 0.25  # sightings further apart than this say nothing about a hit
BOUNCE_FALL_S = 0.6  # a drop from the hand reaches the floor within this

Window = dict[CameraId, tuple[int, int]]


class LiveServe:
    """The moving-ball sightings of one serve, fed in as they are found."""

    def __init__(self, settings: LiveServeSettings):
        self.settings = settings
        self.last_by_camera: dict[CameraId, BallDetection2D] = {}
        self.recent_by_camera = collections.defaultdict(lambda: collections.deque(maxlen=30))
        self.hit: BallDetection2D | None = None  # the last sighting before the hit
        self.hit_at_s: float | None = None
        self.moving: list[BallDetection2D] = []
        self.started_at_s: float | None = None
        self.has_bounced = False
        self.slowest_since_bounce: dict[CameraId, float] = {}  # px/s, the rise to the strike
        self.last_moving_at_s: float | None = None

    def add(self, sighting: BallDetection2D, now_s: float) -> None:
        """Keep the sighting if the ball moved since its camera's last one; now_s is monotonic."""
        previous = self.last_by_camera.get(sighting.camera_id)
        self.last_by_camera[sighting.camera_id] = sighting
        if previous is None or previous.t_ns == sighting.t_ns:
            return
        recent = self.recent_by_camera[sighting.camera_id]
        recent.append(sighting)
        if len(recent) >= 3 and self.is_bounce(sighting.camera_id, *list(recent)[-3:]):
            if not self.has_bounced:
                log.info(
                    "live: bounce seen by %s at v %.0f px", sighting.camera_id, recent[-2].uv[1]
                )
            self.has_bounced = True
            self.slowest_since_bounce[sighting.camera_id] = math.inf
        if sighting.camera_id in self.slowest_since_bounce and len(recent) >= 2:
            step_speed = speed_px_s(recent[-2], recent[-1])
            slowest = self.slowest_since_bounce[sighting.camera_id]
            self.slowest_since_bounce[sighting.camera_id] = min(slowest, step_speed)
        if (
            self.hit is None
            and self.has_bounced
            and len(recent) >= 3
            and self.is_hit(*list(recent)[-3:])
        ):
            self.hit, self.hit_at_s = recent[-3], now_s
            log.info(
                "live: hit seen by %s: left at %.0f px/s, slowest since the bounce %.0f px/s",
                sighting.camera_id,
                speed_px_s(recent[-3], recent[-2]),
                self.slowest_since_bounce.get(sighting.camera_id, 0.0),
            )
        if math.dist(previous.uv, sighting.uv) < self.settings.min_move_px:
            return
        if self.started_at_s is None and self.is_quiet(now_s):
            self.moving.clear()  # stray sightings long before: not the start of this serve
        self.moving.append(sighting)
        self.last_moving_at_s = now_s
        if self.started_at_s is None and len(self.moving) >= self.settings.min_start_sightings:
            self.started_at_s = now_s
            log.info("live: ball moving (%d sightings)", len(self.moving))

    def is_bounce(self, camera_id: CameraId, before, at, after) -> bool:
        """True if the ball fell at least bounce_drop_px to `at` in the last BOUNCE_FALL_S and
        turned back up there (image v grows downwards)."""
        if not before.uv[1] < at.uv[1] > after.uv[1]:
            return False
        fall_ns = BOUNCE_FALL_S * NANOSECONDS_PER_SECOND
        highest_v = min(
            each.uv[1]
            for each in self.recent_by_camera[camera_id]
            if 0 <= at.t_ns - each.t_ns <= fall_ns
        )
        return at.uv[1] - highest_v >= self.settings.bounce_drop_px

    def is_hit(self, at, after, later) -> bool:
        """True if the ball left `at` hit: far faster than at its slowest since the bounce, then
        heading one way. Sightings 65 ms apart can split the strike over two steps, so the step
        just before the hit may already be fast."""
        gaps_s = [(later.t_ns - after.t_ns), (after.t_ns - at.t_ns)]
        if max(gaps_s) > HIT_MAX_GAP_S * NANOSECONDS_PER_SECOND:
            return False
        # A camera that did not see the bounce (it can be below its picture) has no slow speed
        # to compare with: only hit_min_px_s counts for it.
        came = self.slowest_since_bounce.get(at.camera_id, 0.0)
        left, then = speed_px_s(at, after), speed_px_s(after, later)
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
        """True seconds_after_hit after the hit; a moving ball with no hit is forgotten instead."""
        if self.hit_at_s is not None:
            return now_s - self.hit_at_s >= self.settings.seconds_after_hit
        if self.started_at_s is not None and (
            self.is_quiet(now_s) or now_s - self.started_at_s >= self.settings.max_serve_s
        ):
            log.info(
                "live: ball forgotten, no hit after %.1f s (bounce seen: %s)",
                now_s - self.started_at_s,
                self.has_bounced,
            )
            self.moving.clear()
            self.started_at_s, self.has_bounced = None, False
            self.slowest_since_bounce.clear()
        return False

    def window(self, offsets_ns: Mapping[CameraId, int]) -> Window:
        """Each camera's video window around the moving sightings, on its own sensor clock.

        offsets_ns turn each camera's sensor time into shared time, so a camera that never saw
        the ball still gets the same stretch of the serve.
        """
        hit_ns = self.hit.t_ns + offsets_ns[self.hit.camera_id]
        start_ns = hit_ns - round(self.settings.seconds_before_hit * NANOSECONDS_PER_SECOND)
        end_ns = hit_ns + round(self.settings.seconds_after_hit * NANOSECONDS_PER_SECOND)
        return {
            camera_id: (start_ns - offset_ns, end_ns - offset_ns)
            for camera_id, offset_ns in offsets_ns.items()
        }


def speed_px_s(earlier: BallDetection2D, later: BallDetection2D) -> float:
    """How fast the ball moved between two sightings, in raw pixels a second."""
    seconds = (later.t_ns - earlier.t_ns) / NANOSECONDS_PER_SECOND
    return math.dist(earlier.uv, later.uv) / seconds if seconds > 0 else 0.0
