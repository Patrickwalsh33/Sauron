"""Stage 3, live: once the umpire presses Ready, when the serve happens, from live ball sightings.

The serve starts once min_start_sightings moving balls come with no gap of quiet_s between them
(a ball lying still never moves; a lone false sighting is forgotten). It ends once no moving ball
has been seen for quiet_s, or max_serve_s after it started. Its video window, on
each camera's own sensor clock, then goes to the judge.
"""

import math
from collections.abc import Mapping

from lib.config import LiveServeSettings
from lib.contracts import BallDetection2D, CameraId

NANOSECONDS_PER_SECOND = 1_000_000_000

Window = dict[CameraId, tuple[int, int]]


class LiveServe:
    """The moving-ball sightings of one serve, fed in as they are found."""

    def __init__(self, settings: LiveServeSettings):
        self.settings = settings
        self.last_by_camera: dict[CameraId, BallDetection2D] = {}
        self.moving: list[BallDetection2D] = []
        self.started_at_s: float | None = None
        self.last_moving_at_s: float | None = None

    def add(self, sighting: BallDetection2D, now_s: float) -> None:
        """Keep the sighting if the ball moved since its camera's last one; now_s is monotonic."""
        previous = self.last_by_camera.get(sighting.camera_id)
        self.last_by_camera[sighting.camera_id] = sighting
        if previous is None or previous.t_ns == sighting.t_ns:
            return
        if math.dist(previous.uv, sighting.uv) < self.settings.min_move_px:
            return
        if self.started_at_s is None and self.is_quiet(now_s):
            self.moving.clear()  # stray sightings long before: not the start of this serve
        self.moving.append(sighting)
        self.last_moving_at_s = now_s
        if self.started_at_s is None and len(self.moving) >= self.settings.min_start_sightings:
            self.started_at_s = now_s

    def is_quiet(self, now_s: float) -> bool:
        """True when no moving ball has been seen for quiet_s."""
        if self.last_moving_at_s is None:
            return True
        return now_s - self.last_moving_at_s >= self.settings.quiet_s

    def is_over(self, now_s: float) -> bool:
        """True once the serve has started and the ball has been still or gone for quiet_s."""
        if self.started_at_s is None:
            return False
        return self.is_quiet(now_s) or now_s - self.started_at_s >= self.settings.max_serve_s

    def window(self, offsets_ns: Mapping[CameraId, int]) -> Window:
        """Each camera's video window around the moving sightings, on its own sensor clock.

        offsets_ns turn each camera's sensor time into shared time, so a camera that never saw
        the ball still gets the same stretch of the serve.
        """
        shared_ns = [sighting.t_ns + offsets_ns[sighting.camera_id] for sighting in self.moving]
        before_ns = round(self.settings.seconds_before_first_sighting * NANOSECONDS_PER_SECOND)
        after_ns = round(self.settings.seconds_after_last_sighting * NANOSECONDS_PER_SECOND)
        start_ns, end_ns = min(shared_ns) - before_ns, max(shared_ns) + after_ns
        return {
            camera_id: (start_ns - offset_ns, end_ns - offset_ns)
            for camera_id, offset_ns in offsets_ns.items()
        }
