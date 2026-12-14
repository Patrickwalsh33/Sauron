"""Stage 3, live: once the umpire presses Ready, when the serve happens, from live ball sightings.

Each camera's sightings go to its own serve state machine (server/segment/serve_machine.py, the
same one the judge runs): held, dropped, bounced, struck. The serve ends seconds_after_hit after
the first camera's struck; only a hit is judged, so a ball carried back or caught after its
bounce never is. Moving sightings (min_move_px apart) are only counted, for the screen. The
video window around the hit, on each camera's own sensor clock, then goes to the judge.
"""

import logging
import math
from collections.abc import Mapping
from dataclasses import replace

from lib.config import LiveServeSettings, ServeMachineSettings
from lib.contracts import BallDetection2D, CameraId
from server.segment.serve_machine import ORDER, Hit, ServeMachine, State

log = logging.getLogger(__name__)

NANOSECONDS_PER_SECOND = 1_000_000_000

Window = dict[CameraId, tuple[int, int]]


class LiveServe:
    """The serve after Ready, from live sightings: one serve state machine per camera (the same
    one that judges) decides held, dropped, bounced and struck; moving sightings are counted for
    the screen."""

    def __init__(self, settings: LiveServeSettings, machine_settings: ServeMachineSettings):
        self.settings = settings
        self.machine_settings = machine_settings
        self.machines: dict[CameraId, ServeMachine] = {}
        self.last_by_camera: dict[CameraId, BallDetection2D] = {}
        self.added_at_s: dict[CameraId, float] = {}
        self.hit: BallDetection2D | None = None  # the ball at the contact
        self.hit_at_s: float | None = None
        self.moving: list[BallDetection2D] = []
        self.started_at_s: float | None = None
        self.last_moving_at_s: float | None = None

    def ball_state(self) -> State:
        """The furthest any camera's machine is now: what the umpire screen shows."""
        if self.hit is not None:
            return State.STRUCK
        states = [machine.state for machine in self.machines.values()]
        return max(states, key=ORDER.index, default=State.IDLE)

    def see(self, camera_id: CameraId, player) -> None:
        """The server's latest skeleton in one camera, for that camera's machine (a Player)."""
        self.machines.setdefault(camera_id, ServeMachine(self.machine_settings)).see(player)

    def add(self, sighting: BallDetection2D, now_s: float) -> None:
        """Feed one sighting (on its camera's own clock); now_s is monotonic."""
        previous = self.last_by_camera.get(sighting.camera_id)
        if previous is not None and previous.t_ns >= sighting.t_ns:
            return
        self.last_by_camera[sighting.camera_id] = sighting
        self.added_at_s[sighting.camera_id] = now_s
        machine = self.machines.setdefault(sighting.camera_id, ServeMachine(self.machine_settings))
        was = machine.state
        self.took(machine.update(sighting.t_ns, sighting.uv), sighting, now_s)
        seen = machine.recent[-1] if machine.recent else None
        log.debug(
            "live: %s %s->%s at (%.0f, %.0f) speed %.0f down %.0f px/s, %d frames missed",
            sighting.camera_id,
            was,
            machine.state,
            *sighting.uv,
            seen.speed if seen else 0,
            seen.dv if seen else 0,
            seen.missed if seen else 0,
        )
        if previous is None or math.dist(previous.uv, sighting.uv) < self.settings.min_move_px:
            return
        if self.started_at_s is None and self.is_quiet(now_s):
            self.moving.clear()  # stray sightings long before: not the start of this serve
        self.moving.append(sighting)
        self.last_moving_at_s = now_s
        if self.started_at_s is None and len(self.moving) >= self.settings.min_start_sightings:
            self.started_at_s = now_s
            log.info("live: ball moving (%d sightings)", len(self.moving))

    def took(self, hit: Hit | None, sighting: BallDetection2D, now_s: float) -> None:
        if hit is None or self.hit is not None:
            return
        self.hit = replace(sighting, t_ns=hit.contact_t_ns, uv=hit.contact_uv)
        self.hit_at_s = now_s
        log.info(
            "live: hit seen by %s (%s; bounce %s, held %s)",
            sighting.camera_id,
            "+".join(hit.evidence),
            "inferred" if hit.bounce_inferred else "seen",
            hit.was_held,
        )

    def tick(self, now_s: float) -> None:
        """Let time pass for cameras that have stopped seeing the ball (it left the picture), so
        a hit waiting for its last frames is decided."""
        for camera_id, machine in self.machines.items():
            last = self.last_by_camera.get(camera_id)
            if last is None:
                continue  # a skeleton came before any ball: no time to let pass yet
            waited_ns = round((now_s - self.added_at_s[camera_id]) * NANOSECONDS_PER_SECOND)
            self.took(machine.wait_until(last.t_ns + waited_ns), last, now_s)

    def is_quiet(self, now_s: float) -> bool:
        """True when no moving ball has been seen for quiet_s."""
        if self.last_moving_at_s is None:
            return True
        return now_s - self.last_moving_at_s >= self.settings.quiet_s

    def is_over(self, now_s: float) -> bool:
        """True seconds_after_hit after the hit; a moving ball with no hit is forgotten instead."""
        self.tick(now_s)
        if self.hit_at_s is not None:
            return now_s - self.hit_at_s >= self.settings.seconds_after_hit
        if self.started_at_s is not None and (
            self.is_quiet(now_s) or now_s - self.started_at_s >= self.settings.max_serve_s
        ):
            log.info(
                "live: ball moved, no hit after %.1f s (got to %s)",
                now_s - self.started_at_s,
                self.ball_state(),
            )
            self.moving.clear()
            self.started_at_s = None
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
