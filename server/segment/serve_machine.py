"""Stage 6: the serve's sequence in one camera's picture, as a state machine.

    IDLE -> HELD -> DROPPED -> BOUNCED -> STRUCK      (a drop seen from IDLE also counts)
                               BOUNCED -> HELD        (caught: a pre-serve dribble)

Ported from the hackathon's pi/fsm.py, which solved this on one camera. It works in 2D, on one
camera's raw sightings, because there a bounce is a clean turn upward: in 3D it is lost among
triangulation and camera-timing errors. 3D only measures the height at the contact found here.

Image v grows downwards. Velocities are differences between sightings at most max_gap_frames
apart. Rules that matter:
  - a serve bounces before it is hit, so after the drop the first sharp change is the bounce;
  - after the bounce, a sharp change near the first bounce's height is another bounce;
  - a change only stands if two gravity curves fit the path around it far better than one
    (find_kick): per-sighting speeds wobble by hundreds of px/s from 1-2 px of noise;
  - a soft hit that only bends the path is found by that fit alone, when the ball is lost.
With the server's skeleton (see(), as the hackathon did): held is a slow ball near a wrist or
above the hips; a turn within floor_share_of_body of the ankles is a floor bounce; a ball first
seen rising from hand height is a toss, not a rebound; "near the first bounce" is rebounce_m,
measured with the body's size (the hackathon's 6 ball radii: WASB's blob size is the network's,
not the ball's). Without a skeleton each falls back to pixels: any slow ball is held, and the
floor is the first bounce's height. Not ported: the ball growing towards the camera (ours are
side-on).
"""

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from lib.config import ServeMachineSettings
from lib.contracts import BallDetection2D, CameraId, Joint
from server.detect.pose import COCO_17_JOINT_INDEX

NS_PER_S = 1_000_000_000


class State(StrEnum):
    IDLE = "idle"
    HELD = "held"
    DROPPED = "dropped"
    BOUNCED = "bounced"
    STRUCK = "struck"


ORDER = list(State)


@dataclass
class Sighting:
    """The ball in one frame: where, and its velocity since the last sighting (px/s)."""

    frame: int
    t_ns: int
    u: float
    v: float
    du: float = 0.0
    dv: float = 0.0
    missed: int = 0  # frames without the ball just before this one

    @property
    def speed(self) -> float:
        return math.hypot(self.du, self.dv)


@dataclass(frozen=True)
class Player:
    """The server's body in one camera's picture, from the skeleton model (same pixels as the
    ball): what the hackathon's machine used to tell a held ball, a toss and a floor bounce."""

    wrists: tuple[tuple[float, float], ...]
    hip_v: float | None
    shoulder_v: float | None
    ankle_vs: tuple[float, ...]
    box: tuple[float, float, float, float] | None  # u0, v0, u1, v1 of the confident joints

    @classmethod
    def from_joints(cls, joints: Mapping[Joint, tuple[float, float, float]], min_confidence):
        """From joint -> (u, v, confidence); joints below min_confidence are left out."""
        seen = {joint: (u, v) for joint, (u, v, score) in joints.items() if score >= min_confidence}

        def mean_v(*names):
            vs = [seen[name][1] for name in names if name in seen]
            return sum(vs) / len(vs) if vs else None

        points = list(seen.values())
        box = None
        if points:
            us, vs = [u for u, _ in points], [v for _, v in points]
            box = (min(us), min(vs), max(us), max(vs))
        return cls(
            wrists=tuple(seen[j] for j in (Joint.LEFT_WRIST, Joint.RIGHT_WRIST) if j in seen),
            hip_v=mean_v(Joint.LEFT_HIP, Joint.RIGHT_HIP),
            shoulder_v=mean_v(Joint.LEFT_SHOULDER, Joint.RIGHT_SHOULDER),
            ankle_vs=tuple(seen[j][1] for j in (Joint.LEFT_ANKLE, Joint.RIGHT_ANKLE) if j in seen),
            box=box,
        )

    @classmethod
    def from_pose(cls, points, scores, min_confidence):
        """From the pose model's COCO-17 (points K x 2, scores K)."""
        joints = {
            joint: (float(points[index][0]), float(points[index][1]), float(scores[index]))
            for joint, index in COCO_17_JOINT_INDEX.items()
        }
        return cls.from_joints(joints, min_confidence)

    def floor_and_shoulder_v(self) -> tuple[float, float] | None:
        """(the floor under the feet, the shoulders) in image v, or None without both."""
        if not self.ankle_vs or self.shoulder_v is None:
            return None
        floor_v = max(self.ankle_vs)
        return (floor_v, self.shoulder_v) if floor_v > self.shoulder_v else None


@dataclass(frozen=True)
class Hit:
    """A serve seen in one camera: the contact, and the bounce before it."""

    contact_t_ns: int
    contact_uv: tuple[float, float]
    bounce_t_ns: int | None
    bounce_inferred: bool
    was_held: bool
    evidence: tuple[str, ...]


def gravity_fit_error(t: np.ndarray, u: np.ndarray, v: np.ndarray):
    """Fit u linear, v quadratic in t: (squared error, velocity at the end, at the start)."""
    fit_u = np.polyfit(t, u, 1)
    fit_v = np.polyfit(t, v, 2)
    error = float(((np.polyval(fit_u, t) - u) ** 2).sum() + ((np.polyval(fit_v, t) - v) ** 2).sum())
    rate_v = np.polyder(fit_v)
    return error, (fit_u[0], np.polyval(rate_v, t[-1])), (fit_u[0], np.polyval(rate_v, t[0]))


def incoming_departure(path, fitted_index, trigger_frame, settings):
    """Time the departure when three consecutive pictures diverge from the incoming arc."""
    times = np.array([(each.t_ns - path[0].t_ns) / NS_PER_S for each in path])
    pixels = np.array([(each.u, each.v) for each in path])
    tolerance_px = settings.kick_min_px_s / settings.frames_per_s
    for index in range(settings.kick_min_points, min(fitted_index + 1, len(path) - 2)):
        before, first = path[index - 1], path[index]
        if abs(before.frame - trigger_frame) > settings.refine_frames:
            continue
        if path[index + 2].frame - before.frame != 3:
            continue
        horizontal = np.polyfit(times[:index], pixels[:index, 0], 1)
        vertical = np.polyfit(times[:index], pixels[:index, 1], 2)
        sample = times[: index + 3]
        predicted = np.column_stack((np.polyval(horizontal, sample), np.polyval(vertical, sample)))
        residuals = pixels[: index + 3] - predicted
        if np.max(np.linalg.norm(residuals[:index], axis=1)) > tolerance_px:
            continue
        departures = residuals[index:]
        distance = np.linalg.norm(departures[0])
        if distance <= tolerance_px or np.any(np.diff(departures @ departures[0]) <= 0):
            continue
        middle = (times[index - 1] + times[index]) / 2
        return Sighting(
            before.frame,
            (before.t_ns + first.t_ns) // 2,
            float(np.polyval(horizontal, middle)),
            float(np.polyval(vertical, middle)),
        )
    return None


def find_kick(path, min_points, min_kick_px_s, min_gain, near_frame=None, window=None):
    """Where two gravity curves fit the path far better than one, with the velocity jumping by
    min_kick_px_s there: (index into path, jump px/s), or None. With near_frame, only splits
    within `window` frames of it count, so later events can't pull the contact away."""
    n = len(path)
    if n < 2 * min_points:
        return None
    t = np.array([each.t_ns for each in path], dtype=float) / NS_PER_S
    t -= t[0]
    u = np.array([each.u for each in path])
    v = np.array([each.v for each in path])
    one_curve, _, _ = gravity_fit_error(t, u, v)
    best = None
    for k in range(min_points - 1, n - min_points + 1):
        if near_frame is not None and abs(path[k].frame - near_frame) > window:
            continue
        before, end_velocity, _ = gravity_fit_error(t[: k + 1], u[: k + 1], v[: k + 1])
        after, _, start_velocity = gravity_fit_error(t[k:], u[k:], v[k:])
        jump = math.hypot(start_velocity[0] - end_velocity[0], start_velocity[1] - end_velocity[1])
        if best is None or before + after < best[1]:
            best = (k, before + after, jump)
    if best is None:
        return None
    k, two_curves, jump = best
    if one_curve / max(two_curves, 1e-6) >= min_gain and jump >= min_kick_px_s:
        return k, jump
    return None


@dataclass
class ServeMachine:
    """One camera's serve state machine: feed every sighting with update(), and finish() at the
    end; each returns a Hit once the contact is confirmed."""

    settings: ServeMachineSettings
    state: State = State.IDLE
    furthest: State = State.IDLE  # the furthest the serve got, for the reasons a serve wasn't seen
    recent: deque = field(default_factory=lambda: deque(maxlen=64))
    path: list = field(default_factory=list)  # sightings since the drop
    frame: int | None = None  # the last frame fed
    since_frame: int = 0  # when the current state began
    lost: int = 0
    slow_count: int = 0
    was_held: bool = False
    bounce: Sighting | None = None
    bounce_v: float | None = None  # image v of the first bounce
    bounce_inferred: bool = False
    fell_after_bounce: float = 0.0  # fastest fall since the bounce, px/s
    pending: tuple | None = None  # (contact Sighting, evidence) waiting for post_hit_s
    struck_frame: int | None = None
    t0_ns: int | None = None
    jumped_to: tuple | None = None  # (frame, u, v): a sighting too far from the last, unconfirmed
    player: Player | None = None  # the server's latest skeleton in this camera, if any

    # --- feeding ---------------------------------------------------------------------------

    def frame_of(self, t_ns: int) -> int:
        if self.t0_ns is None:
            self.t0_ns = t_ns
        return round((t_ns - self.t0_ns) * self.settings.frames_per_s / NS_PER_S)

    def time_of(self, frame: int) -> int:
        return self.t0_ns + round(frame * NS_PER_S / self.settings.frames_per_s)

    def update(self, t_ns: int, uv: tuple[float, float]) -> Hit | None:
        """Feed one sighting; frames since the last one count as frames without the ball."""
        frame = self.frame_of(t_ns)
        hit = self.skip_to(frame - 1)
        if self.frame is not None and frame <= self.frame:
            return hit  # same or older frame: already fed
        return hit or self.step(frame, t_ns, uv)

    def see(self, player: Player | None):
        """The server's latest skeleton in this camera (the hackathon fed one every few frames)."""
        self.player = player

    def finish(self, t_ns: int) -> Hit | None:
        """No more sightings after t_ns: run on until a lost ball and a pending hit are decided."""
        if self.t0_ns is None:
            return None
        s = self.settings
        lost = max(s.lost_frames, s.bounce_lost_frames)
        extra = lost + math.ceil(s.post_hit_s * s.frames_per_s) + 2
        return self.skip_to(self.frame_of(t_ns) + extra)

    def wait_until(self, t_ns: int) -> Hit | None:
        """No sighting up to t_ns (live: the ball has left this camera's picture)."""
        return None if self.t0_ns is None else self.skip_to(self.frame_of(t_ns))

    def skip_to(self, last_frame: int) -> Hit | None:
        start = 0 if self.frame is None else self.frame + 1
        for frame in range(start, last_frame + 1):
            hit = self.step(frame, self.time_of(frame), None)
            if hit is not None:
                return hit
        return None

    # --- one frame -------------------------------------------------------------------------

    def step(self, frame: int, t_ns: int, uv) -> Hit | None:
        s = self.settings
        self.frame = frame
        seen = previous = None
        if uv is not None and self.is_jump(frame, uv):
            uv = None  # another candidate, not the ball moving: treated as not seen
        if uv is not None:
            previous = self.recent[-1] if self.recent else None
            seen = Sighting(frame, t_ns, float(uv[0]), float(uv[1]))
            if previous is not None and frame - previous.frame <= s.max_gap_frames + 1:
                seconds = max((t_ns - previous.t_ns) / NS_PER_S, 1e-3)
                seen.du = (seen.u - previous.u) / seconds
                seen.dv = (seen.v - previous.v) / seconds
                seen.missed = frame - previous.frame - 1
            else:
                previous = None
            self.recent.append(seen)
            self.lost = 0
        else:
            self.lost += 1
        if self.state in (State.DROPPED, State.BOUNCED, State.STRUCK) and seen is not None:
            self.path.append(seen)
        handler = {
            State.IDLE: self.idle,
            State.HELD: self.held,
            State.DROPPED: self.in_flight,
            State.BOUNCED: self.in_flight,
            State.STRUCK: self.struck,
        }[self.state]
        return handler(seen, previous)

    def seconds_in_state(self) -> float:
        return (self.frame - self.since_frame) / self.settings.frames_per_s

    def go(self, state: State):
        self.state, self.since_frame, self.slow_count = state, self.frame, 0
        self.furthest = max(self.furthest, state, key=ORDER.index)

    def idle(self, seen, previous):
        s = self.settings
        if seen is None:
            return None
        if seen.speed <= s.held_max_px_s and self.near_hand(seen):
            self.slow_count += 1
            if self.slow_count >= s.held_min_frames:
                self.go(State.HELD)
                self.was_held = True
        elif self.is_dropping():
            self.drop()
        elif self.is_rising() and not self.is_toss(list(self.recent)[-s.rebound_frames - 1]):
            # first seen rising fast: the drop and bounce were missed
            self.path = list(self.recent)[-s.rebound_frames - 1 :]
            self.bounced_at(self.path[0], inferred=True, v=None)
        else:
            self.slow_count = 0
        return None

    def held(self, seen, previous):
        s = self.settings
        if seen is not None and self.is_dropping():
            self.drop()
        elif self.lost > s.held_lost_frames or self.seconds_in_state() > s.held_timeout_s:
            self.cancel()
        return None

    def in_flight(self, seen, previous):
        s = self.settings
        if seen is not None and previous is not None:
            before = [each for each in self.path[-4:] if each is not seen]
            if (
                self.state == State.DROPPED
                and seen.dv <= -s.bounce_min_up_px_s
                and max((each.dv for each in before), default=0) >= s.bounce_min_down_px_s
            ):
                lowest = max(before, key=lambda each: each.v, default=previous)
                missed = any(each.missed > 0 for each in [*before, seen])
                self.bounced_at(lowest, inferred=missed, v=lowest.v)
                return None
            # Every sighting a strike is judged from comes after the settle: at the bounce the
            # ball's own curve looked like a hit, 43-109 ms after it (2026-12-13).
            judged_from = min([*before, previous], key=lambda each: each.frame)
            settled = (
                self.state == State.DROPPED
                or judged_from.frame - self.bounce.frame > s.bounce_settle_frames
            )
            if self.state == State.BOUNCED and settled:
                if (
                    seen.dv <= -s.bounce_min_up_px_s
                    and self.fell_after_bounce >= s.reversal_min_down_px_s
                ):
                    lowest = max(before, key=lambda each: each.v, default=previous)
                    if self.near_floor(lowest):
                        self.bounced_at(lowest, inferred=False, v=lowest.v)  # bounced again
                    else:
                        self.strike(lowest, ("reversal",))
                    return None
                self.fell_after_bounce = max(self.fell_after_bounce, seen.dv)
            evidence = self.strike_evidence(seen, previous) if settled else []
            if evidence and self.state == State.DROPPED:
                # a serve bounces before it is hit: the first sharp change after the drop
                lowest = max([*before, previous], key=lambda each: each.v)
                self.bounced_at(lowest, inferred=True, v=lowest.v)
                return None
            if evidence and self.near_floor(previous):
                self.bounced_at(previous, inferred=False, v=previous.v)
                return None
            if evidence:
                self.strike(previous, tuple(evidence))
                return None
        if self.state == State.BOUNCED and seen is not None:
            if seen.speed <= s.held_max_px_s and seen.missed <= s.max_gap_frames:
                self.slow_count += 1
                if self.slow_count >= s.caught_min_frames and self.is_resting():  # a dribble
                    self.clear()
                    self.go(State.HELD)
                    self.was_held = True
                    return None
            else:
                self.slow_count = 0
        falling = self.state == State.DROPPED and self.path and self.path[-1].dv > 0
        max_lost = s.bounce_lost_frames if falling else s.lost_frames
        timeout = s.dropped_timeout_s if self.state == State.DROPPED else s.bounced_timeout_s
        ended = self.lost > max_lost or self.seconds_in_state() > timeout
        if ended and self.state == State.BOUNCED and self.try_kick():
            return None
        if self.lost > max_lost:
            if self.state == State.BOUNCED and self.path and self.left_picture(self.path[-1]):
                self.strike(self.path[-1], ("left_picture",))
            else:
                self.cancel()
        elif self.seconds_in_state() > timeout:
            self.cancel()
        return None

    def struck(self, seen, previous):
        s = self.settings
        if (self.frame - self.struck_frame) / s.frames_per_s < s.post_hit_s:
            return None
        contact, evidence = self.pending
        if self.stayed(contact, list(self.recent)):
            # Seen after the contact, and never far from it: stopped, not struck. A ball caught as
            # it fell after the bounce lifts a few px in the hand, a "reversal" (2026-12-14).
            # Caught, as a dribble is: held again, so the next lift is a new serve's.
            self.clear()
            self.go(State.HELD)
            self.was_held = True
            return None
        confirmed = self.confirm(contact, evidence)
        if confirmed is None:
            return None
        contact, evidence = confirmed
        hit = Hit(
            contact.t_ns,
            (contact.u, contact.v),
            None if self.bounce is None else self.bounce.t_ns,
            self.bounce_inferred,
            self.was_held,
            evidence,
        )
        self.cancel()
        return hit

    # --- tests on the recent sightings -----------------------------------------------------

    def is_jump(self, frame: int, uv) -> bool:
        """True if uv is further from the last sighting than the ball can move. Before the drop,
        two such sightings that agree mean the ball is over there, and the watch starts over from
        them; in flight they are only ignored, so a second spot (a lamp) can't end a serve."""
        s = self.settings
        last = self.recent[-1] if self.recent else None
        if last is None:
            return False
        frames = max(frame - last.frame, 1)
        if math.dist((last.u, last.v), uv) <= s.max_step_px * frames:
            self.jumped_to = None
            return False
        jumped, self.jumped_to = self.jumped_to, (frame, float(uv[0]), float(uv[1]))
        if jumped is not None and self.state in (State.IDLE, State.HELD):
            since = max(frame - jumped[0], 1)
            if math.dist(jumped[1:], uv) <= s.max_step_px * since:
                self.recent.clear()  # the ball is over there: what came before was elsewhere
                self.cancel()
                self.jumped_to = None
                return False
        return True

    def is_dropping(self) -> bool:
        """The last drop_frames sightings fall faster than drop_min_px_s, speeding up."""
        s = self.settings
        if len(self.recent) < s.drop_frames:
            return False
        last = list(self.recent)[-s.drop_frames :]
        if any(each.missed > s.max_gap_frames for each in last[1:]):
            return False
        falls = [each.dv for each in last]
        return all(each >= s.drop_min_px_s for each in falls) and all(
            later >= earlier - s.drop_speedup_tolerance_px_s
            for earlier, later in zip(falls, falls[1:], strict=False)
        )

    def is_resting(self) -> bool:
        """The last caught_min_frames sightings don't fall under gravity: a ball in a hand, not
        one slowing at the top of its bounce (seen from far away that is slow for a while)."""
        s = self.settings
        last = list(self.recent)[-s.caught_min_frames :]
        t = np.array([each.t_ns for each in last], dtype=float) / NS_PER_S
        curve = np.polyfit(t - t[0], [each.v for each in last], 2)
        return 2 * curve[0] < s.caught_max_fall_px_s2

    def stayed(self, contact: Sighting, sightings: Sequence[Sighting]) -> bool:
        """The ball never moved like a struck one just after the contact: stopped (caught).
        A struck ball is fast at once, even flying away from a side camera (~700 px/s,
        live_20261214_152305); a caught one is slow, bar a lone noisy reading as the hand moves
        (live_20261214_152647). Distance in the picture can't tell them apart, nor speed over
        the whole wait: a struck ball may be caught later."""
        after = [each for each in sightings if each.frame > contact.frame][:6]
        if len(after) < self.settings.kick_min_points:
            return False  # lost at once: a struck ball blurs and flies off
        fast = sum(each.speed >= self.settings.kick_min_px_s for each in after)
        return fast < 2

    def is_rising(self) -> bool:
        """The last rebound_frames sightings all rise faster than bounce_min_up_px_s."""
        s = self.settings
        if len(self.recent) < s.rebound_frames + 1:
            return False
        last = list(self.recent)[-s.rebound_frames :]
        return all(
            each.missed <= s.max_gap_frames and each.dv <= -s.bounce_min_up_px_s for each in last
        )

    def near_hand(self, sighting: Sighting) -> bool:
        """A slow ball near a wrist, or above the hips inside the body: held. Without a skeleton
        any slow ball is (the hackathon's _near_hand)."""
        player = self.player
        if player is None:
            return True
        reach = self.settings.held_wrist_px
        if any(math.dist((sighting.u, sighting.v), wrist) <= reach for wrist in player.wrists):
            return True
        if player.hip_v is None or player.box is None:
            return False
        margin = self.settings.toss_margin_px
        return (
            sighting.v <= player.hip_v
            and player.box[0] - margin <= sighting.u <= player.box[2] + margin
        )

    def is_toss(self, start: Sighting) -> bool:
        """A ball rising from hand height is a toss, not a rebound off the floor. Without a
        skeleton it can't be told and the rebound is allowed (the hackathon's _is_toss)."""
        player = self.player
        if player is None or player.hip_v is None:
            return False
        if start.v < player.hip_v:
            return True
        return self.near_hand(start) and start.v < player.hip_v + self.settings.toss_margin_px

    def floor_zone_v(self) -> float | None:
        """Image v below which a turn is a floor bounce: floor_share_of_body of the
        ankle-to-shoulder height above the ankles. None without a skeleton."""
        body = self.player.floor_and_shoulder_v() if self.player else None
        if body is None:
            return None
        floor_v, shoulder_v = body
        return floor_v - self.settings.floor_share_of_body * (floor_v - shoulder_v)

    def rebounce_px(self) -> float:
        """How close to the first bounce's height a turn is another bounce: rebounce_m at the
        body's scale with a skeleton, else rebounce_px."""
        body = self.player.floor_and_shoulder_v() if self.player else None
        if body is None:
            return self.settings.rebounce_px
        floor_v, shoulder_v = body
        px_per_m = (floor_v - shoulder_v) / self.settings.shoulder_to_ankle_m
        return self.settings.rebounce_m * px_per_m

    def near_floor(self, sighting: Sighting) -> bool:
        """Is this low point another bounce rather than a racket contact?

        With the floor not seen yet (the ball was first seen rising), the lowest point so far is
        it: a ball lifted or tossed up before the serve looked like one rising off a missed
        bounce, and its real bounce was then called the hit, live too early (2026-12-13).
        """
        floor_v = self.floor_zone_v()
        if floor_v is not None and sighting.v >= floor_v:
            return True
        if self.bounce_v is None:
            return sighting.v >= max(each.v for each in self.path)
        return sighting.v >= self.bounce_v - self.rebounce_px()

    def left_picture(self, sighting: Sighting) -> bool:
        s, edge = self.settings, self.settings.edge_px
        return (
            sighting.u < edge
            or sighting.v < edge
            or sighting.u > s.image_width_px - edge
            or sighting.v > s.image_height_px - edge
        )

    def strike_evidence(self, seen: Sighting, previous: Sighting) -> list[str]:
        s = self.settings
        evidence = []
        recent = [each for each in self.path[-4:] if each is not seen]
        reference = max([each.speed for each in recent] + [previous.speed])
        if seen.speed >= s.strike_min_px_s and seen.speed >= s.strike_speedup * max(
            reference, s.strike_speed_floor_px_s
        ):
            evidence.append("speed_jump")
        if seen.speed >= s.strike_min_px_s and previous.speed >= s.strike_speed_floor_px_s:
            cosine = (seen.du * previous.du + seen.dv * previous.dv) / (seen.speed * previous.speed)
            if math.degrees(math.acos(max(-1.0, min(1.0, cosine)))) >= s.strike_turn_deg:
                evidence.append("turn")
        if seen.missed >= 1:
            seconds = (seen.t_ns - previous.t_ns) / NS_PER_S
            expected = (previous.u + previous.du * seconds, previous.v + previous.dv * seconds)
            if math.dist((seen.u, seen.v), expected) > s.strike_jump_px:
                evidence.append("jump")
        return evidence

    # --- transitions -----------------------------------------------------------------------

    def drop(self):
        last = list(self.recent)[-self.settings.drop_frames - 1 :]
        self.path = last[1:]
        self.go(State.DROPPED)

    def bounced_at(self, sighting: Sighting, inferred: bool, v: float | None):
        if v is not None and (self.bounce_v is None or v > self.bounce_v):
            # The floor is the lowest bounce seen: a false first "bounce" in the hand (one frame
            # after the drop) made the real hit, below it, read as another bounce (serve 79).
            self.bounce_v = v
        self.bounce, self.bounce_inferred = sighting, inferred
        self.fell_after_bounce = 0.0
        self.go(State.BOUNCED)

    def strike(self, contact: Sighting, evidence: tuple[str, ...]):
        self.pending = (contact, evidence)
        self.struck_frame = self.frame
        self.go(State.STRUCK)

    def after_bounce(self) -> list[Sighting]:
        settle = self.settings.bounce_settle_frames
        return [each for each in self.path if each.frame > self.bounce.frame + settle]

    def try_kick(self) -> bool:
        """A soft hit that only bent the path since the bounce."""
        s = self.settings
        path = self.after_bounce()
        kick = find_kick(path, s.kick_min_points, s.kick_min_px_s, s.kick_min_fit_gain)
        if kick is None or self.near_floor(path[kick[0]]) or self.stayed(path[kick[0]], path):
            return False
        self.strike(path[kick[0]], ("kick",))
        return True

    def confirm(self, contact: Sighting, evidence: tuple[str, ...]):
        """(contact, evidence) moved to the fitted split, or None: it was noise or another
        bounce, and the machine is back to watching the bounced ball."""
        s = self.settings
        if evidence in (("kick",), ("left_picture",)):
            return contact, evidence  # already a fit, or nothing after the contact to fit
        reach = s.refine_frames + 2 * s.kick_min_points
        path = [each for each in self.after_bounce() if abs(each.frame - contact.frame) <= reach]
        after = sum(each.frame > contact.frame for each in path)
        if len(path) - after < s.kick_min_points:
            # Too soon after the bounce to fit the flight in: the bounce's own curve, called a hit
            # 43-109 ms after it on 4 of 7 serves (2026-12-13). Keep watching.
            self.state = State.BOUNCED
            self.pending = None
            return None
        if after < s.kick_min_points:
            return contact, evidence  # the ball left soon after: nothing to fit, trust the trigger
        kick = find_kick(
            path,
            s.kick_min_points,
            s.kick_min_px_s,
            s.kick_min_fit_gain,
            near_frame=contact.frame,
            window=s.refine_frames,
        )
        if kick is None:
            self.state = State.BOUNCED  # noise: keep watching (the bounce's timeout still runs)
            self.pending = None
            return None
        fitted = path[kick[0]]
        if self.near_floor(fitted):
            self.pending = None
            self.bounced_at(fitted, inferred=False, v=fitted.v)
            return None
        departure = incoming_departure(path, kick[0], contact.frame, s)
        if departure is not None and not self.near_floor(departure):
            return departure, (*evidence, "incoming_path")
        if fitted.frame != contact.frame:
            return fitted, (*evidence, "fit")
        return contact, evidence

    def clear(self):
        self.path, self.bounce, self.bounce_v = [], None, None
        self.bounce_inferred, self.fell_after_bounce = False, 0.0
        self.pending = self.struck_frame = None

    def cancel(self):
        self.clear()
        self.was_held = False
        self.go(State.IDLE)


def how_clear(hit: Hit) -> int:
    """2: the hit itself was seen; 1: only a fit found it; 0: the ball was just lost at the
    picture's edge (its contact is the last sighting, maybe frames after the real one)."""
    if hit.evidence[0] == "left_picture":
        return 0
    return 1 if hit.evidence[0] == "kick" else 2


@dataclass(frozen=True)
class ServeSeen:
    """The serve both cameras' machines saw: the hit chosen from each camera, how far each
    camera got, and every hit each saw (a dribble or a second bounce can make more than one)."""

    hits: dict[CameraId, Hit]
    furthest: dict[CameraId, State]
    every_hit: dict[CameraId, list[Hit]] = field(default_factory=dict)

    def clearest(self) -> list[Hit]:
        """The hits seen most clearly: a camera that saw the hit outweighs one that lost it."""
        if not self.hits:
            return []
        best = max(how_clear(hit) for hit in self.hits.values())
        return [hit for hit in self.hits.values() if how_clear(hit) == best]

    def contact_ns(self) -> int | None:
        """The contact on the shared clock: the clearest cameras' mean."""
        hits = self.clearest()
        return round(sum(hit.contact_t_ns for hit in hits) / len(hits)) if hits else None

    def bounce_ns(self) -> int | None:
        times = [hit.bounce_t_ns for hit in self.hits.values() if hit.bounce_t_ns is not None]
        return min(times) if times else None

    def disagreement_ns(self) -> int:
        times = [hit.contact_t_ns for hit in self.clearest()]
        return max(times) - min(times) if times else 0


def pick_hits(
    every_hit: dict[CameraId, list[Hit]], agree_ns: int, live_hit_ns: int | None
) -> dict[CameraId, Hit]:
    """One hit per camera: the earliest pair the cameras agree on; else each camera's hit nearest
    the one seen live, or its first."""
    cameras = [camera_id for camera_id, hits in every_hit.items() if hits]
    if len(cameras) == 2:
        first, second = cameras
        pairs = [
            (a, b)
            for a in every_hit[first]
            for b in every_hit[second]
            if abs(a.contact_t_ns - b.contact_t_ns) <= agree_ns
        ]
        if pairs:
            a, b = min(pairs, key=lambda pair: min(each.contact_t_ns for each in pair))
            return {first: a, second: b}
    if live_hit_ns is None:
        return {camera_id: every_hit[camera_id][0] for camera_id in cameras}
    return {
        camera_id: min(every_hit[camera_id], key=lambda hit: abs(hit.contact_t_ns - live_hit_ns))
        for camera_id in cameras
    }


def watch_serve(
    detections: Sequence[BallDetection2D],
    settings: ServeMachineSettings,
    live_hit_ns: int | None = None,
    players: Mapping[CameraId, Sequence[tuple[int, Player]]] | None = None,
) -> ServeSeen:
    """Run one machine per camera over its sightings (times on the shared clock). players gives
    each camera's skeletons as (t_ns, Player); each machine sees the latest before a sighting."""
    every_hit, furthest = {}, {}
    for camera_id in sorted({each.camera_id for each in detections}):
        sightings = sorted(
            (each for each in detections if each.camera_id == camera_id), key=lambda e: e.t_ns
        )
        bodies = sorted((players or {}).get(camera_id, ()), key=lambda each: each[0])
        machine, shown = ServeMachine(settings), 0
        hits = []
        for sighting in sightings:
            while shown < len(bodies) and bodies[shown][0] <= sighting.t_ns:
                machine.see(bodies[shown][1])
                shown += 1
            hits.append(machine.update(sighting.t_ns, sighting.uv))
        hits.append(machine.finish(sightings[-1].t_ns))
        every_hit[camera_id] = [hit for hit in hits if hit is not None]
        furthest[camera_id] = machine.furthest
    agree_ns = round(settings.contact_agree_s * NS_PER_S)
    return ServeSeen(pick_hits(every_hit, agree_ns, live_hit_ns), furthest, every_hit)
