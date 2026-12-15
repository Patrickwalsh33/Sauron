"""The serve state machine on simulated ball paths (ported from the hackathon's test_fsm.py,
pixels scaled x2.3 for our cameras). Only what it outputs is checked: a serve or not, and where
its contact is."""

import json
import pathlib
import random
import unittest

import numpy as np

from lib.config import load_judge_config
from lib.contracts import Joint
from server.detect.pose import COCO_17_JOINT_INDEX
from server.segment.serve_machine import Player, ServeMachine, Sighting

PATHS = pathlib.Path(__file__).parent / "paths"  # real cameras' sightings, for real cases
FPS = 46.0
GRAVITY_PX_S2 = 3400.0
FLOOR_V = 900.0
WAIST_V = 600.0
NS_PER_FRAME = round(1e9 / FPS)


class Sim:
    """A ball path, one (u, v) per frame, or None where the detector lost it."""

    def __init__(self, u=690.0, v=590.0):
        self.u, self.v, self.du, self.dv = u, v, 0.0, 0.0
        self.frames = []
        self.hit_frame = None

    def hold(self, n):
        self.frames += [(self.u, self.v)] * n
        return self

    def throw(self, dv):
        self.dv = dv
        return self

    def move(self, restitution=0.75):
        dt = 1 / FPS
        self.dv += GRAVITY_PX_S2 * dt
        self.u += self.du * dt
        self.v += self.dv * dt
        if self.v >= FLOOR_V:
            self.v = FLOOR_V - (self.v - FLOOR_V)
            self.dv = -restitution * abs(self.dv)

    def fly_until(self, done, lose=()):
        for i in range(400):
            self.move()
            self.frames.append(None if i in lose else (self.u, self.v))
            if done(self):
                return self
        raise AssertionError("never happened")

    def bounce_then_rise_to(self, v, lose_at_floor=0):
        bounced = {"yes": False}

        def done(sim):
            if sim.dv < 0 and sim.v > FLOOR_V - 90:
                bounced["yes"] = True
            return bounced["yes"] and sim.dv < 0 and sim.v <= v

        probe = Sim(self.u, self.v)
        probe.du, probe.dv = self.du, self.dv
        probe.fly_until(lambda sim: sim.dv < 0 and sim.v > FLOOR_V - 140)
        at_floor = len(probe.frames) - 1
        first = at_floor - lose_at_floor // 2
        return self.fly_until(done, lose=range(first, first + lose_at_floor))

    def hit(self, du, dv, frames=12):
        self.hit_frame = len(self.frames) - 1
        self.du, self.dv = du, dv
        for _ in range(frames):
            self.dv += GRAVITY_PX_S2 / FPS
            self.u += self.du / FPS
            self.v += self.dv / FPS
            self.frames.append((self.u, self.v))
        return self

    def roll(self, n):
        for _ in range(n):
            self.move(restitution=0.6)
            self.frames.append((self.u, self.v))
        return self

    def jitter(self, px, seed, after=20):
        rng = random.Random(seed)
        self.frames = [
            frame
            if frame is None or i < after
            else (frame[0] + rng.uniform(-px, px), frame[1] + rng.uniform(-px, px))
            for i, frame in enumerate(self.frames)
        ]
        return self


def run(sim, every=1, player=None):
    """Feed the path to a fresh machine (every Nth frame, as live sees ~1 in 3); return its hits.
    player: the server's skeleton the machine sees throughout."""
    machine = ServeMachine(load_judge_config().serve_machine)
    machine.see(player)
    hits = []
    for i, frame in enumerate(sim.frames):
        if frame is not None and i % every == 0:
            hit = machine.update(1_000_000_000 + i * NS_PER_FRAME, frame)
            if hit is not None:
                hits.append(hit)
    hit = machine.finish(1_000_000_000 + len(sim.frames) * NS_PER_FRAME)
    return hits + ([hit] if hit else [])


class ServeMachineTest(unittest.TestCase):
    def assert_contact_at_hit(self, hits, sim, frames=2, px=16):
        self.assertEqual(len(hits), 1, f"expected one serve, got {hits}")
        hit = hits[0]
        contact_frame = (hit.contact_t_ns - 1_000_000_000) / NS_PER_FRAME
        hit_v = sim.frames[sim.hit_frame][1]
        message = f"contact at frame {contact_frame:.0f}, hit at {sim.hit_frame}: {hit.evidence}"
        self.assertLessEqual(abs(contact_frame - sim.hit_frame), frames, message)
        self.assertLessEqual(abs(hit.contact_uv[1] - hit_v), px, message)
        return hit

    def test_drop_bounce_hit_below_the_waist(self):
        sim = Sim().hold(20).bounce_then_rise_to(728).hit(-1150, -1610)
        hit = self.assert_contact_at_hit(run(sim), sim)
        self.assertGreater(hit.contact_uv[1], WAIST_V)
        self.assertTrue(hit.was_held)
        self.assertIsNotNone(hit.bounce_t_ns)

    def test_ball_thrown_down_bounces_high_and_is_hit_above_the_waist(self):
        sim = Sim().hold(20).throw(1610).bounce_then_rise_to(WAIST_V - 90).hit(-1150, -1610)
        hit = self.assert_contact_at_hit(run(sim), sim)
        self.assertLess(hit.contact_uv[1], WAIST_V)

    def test_ball_lost_at_the_bounce_is_not_the_hit(self):
        sim = Sim().hold(20).bounce_then_rise_to(728, lose_at_floor=3).hit(-1150, -1610)
        hit = self.assert_contact_at_hit(run(sim), sim)
        self.assertLess(hit.contact_uv[1], FLOOR_V - 90)

    def test_toss_up_then_bounce_then_soft_underarm_hit(self):
        sim = Sim().hold(20).throw(-1380)
        sim.fly_until(lambda each: each.dv > 0)
        sim.bounce_then_rise_to(681).hit(-1150, -1610)
        self.assert_contact_at_hit(run(sim), sim)

    def test_bounce_and_roll_away_is_not_a_serve(self):
        sim = Sim().hold(20)
        sim.du = -345
        self.assertEqual(run(sim.roll(80)), [])

    def test_bounce_with_detector_wobble_is_not_a_serve(self):
        sim = Sim().hold(20)
        sim.du = -140
        self.assertEqual(run(sim.roll(70).jitter(4.6, seed=1)), [])

    def test_soft_hit_is_found_despite_wobble(self):
        sim = Sim().hold(20).bounce_then_rise_to(750).hit(-1035, -1495, frames=14)
        self.assert_contact_at_hit(run(sim.jitter(3.5, seed=2)), sim)

    def test_fast_hit_that_leaves_the_picture_at_once_is_still_a_serve(self):
        sim = Sim().hold(20).throw(1610).bounce_then_rise_to(WAIST_V - 90)
        sim.hit(-5750, -3450, frames=3)
        hit = self.assert_contact_at_hit(run(sim), sim)
        self.assertLess(hit.contact_uv[1], WAIST_V)

    def test_later_events_dont_move_the_contact(self):
        sim = Sim().hold(20).throw(1610).bounce_then_rise_to(WAIST_V - 70).hit(-920, -2070, 8)
        sim.frames += [sim.frames[-1]] * 12  # stops dead at the top (caught)
        hit = self.assert_contact_at_hit(run(sim), sim)
        self.assertLess(hit.contact_uv[1], WAIST_V)

    def test_blurred_strike_is_timed_between_incoming_and_outgoing_pictures(self):
        recorded = json.loads((PATHS / "blurred_strike.json").read_text())
        machine = ServeMachine(load_judge_config().serve_machine)
        rows = recorded["sightings_t_ns_u_v"]
        hits = [machine.update(t_ns, (u, v)) for t_ns, u, v in rows]
        hits.append(machine.finish(rows[-1][0]))
        (hit,) = [each for each in hits if each]
        self.assertLessEqual(recorded["last_round_ball_ns"], hit.contact_t_ns)
        self.assertLessEqual(hit.contact_t_ns, recorded["first_outgoing_ball_ns"])

    def test_live_sees_one_frame_in_three_and_still_finds_the_serve(self):
        sim = Sim().hold(30).bounce_then_rise_to(728).hit(-1150, -1610, frames=15)
        # Live's contact is a frame or two off (~70 px at this speed); judging pins it.
        self.assert_contact_at_hit(run(sim, every=3), sim, frames=3, px=80)

    def test_zipping_between_two_candidates_is_not_a_serve(self):
        sim = Sim().hold(40)
        lamp = (1096.0, 395.0)  # the detector flicks to a lamp and back, as after Ready
        sim.frames = [lamp if i % 3 == 1 else each for i, each in enumerate(sim.frames)]
        self.assertEqual(run(sim), [])

    def test_a_flick_to_another_spot_mid_serve_is_ignored(self):
        sim = Sim().hold(20).bounce_then_rise_to(728).hit(-1150, -1610)
        for i in (24, 31, len(sim.frames) - 12):
            sim.frames[i] = (1096.0, 395.0)
        self.assert_contact_at_hit(run(sim), sim)

    def test_a_ball_tossed_up_first_is_not_hit_at_its_bounce(self):
        sim = Sim().throw(-1380)  # first seen already going up: tossed from the hand
        sim.fly_until(lambda each: each.dv > 0)
        sim.bounce_then_rise_to(681).hit(-1150, -1610)
        self.assert_contact_at_hit(run(sim), sim)

    def test_a_ball_caught_as_it_falls_after_the_bounce_is_not_a_serve(self):
        # live_20261214_152647: up off the floor, over the top, caught falling at ~900 px/s; the
        # hand stopped it with a few px lift (read as a "reversal") and held it still.
        recorded = json.loads((PATHS / "caught_after_bounce.json").read_text())
        machine = ServeMachine(load_judge_config().serve_machine)
        rows = recorded["sightings_t_ns_u_v"]
        hits = [machine.update(1_000_000_000 + t_ns, (u, v)) for t_ns, u, v in rows]
        hits.append(machine.finish(1_000_000_000 + rows[-1][0]))
        self.assertEqual([hit for hit in hits if hit is not None], [])

    def test_a_false_bounce_in_the_hand_does_not_hide_the_hit(self):
        # Serve 79 (live_20261214_155924): a wobble one frame after the drop was called the
        # bounce, at hand height; the real hit, below that, then read as another bounce.
        recorded = json.loads((PATHS / "false_bounce_in_the_hand.json").read_text())
        machine = ServeMachine(load_judge_config().serve_machine)
        rows = recorded["sightings_t_ns_u_v"]
        hits = [machine.update(1_000_000_000 + t_ns, (u, v)) for t_ns, u, v in rows]
        hits = [hit for hit in [*hits, machine.finish(1_000_000_000 + rows[-1][0])] if hit]
        live_ns = 1_000_000_000 + recorded["live_hit_t_ns"]
        self.assertTrue(any(abs(hit.contact_t_ns - live_ns) < 150_000_000 for hit in hits), hits)

    def test_a_dribble_is_not_a_serve(self):
        sim = Sim().hold(20).bounce_then_rise_to(760)
        sim.du = sim.dv = 0.0
        sim.hold(15)  # caught after the bounce
        self.assertEqual(run(sim), [])


# A server standing at the ball: ankles on the floor, shoulders 1.4 m up (300 px a metre, as
# waist to floor is ~300 px), wrists where the ball is held.
SHOULDER_V = FLOOR_V - 1.4 * 300


def standing_player(wrist=(690.0, 590.0), body_u=690.0):
    return Player(
        wrists=(wrist,),
        hip_v=WAIST_V + 40,
        shoulder_v=SHOULDER_V,
        ankle_vs=(FLOOR_V, FLOOR_V - 5),
        box=(body_u - 120, SHOULDER_V - 150, body_u + 120, FLOOR_V),
    )


def sighting(v, u=690.0):
    return Sighting(frame=0, t_ns=0, u=u, v=v)


class WithTheBodyTest(unittest.TestCase):
    """The hackathon's rules that use the server's skeleton."""

    def machine(self, player):
        machine = ServeMachine(load_judge_config().serve_machine)
        machine.see(player)
        return machine

    def test_a_serve_is_still_found_with_the_body(self):
        sim = Sim().hold(20).bounce_then_rise_to(728).hit(-1150, -1610)
        hit = ServeMachineTest().assert_contact_at_hit(run(sim, player=standing_player()), sim)
        self.assertTrue(hit.was_held)

    def test_a_slow_ball_away_from_the_hands_and_body_is_not_held(self):
        sim = Sim().hold(20).bounce_then_rise_to(728).hit(-1150, -1610)
        hits = run(sim, player=standing_player(wrist=(100.0, 600.0), body_u=150.0))
        self.assertFalse(any(hit.was_held for hit in hits))

    def test_a_turn_by_the_feet_is_a_floor_bounce(self):
        machine = self.machine(standing_player())
        machine.bounce_v = 1000.0  # the first bounce looked lower (nearer the camera)
        self.assertTrue(machine.near_floor(sighting(860.0)))  # within 15% of the body: the floor
        self.assertFalse(machine.near_floor(sighting(700.0)))
        without = self.machine(None)
        without.bounce_v = 1000.0
        self.assertFalse(without.near_floor(sighting(860.0)))  # 70 px from 1000: not without it

    def test_near_the_first_bounce_is_measured_with_the_body(self):
        self.assertAlmostEqual(self.machine(standing_player()).rebounce_px(), 0.2 * 300)
        self.assertEqual(self.machine(None).rebounce_px(), 70)

    def test_a_ball_rising_from_hand_height_is_a_toss(self):
        machine = self.machine(standing_player())
        self.assertTrue(machine.is_toss(sighting(WAIST_V)))
        self.assertFalse(machine.is_toss(sighting(FLOOR_V - 10)))
        self.assertFalse(self.machine(None).is_toss(sighting(WAIST_V)))

    def test_unsure_joints_are_left_out(self):
        points, scores = np.zeros((17, 2)), np.zeros(17)
        for joint, (u, v, score) in {
            Joint.LEFT_WRIST: (10, 20, 0.9),
            Joint.RIGHT_WRIST: (30, 40, 0.2),
            Joint.LEFT_ANKLE: (0, 900, 0.9),
            Joint.LEFT_SHOULDER: (0, 480, 0.9),
        }.items():
            points[COCO_17_JOINT_INDEX[joint]], scores[COCO_17_JOINT_INDEX[joint]] = (u, v), score
        player = Player.from_pose(points, scores, 0.5)
        self.assertEqual(player.wrists, ((10.0, 20.0),))
        self.assertEqual(player.floor_and_shoulder_v(), (900.0, 480.0))
        self.assertIsNone(player.hip_v)


if __name__ == "__main__":
    unittest.main()
