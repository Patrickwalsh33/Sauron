"""Checks the replay: the court follows the FIP rules; the tracks match the judge's own maths."""

import unittest

import numpy as np

from lib.ballistics import position_at
from lib.config import load_court_config
from lib.contracts import Joint, Skeleton3D
from server.fuse.skeleton import skeleton_at
from tests.server.test_pipeline import run
from tools.replay.court_geometry import court_geometry
from tools.replay.replay import (
    ball_track,
    body_track,
    build_replay,
    replay_times_ns,
)

COURT = load_court_config()
STEP_NS = 2_000_000
MAX_GAP_NS = 35_000_000
MILLIMETRE = 0.001


def quads_covering(geometry, kind: str, point) -> list[dict]:
    """Return the wall quads of a kind whose vertical rectangle contains the point."""
    x, y, z = point
    found = []
    for quad in geometry["walls"]:
        corners = np.array(quad["corners"])
        low, high = corners.min(axis=0), corners.max(axis=0)
        inside = all(
            low[i] - MILLIMETRE <= value <= high[i] + MILLIMETRE
            for i, value in enumerate((x, y, z))
        )
        if quad["kind"] == kind and inside:
            found.append(quad)
    return found


class CourtGeometryTest(unittest.TestCase):
    def setUp(self):
        self.geometry = court_geometry(COURT).as_dict()

    def floor_line(self, name):
        return next(line for line in self.geometry["lines"] if line["name"] == name)

    def test_service_lines_are_6_95_m_from_the_net_and_5_cm_wide(self):
        for name, centre_y_m in (("service_line_near", 3.05), ("service_line_far", 16.95)):
            line = self.floor_line(name)
            np.testing.assert_allclose(line["centre"], [0.0, centre_y_m], atol=MILLIMETRE)
            np.testing.assert_allclose(line["size"], [10.0, 0.05], atol=MILLIMETRE)

    def test_centre_line_runs_from_20_cm_behind_the_service_line_to_the_net(self):
        line = self.floor_line("centre_line_near")
        centre_y_m, length_m = line["centre"][1], line["size"][1]
        self.assertAlmostEqual(centre_y_m - length_m / 2, 3.05 - 0.20, delta=MILLIMETRE)
        self.assertAlmostEqual(centre_y_m + length_m / 2, 10.0, delta=MILLIMETRE)

    def test_net_sags_from_92_cm_at_the_ends_to_88_cm_at_the_centre(self):
        net = self.geometry["net"]
        self.assertEqual(
            (net["y_m"], net["centre_height_m"], net["end_height_m"]), (10.0, 0.88, 0.92)
        )

    def test_back_walls_are_3_m_glass_then_1_m_mesh(self):
        for y_m in (0.0, 20.0):
            self.assertTrue(quads_covering(self.geometry, "glass", (0.0, y_m, 2.9)))
            self.assertTrue(quads_covering(self.geometry, "mesh", (0.0, y_m, 3.9)))
            self.assertFalse(quads_covering(self.geometry, "glass", (0.0, y_m, 3.1)))

    def test_side_glass_steps_down_from_3_m_to_2_m(self):
        for x_m in (-5.0, 5.0):
            for y_m in (1.0, 19.0):
                self.assertTrue(quads_covering(self.geometry, "glass", (x_m, y_m, 2.9)))
                self.assertTrue(quads_covering(self.geometry, "mesh", (x_m, y_m, 3.9)))
            for y_m in (3.0, 17.0):
                self.assertTrue(quads_covering(self.geometry, "glass", (x_m, y_m, 1.9)))
                self.assertFalse(quads_covering(self.geometry, "glass", (x_m, y_m, 2.1)))
                self.assertTrue(quads_covering(self.geometry, "mesh", (x_m, y_m, 2.9)))
            self.assertFalse(quads_covering(self.geometry, "glass", (x_m, 6.0, 1.0)))
            self.assertTrue(quads_covering(self.geometry, "mesh", (x_m, 6.0, 2.9)))

    def test_glass_and_back_rails_share_two_metre_joints(self):
        panels = self.geometry["walls"]
        self.assertEqual(sum(panel["kind"] == "glass" for panel in panels), 18)
        corners = {tuple(point) for panel in panels for point in panel["corners"]}
        for x in range(-5, 6, 2):
            for height in (3, 4):
                self.assertIn((x, 0, height), corners)

    def test_nothing_is_higher_than_4_m(self):
        top_m = max(corner[2] for quad in self.geometry["walls"] for corner in quad["corners"])
        self.assertAlmostEqual(top_m, 4.0)

    def test_each_side_has_a_door_by_the_net_in_opposite_halves(self):
        self.assertFalse(quads_covering(self.geometry, "mesh", (5.0, 9.5, 1.0)))
        self.assertTrue(quads_covering(self.geometry, "mesh", (5.0, 10.5, 1.0)))
        self.assertFalse(quads_covering(self.geometry, "mesh", (-5.0, 10.5, 1.0)))
        self.assertTrue(quads_covering(self.geometry, "mesh", (-5.0, 9.5, 1.0)))
        self.assertTrue(quads_covering(self.geometry, "mesh", (5.0, 9.5, 2.5)))


class TracksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.serve, cls.record = run()
        cls.times_ns = replay_times_ns(cls.record, STEP_NS)

    def test_timeline_covers_the_flights_and_lands_exactly_on_contact(self):
        segments = self.record.segments
        self.assertEqual(self.times_ns[0], segments[0].t_start_ns)
        self.assertEqual(self.times_ns[-1], segments[-1].t_end_ns)
        self.assertIn(self.record.contact.t_ns, self.times_ns)
        self.assertTrue(all(b > a for a, b in zip(self.times_ns, self.times_ns[1:], strict=False)))

    def test_ball_is_the_judges_fitted_curve(self):
        track = ball_track(self.record.segments, self.times_ns)
        for segment in self.record.segments:
            middle_ns = (segment.t_start_ns + segment.t_end_ns) // 2
            index = min(range(len(self.times_ns)), key=lambda i: abs(self.times_ns[i] - middle_ns))
            expected = position_at(segment, self.times_ns[index])
            np.testing.assert_allclose(track[index], expected)

    def test_ball_is_not_drawn_between_flights(self):
        segments = self.record.segments
        gaps = [(a.t_end_ns, b.t_start_ns) for a, b in zip(segments, segments[1:], strict=False)]
        start_ns, end_ns = max(gaps, key=lambda gap: gap[1] - gap[0])
        between = [t for t in self.times_ns if start_ns < t < end_ns]
        track = ball_track(segments, between)
        self.assertTrue(all(position is None for position in track))

    def test_body_is_the_judges_interpolation_and_missing_across_a_gap(self):
        joints = {Joint.LEFT_HIP: np.array([0.0, 2.0, 1.0])}
        skeletons = [Skeleton3D(t_ns=0, joints=joints), Skeleton3D(t_ns=20_000_000, joints=joints)]
        skeletons.append(Skeleton3D(t_ns=200_000_000, joints=joints))
        track = body_track(skeletons, [10_000_000, 100_000_000], MAX_GAP_NS)
        expected = skeleton_at(skeletons, 10_000_000, MAX_GAP_NS).joints[Joint.LEFT_HIP]
        np.testing.assert_allclose(track[0][Joint.LEFT_HIP], expected)
        self.assertIsNone(track[1])


class ReplayTest(unittest.TestCase):
    def test_times_start_at_zero_and_the_contact_sits_on_its_sample(self):
        _, record = run()
        replay = build_replay(record, COURT, STEP_NS, MAX_GAP_NS)
        self.assertEqual(replay.times_s[0], 0.0)
        self.assertAlmostEqual(replay.times_s[replay.contact.index], replay.contact.time_s)
        moved = replay.contact.position - record.contact.position
        self.assertGreater(np.linalg.norm(moved), 0.0)  # placed on the drawn court like the rest
        self.assertEqual(len(replay.ball), len(replay.times_s))
        self.assertEqual(len(replay.body), len(replay.times_s))

    def test_the_server_stands_behind_the_service_line_and_the_ball_leaves_for_the_net(self):
        _, record = run()
        replay = build_replay(record, COURT, STEP_NS, MAX_GAP_NS)
        hips = [
            np.mean([joints[Joint.LEFT_HIP], joints[Joint.RIGHT_HIP]], axis=0)
            for joints in replay.body
            if joints and Joint.LEFT_HIP in joints and Joint.RIGHT_HIP in joints
        ]
        self.assertTrue(0 < np.mean(hips, axis=0)[1] < COURT.service_line_y_m)
        seen = [point for point in replay.ball if point is not None]
        self.assertAlmostEqual(min(point[2] for point in seen), 0.033, delta=0.005)  # on the floor
        self.assertGreater(seen[-1][1], seen[0][1])  # towards the net
