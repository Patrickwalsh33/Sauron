"""Checks stage 7: contact height against waist height gives LEGAL, FAULT or UNCERTAIN."""

import unittest
from dataclasses import replace

import numpy as np

from lib.config import VerdictSettings
from lib.contracts import Contact, ContactMethod, Joint, Skeleton3D, VerdictResult
from server.contact.rule_results import HitDecision
from server.judge.judge import foot_on_ground, judge_serve

SETTINGS = VerdictSettings(
    uncertainty_band_m=0.05, max_ankle_height_on_ground_m=0.15, calls_foot_faults=True
)
WAIST_HEIGHT_M = 1.00
HEIGHT_SIGMA_M = 0.005
SERVE_ID = "serve-001"
HIT = HitDecision(True, ["PASS bounce behind the service line"])
NO_HIT = HitDecision(False, ["FAIL no flight leaves toward the net"])


def contact_at(height_m: float, height_sigma_m: float = HEIGHT_SIGMA_M) -> Contact:
    """Return a contact at the given height, sigma metres sure."""
    return Contact(
        t_ns=0,
        position=np.array([1.5, 2.0, height_m]),
        height_m=height_m,
        height_sigma_m=height_sigma_m,
        method=ContactMethod.PATH_INTERSECTION,
    )


def judge(
    contact: Contact | None,
    hit: HitDecision = HIT,
    waist_height_m=WAIST_HEIGHT_M,
    is_foot_on_ground: bool | None = True,
):
    """Return the verdict for one serve with the test settings."""
    return judge_serve(SERVE_ID, hit, contact, waist_height_m, is_foot_on_ground, SETTINGS)


def ankles_at(left_height_m: float, right_height_m: float) -> Skeleton3D:
    """Return a skeleton holding only both ankles at the given heights."""
    return Skeleton3D(
        t_ns=0,
        joints={
            Joint.LEFT_ANKLE: np.array([1.4, 2.0, left_height_m]),
            Joint.RIGHT_ANKLE: np.array([1.6, 2.0, right_height_m]),
        },
    )


class FourOutcomesTest(unittest.TestCase):
    def test_legal_when_the_contact_is_5_cm_or_more_below_the_waist(self):
        verdict = judge(contact_at(WAIST_HEIGHT_M - 0.05))
        self.assertEqual(verdict.result, VerdictResult.LEGAL)

    def test_fault_when_the_contact_is_more_than_5_cm_above_the_waist(self):
        verdict = judge(contact_at(WAIST_HEIGHT_M + 0.051))
        self.assertEqual(verdict.result, VerdictResult.FAULT)

    def test_the_measured_spread_does_not_widen_the_band(self):
        verdict = judge(contact_at(WAIST_HEIGHT_M + 0.17, height_sigma_m=0.09))  # serve 78
        self.assertEqual(verdict.result, VerdictResult.FAULT)

    def test_uncertain_within_5_cm_of_the_waist(self):
        for height_m in (WAIST_HEIGHT_M - 0.04, WAIST_HEIGHT_M, WAIST_HEIGHT_M + 0.04):
            with self.subTest(height_m=height_m):
                self.assertEqual(judge(contact_at(height_m)).result, VerdictResult.UNCERTAIN)

    def test_not_a_serve_without_a_hit(self):
        verdict = judge(contact_at(0.8), hit=NO_HIT)
        self.assertEqual(verdict.result, VerdictResult.NOT_A_SERVE)
        self.assertEqual(verdict.reasons, NO_HIT.reasons)
        self.assertIsNone(verdict.contact_height_m)


class MissingMeasurementTest(unittest.TestCase):
    def test_uncertain_without_a_contact_point(self):
        verdict = judge(None)
        self.assertEqual(verdict.result, VerdictResult.UNCERTAIN)
        self.assertEqual(verdict.reasons[-1], "UNCERTAIN ball height at the hit not measured")

    def test_uncertain_without_a_waist_height(self):
        verdict = judge(contact_at(0.8), waist_height_m=None)
        self.assertEqual(verdict.result, VerdictResult.UNCERTAIN)
        self.assertIn("waist", verdict.reasons[-1])


class VerdictFieldsTest(unittest.TestCase):
    def test_records_heights_margin_and_band(self):
        verdict = judge(contact_at(0.90, height_sigma_m=0.01))
        self.assertEqual(verdict.serve_id, SERVE_ID)
        self.assertAlmostEqual(verdict.contact_height_m, 0.90)
        self.assertAlmostEqual(verdict.waist_height_m, WAIST_HEIGHT_M)
        self.assertAlmostEqual(verdict.margin_m, 0.10)
        self.assertAlmostEqual(verdict.uncertainty_m, 0.05)
        self.assertTrue(verdict.foot_on_ground)

    def test_keeps_the_hit_rule_reasons_then_adds_the_call(self):
        verdict = judge(contact_at(0.90))
        self.assertEqual(verdict.reasons[:-1], HIT.reasons)
        self.assertIn("LEGAL", verdict.reasons[-1])


class FootOnGroundTest(unittest.TestCase):
    def test_one_ankle_near_the_floor_is_enough(self):
        self.assertTrue(
            foot_on_ground(ankles_at(0.08, 0.40), SETTINGS.max_ankle_height_on_ground_m)
        )

    def test_both_ankles_raised_is_a_jump(self):
        self.assertFalse(
            foot_on_ground(ankles_at(0.30, 0.40), SETTINGS.max_ankle_height_on_ground_m)
        )

    def test_answer_is_a_plain_bool_so_the_verdict_saves_as_json(self):
        answer = foot_on_ground(ankles_at(0.08, 0.40), SETTINGS.max_ankle_height_on_ground_m)
        self.assertIs(type(answer), bool)

    def test_unknown_without_an_ankle(self):
        no_ankles = Skeleton3D(t_ns=0, joints={})
        self.assertIsNone(foot_on_ground(no_ankles, SETTINGS.max_ankle_height_on_ground_m))


class FootFaultTest(unittest.TestCase):
    def test_no_foot_on_the_ground_is_a_fault_even_below_the_waist(self):
        verdict = judge(contact_at(0.80), is_foot_on_ground=False)
        self.assertEqual(verdict.result, VerdictResult.FAULT)
        self.assertFalse(verdict.foot_on_ground)
        self.assertIn("foot", verdict.reasons[-1])

    def test_with_foot_faults_off_only_the_height_is_called(self):
        height_only = replace(SETTINGS, calls_foot_faults=False)
        verdict = judge_serve(SERVE_ID, HIT, contact_at(0.80), WAIST_HEIGHT_M, False, height_only)
        self.assertEqual(verdict.result, VerdictResult.LEGAL)
        self.assertNotIn("foot", verdict.reasons[-1])

    def test_an_unknown_foot_leaves_the_height_call(self):
        verdict = judge(contact_at(0.80), is_foot_on_ground=None)
        self.assertEqual(verdict.result, VerdictResult.LEGAL)
        self.assertIsNone(verdict.foot_on_ground)
