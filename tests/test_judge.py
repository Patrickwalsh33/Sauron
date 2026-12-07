"""Checks stage 7: contact height against waist height gives LEGAL, FAULT or UNCERTAIN."""

import unittest

import numpy as np

from common.config import VerdictSettings
from common.contracts import Contact, ContactMethod, VerdictResult
from server.contact.hit_rules import HitDecision
from server.judge.judge import judge_serve

SETTINGS = VerdictSettings(uncertainty_multiplier_k=2.0, max_ankle_height_on_ground_m=0.15)
WAIST_HEIGHT_M = 1.00
HEIGHT_SIGMA_M = 0.005
SERVE_ID = "serve-001"
HIT = HitDecision(True, None, None, None, None, ["PASS bounce behind the service line"])
NO_HIT = HitDecision(False, None, None, None, None, ["FAIL no flight leaves toward the net"])


def contact_at(height_m: float, height_sigma_m: float = HEIGHT_SIGMA_M) -> Contact:
    """Return a contact at the given height, sigma metres sure."""
    return Contact(
        t_ns=0,
        position=np.array([1.5, 2.0, height_m]),
        height_m=height_m,
        height_sigma_m=height_sigma_m,
        method=ContactMethod.PATH_INTERSECTION,
    )


def judge(contact: Contact | None, hit: HitDecision = HIT, waist_height_m=WAIST_HEIGHT_M):
    """Return the verdict for one serve with the test settings."""
    return judge_serve(SERVE_ID, hit, contact, waist_height_m, SETTINGS)


class FourOutcomesTest(unittest.TestCase):
    def test_legal_when_the_whole_uncertainty_band_is_at_or_below_the_waist(self):
        verdict = judge(contact_at(WAIST_HEIGHT_M - 2 * HEIGHT_SIGMA_M))
        self.assertEqual(verdict.result, VerdictResult.LEGAL)

    def test_fault_when_the_whole_uncertainty_band_is_above_the_waist(self):
        verdict = judge(contact_at(WAIST_HEIGHT_M + 2 * HEIGHT_SIGMA_M + 0.001))
        self.assertEqual(verdict.result, VerdictResult.FAULT)

    def test_uncertain_when_the_band_straddles_the_waist(self):
        for height_m in (WAIST_HEIGHT_M - 0.005, WAIST_HEIGHT_M, WAIST_HEIGHT_M + 0.005):
            with self.subTest(height_m=height_m):
                self.assertEqual(judge(contact_at(height_m)).result, VerdictResult.UNCERTAIN)

    def test_not_a_serve_when_the_hit_rules_failed(self):
        verdict = judge(contact_at(0.8), hit=NO_HIT)
        self.assertEqual(verdict.result, VerdictResult.NOT_A_SERVE)
        self.assertEqual(verdict.reasons, NO_HIT.reasons)
        self.assertIsNone(verdict.contact_height_m)


class MissingMeasurementTest(unittest.TestCase):
    def test_uncertain_without_a_contact_point(self):
        verdict = judge(None)
        self.assertEqual(verdict.result, VerdictResult.UNCERTAIN)
        self.assertIn("contact", verdict.reasons[-1])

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
        self.assertAlmostEqual(verdict.uncertainty_m, 0.02)
        self.assertIsNone(verdict.foot_on_ground)

    def test_keeps_the_hit_rule_reasons_then_adds_the_call(self):
        verdict = judge(contact_at(0.90))
        self.assertEqual(verdict.reasons[:-1], HIT.reasons)
        self.assertIn("LEGAL", verdict.reasons[-1])
