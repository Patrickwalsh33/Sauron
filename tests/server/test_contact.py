"""Checks the contact point: where the post-bounce and outgoing flights meet, and how sure it is."""

import unittest
from dataclasses import replace

import numpy as np

from lib.ballistics import NANOSECONDS_PER_SECOND, position_at
from lib.contracts import BallDetection2D, BallSegment3D, CameraId, ContactMethod, SegmentKind
from server.contact.contact import find_contact
from server.fuse.ballistic_fit import BallFit
from tests.generators.synthetic_serve import ServeScenario
from tests.server.test_hit_rules import HIT_SETTINGS, STOCK_LENS, WIDE_LENS, judge_hit

MIN_OUTGOING_FRAMES = HIT_SETTINGS.min_outgoing_frames_for_intersection
# Issue #23 done-when: synthetic contact height within 1 cm.
MAX_HEIGHT_ERROR_M = 0.01
MAX_TIME_ERROR_NS = 5_000_000
CONTACT_NS = 100_000_000
FRAME_PERIOD_NS = 21_739_130
NO_UNCERTAINTY = np.zeros((6, 6))


def seconds(t_ns: int) -> float:
    """Return a time in nanoseconds as seconds."""
    return t_ns / NANOSECONDS_PER_SECOND


def exact_fit(kind, t_start_ns, t_end_ns, start_position_m, start_velocity_m_per_s, frames):
    """Return a noise-free fit with one detection per frame from t_start_ns."""
    segment = BallSegment3D(
        kind=kind,
        t_start_ns=t_start_ns,
        t_end_ns=t_end_ns,
        params=np.concatenate([start_position_m, start_velocity_m_per_s]),
        covariance=NO_UNCERTAINTY,
        residual_px=0.0,
    )
    inliers = [
        BallDetection2D(CameraId.SIDE_LEFT, t_start_ns + frame * FRAME_PERIOD_NS, (0, 0), 1, None)
        for frame in range(frames)
    ]
    return BallFit(segment=segment, inliers=inliers, outliers=[])


def flights_meeting_at_contact(outgoing_frames=MIN_OUTGOING_FRAMES):
    """Return a rising post-bounce flight and an outgoing one leaving from where it is at 0.1 s."""
    post_bounce = exact_fit(
        SegmentKind.POST_BOUNCE,
        0,
        CONTACT_NS - FRAME_PERIOD_NS // 2,
        np.array([1.5, 2.0, 0.2]),
        np.array([0.0, 0.5, 4.0]),
        frames=4,
    )
    contact_position_m = position_at(post_bounce.segment, CONTACT_NS)
    outgoing = exact_fit(
        SegmentKind.OUTGOING,
        CONTACT_NS,
        CONTACT_NS + 3 * FRAME_PERIOD_NS,
        contact_position_m,
        np.array([0.0, 20.0, -1.0]),
        frames=outgoing_frames,
    )
    return post_bounce, outgoing, contact_position_m


class ExactFlightsTest(unittest.TestCase):
    def test_contact_is_where_the_two_flights_meet(self):
        post_bounce, outgoing, contact_position_m = flights_meeting_at_contact()
        contact = find_contact(
            post_bounce, outgoing, outgoing.segment.t_start_ns, MIN_OUTGOING_FRAMES
        )
        self.assertAlmostEqual(seconds(contact.t_ns), seconds(CONTACT_NS), places=6)
        np.testing.assert_allclose(contact.position, contact_position_m, atol=1e-9)
        self.assertAlmostEqual(contact.height_m, contact_position_m[2], places=9)
        self.assertEqual(contact.method, ContactMethod.PATH_INTERSECTION)

    def test_perfect_fits_give_no_height_uncertainty(self):
        post_bounce, outgoing, _ = flights_meeting_at_contact()
        contact = find_contact(
            post_bounce, outgoing, outgoing.segment.t_start_ns, MIN_OUTGOING_FRAMES
        )
        self.assertAlmostEqual(contact.height_sigma_m, 0.0)

    def test_too_few_outgoing_frames_falls_back_to_the_frame_window(self):
        post_bounce, outgoing, contact_position_m = flights_meeting_at_contact(
            MIN_OUTGOING_FRAMES - 1
        )
        first_after_ns = outgoing.segment.t_start_ns
        contact = find_contact(post_bounce, outgoing, first_after_ns, MIN_OUTGOING_FRAMES)
        self.assertEqual(contact.method, ContactMethod.FRAME_WINDOW)
        self.assertEqual(contact.t_ns, round((post_bounce.segment.t_end_ns + first_after_ns) / 2))

    def test_frame_window_height_is_on_the_curve_and_as_uncertain_as_the_gap(self):
        post_bounce, _, _ = flights_meeting_at_contact()
        first_after_ns = CONTACT_NS + FRAME_PERIOD_NS // 2
        contact = find_contact(post_bounce, None, first_after_ns, MIN_OUTGOING_FRAMES)
        gap_heights_m = [
            position_at(post_bounce.segment, t_ns)[2]
            for t_ns in (post_bounce.segment.t_end_ns, first_after_ns)
        ]
        expected_height_m = position_at(post_bounce.segment, contact.t_ns)[2]
        self.assertAlmostEqual(contact.height_m, expected_height_m, places=9)
        # A noise-free curve leaves only the gap: a uniform spread over it.
        spread_m = abs(gap_heights_m[1] - gap_heights_m[0])
        self.assertAlmostEqual(contact.height_sigma_m, spread_m / np.sqrt(12), places=9)


class SyntheticServeTest(unittest.TestCase):
    def test_contact_height_within_1_cm_with_a_sensible_sigma(self):
        for seed in range(10):
            serve, decision = judge_hit(ServeScenario(), replace(WIDE_LENS, seed=seed))
            contact = find_contact(
                decision.post_bounce,
                decision.outgoing,
                decision.first_detection_after_hit_ns,
                MIN_OUTGOING_FRAMES,
            )
            height_error_m = abs(contact.height_m - serve.contact_position[2])
            with self.subTest(seed=seed):
                self.assertLess(height_error_m, MAX_HEIGHT_ERROR_M)
                self.assertLess(abs(contact.t_ns - serve.contact_t_ns), MAX_TIME_ERROR_NS)
                # Sensible: above zero, under the 1 cm target, and the error inside 3 sigma.
                self.assertGreater(contact.height_sigma_m, 0.0)
                self.assertLess(contact.height_sigma_m, MAX_HEIGHT_ERROR_M)
                self.assertLess(height_error_m, 3 * contact.height_sigma_m)


class StockLensContactTest(unittest.TestCase):
    def test_contact_height_within_about_a_centimetre_from_both_cameras_up_to_contact(self):
        errors_m, sigmas_m = [], []
        for seed in range(20):
            serve, decision = judge_hit(ServeScenario(), replace(STOCK_LENS, seed=seed))
            contact = find_contact(
                decision.post_bounce,
                decision.outgoing,
                decision.first_detection_after_hit_ns,
                MIN_OUTGOING_FRAMES,
            )
            errors_m.append(contact.height_m - serve.contact_position[2])
            sigmas_m.append(contact.height_sigma_m)
        self.assertLess(float(np.sqrt(np.mean(np.square(errors_m)))), 0.015)
        self.assertLess(max(abs(error_m) for error_m in errors_m), 0.03)
        # Every error inside 3 reported sigma: the uncertainty is honest.
        for error_m, sigma_m in zip(errors_m, sigmas_m, strict=True):
            self.assertLess(abs(error_m), 3 * sigma_m)
