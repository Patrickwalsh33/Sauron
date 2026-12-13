"""Checks stages 5-7 end to end: a synthetic serve's ball track plus a skeleton give the verdict."""

import unittest
from dataclasses import replace

import numpy as np

from lib.camera import planned_cameras
from lib.config import load_judge_config
from lib.contracts import Joint, Skeleton3D, VerdictResult
from server.pipeline import run_serve
from tests.generators.synthetic_serve import (
    Finish,
    ServeScenario,
    frame_times_ns,
    make_synthetic_serve,
)
from tests.server.test_hit_rules import FIT_SETTINGS, HIT_SETTINGS, SPLIT_SETTINGS, WIDE_LENS

CONFIG = replace(
    load_judge_config(),
    ball_fit=FIT_SETTINGS,
    track_split=SPLIT_SETTINGS,
    hit_rules=HIT_SETTINGS,
)
HIP_TO_SHOULDER_M = 0.5
# The hitting wrist sits about a forearm-and-racket below and behind the contact.
WRIST_FROM_CONTACT_M = np.array([0.0, -0.3, -0.45])
ANKLE_ON_FLOOR_M = 0.1
ANKLE_IN_A_JUMP_M = 0.4
WAIST_CLEARANCE_M = 0.1


def projections():
    """Return each planned camera's projection matrix for the wide lens."""
    return {
        camera_id: camera.projection_matrix
        for camera_id, camera in planned_cameras(WIDE_LENS.focal_length_px).items()
    }


def body_around(serve, waist_height_m: float, ankle_height_m: float) -> list[Skeleton3D]:
    """Return a still body, one skeleton per frame, with its wrist by the contact point."""
    contact_m = serve.contact_position
    waist_share = CONFIG.skeleton.waist_share_of_hip_to_shoulder
    hip_height_m = waist_height_m - waist_share * HIP_TO_SHOULDER_M
    shoulder_height_m = hip_height_m + HIP_TO_SHOULDER_M
    joints = {
        Joint.LEFT_SHOULDER: np.array([contact_m[0] - 0.2, contact_m[1] - 0.4, shoulder_height_m]),
        Joint.RIGHT_SHOULDER: np.array([contact_m[0] + 0.2, contact_m[1] - 0.4, shoulder_height_m]),
        Joint.LEFT_HIP: np.array([contact_m[0] - 0.15, contact_m[1] - 0.4, hip_height_m]),
        Joint.RIGHT_HIP: np.array([contact_m[0] + 0.15, contact_m[1] - 0.4, hip_height_m]),
        Joint.LEFT_ANKLE: np.array([contact_m[0] - 0.15, contact_m[1] - 0.4, ankle_height_m]),
        Joint.RIGHT_ANKLE: np.array([contact_m[0] + 0.15, contact_m[1] - 0.4, ankle_height_m]),
        Joint.RIGHT_WRIST: contact_m + WRIST_FROM_CONTACT_M,
    }
    start_ns, end_ns = serve.segments[0].t_start_ns, serve.segments[-1].t_end_ns
    return [
        Skeleton3D(t_ns=t_ns, joints=joints)
        for t_ns in frame_times_ns(start_ns, end_ns, WIDE_LENS, offset_frames=0.0)
    ]


def run(scenario=None, waist_above_contact_m=WAIST_CLEARANCE_M, ankle_m=ANKLE_ON_FLOOR_M):
    """Return the stored record for one synthetic serve with a body of the given waist."""
    scenario = ServeScenario() if scenario is None else scenario
    serve = make_synthetic_serve(scenario, WIDE_LENS)
    detections = [detection for found in serve.detections.values() for detection in found]
    skeletons = []
    if serve.contact_position is not None:
        waist_height_m = serve.contact_position[2] + waist_above_contact_m
        skeletons = body_around(serve, waist_height_m, ankle_m)
    record = run_serve("serve-001", detections, skeletons, projections(), CONFIG)
    return serve, record


class RunServeTest(unittest.TestCase):
    def test_contact_below_the_waist_is_legal(self):
        serve, record = run()
        self.assertEqual(record.verdict.result, VerdictResult.LEGAL, record.verdict.reasons)
        self.assertAlmostEqual(record.contact.height_m, serve.contact_position[2], delta=0.01)
        self.assertTrue(record.verdict.foot_on_ground)
        self.assertTrue(
            any("wrist" in reason and "PASS" in reason for reason in record.verdict.reasons)
        )

    def test_contact_above_the_waist_is_a_fault(self):
        _, record = run(waist_above_contact_m=-WAIST_CLEARANCE_M)
        self.assertEqual(record.verdict.result, VerdictResult.FAULT, record.verdict.reasons)

    def test_both_feet_off_the_floor_is_a_fault(self):
        _, record = run(ankle_m=ANKLE_IN_A_JUMP_M)
        self.assertEqual(record.verdict.result, VerdictResult.FAULT)
        self.assertFalse(record.verdict.foot_on_ground)

    def test_without_a_skeleton_the_waist_is_unknown(self):
        serve = make_synthetic_serve(ServeScenario(), WIDE_LENS)
        detections = [detection for found in serve.detections.values() for detection in found]
        record = run_serve("serve-001", detections, [], projections(), CONFIG)
        self.assertEqual(record.verdict.result, VerdictResult.UNCERTAIN)

    def test_a_throw_is_not_a_serve(self):
        throw = replace(ServeScenario(), finish=Finish.CATCH_AND_THROW)
        _, record = run(throw)
        self.assertEqual(record.verdict.result, VerdictResult.NOT_A_SERVE)
        self.assertIsNone(record.contact)

    def test_a_hit_seen_live_but_lost_by_one_camera_goes_to_the_umpire(self):
        serve = make_synthetic_serve(ServeScenario(), WIDE_LENS)
        hit_ns = serve.segments[-1].t_start_ns
        # one camera loses the ball from the drop to the hit: the 3D track has no strike
        detections = [
            detection
            for camera_id, found in serve.detections.items()
            for detection in found
            if camera_id is min(serve.detections) or detection.t_ns > hit_ns
        ]
        record = run_serve("serve-001", detections, [], projections(), CONFIG, None, hit_ns)
        self.assertEqual(record.verdict.result, VerdictResult.UNCERTAIN, record.verdict.reasons)
        lost = run_serve("serve-001", detections, [], projections(), CONFIG)
        self.assertEqual(lost.verdict.result, VerdictResult.NOT_A_SERVE)

    def test_keeps_every_stage_output(self):
        _, record = run()
        self.assertGreater(len(record.detections), 0)
        self.assertGreaterEqual(len(record.segments), 3)
        self.assertGreater(len(record.skeletons), 0)
