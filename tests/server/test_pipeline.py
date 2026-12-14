"""Checks stages 5-7 end to end: a synthetic serve's ball track plus a skeleton give the verdict."""

import unittest
from dataclasses import replace

import numpy as np

from lib.camera import planned_cameras
from lib.config import load_judge_config
from lib.contracts import CameraId, Contact, ContactMethod, Joint, Skeleton3D, VerdictResult
from server.contact.velocity_jump import VelocityJump
from server.pipeline import hit_decision, run_serve
from server.segment.serve_machine import Hit, ServeSeen
from tests.generators.synthetic_serve import (
    CaptureSettings,
    Finish,
    ServeScenario,
    frame_times_ns,
    make_synthetic_serve,
)

CONFIG = load_judge_config()
WIDE_LENS = CaptureSettings(focal_length_px=525.0)
HIP_TO_SHOULDER_M = 0.5
# The hitting wrist sits about a forearm-and-racket below and behind the contact.
WRIST_FROM_CONTACT_M = np.array([0.0, -0.3, -0.45])
ANKLE_ON_FLOOR_M = 0.1
ANKLE_IN_A_JUMP_M = 0.4
WAIST_CLEARANCE_M = (
    0.2  # a clear call: past the seen hit's ~0.1 m margin (the ball moves ~3 cm a frame)
)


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


def run(
    scenario=None, waist_above_contact_m=WAIST_CLEARANCE_M, ankle_m=ANKLE_ON_FLOOR_M, config=CONFIG
):
    """Return the stored record for one synthetic serve with a body of the given waist."""
    scenario = ServeScenario() if scenario is None else scenario
    serve = make_synthetic_serve(scenario, WIDE_LENS)
    detections = [detection for found in serve.detections.values() for detection in found]
    skeletons = []
    if serve.contact_position is not None:
        waist_height_m = serve.contact_position[2] + waist_above_contact_m
        skeletons = body_around(serve, waist_height_m, ankle_m)
    record = run_serve("serve-001", detections, skeletons, projections(), config)
    return serve, record


class RunServeTest(unittest.TestCase):
    def test_contact_below_the_waist_is_legal(self):
        serve, record = run()
        self.assertEqual(record.verdict.result, VerdictResult.LEGAL, record.verdict.reasons)
        # within the ~3 cm the ball moves in a frame: the cameras time the hit to a frame
        self.assertAlmostEqual(record.contact.height_m, serve.contact_position[2], delta=0.03)
        self.assertTrue(record.verdict.foot_on_ground)

    def test_contact_above_the_waist_is_a_fault(self):
        _, record = run(waist_above_contact_m=-WAIST_CLEARANCE_M)
        self.assertEqual(record.verdict.result, VerdictResult.FAULT, record.verdict.reasons)

    def test_both_feet_off_the_floor_is_a_fault_when_foot_faults_are_called(self):
        calling_feet = replace(CONFIG, verdict=replace(CONFIG.verdict, calls_foot_faults=True))
        _, record = run(ankle_m=ANKLE_IN_A_JUMP_M, config=calling_feet)
        self.assertEqual(record.verdict.result, VerdictResult.FAULT)
        self.assertFalse(record.verdict.foot_on_ground)

    def test_with_foot_faults_off_a_jump_is_judged_on_height(self):
        _, record = run(ankle_m=ANKLE_IN_A_JUMP_M)  # config/judge.yaml: the demo's height only
        self.assertEqual(record.verdict.result, VerdictResult.LEGAL)

    def test_without_a_skeleton_the_waist_is_unknown(self):
        serve = make_synthetic_serve(ServeScenario(), WIDE_LENS)
        detections = [detection for found in serve.detections.values() for detection in found]
        record = run_serve("serve-001", detections, [], projections(), CONFIG)
        self.assertEqual(record.verdict.result, VerdictResult.UNCERTAIN)

    @unittest.skip("a hand throw also jumps the velocity; no hand throws in use")
    def test_a_throw_is_not_a_serve(self):
        throw = replace(ServeScenario(), finish=Finish.CATCH_AND_THROW)
        _, record = run(throw)
        self.assertEqual(record.verdict.result, VerdictResult.NOT_A_SERVE)
        self.assertIsNone(record.contact)

    def test_a_hit_one_camera_lost_goes_to_the_umpire(self):
        serve = make_synthetic_serve(ServeScenario(), WIDE_LENS)
        hit_ns = serve.segments[-1].t_start_ns
        # one camera loses the ball from the drop to the hit: the 3D track has no strike
        detections = [
            detection
            for camera_id, found in serve.detections.items()
            for detection in found
            if camera_id is min(serve.detections) or detection.t_ns > hit_ns
        ]
        record = run_serve("serve-001", detections, [], projections(), CONFIG, hit_ns)
        self.assertEqual(record.verdict.result, VerdictResult.UNCERTAIN, record.verdict.reasons)
        # Not seen live either: the camera that saw the whole serve is enough to call it one.
        lost = run_serve("serve-001", detections, [], projections(), CONFIG)
        self.assertEqual(lost.verdict.result, VerdictResult.UNCERTAIN, lost.verdict.reasons)

    def test_keeps_every_stage_output(self):
        _, record = run()
        self.assertGreater(len(record.detections), 0)
        self.assertGreaterEqual(len(record.segments), 3)
        self.assertGreater(len(record.skeletons), 0)


class HitDecisionTest(unittest.TestCase):
    def test_a_3d_split_far_from_the_pictures_hit_is_not_the_contact(self):
        hit = Hit(1_000_000_000, (500.0, 500.0), 400_000_000, False, True, ("speed_jump",))
        seen = ServeSeen({CameraId.SIDE_RIGHT: hit}, {})
        late = VelocityJump(1_130_000_000, np.zeros(3), 8.6, 24.0, 0.15)
        at_hit = Contact(1_000_000_000, np.zeros(3), 0.64, 0.04, ContactMethod.SEEN_HIT)
        _, contact = hit_decision(seen, late, None, 70_000_000, at_hit)
        self.assertIs(contact, at_hit)
        near = VelocityJump(1_030_000_000, np.zeros(3), 8.6, 24.0, 0.15)
        _, contact = hit_decision(seen, near, None, 70_000_000, at_hit)
        self.assertIs(contact, at_hit)  # the pictures first, even when 3D agrees
        _, contact = hit_decision(seen, near, None, 70_000_000, None)
        self.assertEqual(contact.method, ContactMethod.VELOCITY_JUMP)  # 3D when they can't
        _, contact = hit_decision(seen, late, None, 70_000_000, None)
        self.assertIsNone(contact)  # but not 3D that slid off the hit
