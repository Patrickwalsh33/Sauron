"""Replay clips: a judged serve's camera video comes back as MP4 a browser can play and seek."""

import http.client
import pathlib
import tempfile
import unittest

import numpy as np

from lib.camera import undistort
from lib.config import load_camera_configs
from lib.contracts import CameraId, Joint, Skeleton3D
from server.calib.live import Calibration
from server.ingest.ingest import SessionRecorder
from server.publish.clips import distort, times_shown
from server.publish.replay_body import nearest_hips
from server.publish.store import save_serve
from server.publish.umpire import serve
from tests.server.test_ingest import STEP_NS, messages
from tests.server.test_pipeline import run

_, RECORD = run()


def judged_serve(serves: pathlib.Path) -> None:
    """A serve folder as live judging leaves it: serve.json and both cameras' raw clip."""
    save_serve(RECORD, serves / "live_1")
    recorder = SessionRecorder(serves / "live_1" / "replay")
    left = messages(CameraId.SIDE_LEFT)
    right = messages(CameraId.SIDE_RIGHT, offset_ns=STEP_NS // 2)
    for left_message, right_message in zip(left, right, strict=True):
        recorder.write(left_message)
        recorder.write(right_message)
    recorder.close({})


class ClipTest(unittest.TestCase):
    def test_distort_undoes_undistort(self):
        camera = load_camera_configs()[CameraId.SIDE_LEFT]
        raw = np.array([[100.0, 80.0], [648.0, 486.0], [1200.0, 900.0]])
        np.testing.assert_allclose(distort(camera, undistort(camera, raw)), raw, atol=0.5)

    def test_the_replay_slows_down_round_the_contact_and_holds_on_it(self):
        contact_ns = 5_000_000_000
        far, near = contact_ns - 2_000_000_000, contact_ns - 100_000_000
        self.assertEqual(times_shown(far, contact_ns, is_contact=False), 1)
        self.assertGreater(times_shown(near, contact_ns, is_contact=False), 1)
        self.assertEqual(times_shown(contact_ns, contact_ns, is_contact=True), 23)  # 0.5 s
        self.assertEqual(times_shown(near, None, is_contact=False), 1)  # no contact measured

    def test_the_hip_is_marked_from_the_nearest_skeleton_when_they_stop_before_the_contact(self):
        hips = {Joint.LEFT_HIP: np.zeros(3)}
        early, late = Skeleton3D(0, hips), Skeleton3D(100_000_000, hips)
        no_hip = Skeleton3D(200_000_000, {Joint.NOSE: np.zeros(3)})
        skeletons = [early, late, no_hip]
        self.assertIs(nearest_hips(skeletons, 400_000_000), late)
        self.assertIsNone(nearest_hips(skeletons, 5_000_000_000))

    def test_a_serve_clip_is_mp4_and_seekable_and_an_unknown_serve_is_404(self):
        with tempfile.TemporaryDirectory() as folder:
            serves = pathlib.Path(folder)
            judged_serve(serves)
            server = serve(serves, port=0, calibration=Calibration(cameras_dir=folder))
            port = server.server_address[1]
            try:
                page = http.client.HTTPConnection("localhost", port, timeout=60)
                page.request("GET", "/serves/live_1/clip/left.mp4")
                response = page.getresponse()
                body = response.read()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader("Content-Type"), "video/mp4")
                self.assertEqual(body[4:8], b"ftyp")  # an MP4 file
                page.request("GET", "/serves/live_1/clip/left.mp4", headers={"Range": "bytes=0-99"})
                response = page.getresponse()
                self.assertEqual((response.status, len(response.read())), (206, 100))
                page.request("GET", "/serves/nothing/clip/left.mp4")
                response = page.getresponse()
                response.read()
                self.assertEqual(response.status, 404)
            finally:
                server.shutdown()
