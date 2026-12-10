"""Guided lens calibration on the umpire server (#11): poses held still are captured, then used."""

import http.client
import json
import pathlib
import tempfile
import time
import unittest

from lib.contracts import CameraId, Frame, FrameHeader
from server.calib.live import STEPS, Calibration
from server.publish.umpire import serve
from tests.tools.test_lens_calibration import POSES, render

MIDDLE_POSE = POSES[5]  # board centred in the picture: the first step's box
FRAME_NS = 21_712_000


class Clock:
    """Frames with rising sensor timestamps, one frame period apart."""

    def __init__(self):
        self.n = 0

    def frame(self, image):
        self.n += 1
        header = FrameHeader(CameraId.SIDE_LEFT, self.n, 10**12 + self.n * FRAME_NS, 1993, 21712)
        return Frame(header=header, image=image)


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.calibration = Calibration(cameras_dir=self.dir.name)
        self.session = self.calibration.sessions["left"]
        self.clock = Clock()

    def tearDown(self):
        self.dir.cleanup()

    def hold(self, image, seconds):
        for _ in range(round(seconds * 1e9 / FRAME_NS)):
            self.session.process(self.clock.frame(image))

    def test_board_held_still_in_the_box_is_captured(self):
        self.session.act("start")
        image = render(*MIDDLE_POSE)
        self.hold(image, 0.4)  # under hold_s: not yet
        self.assertEqual(self.session.snapshot()["board"], "holding")
        self.assertEqual(len(self.session.views), 0)
        self.hold(image, 0.6)
        self.assertEqual(len(self.session.views), 1)
        self.assertEqual(self.session.step, 1)

    def test_board_outside_the_box_is_not_captured(self):
        self.session.act("start")
        self.session.act("skip")  # step 2: top-left corner; the board is in the middle
        self.hold(render(*MIDDLE_POSE), 1.5)
        self.assertEqual(self.session.snapshot()["board"], "outside")
        self.assertEqual(len(self.session.views), 0)

    def test_moving_board_resets_the_hold(self):
        self.session.act("start")
        for i in range(40):  # alternate two poses: never still
            self.session.process(self.clock.frame(render(*POSES[5 + i % 2])))
        self.assertEqual(len(self.session.views), 0)

    def test_capture_by_hand_then_calibrate_writes_the_camera_file(self):
        self.session.act("start")
        self.assertIn("at least", self.session.act("calibrate")["message"])
        for pose in POSES:
            self.session.process(self.clock.frame(render(*pose)))
            self.session.act("capture")
        self.assertEqual(len(self.session.views), len(POSES))
        state = self.session.act("calibrate")
        self.assertTrue(state["result"]["passed"], state["message"])
        self.assertLess(state["rms_px"], 0.5)
        self.assertAlmostEqual(state["result"]["fx"], 1286.0, delta=15)
        self.assertEqual(state["state"], "done")
        self.assertTrue((pathlib.Path(self.dir.name) / "side_left.yaml").exists())

    def test_skipping_every_pose_ends_ready(self):
        self.session.act("start")
        for _ in STEPS:
            self.session.act("skip")
        self.assertEqual(self.session.snapshot()["state"], "ready")


class EndpointsTest(unittest.TestCase):
    def test_readings_buttons_and_live_picture(self):
        with tempfile.TemporaryDirectory() as d:
            calibration = Calibration(cameras_dir=d)
            server = serve(pathlib.Path(d), port=0, poll_s=0.05, calibration=calibration)
            page = http.client.HTTPConnection("localhost", server.server_address[1], timeout=5)
            try:
                page.request("GET", "/calibration")
                left = json.loads(page.getresponse().read())["lens"]["left"]
                self.assertEqual((left["state"], left["connected"]), ("idle", False))

                post = lambda body: page.request("POST", "/calibration/lens/left", body=body)  # noqa: E731
                post(json.dumps({"action": "start"}))
                self.assertEqual(json.loads(page.getresponse().read())["state"], "capturing")
                post(json.dumps({"action": "explode"}))
                response = page.getresponse()
                response.read()
                self.assertEqual(response.status, 400)

                with calibration.new_frame:  # stand in for a Pi
                    frame = Clock().frame(render(*MIDDLE_POSE))
                    calibration.latest["left"] = (frame, time.monotonic())
                    calibration.new_frame.notify_all()
                page.request("GET", "/cameras/left/live.mjpg")
                stream = page.getresponse()
                self.assertIn("multipart/x-mixed-replace", stream.getheader("Content-Type"))
                self.assertEqual(stream.fp.readline(), b"--frame\r\n")
                self.assertEqual(stream.fp.readline(), b"Content-Type: image/jpeg\r\n")
                length = int(stream.fp.readline().split(b":")[1])
                stream.fp.readline()
                self.assertEqual(stream.fp.read(length)[:2], b"\xff\xd8")  # a JPEG
            finally:
                page.close()
                server.shutdown()


if __name__ == "__main__":
    unittest.main()
