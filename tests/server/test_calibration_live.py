"""Lens calibration on the umpire server (#11): a still board over clear squares is captured."""

import http.client
import json
import pathlib
import tempfile
import unittest

from lib.contracts import CameraId, Frame, FrameHeader
from server.calib.lens_session import MIN_VIEWS
from server.calib.live import Calibration
from server.publish.umpire import serve
from tests.tools.test_lens_calibration import POSES, render

MIDDLE_POSE = POSES[5]  # board centred in the picture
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

    def test_board_held_still_over_clear_squares_is_captured(self):
        self.session.act("start")
        image = render(*MIDDLE_POSE)
        self.hold(image, 0.4)  # under hold_s: not yet
        self.assertEqual(self.session.snapshot()["board"], "holding")
        self.assertEqual(len(self.session.views), 0)
        self.hold(image, 0.6)
        self.assertEqual(len(self.session.views), 1)
        self.assertGreater(self.session.snapshot()["squares_seen"], 0)

    def test_board_over_squares_already_covered_is_not_captured_again(self):
        self.session.act("start")
        self.hold(render(*MIDDLE_POSE), 1.0)
        self.hold(render(*MIDDLE_POSE), 1.5)
        self.assertEqual(self.session.snapshot()["board"], "covered")
        self.assertEqual(len(self.session.views), 1)

    def test_moving_board_resets_the_hold(self):
        self.session.act("start")
        for i in range(40):  # alternate two poses: never still
            self.session.process(self.clock.frame(render(*POSES[5 + i % 2])))
        self.assertEqual(len(self.session.views), 0)

    def test_sweeping_every_square_ends_ready_and_calibrates(self):
        self.session.act("start")
        self.assertIn("at least", self.session.act("calibrate")["message"])
        for _ in range(2):  # the first sweep fills the squares, the second adds views until ready
            for pose in POSES:
                self.hold(render(*pose), 1.0)
        snapshot = self.session.snapshot()
        self.assertEqual((snapshot["state"], snapshot["squares_seen"]), ("ready", 16))
        self.assertGreaterEqual(snapshot["views"], MIN_VIEWS)
        state = self.session.act("calibrate")
        self.assertTrue(state["result"]["passed"], state["message"])
        self.assertLess(state["rms_px"], 0.5)
        self.assertAlmostEqual(state["result"]["fx"], 1286.0, delta=15)
        self.assertEqual(state["state"], "done")
        self.assertTrue((pathlib.Path(self.dir.name) / "side_left.yaml").exists())
        self.session.reset()  # a later visit: the file written above reads back as saved
        self.assertEqual(self.session.snapshot()["saved"]["rms_px"], round(state["rms_px"], 3))

    def test_saved_lens_reads_the_camera_files_first_line(self):
        self.assertIsNone(self.session.snapshot()["saved"])  # no file yet
        line = "# side_left: lens from ChArUco calibration 2026-12-10, RMS 0.301 px over 16 views."
        (pathlib.Path(self.dir.name) / "side_left.yaml").write_text(line + "\n")
        saved = self.session.snapshot()["saved"]
        self.assertEqual(saved, {"date": "2026-12-10", "rms_px": 0.301, "views": 16})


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

                calibration.feeds.put(Clock().frame(render(*MIDDLE_POSE)))  # stand in for a Pi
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
