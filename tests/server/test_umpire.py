"""Umpire screen (#35): new serve.json files are pushed to open screens within 2 s."""

import http.client
import json
import pathlib
import tempfile
import time
import unittest

import numpy as np

from lib.contracts import CameraId, Frame, FrameHeader
from server.calib.live import Calibration
from server.publish.store import SERVE_FILE, save_serve
from server.publish.umpire import Verdicts, serve
from tests.server.test_pipeline import run

_, RECORD = run()  # a real pipeline output for one synthetic serve


def save(serves: pathlib.Path, name: str):
    save_serve(RECORD, serves / name)


class VerdictsTest(unittest.TestCase):
    def test_old_serves_are_history_but_the_latest_is_shown(self):
        with tempfile.TemporaryDirectory() as d:
            serves = pathlib.Path(d)
            save(serves, "a")
            time.sleep(0.02)
            save(serves, "b")
            v = Verdicts(serves)
            self.assertEqual([m["folder"] for m in v.messages], ["b"])
            self.assertEqual(v.scan(), 0)  # nothing new

    def test_new_serve_published_once_and_half_written_file_waits(self):
        with tempfile.TemporaryDirectory() as d:
            serves = pathlib.Path(d)
            v = Verdicts(serves)
            (serves / "c").mkdir()
            (serves / "c" / SERVE_FILE).write_text('{"serve_id": "c", "verd')  # mid-write
            self.assertEqual(v.scan(), 0)
            save(serves, "c")
            self.assertEqual(v.scan(), 1)
            self.assertEqual(v.scan(), 0)
            message = v.messages[-1]
            self.assertEqual(message["serve_id"], RECORD.serve_id)
            self.assertEqual(message["verdict"]["result"], RECORD.verdict.result)


class ScreenTest(unittest.TestCase):
    def test_verdict_reaches_an_open_screen_within_2_s(self):
        with tempfile.TemporaryDirectory() as d:
            serves = pathlib.Path(d)
            server = serve(serves, port=0, poll_s=0.05)
            port = server.server_address[1]
            try:
                page = http.client.HTTPConnection("localhost", port, timeout=5)
                page.request("GET", "/")
                self.assertIn(b"scripts/main.js", page.getresponse().read())
                page.request("GET", "/scripts/feed.js")
                self.assertIn(b"EventSource", page.getresponse().read())
                page.request("GET", "/../pyproject.toml")
                self.assertEqual(page.getresponse().status, 404)

                screen = http.client.HTTPConnection("localhost", port, timeout=5)
                screen.request("GET", "/events")
                stream = screen.getresponse()
                self.assertEqual(stream.getheader("Content-Type"), "text/event-stream")
                time.sleep(0.1)
                start = time.monotonic()
                save(serves, "serve001")
                line = stream.fp.readline()
                self.assertLess(time.monotonic() - start, 2.0)
                message = json.loads(line.decode().removeprefix("data: "))
                self.assertEqual(message["folder"], "serve001")
                self.assertEqual(message["verdict"]["result"], RECORD.verdict.result)
                screen.close()
            finally:
                server.shutdown()


if __name__ == "__main__":
    unittest.main()


class LivePicturesTest(unittest.TestCase):
    def test_a_camera_picture_streams_as_mjpeg_and_a_silent_camera_is_404(self):
        header = FrameHeader(CameraId.SIDE_LEFT, 3, 0, exposure_us=0, frame_duration_us=0)
        with tempfile.TemporaryDirectory() as d:
            cameras = Calibration(cameras_dir=d)
            cameras.feeds.put(Frame(header=header, image=np.zeros((972, 1296, 3), np.uint8)))
            server = serve(pathlib.Path(d), port=0, calibration=cameras)
            try:
                page = http.client.HTTPConnection("localhost", server.server_address[1], timeout=5)
                page.request("GET", "/cameras/right/live.mjpg")
                self.assertEqual(page.getresponse().status, 404)  # right camera sent nothing
                page = http.client.HTTPConnection("localhost", server.server_address[1], timeout=5)
                page.request("GET", "/cameras/right/live.mjpg?ball&pose")
                self.assertEqual(page.getresponse().status, 404)  # no picture, no overlays
                page = http.client.HTTPConnection("localhost", server.server_address[1], timeout=5)
                page.request("GET", "/cameras/left/live.mjpg")
                response = page.getresponse()
                content_type = response.getheader("Content-Type")
                self.assertTrue(content_type.startswith("multipart/x-mixed-replace"))
                first_part = response.read(200)
                self.assertIn(b"Content-Type: image/jpeg", first_part)
                self.assertIn(b"\xff\xd8", first_part)  # the JPEG itself starts
            finally:
                server.shutdown()
