"""Exposure modes (calibrate / game): the server asks, the Pi's ModeControl answers."""

import http.client
import json
import pathlib
import socket
import tempfile
import threading
import time
import unittest

import zmq

from client.capture import ModeControl, load_config, mode_controls
from server.calib.live import Calibration
from server.ingest.control import ask, ask_all, control_endpoint
from server.ingest.feeds import CameraFeeds
from server.publish.umpire import serve
from tests.client.test_capture import FakeCamera


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakePi:
    """A ModeControl on a real REP socket, at the port after a made-up stream port."""

    def __init__(self, camera_id="side_left"):
        stream_port = free_port() - 1  # the control port is the free one
        self.stream = f"tcp://127.0.0.1:{stream_port}"
        self.camera = FakeCamera()
        config = load_config(camera_id=camera_id)
        every_control = [*mode_controls(config, "calibrate"), *mode_controls(config, "game")]
        available = {name: 0 for name in every_control}
        self.modes = ModeControl(self.camera, config, camera_id, "game", available)
        socket = zmq.Context.instance().socket(zmq.REP)
        socket.bind(control_endpoint(self.stream))
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.modes.serve, args=(socket, self.stop))
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join()


class ControlTest(unittest.TestCase):
    def test_control_port_is_the_one_after_the_stream(self):
        self.assertEqual(control_endpoint("tcp://10.54.129.182:5555"), "tcp://10.54.129.182:5556")

    def test_server_switches_a_pi_and_reads_it_back(self):
        pi = FakePi()
        try:
            self.assertEqual(ask(pi.stream)["mode"], "game")
            reply = ask(pi.stream, "calibrate")
            self.assertEqual((reply["camera_id"], reply["mode"]), ("side_left", "calibrate"))
            self.assertTrue(pi.camera.applied[-1]["AeEnable"])
            self.assertEqual(ask(pi.stream)["mode"], "calibrate")
        finally:
            pi.close()

    def test_a_silent_pi_is_an_error_after_the_timeout_not_a_hang(self):
        start = time.monotonic()
        replies = ask_all([f"tcp://127.0.0.1:{free_port() - 1}"] * 2, "game", timeout_s=0.3)
        self.assertLess(time.monotonic() - start, 1.0)  # asked at once, not one after the other
        self.assertTrue(all("error" in reply for reply in replies))


class PingTest(unittest.TestCase):
    def test_status_shows_each_pis_round_trip(self):
        pi = FakePi("side_right")
        try:
            feeds = CameraFeeds([pi.stream])
            deadline = time.monotonic() + 2
            while feeds.status()["cameras"]["right"]["ping_ms"] is None:
                self.assertLess(time.monotonic(), deadline, "the Pi answered but no ping showed")
                time.sleep(0.05)
            self.assertLess(feeds.status()["cameras"]["right"]["ping_ms"], 500)
            self.assertIsNone(feeds.status()["cameras"]["left"]["ping_ms"])  # no left Pi
        finally:
            pi.close()


class EndpointTest(unittest.TestCase):
    def test_umpire_sets_every_camera_mode(self):
        left, right = FakePi("side_left"), FakePi("side_right")
        with tempfile.TemporaryDirectory() as d:
            calibration = Calibration(cameras_dir=d)
            calibration.feeds.streams = [
                left.stream,
                right.stream,
            ]  # no frames needed to switch modes
            server = serve(pathlib.Path(d), port=0, calibration=calibration)
            page = http.client.HTTPConnection("localhost", server.server_address[1], timeout=5)
            try:
                page.request("POST", "/cameras/mode", body=json.dumps({"mode": "calibrate"}))
                cameras = json.loads(page.getresponse().read())["cameras"]
                self.assertEqual(
                    {c["camera_id"]: c["mode"] for c in cameras},
                    {"side_left": "calibrate", "side_right": "calibrate"},
                )
                page.request("POST", "/cameras/mode", body=json.dumps({"mode": "auto"}))
                response = page.getresponse()
                response.read()
                self.assertEqual(response.status, 400)
                page.request("GET", "/cameras/mode")
                cameras = json.loads(page.getresponse().read())["cameras"]
                self.assertEqual([c["mode"] for c in cameras], ["calibrate", "calibrate"])
            finally:
                page.close()
                server.shutdown()
                left.close()
                right.close()


if __name__ == "__main__":
    unittest.main()
