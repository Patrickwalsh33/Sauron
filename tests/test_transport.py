"""Frame transport (issue #5): wire format, gap detection, and a real PUB/SUB loopback."""

import pathlib
import tempfile
import time
import unittest

import zmq

from common.contracts import CameraId, FrameHeader
from common.transport import GapDetector, pack, unpack
from node.capture import FrameRecorder
from server.ingest.receiver import receive, subscribe


def header(n, camera=CameraId.SIDE_LEFT):
    return FrameHeader(
        camera_id=camera,
        frame_number=n,
        sensor_timestamp_ns=10**12 + n * 21_712_000,
        exposure_us=1993,
        frame_duration_us=21712,
    )


class WireFormatTest(unittest.TestCase):
    def test_round_trip_keeps_header_and_raw_payload(self):
        payload = bytes(range(256)) * 80  # about one frame's worth
        parts = pack(header(812), payload)
        self.assertEqual(parts[1], payload)  # raw, not base64
        message = unpack(parts)
        self.assertEqual(message.header, header(812))
        self.assertEqual(message.payload, payload)


class GapDetectorTest(unittest.TestCase):
    def test_gaps_per_camera(self):
        gaps = GapDetector()
        self.assertEqual(gaps.missing(header(500)), 0)  # joined mid-stream: not a gap
        self.assertEqual(gaps.missing(header(501)), 0)
        self.assertEqual(gaps.missing(header(0, CameraId.SIDE_RIGHT)), 0)  # other camera
        self.assertEqual(gaps.missing(header(505)), 3)
        self.assertEqual(gaps.missing(header(1, CameraId.SIDE_RIGHT)), 0)
        self.assertLess(gaps.missing(header(0)), 0)  # node restarted its count


class FakeRequest:
    def __init__(self, n):
        self.n = n

    def get_metadata(self):
        h = header(self.n)
        return {
            "SensorTimestamp": h.sensor_timestamp_ns,
            "ExposureTime": h.exposure_us,
            "FrameDuration": h.frame_duration_us,
        }


class LoopbackTest(unittest.TestCase):
    def test_node_publishes_and_receiver_reports_lost_frame(self):
        context = zmq.Context()
        publisher = context.socket(zmq.PUB)
        port = publisher.bind_to_random_port("tcp://127.0.0.1")
        subscriber = subscribe([f"tcp://127.0.0.1:{port}"], context)
        subscriber.setsockopt(zmq.RCVTIMEO, 2000)  # fail, don't hang, if nothing arrives
        time.sleep(0.3)  # PUB/SUB slow joiner: let the subscription reach the publisher

        with tempfile.TemporaryDirectory() as d:
            recorder = FrameRecorder(pathlib.Path(d) / "cam", "side_left", publisher)
            for n in range(6):
                if n != 3:  # frame 3 has no metadata, so it is recorded but not published
                    recorder.on_request(FakeRequest(n))
                recorder.outputframe(f"frame{n}".encode(), timestamp=n * 21712)
            recorder.stop()

        stream = receive(subscriber)
        got = [next(stream) for _ in range(5)]
        self.assertEqual([m.header.frame_number for m, _ in got], [0, 1, 2, 4, 5])
        self.assertEqual([missing for _, missing in got], [0, 0, 0, 1, 0])
        self.assertEqual(got[3][0].payload, b"frame4")
        self.assertEqual(got[3][0].header.sensor_timestamp_ns, header(4).sensor_timestamp_ns)
        subscriber.close(linger=0)
        publisher.close(linger=0)
        context.term()
