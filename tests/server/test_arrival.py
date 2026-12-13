import unittest

from lib.contracts import CameraId, FrameHeader
from server.sync.arrival import arrival_offsets_ns

LEFT, RIGHT = CameraId.SIDE_LEFT, CameraId.SIDE_RIGHT


def header(camera, t_ns, clock_offset_ns=None):
    return FrameHeader(camera, 0, t_ns, 5000, 20000, clock_offset_ns)


class ArrivalOffsetsTest(unittest.TestCase):
    def test_synced_clocks_beat_arrival_order(self):
        # Right's frame arrives just after left's, but its Pi booted 7 s later and says so.
        headers = [header(LEFT, 100_000, 1_000_000), header(RIGHT, 50_000, 7_001_000_000)]
        self.assertEqual(
            arrival_offsets_ns(headers, [LEFT, RIGHT]), {LEFT: 0, RIGHT: 7_000_000_000}
        )

    def test_falls_back_to_arrival_when_a_camera_sends_no_clock(self):
        headers = [header(LEFT, 100_000, 1_000_000), header(RIGHT, 40_000)]
        self.assertEqual(arrival_offsets_ns(headers, [LEFT, RIGHT]), {LEFT: 0, RIGHT: 60_000})


if __name__ == "__main__":
    unittest.main()
