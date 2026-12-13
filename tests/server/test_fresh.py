import time
import unittest

from lib.contracts import CameraId, FrameHeader, FrameMessage
from server.ingest.feeds import fresh

KEY, P = b"\x00\x00\x00\x01\x67rest", b"\x00\x00\x00\x01\x41rest"


def message(number, age_ms, payload):
    """A frame taken age_ms ago on a Pi whose clock offset is 0 (monotonic == realtime)."""
    taken_ns = time.time_ns() - age_ms * 1_000_000
    header = FrameHeader(CameraId.SIDE_LEFT, number, taken_ns, 5000, 21000, 0)
    return FrameMessage(header, payload)


class FreshTest(unittest.TestCase):
    def test_skips_stale_frames_to_the_next_fresh_keyframe(self):
        frames = [
            message(0, 10, KEY),
            message(1, 900, P),  # stale: skipping starts
            message(2, 10, P),  # fresh but can't be decoded without frame 1
            message(3, 900, KEY),  # stale keyframe
            message(4, 10, KEY),  # resume here
            message(5, 10, P),
        ]
        kept = [m.header.frame_number for m in fresh(frames)]
        self.assertEqual(kept, [0, 4, 5])

    def test_frames_without_a_clock_all_pass(self):
        header = FrameHeader(CameraId.SIDE_LEFT, 0, 0, 5000, 21000)
        self.assertEqual(len(list(fresh([FrameMessage(header, P)] * 3))), 3)


if __name__ == "__main__":
    unittest.main()
