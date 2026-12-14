import unittest

import numpy as np

from server.contact.velocity_jump import BallPath, without_impossible_jumps

FRAME_NS = 21_739_000  # 46 fps


def path_of(positions_m):
    times = np.arange(len(positions_m), dtype=np.int64) * FRAME_NS
    return BallPath(times, np.array(positions_m, dtype=float))


class ImpossibleJumpTest(unittest.TestCase):
    def test_wrong_pairs_metres_away_are_dropped(self):
        real = [[0.0, 0.0, 1.0 - 0.1 * i] for i in range(5)]  # ~4.6 m/s
        path = path_of([*real, [-1.1, 4.2, 0.8], [2.6, 4.5, 0.9]])  # 3.7 m in a frame

        kept = without_impossible_jumps(path, 60.0)

        np.testing.assert_array_equal(kept.positions_m, real)

    def test_a_lone_wrong_pair_keeps_its_real_neighbours(self):
        path = path_of([[0, 0, 1.0], [0, 0, 0.9], [3, 3, 0.8], [0, 0, 0.7], [0, 0, 0.6]])

        kept = without_impossible_jumps(path, 60.0)

        self.assertEqual(kept.positions_m[:, 2].tolist(), [1.0, 0.9, 0.7, 0.6])

    def test_a_fast_serve_is_kept(self):
        path = path_of([[0.8 * i, 0, 1.0] for i in range(4)])  # 37 m/s

        self.assertEqual(len(without_impossible_jumps(path, 60.0).times_ns), 4)


if __name__ == "__main__":
    unittest.main()
