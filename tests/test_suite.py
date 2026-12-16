import unittest

import numpy as np

from edgedive.suite import cases, tiles


class SuiteTests(unittest.TestCase):
    def test_locality(self):
        for layout in ("contiguous", "random"):
            a, b = tiles(2, 256, 0.25, layout, 7)
            self.assertEqual(np.count_nonzero(a.rgb != b.rgb), 4 * 64 * 64 * 3)

    def test_sweep(self):
        matrix = list(cases(64, 1, 7, True, 5, 100))
        self.assertEqual(len(matrix), 40)
        self.assertEqual(len({(name, mode, cache) for name, mode, cache, _, _ in matrix}), 40)
        self.assertTrue(all(next(source).index == 0 for *_, source in matrix))
