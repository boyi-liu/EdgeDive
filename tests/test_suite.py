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

    def test_background(self):
        from edgedive.backends import Reference
        from edgedive.contention import rate_order, sample

        self.assertEqual(sorted(rate_order(2)), [0, 5, 15, 30, 60])
        x = np.zeros((4, 4, 3), dtype=np.uint8)
        times, actual = sample(Reference(), x, 0, 2, None)
        self.assertEqual(actual, 0)
        self.assertEqual(len(times), 2)

        def bad():
            raise RuntimeError("failed conversion")

        self.assertRaisesRegex(
            RuntimeError, "failed conversion", sample, Reference(), x, 30, 2, bad
        )
