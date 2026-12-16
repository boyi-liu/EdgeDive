import unittest

from edgedive.agents import Marker
from edgedive.compare import compare
from edgedive.replay import replay
from edgedive.sources import synthetic


class CompareTests(unittest.TestCase):
    def rows(self, robot=False):
        return list(replay(synthetic(2, size=64), Marker(robot)))

    def test_point(self):
        a, b = self.rows(), self.rows()
        b[1]["output"]["xy"][0] += 0.0001
        first, second = compare(a, b)
        self.assertTrue(first["exact"])
        self.assertFalse(second["exact"])
        self.assertTrue(second["pixel_match"])
        self.assertAlmostEqual(second["max_abs"], 0.0001)

    def test_actions(self):
        a, b = self.rows(True), self.rows(True)
        b[1]["output"]["actions"][0][1] -= 0.05
        self.assertAlmostEqual(list(compare(a, b))[1]["max_abs"], 0.05)
        b[1]["output"]["actions"][0] = [0.1]
        with self.assertRaises(ValueError):
            list(compare(a, b))

    def test_pairing(self):
        a, b = self.rows(), self.rows()
        with self.assertRaises(ValueError):
            list(compare(a, b[:1]))
        b[0]["admitted"] = False
        with self.assertRaises(ValueError):
            list(compare(a, b))
        b[0].update(admitted=True, index=1)
        with self.assertRaises(ValueError):
            list(compare(a, b))
