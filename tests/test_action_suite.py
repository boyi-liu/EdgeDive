import hashlib
import unittest

from edgedive.action_suite import action_stats, fingerprint
from edgedive.agents import Marker
from edgedive.replay import replay
from edgedive.sources import synthetic


class ActionStatsTests(unittest.TestCase):
    def test_pair_summary(self):
        def rows():
            return list(replay(synthetic(2, size=64), Marker(True)))

        ref = rows()
        test = rows()
        test[1]["metrics"].update(vision_mode="partial", verified=True)
        test[1]["output"]["actions"][0][0] += 0.5
        stats = action_stats(ref, test)
        self.assertEqual(stats["partial"], 1)
        self.assertEqual(stats["verified_updates"], 1)
        self.assertEqual(stats["exact_chunks"], 1)
        self.assertEqual(stats["max_abs"], 0.5)
        self.assertEqual(stats["mae"], 0.125)
        self.assertRaises(ValueError, action_stats, ref, test[:1])

    def test_input_fingerprints(self):
        def digest(seed):
            h = hashlib.sha256()
            list(fingerprint(synthetic(2, size=64, seed=seed), h))
            return h.hexdigest()

        self.assertEqual(digest(7), digest(7))
        self.assertNotEqual(digest(7), digest(37))
