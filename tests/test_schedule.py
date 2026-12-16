import unittest

import numpy as np

from edgedive.backends import Reference
from edgedive.replay import replay, summary
from edgedive.schedule import Policy, Scheduler
from edgedive.sources import Frame, synthetic


class ScheduleTests(unittest.TestCase):
    def test_newest_only(self):
        clock = iter([0, 0.095, 0.095, 0.095, 0.095, 0.095, 0.095, 0.10])
        rows = list(
            replay(synthetic(4, fps=40), Reference(), lambda: next(clock), Policy("latest"))
        )
        self.assertEqual([r["index"] for r in rows if r["admitted"]], [0, 3])
        self.assertIsNone(rows[1]["age_ms"])
        self.assertEqual(summary(rows)["reasons"], {"admit": 2, "superseded": 2})
        self.assertAlmostEqual(rows[3]["age_ms"], 25)

    def test_debt_and_change(self):
        # Charge ten MB at 0.1 GB/s, or about 100 ms between updates.
        gate = Scheduler(Policy("budget", gbps=0.1, pass_bytes=10_000_000, max_gap_ms=250))
        a = np.zeros((64, 64, 3), dtype=np.uint8)

        def check(i, t):
            return gate.decide(Frame(i, t, a), t)[0]

        self.assertEqual(check(0, 0), "initial")
        self.assertEqual(check(1, 10), "identical")
        a[0, 0] = 255
        self.assertEqual(check(2, 20), "budget")
        self.assertEqual(check(3, 110), "admit")
        a[:40] = 255
        self.assertEqual(check(4, 115), "event")
        self.assertEqual(check(5, 365), "refresh")

    def test_sparse_sampling_keeps_rollup_honest(self):
        rows = list(replay(synthetic(9, fps=10), Reference(), policy=Policy("stride", stride=4)))
        report = summary(rows)
        self.assertEqual(report["max_capture_gap_ms"], 400)
        self.assertEqual(report["dropped"], 6)
        self.assertEqual(report["input_bytes"], report["charge_bytes"] * 3)

    def test_reject_invalid(self):
        for bad in ({"gbps": 0}, {"max_gap_ms": -1}, {"stride": 0}, {"event_threshold": 1.1}):
            self.assertRaises(ValueError, Policy, **bad)

    def test_one_frame_event(self):
        # The marker appears only at t=366.7 ms, inside a 250 ms model call.
        class Slow(Reference):
            def infer(self, rgb):
                nonlocal elapsed
                elapsed += 0.250
                return super().infer(rgb)

        def now():
            return elapsed

        for hold, expected in [(0, False), (50, False), (200, True)]:
            elapsed = 0.0
            policy = Policy("budget", event_threshold=0.01, event_hold_ms=hold)
            rows = list(replay(synthetic(16, size=320), Slow(), now, policy))
            self.assertEqual(rows[11]["admitted"], expected)
            if expected:
                self.assertEqual(rows[11]["reason"], "retained")
