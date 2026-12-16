import io
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from edgedive.agents import StarVLA
from edgedive.cli import main
from edgedive.performance import error, order, summary


class PerformanceTests(unittest.TestCase):
    def test_rotation(self):
        modes = ["native", "v11", "auto"]
        for repeat in range(3):
            runs = [order(modes, i, repeat) for i in range(len(modes))]
            self.assertEqual(sorted(runs[0]), sorted(modes))
            for position in zip(*runs, strict=True):
                self.assertEqual(sorted(position), sorted(modes))
        self.assertEqual(order(modes, 2, 1), modes[::-1])

    def test_error(self):
        ref = [[1.0, 2.0]]
        self.assertEqual(error(ref, ref), 0)
        self.assertEqual(error(ref, [[1, 2.25]]), 0.25)
        for y in ([[1]], [1, 2], [[1, float("nan")]], [[float("inf"), 2]]):
            self.assertRaises(ValueError, error, ref, y)
        self.assertRaises(ValueError, error, [], [])

    def test_summary(self):
        rows = [
            {
                "frame": i,
                "ms": t,
                "path": p,
                "decision": d,
                "verified": v,
                "disabled": None,
                "max_abs": err,
            }
            for i, (t, p, d, v, err) in enumerate(
                [
                    (500, "calibrate", "new_layout", None, 0),
                    (80, "partial", "profit", True, 0),
                    (100, "refresh", "cost", None, 0.25),
                ]
            )
        ]
        result = summary(rows)
        self.assertEqual(result["warm_sum_ms"], 180)
        self.assertEqual(result["warm_p50_ms"], 90)
        self.assertEqual(result["total_ms"], 680)
        self.assertEqual(result["cost_skip"], 1)
        self.assertEqual(result["verified"], 1)
        self.assertEqual(result["matches"], 2)
        self.assertEqual(result["max_abs"], 0.25)
        self.assertRaises(ValueError, summary, rows[:1])

    def test_cli_contract(self):
        cmd = ["bench", "--out", "unused"]
        star = ["--backend", "starvla", "--model", "x"]
        fast = ["--fast-vision", "layout"]
        with redirect_stderr(io.StringIO()):
            for flags in (
                fast,
                star + ["--verify-vision"],
                star + fast + ["--window-cache"],
                star + ["--fast-vision", "auto"],
            ):
                with self.assertRaises(SystemExit) as e:
                    main(cmd + flags)
                self.assertEqual(e.exception.code, 2)
        with patch.object(StarVLA, "load", side_effect=RuntimeError("stop")) as load:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                main(cmd + star + fast + ["--verify-vision"])
            self.assertEqual(
                load.call_args.kwargs, {"fast_vision": "layout", "verify_vision": True}
            )
        self.assertRaises(
            ValueError, StarVLA.load, "x", "cuda", "prompt", True, fast_vision="layout"
        )
        self.assertRaises(ValueError, StarVLA.load, "x", "cuda", "prompt", verify_vision=True)
