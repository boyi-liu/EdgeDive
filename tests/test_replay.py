import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from edgedive.backends import Reference
from edgedive.cli import main
from edgedive.replay import record, replay
from edgedive.sources import Frame, synthetic, video


class ReplayTests(unittest.TestCase):
    def test_backlog(self):
        ticks = iter([0, 0.05, 0.05, 0.10, 0.10, 0.15])
        rows = list(replay(synthetic(3, fps=25), Reference(), lambda: next(ticks)))
        np.testing.assert_allclose([r["age_ms"] for r in rows], [50, 60, 70])

    def test_inputs(self):
        a, b = synthetic(2)
        np.testing.assert_array_equal(a.rgb, b.rgb)
        self.assertRaises(ValueError, list, synthetic(fps=0))
        self.assertRaises(ValueError, Frame, 1, 3, np.zeros(3))
        self.assertRaises(ValueError, list, replay([b, a], Reference()))

    def test_files(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "demo"
            main(["bench", "--out", str(out), "--frames", "3"])
            self.assertEqual(json.loads((out / "summary.json").read_text())["processed"], 3)
            self.assertEqual(len((out / "frames.jsonl").read_text().splitlines()), 3)
            self.assertRaises(FileExistsError, record, out, {}, Reference(), synthetic(1))

    def test_video(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("optional video support")
        with tempfile.TemporaryDirectory() as root:
            p = str(Path(root) / "test.avi")
            writer = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 64))
            for f in synthetic(3, size=64):
                writer.write(f.rgb[:, :, ::-1])
            writer.release()
            frames = list(video(p, 3))
            self.assertEqual([f.pts_ms for f in frames], [0, 50, 100])
            self.assertGreater(frames[0].rgb[35, 11, 0], 180)
