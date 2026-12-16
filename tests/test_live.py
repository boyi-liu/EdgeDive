import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from edgedive import Policy, stream
from edgedive.backends import Reference
from edgedive.live import Mailbox
from edgedive.replay import record, summary
from edgedive.sources import synthetic


class LiveTests(unittest.TestCase):
    def test_bounded(self):
        box = Mailbox()
        for f in synthetic(100, size=32):
            box.offer(f)
        box.finish()
        last, n, size = box.take()
        self.assertEqual((last.index, n, size), (99, 99, 99 * 32 * 32 * 3))
        self.assertEqual(box.take(), (None, 0, 0))

    def test_overload(self):
        busy = threading.Event()
        done = threading.Event()

        def source():
            gen = synthetic(10, size=32)
            yield next(gen)
            if not busy.wait(2):
                raise AssertionError("missing backend")
            yield from gen
            done.set()

        class Block(Reference):
            def infer(self, rgb):
                busy.set()
                if not done.wait(2):
                    raise AssertionError("producer stalled")
                return super().infer(rgb)

        rows = list(stream(source(), Block()))
        self.assertEqual([r["index"] for r in rows], [0, 9])
        result = summary(rows)
        self.assertEqual(result["received"], 10)
        self.assertEqual(result["reasons"]["overwritten"], 8)
        self.assertEqual(result["input_bytes"], 10 * 32 * 32 * 3)

    def test_failure(self):
        def bad():
            yield next(synthetic(1))
            raise ValueError("source lost")

        self.assertRaisesRegex(ValueError, "source lost", list, stream(bad(), Reference()))
        self.assertRaises(ValueError, list, stream(synthetic(1), Reference(), Policy()))

    def test_paced(self):
        with TemporaryDirectory() as d:
            report = record(
                Path(d) / "data", {}, Reference(), synthetic(3, fps=50), Policy("latest"), live=True
            )
            self.assertEqual(report["received"], 3)
            self.assertGreaterEqual(report["p95_age_ms"], 0)

    def test_event_slot_expiration(self):
        a, b, c = synthetic(3, fps=20)
        for clock, expected in [(110, 1), (160, 2)]:
            box = Mailbox(hold_ms=100)
            box.offer(a)
            box.offer(b, marked=True)
            box.offer(c)
            box.finish()
            frame, skipped, _ = box.take(lambda clock=clock: clock)
            self.assertEqual(frame.index, expected)
            self.assertEqual(skipped, expected)
            if expected == 1:
                self.assertEqual(box.take()[0].index, 2)
            self.assertIsNone(box.take()[0])
