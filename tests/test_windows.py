import importlib.util
import unittest

import numpy as np

from edgedive.sources import synthetic

available = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))


@unittest.skipUnless(available, "requires qwen extra")
class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch

        torch.set_num_threads(cls.threads)

    def test_equivalence(self):
        import torch

        from edgedive.windows import MiniVision

        cached = MiniVision(cache=True)
        dense = MiniVision()
        modes = []
        with torch.inference_mode():
            for f in synthetic(13, size=144, scenario="gui"):
                torch.testing.assert_close(cached.tensor(f.rgb), dense.tensor(f.rgb))
                modes.append(cached.cache.metrics["vision_mode"])
        self.assertEqual(set(modes), {"full", "identical", "partial"})
        self.assertEqual(cached.cache.metrics["windows"], 9)

    def test_reset_and_alias(self):
        from edgedive.windows import MiniVision

        encoder = MiniVision(cache=True)
        frame = np.zeros((96, 128, 3), dtype=np.uint8)
        original = encoder.infer(frame)
        frame[-1, -1, 0] = 255
        update = encoder.infer(frame)
        self.assertEqual(update.metrics["updated_windows"], 1)
        self.assertNotEqual(original.output, update.output)
        self.assertEqual(encoder.infer(frame[:64]).metrics["vision_mode"], "full")
        encoder.cache.uninstall()
        self.assertEqual(encoder.infer(frame).output, update.output)

    def test_identical_only_delegates_changes(self):
        from unittest.mock import Mock

        import torch

        from edgedive.windows import MiniVision

        cached = MiniVision(cache="identical")
        dense = MiniVision()
        cached.cache.dense = Mock(wraps=cached.cache.dense)
        modes = []
        with torch.inference_mode():
            for frame in synthetic(8, size=96):
                actual = cached.tensor(frame.rgb)
                self.assertTrue(torch.equal(actual, dense.tensor(frame.rgb)))
                modes.append(cached.cache.metrics["vision_mode"])
                actual.zero_()
        self.assertEqual(modes, ["dense", "identical", "identical", "identical"] * 2)
        self.assertEqual(cached.cache.dense.call_count, 2)
        self.assertIsNone(cached.cache.local)

    def test_cache_can_be_disabled(self):
        from edgedive.windows import MiniVision

        encoder = MiniVision(cache=True)
        f = next(synthetic(1, size=64))
        encoder.infer(f.rgb)
        encoder.cache.enabled = False
        self.assertEqual(encoder.infer(f.rgb).metrics, {})
        encoder.cache.enabled = True
        self.assertEqual(encoder.infer(f.rgb).metrics["vision_mode"], "full")

    def test_accelerator_if_available(self):
        import torch

        from edgedive.windows import MiniVision

        for device, present in [
            ("mps", torch.backends.mps.is_available()),
            ("cuda", torch.cuda.is_available()),
        ]:
            if not present:
                continue
            cached = MiniVision(device, True)
            dense = MiniVision(device)
            with torch.inference_mode():
                for frame in synthetic(6, size=96):
                    torch.testing.assert_close(
                        cached.tensor(frame.rgb), dense.tensor(frame.rgb), atol=1e-5, rtol=1e-4
                    )
