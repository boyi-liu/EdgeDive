import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

available = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))


@unittest.skipUnless(available, "requires qwen extra")
class PrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch

        torch.set_num_threads(cls.threads)

    def encoder(self, verify=True):
        from edgedive.precision import CalibratedWindowCache
        from edgedive.windows import MiniVision

        model = MiniVision()
        model.cache = CalibratedWindowCache(model.vision, verify=verify).install()
        return model

    def test_partition(self):
        from edgedive.precision import groups

        widths = [64, 64, 48, 64, 64, 48, 48, 48, 36]
        self.assertEqual(list(groups(widths, 256)), [[0, 1, 2, 3], [4, 5, 6, 7, 8]])
        self.assertRaises(ValueError, list, groups(widths, 48))

    def test_equivalence_and_overflow(self):
        import torch

        from edgedive.windows import MiniVision

        model = self.encoder()
        dense = MiniVision()
        x = np.zeros((96, 96, 3), dtype=np.uint8)
        with torch.inference_mode():
            self.assertTrue(torch.equal(dense.tensor(x), model.tensor(x)))
            self.assertEqual(model.cache.metrics["vision_mode"], "calibrate")
            self.assertTrue(torch.equal(dense.tensor(x), model.tensor(x)))
            self.assertEqual(model.cache.metrics["vision_mode"], "identical")
            x[-1, -1] = 131
            self.assertTrue(torch.equal(dense.tensor(x), model.tensor(x)))
            metrics = model.cache.metrics
            self.assertTrue(metrics["verified"])
            self.assertEqual(metrics["changed_rows"], 16)
            self.assertEqual(metrics["padding_rows"], metrics["bucket_rows"] - 16)
            x[:] = 255
            self.assertTrue(torch.equal(dense.tensor(x), model.tensor(x)))
            self.assertEqual(model.cache.metrics["vision_mode"], "refresh")
            model.tensor(x[:64, :64])
            self.assertEqual(model.cache.metrics["disabled_reason"], "no_matching_shape")

    def test_failed_calibration_and_layout_change(self):
        model = self.encoder()
        x = np.zeros((96, 96, 3), dtype=np.uint8)
        with patch.object(model.cache, "_calibrate", return_value=None):
            self.assertIsNone(model.infer(x).metrics["bucket_rows"])
        self.assertEqual(model.infer(255 - x).metrics["vision_mode"], "dense")
        self.assertEqual(model.infer(x[:80]).metrics["vision_mode"], "calibrate")

    def test_drift_returns_native_and_disables_updates(self):
        import torch

        from edgedive.windows import MiniVision

        model = self.encoder()
        dense = MiniVision()
        x = np.zeros((96, 96, 3), dtype=np.uint8)
        model.infer(x)
        x[-1, -1] = 250
        with torch.inference_mode():
            reference = dense.tensor(x)
            with patch.object(model.cache, "_suffix", return_value=reference + 1):
                result = model.tensor(x)
            self.assertTrue(torch.equal(reference, result))
            self.assertEqual(model.cache.metrics["vision_mode"], "fallback")
            self.assertFalse(model.cache.metrics["verified"])
            result.zero_()
            self.assertTrue(torch.equal(reference, model.tensor(x)))
            x[-1, -1] = 125
            self.assertTrue(torch.equal(dense.tensor(x), model.tensor(x)))
            self.assertEqual(model.cache.metrics["disabled_reason"], "embedding_mismatch")
            self.assertEqual(model.cache.metrics["vision_mode"], "dense")

    def test_calibrated_path_omits_second_pass(self):
        model = self.encoder(verify=False)
        x = np.zeros((96, 96, 3), dtype=np.uint8)
        model.infer(x)
        x[-1, -1] = 1
        with patch.object(model.cache, "dense", side_effect=AssertionError):
            metrics = model.infer(x).metrics
        self.assertIsNone(metrics["verified"])
        self.assertEqual(metrics["vision_mode"], "partial")

    def test_projection_shape_and_hook_cleanup(self):
        import torch

        model = self.encoder()
        cache = model.cache
        x = np.zeros((96, 96, 3), dtype=np.uint8)
        model.infer(x)
        cache.full_down_projection = True
        projection = model.vision.blocks[0].mlp.down_proj
        seen = []
        original = projection.forward

        def observe(hidden):
            seen.append(len(hidden))
            return original(hidden)

        with torch.inference_mode(), patch.object(projection, "forward", side_effect=observe):
            patches = model.vision.patch_embed(cache.raw)
            rows, value = cache._run_group(patches, [3], 64)
            self.assertEqual(seen, [144])
            self.assertEqual(len(rows), 16)
            self.assertTrue(torch.equal(value, cache.local.index_select(0, rows)))
            with (
                patch.object(projection, "forward", side_effect=RuntimeError("interrupted")),
                self.assertRaisesRegex(RuntimeError, "interrupted"),
            ):
                cache._run_group(patches, [3], 64)
            self.assertEqual(len(projection(torch.zeros(7, projection.in_features))), 7)
            self.assertEqual(seen, [144, 7])
