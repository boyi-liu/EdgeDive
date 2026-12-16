import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

available = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))


@unittest.skipUnless(available, "requires qwen extra")
class FastVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch

        torch.set_num_threads(cls.threads)

    @staticmethod
    def model(mode, verify=True):
        from edgedive.fast import FastVision
        from edgedive.windows import MiniVision

        model = MiniVision()
        model.cache = FastVision(model.vision, mode, verify=verify).install()
        return model

    def test_price_threshold_and_capacity(self):
        from edgedive.fast import Plan, choose, targets

        self.assertEqual(targets([64] * 5 + [4]), [64, 128, 256, 320])
        a, b = Plan(64, True, 9.5), Plan(128, False, 8.0)
        self.assertEqual(choose([a, b], 1, None), (a, "smallest"))
        self.assertEqual(choose([a, b], 1, 10), (b, "profit"))
        self.assertEqual(choose([a], 64, 10), (None, "cost"))
        self.assertEqual(choose([a, b], 129, 10), (None, "capacity"))
        self.assertEqual(choose([a, b], 65, 8.2), (None, "cost"))

    def test_layout_and_dynamic(self):
        import torch

        from edgedive.windows import MiniVision

        dense = MiniVision()
        with torch.inference_mode():
            for mode in ("layout", "dynamic"):
                model = self.model(mode)
                x = np.zeros((144, 144, 3), dtype=np.uint8)
                output = model.tensor(x)
                self.assertTrue(torch.equal(output, dense.tensor(x)))
                self.assertEqual(model.cache.metrics["vision_mode"], "calibrate")
                output.zero_()
                self.assertTrue(torch.equal(model.tensor(x), dense.tensor(x)))
                self.assertEqual(model.cache.metrics["vision_mode"], "identical")
                x[-1, -1] = 255
                self.assertTrue(torch.equal(model.tensor(x), dense.tensor(x)))
                meta = model.cache.metrics
                self.assertTrue(meta["verified"])
                if mode == "dynamic" and meta["plans"]:
                    self.assertEqual(meta["vision_mode"], "partial")
                    self.assertEqual(meta["changed_rows"], 4)
                    self.assertEqual(meta["padding_rows"], meta["bucket_rows"] - 4)
                elif mode == "dynamic":
                    self.assertEqual(meta["vision_mode"], "refresh")
                    self.assertEqual(meta["decision"], "no_matching_shape")
                else:
                    self.assertEqual(meta["decision"], "static")
                x[:] = 128
                self.assertTrue(torch.equal(model.tensor(x), dense.tensor(x)))
                self.assertEqual(model.cache.metrics["vision_mode"], "refresh")
                self.assertTrue(model.cache.metrics["verified"])
                model.tensor(x[:96])
                self.assertEqual(model.cache.metrics["vision_mode"], "calibrate")

    def exact_prefix(self, mode, verify=True):
        """Make the local residual blocks identities for deterministic shape acceptance.

        The patch projection, full-vision suffix and real gather/scatter still run.
        Random weights can legitimately reject all buckets on some CPU kernels.
        """
        import torch

        model = self.model(mode, verify=verify)
        with torch.no_grad():
            for block in model.vision.blocks[: model.cache.boundary]:
                for proj in (block.attn.proj, block.mlp.down_proj):
                    proj.weight.zero_()
                    if proj.bias is not None:
                        proj.bias.zero_()
        return model

    def test_partial_update_with_approved_shape(self):
        import torch

        model = self.exact_prefix("dynamic")
        x = np.zeros((144, 144, 3), dtype=np.uint8)
        with torch.inference_mode():
            before = model.tensor(x)
            x[-1, -1] = 255
            after = model.tensor(x)
        meta = model.cache.metrics
        self.assertFalse(torch.equal(before, after))
        self.assertTrue(meta["verified"])
        self.assertEqual(meta["vision_mode"], "partial")
        self.assertEqual(meta["changed_rows"], 4)
        self.assertEqual(meta["padding_rows"], meta["bucket_rows"] - 4)

    def test_no_matching_shape_refreshes_without_pricing(self):
        model = self.model("predict")
        x = np.zeros((144, 144, 3), dtype=np.uint8)
        with (
            patch.object(model.cache, "_candidates", return_value=()),
            patch.object(model.cache, "_price", side_effect=AssertionError),
            patch.object(model.cache, "_changed", side_effect=AssertionError),
        ):
            model.infer(x)
            meta = model.infer(255 - x).metrics
        self.assertEqual(meta["vision_mode"], "refresh")
        self.assertEqual(meta["decision"], "no_matching_shape")
        self.assertTrue(meta["verified"])
        self.assertIsNone(meta["predicted_full_ms"])
        self.assertIsNone(meta["disabled_reason"])

    def test_reject_cost_before_scan(self):
        model = self.exact_prefix("predict", verify=False)
        x = np.zeros((144, 144, 3), dtype=np.uint8)
        meta = model.infer(x).metrics
        self.assertGreater(meta["predicted_full_ms"], 0)
        self.assertTrue(meta["plans"])
        self.assertTrue(all(p["ms"] > 0 for p in meta["plans"]))
        model.cache.full_ms = 0
        with (
            patch.object(model.cache, "_changed", side_effect=AssertionError),
            patch.object(model.cache, "dense", side_effect=AssertionError),
        ):
            result = model.infer(255 - x)
        self.assertEqual(result.metrics["decision"], "cost")
        self.assertEqual(result.metrics["vision_mode"], "refresh")
        self.assertIsNone(result.metrics["verified"])

    def test_failed_verification_is_sticky_until_reset(self):
        import torch

        from edgedive.windows import MiniVision

        dense = MiniVision()
        model = self.model("dynamic")
        x = np.zeros((144, 144, 3), dtype=np.uint8)
        model.infer(x)
        x[-1, -1] = 255
        with torch.inference_mode():
            expected = dense.tensor(x)
            with patch.object(model.cache, "_tail", return_value=expected + 1):
                self.assertTrue(torch.equal(model.tensor(x), expected))
            self.assertEqual(model.cache.metrics["vision_mode"], "fallback")
            self.assertEqual(model.cache.metrics["disabled_reason"], "embedding_mismatch")
            self.assertFalse(model.cache.metrics["verified"])
            self.assertIsNone(model.cache.local)
            self.assertTrue(torch.equal(model.tensor(255 - x), dense.tensor(255 - x)))
            self.assertEqual(model.cache.metrics["vision_mode"], "dense")
            model.tensor(x[:96])
            self.assertIsNone(model.cache.metrics["disabled_reason"])

    def test_invalid_and_incompatible_modes(self):
        import torch

        from edgedive.fast import FastVision
        from edgedive.windows import MiniVision

        model = MiniVision()
        self.assertRaises(ValueError, FastVision, model.vision, "unknown")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            self.model("fused").infer(np.zeros((96, 96, 3), dtype=np.uint8))
        model.vision.blocks[0].attn = torch.nn.Identity()
        self.assertRaises(ValueError, FastVision, model.vision, "layout")

    def test_cuda_rotation_and_replay(self):
        import torch

        if not torch.cuda.is_available() or not importlib.util.find_spec("triton"):
            self.skipTest("requires CUDA and Triton")
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

        from edgedive.fastops import Replay
        from edgedive.rotary import fused_rotation

        with torch.inference_mode():
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                    continue
                rows, heads, dim = 73, 3, 64
                src = torch.randn(rows, 3 * heads * dim, device="cuda", dtype=dtype)
                angles = torch.randn(rows, dim, device="cuda")
                pos = (angles.cos(), angles.sin())

                def rotate(x, pos=pos, heads=heads):
                    return torch.stack(fused_rotation(x, *pos, heads))

                replay = Replay(rotate, src)
                for x in (src, src + 1):
                    q, k, _ = x.view(rows, 3, heads, dim).unbind(1)
                    native = torch.stack(apply_rotary_pos_emb_vision(q, k, *pos))
                    self.assertTrue(torch.equal(rotate(x), native))
                    self.assertTrue(torch.equal(replay(x), native))
                self.assertRaises(ValueError, replay, src[:-1])
