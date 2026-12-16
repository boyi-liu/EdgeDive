import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from edgedive.agents import GUIActor, StarVLA
from edgedive.cli import main
from edgedive.vision import VisionAgent, resolve, variants


class BindingTests(unittest.TestCase):
    def test_options_and_native_default(self):
        self.assertEqual(resolve("cpu", False, None, False, window="legacy"), "native")
        for mode in ("legacy", "guarded"):
            self.assertEqual(resolve("cuda", True, None, False, window=mode), mode)
        for mode in ("graph", "auto", "combined", "fused"):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                GUIActor.load("unused", "cpu", "find", fast_vision=mode)
        with self.assertRaisesRegex(ValueError, "one vision mode"):
            GUIActor.load("unused", "cuda", "find", True, fast_vision="layout")
        with self.assertRaisesRegex(ValueError, "fast vision"):
            GUIActor.load("unused", "cuda", "find", verify_vision=True)

    def test_same_cli_for_gui(self):
        with (
            patch.object(GUIActor, "load", side_effect=RuntimeError("stop")) as load,
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            main(
                [
                    "bench",
                    "--model",
                    "unused",
                    "--backend",
                    "gui-actor",
                    "--device",
                    "cuda",
                    "--out",
                    "unused",
                    "--fast-vision",
                    "auto",
                    "--verify-vision",
                ]
            )
        self.assertEqual(load.call_args.kwargs, {"fast_vision": "auto", "verify_vision": True})

    def test_variant_teardown_on_error(self):
        class Model(VisionAgent):
            vision_tower = SimpleNamespace(forward=object())

        model = Model()
        original = model.vision_tower.forward
        with self.assertRaisesRegex(ValueError, "unique"), variants(model, ["native", "native"]):
            pass
        with self.assertRaisesRegex(RuntimeError, "abort"), variants(model, ["native"]) as activate:
            activate("native")
            model.vision_tower.forward = None
            raise RuntimeError("abort")
        self.assertIs(model.vision_tower.forward, original)
        self.assertIsNone(model.cache)


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "transformers")), "requires qwen extra"
)
class SharedVisionTests(unittest.TestCase):
    def test_switch_adapters_and_keep_state_independent(self):
        import torch

        from edgedive.windows import MiniVision

        model = MiniVision()
        tower = model.vision
        native = tower.forward
        image = np.zeros((96, 96, 3), dtype=np.uint8)
        actor = GUIActor(SimpleNamespace(visual=tower), None, None, "point")
        robot = StarVLA(
            SimpleNamespace(qwen_vl_interface=SimpleNamespace(model=actor.model)), "act"
        )
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with torch.inference_mode():
            expected = model.tensor(image)
            for agent in (actor, robot):
                self.assertIs(agent.vision_tower, tower)
                self.assertIs(agent.configure_vision("layout"), agent)
                with self.assertRaisesRegex(ValueError, "native"), variants(agent, ["layout"]):
                    pass
                self.assertTrue(torch.equal(expected, model.tensor(image)))
                self.assertEqual(agent.cache.metrics["vision_mode"], "calibrate")
                model.tensor(image)
                self.assertEqual(agent.cache.metrics["vision_mode"], "identical")
                agent.reset_vision()
                self.assertIsNone(agent.cache.signature)
                agent.configure_vision()
                self.assertEqual(tower.forward, native)
                with variants(agent, ["native", "layout", "dynamic"]) as activate:
                    for name, op in (
                        ("layout", "calibrate"),
                        ("dynamic", "calibrate"),
                        ("layout", "identical"),
                    ):
                        activate(name)
                        self.assertTrue(torch.equal(model.tensor(image), expected))
                        self.assertEqual(agent.cache.metrics["vision_mode"], op)
                    activate("native")
                    self.assertIsNone(agent.cache)
                self.assertEqual(tower.forward, native)

    def test_block_mask_has_independent_edge_and_padding_spans(self):
        import torch

        from edgedive.fastops import window_mask

        mask = window_mask([3, 2, 1], torch.device("cpu"))
        self.assertEqual(mask.dtype, torch.bool)
        expected = torch.block_diag(torch.ones(3, 3), torch.ones(2, 2), torch.ones(1, 1))
        self.assertTrue(torch.equal(mask[0], expected.bool()))

    def test_host_bounds_cleanup(self):
        import torch

        from edgedive.vision import HostBounds

        class Block(torch.nn.Module):
            def forward(self, x, cu_seqlens):
                self.received = cu_seqlens
                return x + 1

        class Tower(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([Block(), Block()])

            def forward(self, x):
                offsets = torch.tensor([0, 2, 4])
                for block in self.blocks:
                    x = block(x, cu_seqlens=offsets)
                return x

        tower = Tower()
        original = tower.forward
        with patch("edgedive.fastops.attention_kind", return_value="masked"):
            policy = HostBounds(tower).install()
        self.assertEqual(tower(1), 3)
        self.assertEqual(policy.metrics["boundary_tensors"], 1)
        with (
            patch.object(tower.blocks[1], "forward", side_effect=RuntimeError("abort")),
            self.assertRaisesRegex(RuntimeError, "abort"),
        ):
            tower(1)
        self.assertTrue(all(not b._forward_pre_hooks for b in tower.blocks))
        policy.uninstall()
        self.assertEqual(tower.forward, original)
