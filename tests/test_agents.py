import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

from edgedive.agents import GUIActor, Marker, StarVLA, chunk_result, point_result
from edgedive.replay import replay
from edgedive.schedule import Policy
from edgedive.sources import synthetic


class AgentTests(unittest.TestCase):
    def test_coordinates(self):
        self.assertEqual(point_result([[1.0, 0.0]], (20, 30, 3)).output["pixel"], [29, 0])
        self.assertEqual(point_result([], (20, 30)).output, {"kind": "abstain"})
        self.assertRaises(ValueError, point_result, [[np.nan, 0]], (20, 30))

    def test_two_paths(self):
        for robot, kind in ((False, "point"), (True, "normalized_chunk")):
            rows = list(replay(synthetic(4, size=64), Marker(robot), policy=Policy("stride")))
            self.assertEqual(rows[0]["output"]["kind"], kind)
            self.assertIsNone(rows[1]["output"])
        self.assertEqual(Marker().infer(next(synthetic(1, size=64)).rgb).output["pixel"], [12, 36])
        self.assertEqual(
            Marker().infer(np.zeros((32, 32, 3), dtype=np.uint8)).output["kind"], "abstain"
        )

    def test_invalid_chunks(self):
        for seq in [[], np.zeros((2, 5, 6)), np.zeros((1, 0, 7)), [[[np.inf]]]]:
            self.assertRaises(ValueError, chunk_result, {"normalized_actions": seq})

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "optional Pillow")
    def test_sdk_boundaries(self):
        rgb = next(synthetic(1, size=96)).rgb

        def point(messages, model, tokenizer, processor, use_placeholder, topk):
            self.assertEqual(messages[1]["content"][1]["text"], "find")
            self.assertEqual(messages[1]["content"][0]["image"].size, (96, 96))
            self.assertEqual(topk, 1)
            self.assertTrue(use_placeholder)
            return {"topk_points": [[0.25, 0.5]]}

        actor = GUIActor(None, SimpleNamespace(tokenizer=None), point, "find")
        self.assertEqual(actor.infer(rgb).output["pixel"], [24, 48])

        def predict(examples):
            self.assertEqual(examples[0]["lang"], "lift")
            self.assertEqual(len(examples[0]["image"]), 2)
            self.assertEqual(examples[0]["state"], [1])
            return {"normalized_actions": np.zeros((1, 6, 7))}

        robot = StarVLA(SimpleNamespace(predict_action=predict), "lift")
        self.assertEqual(robot.predict([rgb, rgb], [1]).metrics, {"horizon": 6, "action_dim": 7})
