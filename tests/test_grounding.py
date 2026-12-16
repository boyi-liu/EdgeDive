import importlib.util
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from edgedive.agents import point_result
from edgedive.grounding import click, observations, replay, screens, summarize
from edgedive.vision import VisionAgent


class Fixture(VisionAgent):
    def __init__(self):
        self.tower = SimpleNamespace(forward=object())
        self.prompts = []

    @property
    def vision_tower(self):
        return self.tower

    def infer(self, rgb):
        self.prompts.append(self.prompt)
        x = 0.5 if self.prompt == "middle" else 0.75
        return self.with_metrics(point_result([[x, 0.25]], rgb.shape))


def fixture_rows():
    agent = Fixture()
    rgb = np.zeros((80, 100, 3), dtype=np.uint8)
    frames = [
        (i, {"instruction": task, "bbox": [45, 15, 10, 10], "data_type": "text"}, "screen", rgb)
        for i, task in enumerate(("middle", "right"))
    ]
    policy = SimpleNamespace(
        metrics={"vision_mode": "refresh"}, forward=object(), reset=lambda: None
    )

    def make(tower, mode, verify):
        return None if mode == "native" else policy

    with patch("edgedive.vision.make_policy", side_effect=make):
        rows = list(replay(agent, frames, ["native", "layout"], 0, False))
    return rows, agent


class GroundingTests(unittest.TestCase):
    def test_half_open_box_and_abstain(self):
        shape = (100, 200, 3)
        bbox = [50, 10, 50, 40]
        for xy, hit in (([0.25, 0.1], 1), ([0.5, 0.1], 0), ([0.25, 0.5], 0), ([1, 1], 0)):
            self.assertEqual(click(point_result([xy], shape).output, bbox, shape)["hit"], hit)
        self.assertEqual(click({"kind": "abstain"}, bbox, shape)["hit"], 0)
        self.assertRaises(ValueError, click, {"kind": "abstain"}, [190, 0, 20, 10], shape)
        self.assertRaises(
            ValueError, click, {"kind": "point", "xy": [0.25, 0.1], "pixel": [3, 4]}, bbox, shape
        )

    def test_stream_keeps_target_and_does_not_mutate_input(self):
        rgb = np.full((80, 120, 3), 72, dtype=np.uint8)
        items = list(observations(rgb, [0, 0, 30, 30], "stream"))
        self.assertEqual([e for e, _ in items], ["screen", "marker", "marker", "repeat"])
        for _, x in items:
            np.testing.assert_array_equal(x[:30, :30], rgb[:30, :30])
        self.assertFalse(np.array_equal(items[1][1], items[2][1]))
        np.testing.assert_array_equal(items[2][1], items[3][1])
        self.assertTrue((rgb == 72).all())

    def test_distinguish_parity_hits_abstain_and_shift(self):
        rows, agent = fixture_rows()
        self.assertEqual(agent.prompts, ["middle", "middle", "right", "right"])
        self.assertIsNone(agent.cache)
        self.assertEqual(rows[0]["rgb_sha256"], rows[-1]["rgb_sha256"])
        a, b = summarize(rows)
        self.assertEqual((a["hits"], b["hits"], b["exact"], b["same_pixel"]), (1, 1, 2, 2))
        rows[1].update(u=0.501)
        b = summarize(rows)[1]
        self.assertEqual((b["exact"], b["same_pixel"]), (1, 2))
        rows[1].update(x=53, u=0.53)
        b = summarize(rows)[1]
        self.assertEqual((b["hits"], b["same_pixel"], b["max_pixel_shift"]), (1, 1, 3.0))
        rows[1].update(x=None, y=None, u=None, v=None, hit=0)
        b = summarize(rows)[1]
        self.assertEqual((b["abstain"], b["paired_points"], b["hits"]), (1, 1, 0))

    def test_reject_tampered_reports(self):
        rows, _ = fixture_rows()
        for change in (
            {"hit": 0},
            {"ms": -1},
            {"position": 4},
            {"rgb_sha256": "wrong"},
            {"sample": 45},
            {"x": 97},
        ):
            self.assertRaises(ValueError, summarize, [rows[0], {**rows[1], **change}, *rows[2:]])
        self.assertRaises(ValueError, summarize, rows + [rows[0]])
        self.assertRaises(ValueError, summarize, rows[:2])
        self.assertRaises(ValueError, summarize, rows[:3])

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "needs Pillow")
    def test_native_resolution_filter_and_limit(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            labels = []
            with zipfile.ZipFile(root / "screenspotv2_image.zip", "w") as archive:
                for i, width in enumerate((80, 100, 100, 100)):
                    buf = io.BytesIO()
                    Image.new("RGB", (width, 64)).save(buf, "PNG")
                    name = f"img{i}.png"
                    archive.writestr("screenspotv2_image/" + name, buf.getvalue())
                    labels.append({"img_filename": name, "bbox": [30, 30, 10, 10]})
            (root / "screenspot_desktop_v2.json").write_text(json.dumps(labels))
            selected = list(screens(root, "desktop", [100, 64], 2, "screens"))
            self.assertEqual([i for i, _, _, _ in selected], [1, 2])
            self.assertEqual(selected[0][-1].shape, (64, 100, 3))
            with self.assertRaisesRegex(ValueError, "matching"):
                list(screens(root, "desktop", [100, 64], 5, "screens"))
