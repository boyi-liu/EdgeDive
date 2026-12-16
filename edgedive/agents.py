"""Adapters for single-screen grounding and visual robot policies. No actuation."""

import numpy as np

from .backends import Result


def point_result(points, shape):
    """Convert normalized model coordinates to bounded image pixel indices."""
    if points is None or len(points) == 0:
        return Result({"kind": "abstain"})
    xy = np.asarray(points[0], dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all() or (xy < 0).any() or (xy > 1).any():
        raise ValueError("expected a normalized (x, y) pair")
    h, w = shape[:2]
    return Result(
        {
            "kind": "point",
            "xy": xy.tolist(),
            "pixel": [min(int(xy[0] * w), w - 1), min(int(xy[1] * h), h - 1)],
        }
    )


def chunk_result(prediction):
    seq = prediction["normalized_actions"]
    if hasattr(seq, "detach"):
        seq = seq.detach().float().cpu().numpy()
    seq = np.asarray(seq, dtype=float)
    if seq.ndim != 3 or seq.shape[0] != 1 or not seq.size or not np.isfinite(seq).all():
        raise ValueError("expected one finite nonempty [1, time, action_dim] prediction")
    return Result(
        {"kind": "normalized_chunk", "actions": seq[0].tolist()},
        {"horizon": seq.shape[1], "action_dim": seq.shape[2]},
    )


class GUIActor:
    """Use an installed GUI-Actor checkout and its own Transformers environment."""

    name = "gui-actor-qwen2.5"

    def __init__(self, model, processor, inference, prompt):
        self.model = model
        self.processor = processor
        self.inference = inference
        self.prompt = prompt

    @classmethod
    def load(cls, checkpoint, device, prompt):
        import torch
        from gui_actor.inference import inference
        from gui_actor.modeling_qwen25vl import Qwen2_5_VLForConditionalGenerationWithPointer
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        model = Qwen2_5_VLForConditionalGenerationWithPointer.from_pretrained(
            checkpoint,
            torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="sdpa",
        )
        return cls(model.eval().to(device), processor, torch.inference_mode()(inference), prompt)

    def infer(self, rgb):
        from PIL import Image

        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "Locate the requested GUI element on the screen. Indicate the click position using the visual pointer tokens.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": Image.fromarray(rgb)},
                    {"type": "text", "text": self.prompt},
                ],
            },
        ]
        result = self.inference(
            messages,
            self.model,
            self.processor.tokenizer,
            self.processor,
            use_placeholder=True,
            topk=1,
        )
        return point_result(result["topk_points"], rgb.shape)


class StarVLA:
    """The upstream policy owns preprocessing, checkpoint loading and normalization."""

    name = "starvla"

    def __init__(self, model, prompt):
        self.model = model
        self.prompt = prompt

    @classmethod
    def load(cls, checkpoint, device, prompt):
        from starVLA.model.framework.base_framework import baseframework

        model = baseframework.from_pretrained(checkpoint).to(device).eval()
        return cls(model, prompt)

    def predict(self, views, state=None):
        from PIL import Image

        sample = {"lang": self.prompt, "image": [Image.fromarray(im) for im in views]}
        if state is not None:
            sample["state"] = state
        return chunk_result(self.model.predict_action(examples=[sample]))

    def infer(self, rgb):
        return self.predict([rgb])


class Marker:
    """Deterministic red-square detector to exercise the two output contracts."""

    def __init__(self, robot=False):
        self.robot = robot
        self.name = "fixture-centroid-" + ("robot" if robot else "gui")

    def infer(self, rgb):
        y, x = np.where((rgb[:, :, 0] > 210) & (rgb[:, :, 1] < 70) & (rgb[:, :, 2] < 70))
        if x.size == 0:
            return Result({"kind": "abstain"})
        xy = (np.array([x.mean(), y.mean()]) + 0.5) / [rgb.shape[1], rgb.shape[0]]
        if not self.robot:
            return point_result([xy], rgb.shape)
        # Image-plane displacement only, never a robot command.
        return chunk_result({"normalized_actions": (xy * 2 - 1).reshape(1, 1, 2)})
