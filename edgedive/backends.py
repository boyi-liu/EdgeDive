"""Backends return host-visible outputs, including device synchronization."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class Result:
    output: object
    metrics: dict = field(default_factory=dict)


class Backend(Protocol):
    name: str

    def infer(self, rgb: np.ndarray) -> Result: ...


class Reference:
    name = "numpy-rgb-mean"

    def infer(self, rgb):
        return Result(rgb.mean(axis=(0, 1)).tolist())


class Qwen:
    """A stateless single-image VLM baseline with local weights and greedy decoding."""

    name = "qwen2.5-vl"

    def __init__(self, model, device, prompt, tokens, cache=False):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.device = torch.device(device)
        self.tokens = tokens
        self.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
        self.model = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model,
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.float32 if device == "cpu" else torch.float16,
                attn_implementation="sdpa",
            )
            .to(self.device)
            .eval()
        )
        self.cache = None
        if cache:
            from .windows import WindowCache

            self.cache = WindowCache(
                self.model.visual, identical_only=cache == "identical"
            ).install()
        self.text = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def infer(self, rgb):
        from PIL import Image

        with self.torch.inference_mode():
            batch = self.processor(
                text=[self.text], images=[Image.fromarray(rgb)], return_tensors="pt"
            )
            inputs = batch.to(self.device)
            length = inputs["input_ids"].shape[1]
            ids = self.model.generate(**inputs, max_new_tokens=self.tokens, do_sample=False)
            out = ids[0, length:].cpu()
            return Result(
                self.processor.decode(out, skip_special_tokens=True),
                {
                    "input_tokens": length,
                    "generated_tokens": out.numel(),
                    **(self.cache.metrics if self.cache else {}),
                },
            )
