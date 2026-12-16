"""Single-snapshot reuse for Qwen2.5-VL windowed vision encoders.

A changed pixel can affect its entire local attention window. Past the first
global block it can affect every output. Only bypass the whole visual tower
when the full preprocessed input matches. Use one instance per serial stream.
"""

import torch


def nbytes(t):
    return t.numel() * t.element_size()


class WindowCache:
    def __init__(self, vision, *, identical_only=False):
        self.vision = vision
        self.dense = vision.forward
        self.boundary = min(vision.fullatt_block_indexes)
        self.identical_only = identical_only
        self.enabled = True
        self.reset()

    def reset(self):
        self.signature = None
        self.raw = self.local = self.output = None
        self.order = self.inverse = self.bounds = self.full = self.pos = None
        self.metrics = {}

    def install(self):
        self.vision.forward = self.forward
        return self

    def uninstall(self):
        self.vision.forward = self.dense
        self.reset()

    def forward(self, hidden_states, grid_thw, **kwargs):
        x = hidden_states
        v = self.vision
        if (
            v.training
            or torch.is_grad_enabled()
            or grid_thw.shape[0] != 1
            or int(grid_thw[0, 0]) != 1
            or kwargs
            or not self.enabled
        ):
            self.reset()
            return self.dense(x, grid_thw=grid_thw, **kwargs)
        # A different autocast context can change the output for identical patches.
        autocast = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else None
        )
        signature = (tuple(grid_thw.flatten().tolist()), x.dtype, x.device, autocast)
        same = self.signature == signature
        compared = nbytes(x) if same else 0
        if same and torch.equal(x, self.raw):
            self.metrics = self._stats("identical", 0, compared)
            return self.output.clone()

        if self.identical_only:
            # Keep the model's original execution path and matrix shapes for
            # every changed frame, including the first. No local state needed.
            output = self.dense(x, grid_thw=grid_thw)
            self.raw, self.output = x.clone(), output.clone()
            self.signature = signature
            self.metrics = self._stats("dense", 0, compared)
            return output

        return self._encode(x, grid_thw, signature, same, compared)

    def _changed(self, x):
        delta = (x != self.raw).any(dim=1).index_select(0, self.order)
        return torch.stack([w.any() for w in delta.split(self.widths)]).tolist()

    def _suffix(self, local):
        v = self.vision
        state = local
        for i in range(self.boundary, len(v.blocks)):
            span = self.full if i in v.fullatt_block_indexes else self.bounds
            state = v.blocks[i](state, cu_seqlens=span, position_embeddings=self.pos)
        return v.merger(state).index_select(0, self.inverse)

    def _encode(self, x, grid_thw, signature, same, compared):
        v = self.vision
        if not same:
            self.reset()
            self._layout(grid_thw, x.device)

        # Patch projection is position-independent. Group by the transformer's
        # actual window permutation, including incomplete right/bottom windows.
        idx = self.order
        changed = self._changed(x) if same else [True] * len(self.widths)
        active = sum(changed)
        if active == len(changed):
            take = idx
            scatter = None
            bounds = self.bounds
            pos = self.pos
        else:
            windows = [i for i, on in enumerate(changed) if on]
            scatter = torch.cat(
                [
                    torch.arange(self.offsets[i], self.offsets[i + 1], device=x.device)
                    for i in windows
                ]
            )
            take = idx.index_select(0, scatter)
            lengths = [self.widths[i] for i in windows]
            bounds = torch.tensor([0] + lengths, device=x.device, dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )
            pos = tuple(p.index_select(0, scatter) for p in self.pos)
        # Preserve the full patch-convolution shape. On CUDA, shrinking its batch
        # can change the cuDNN TF32 algorithm and cause patch-level drift.
        current = v.patch_embed(x).index_select(0, take)
        for i in range(self.boundary):
            current = v.blocks[i](current, cu_seqlens=bounds, position_embeddings=pos)
        local = current
        if scatter is not None:
            # Advanced indexing also works on Metal without a CPU fallback.
            local = self.local.clone()
            local[scatter] = current
        output = self._suffix(local)

        # Publish a consistent snapshot only after all downstream work succeeds.
        self.raw, self.local, self.output = x.clone(), local, output.clone()
        self.signature = signature
        self.metrics = self._stats("partial" if scatter is not None else "full", active, compared)
        return output

    def _layout(self, grid, device):
        v = self.vision
        order, ends = v.get_window_index(grid)
        group = v.spatial_merge_unit
        self.order = (
            order.to(device)[:, None] * group + torch.arange(group, device=device)
        ).flatten()
        self.inverse = order.argsort().to(device)
        self.offsets = sorted({int(i) for i in ends})
        self.widths = [b - a for a, b in zip(self.offsets, self.offsets[1:])]
        self.bounds = torch.tensor(self.offsets, dtype=torch.int32, device=device)
        self.full = self.bounds[[0, -1]]
        angles = v.rot_pos_emb(grid).index_select(0, self.order).repeat(1, 2)
        self.pos = (angles.cos(), angles.sin())

    def _stats(self, mode, active, compared):
        if self.identical_only:
            return {
                "vision_mode": mode,
                "snapshot_bytes": nbytes(self.raw) + nbytes(self.output),
                "compared_bytes": compared,
            }
        tensors = (
            self.raw,
            self.local,
            self.output,
            self.order,
            self.inverse,
            self.bounds,
            self.full,
            *self.pos,
        )
        return {
            "vision_mode": mode,
            "windows": len(self.widths),
            "updated_windows": active,
            "snapshot_bytes": sum(map(nbytes, tensors)),
            "compared_bytes": compared,
            "local_layers": self.boundary,
        }


class MiniVision:
    """Offline architecture fixture. No trained weights or semantic predictions."""

    name = "qwen2.5-vision-random"

    def __init__(self, device="cpu", cache=False, seed=7):
        from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            Qwen2_5_VisionTransformerPretrainedModel,
        )

        cfg = Qwen2_5_VLVisionConfig(
            depth=4,
            hidden_size=96,
            num_heads=4,
            intermediate_size=256,
            patch_size=8,
            temporal_patch_size=1,
            window_size=64,
            spatial_merge_size=2,
            fullatt_block_indexes=[2],
            out_hidden_size=128,
        )
        cfg._attn_implementation = "sdpa"
        self.device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.vision = Qwen2_5_VisionTransformerPretrainedModel(cfg).eval().to(self.device)
        self.cache = (
            WindowCache(self.vision, identical_only=cache == "identical").install()
            if cache
            else None
        )

    def tensor(self, rgb):
        h, w, _ = rgb.shape
        if h % 16 or w % 16:
            raise ValueError("mini requires both image dimensions divisible by 16")
        x = torch.tensor(rgb, device=self.device).float() / 255
        x = x.reshape(h // 16, 2, 8, w // 16, 2, 8, 3).permute(0, 3, 1, 4, 6, 2, 5).reshape(-1, 192)
        grid = torch.tensor([[1, h // 8, w // 8]], device=self.device)
        return self.vision(x, grid_thw=grid)

    @torch.inference_mode()
    def infer(self, rgb):
        from .backends import Result

        vector = self.tensor(rgb).mean(dim=0)[:4].cpu().tolist()
        return Result(vector, self.cache.metrics.copy() if self.cache else {"vision_mode": "dense"})
