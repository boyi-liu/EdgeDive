"""Calibrate a fixed token count for local attention and guard the visual boundary."""

from contextlib import ExitStack

import torch
from torch.nn.functional import pad

from .windows import WindowCache, nbytes


def groups(widths, limit):
    """Pack whole windows in order. Padding always has a separate attention span."""
    first = size = 0
    for i, width in enumerate(widths):
        if width > limit:
            raise ValueError("a window exceeds the row limit")
        if size + width > limit:
            yield list(range(first, i))
            first, size = i, 0
        size += width
    if size:
        yield list(range(first, len(widths)))


class CalibratedWindowCache(WindowCache):
    """Serial, frozen StarVLA encoder. A new layout triggers a native calibration.

    Calibration checks the whole local prefix on the first input. A match on
    one input cannot prove equality for later inputs. Verification compares
    each partial result with native vision before the policy can consume it.
    """

    def __init__(self, vision, *, verify=True):
        self.verify = verify
        super().__init__(vision)

    def reset(self):
        super().reset()
        self.bucket = None
        self.full_down_projection = False
        self.disabled_reason = None

    def _native(self, x, grid):
        # This is the actual input to the first global block, in window order.
        captured = []

        def capture(module, args):
            captured.append(args[0].clone())

        handle = self.vision.blocks[self.boundary].register_forward_pre_hook(capture)
        try:
            result = self.dense(x, grid_thw=grid)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError("expected one global attention boundary")
        return result, captured[0]

    def _run_group(self, patches, windows, limit):
        rows = torch.cat(
            [
                torch.arange(self.offsets[i], self.offsets[i + 1], device=patches.device)
                for i in windows
            ]
        )
        extra = limit - rows.numel()
        widths = [self.widths[i] for i in windows]
        if extra:
            widths.append(extra)
        ends = torch.tensor([0, *widths], dtype=torch.int32, device=patches.device).cumsum(
            0, dtype=torch.int32
        )
        hidden = patches.index_select(0, self.order.index_select(0, rows))
        positions = tuple(p.index_select(0, rows) for p in self.pos)
        if extra:
            hidden = pad(hidden, (0, 0, 0, extra))
            positions = tuple(pad(p, (0, 0, 0, extra)) for p in positions)

        def expand(module, inputs):
            return (pad(inputs[0], (0, 0, 0, len(patches) - limit)),)

        def trim(module, inputs, output):
            return output[:limit]

        for i in range(self.boundary):
            block = self.vision.blocks[i]
            # Some BF16 GEMM kernels differ only at the MLP output projection.
            # Preserve its row count without expanding attention, gate or up.
            with ExitStack() as hooks:
                if self.full_down_projection:
                    hooks.enter_context(block.mlp.down_proj.register_forward_pre_hook(expand))
                    hooks.enter_context(block.mlp.down_proj.register_forward_hook(trim))
                hidden = block(hidden, cu_seqlens=ends, position_embeddings=positions)
        return rows, hidden[: rows.numel()]

    def _calibrate(self, x, native_local):
        patches = self.vision.patch_embed(x)
        for preserve_down in (False, True):
            self.full_down_projection = preserve_down
            limit = max(self.widths)
            while limit < len(patches):
                for window_ids in groups(self.widths, limit):
                    rows, result = self._run_group(patches, window_ids, limit)
                    if not torch.equal(result, native_local.index_select(0, rows)):
                        break
                else:
                    return limit
                limit *= 2
        self.full_down_projection = False
        return None

    def _encode(self, x, grid_thw, signature, same, compared):
        verified = None
        changed_rows = padding = 0
        if not same:
            self.reset()
            self._layout(grid_thw, x.device)
            output, local = self._native(x, grid_thw)
            self.bucket = self._calibrate(x, local)
            if self.bucket is None:
                self.disabled_reason = "no_matching_shape"
            mode = "calibrate"
            active = len(self.widths)
        elif self.disabled_reason:
            output = self.dense(x, grid_thw=grid_thw)
            local, mode, active = None, "dense", len(self.widths)
        else:
            windows = [i for i, on in enumerate(self._changed(x)) if on]
            changed_rows = sum(self.widths[i] for i in windows)
            if changed_rows > self.bucket:
                output, local = self._native(x, grid_thw)
                mode, active = "refresh", len(self.widths)
            else:
                patches = self.vision.patch_embed(x)
                rows, updated = self._run_group(patches, windows, self.bucket)
                padding = self.bucket - changed_rows
                local = self.local.clone()
                local[rows] = updated
                output = self._suffix(local)
                mode, active = "partial", len(windows)
                if self.verify:
                    reference = self.dense(x, grid_thw=grid_thw)
                    verified = torch.equal(output, reference)
                    if not verified:
                        self.disabled_reason = "embedding_mismatch"
                        output, mode, active = reference, "fallback", len(self.widths)

        self.local = None if self.disabled_reason else local
        self.raw, self.output = x.clone(), output.clone()
        self.signature = signature
        self.metrics = self._stats(mode, active, compared)
        self.metrics.update(verified=verified, changed_rows=changed_rows, padding_rows=padding)
        return output

    def _stats(self, mode, active, compared):
        return {
            "vision_mode": mode,
            "cache_policy": "guarded" if self.verify else "calibrated",
            "windows": len(self.widths),
            "updated_windows": active,
            "bucket_rows": self.bucket,
            "full_down_projection": self.full_down_projection,
            "total_rows": self.offsets[-1],
            "local_layers": self.boundary,
            "compared_bytes": compared,
            "snapshot_bytes": sum(
                nbytes(t)
                for t in (
                    self.raw,
                    self.output,
                    self.local,
                    self.order,
                    self.inverse,
                    self.bounds,
                    self.full,
                    *self.pos,
                )
                if t is not None
            ),
            "disabled_reason": self.disabled_reason,
        }
