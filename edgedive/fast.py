"""Calibrated visual inference on a frozen, single-view Qwen2.5-VL encoder."""

import statistics
import time
from dataclasses import dataclass

import torch
from torch.nn.functional import pad

from .fastops import Replay, attention_kind, blocks, window_mask
from .precision import CalibratedWindowCache, groups
from .vision import FAST_MODES, FUSED_MODES
from .windows import nbytes


@dataclass(frozen=True)
class Plan:
    rows: int
    expand_down: bool
    cost_ms: float | None = None


def choose(plans, changed_rows, full_ms):
    """Keep all changed windows or refresh. Reject small predicted savings."""
    fitting = [plan for plan in plans if plan.rows >= changed_rows]
    if not fitting:
        return None, "capacity"
    if full_ms is None:
        return min(fitting, key=lambda p: p.rows), "smallest"
    best = min(fitting, key=lambda p: p.cost_ms)
    if best.cost_ms >= 0.95 * full_ms:
        return None, "cost"
    return best, "profit"


def targets(widths):
    """Bound the number of calibration trials, even for large grids."""
    step, total = max(widths), sum(widths)
    values = [step, step * 2, step * 4, step * 5, step * 8, step * 12]
    return [n for n in values if n < total]


def _time(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter_ns()
    fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter_ns() - start) / 1e6


class FastVision(CalibratedWindowCache):
    """One frozen encoder and one serial stream. Every new grid is checked natively."""

    def __init__(self, vision, mode, *, verify=False):
        if mode not in FAST_MODES:
            raise ValueError("unknown vision optimization")
        self.attention_kind = attention_kind(vision)
        self.mode = mode
        self.dynamic = mode in ("dynamic", "predict", "combined", "auto")
        self.predict = mode in ("predict", "combined", "auto")
        self.fused = mode in FUSED_MODES
        self.graphs = mode in ("graph", "auto")
        super().__init__(vision, verify=verify)

    def reset(self):
        super().reset()
        self.plans = []
        self.full_ms = None
        self.masks = None
        self.prefix_graph = self.suffix_graph = None

    def _prefix(self, x):
        z = self.vision.patch_embed(x).index_select(0, self.order)
        return blocks(
            self.vision,
            z,
            0,
            self.boundary,
            tuple(self.widths),
            self.pos,
            self.fused,
            masks=self.masks,
        )

    def _tail(self, z):
        v = self.vision
        state = blocks(
            v,
            z,
            self.boundary,
            len(v.blocks),
            tuple(self.widths),
            self.pos,
            self.fused,
            masks=self.masks,
        )
        return v.merger(state).index_select(0, self.inverse)

    def _group(self, patches, windows, plan):
        spans = [self.widths[i] for i in windows]
        ids = torch.cat(
            [
                torch.arange(self.offsets[i], self.offsets[i + 1], device=patches.device)
                for i in windows
            ]
        )
        z = patches.index_select(0, self.order.index_select(0, ids))
        pos = tuple(p.index_select(0, ids) for p in self.pos)
        extra = plan.rows - len(ids)
        if extra:
            spans.append(extra)
            z = pad(z, (0, 0, 0, extra))
            pos = tuple(pad(p, (0, 0, 0, extra)) for p in pos)
        updated = blocks(
            self.vision,
            z,
            0,
            self.boundary,
            tuple(spans),
            pos,
            self.fused,
            len(patches) if plan.expand_down else None,
            masks=(window_mask(spans, patches.device), None) if self.masks else None,
        )
        return ids, updated[: len(ids)]

    def _update(self, x, windows, plan):
        ids, updated = self._group(self.vision.patch_embed(x), windows, plan)
        local = self.local.clone()
        local[ids] = updated
        return local

    def _candidates(self, x, local):
        patches = self.vision.patch_embed(x)
        for size in targets(self.widths):
            for expand in (False, True):
                plan = Plan(size, expand)
                for group in groups(self.widths, size):
                    ids, update = self._group(patches, group, plan)
                    if not torch.equal(update, local.index_select(0, ids)):
                        break
                else:
                    yield plan
                    break

    def _price(self, x):
        # Include the change scan, gather, padding, clone and scatter. The full
        # path and every candidate share the same post-global work.
        full = self.prefix_graph or self._prefix
        self.raw = x.clone()

        def measure(plan):
            sample = next(groups(self.widths, plan.rows))

            def partial():
                self._changed(x)
                self._update(x, sample, plan)

            return partial

        work = [lambda: full(x)] + [measure(p) for p in self.plans]
        samples = [[] for _ in work]
        for rep in range(3):
            for j in range(len(work)):
                i = (j + rep) % len(work)
                samples[i].append(_time(work[i], x.device))
        self.full_ms = statistics.median(samples[0])
        self.plans = [
            Plan(p.rows, p.expand_down, statistics.median(s))
            for p, s in zip(self.plans, samples[1:], strict=True)
        ]

    def _prepare(self, x, grid):
        self.reset()
        if self.fused and x.device.type != "cuda":
            raise ValueError("fused vision requires CUDA and Triton")
        self._layout(grid, x.device)
        native, self.local = self._native(x, grid)
        if self.attention_kind == "masked":
            local_mask = window_mask(self.widths, x.device)
            self.masks = (local_mask, torch.ones_like(local_mask))
        if self.graphs:
            self.prefix_graph = Replay(self._prefix, x)
            self.suffix_graph = Replay(self._tail, self.local)
        candidate = (self.prefix_graph or self._prefix)(x)
        output = (self.suffix_graph or self._tail)(candidate)
        if not torch.equal(candidate, self.local) or not torch.equal(output, native):
            self.disabled_reason = "layout_mismatch"
        elif self.dynamic:
            self.plans = list(self._candidates(x, self.local))
            if self.plans and self.predict:
                self._price(x)
        return native

    def _encode(self, x, grid_thw, signature, same, compared):
        plan = verified = None
        active, changed = 0, None
        if not same:
            output = self._prepare(x, grid_thw)
            mode, decision = "calibrate", "new_layout"
        elif self.disabled_reason:
            output = self.dense(x, grid_thw=grid_thw)
            mode, decision = "dense", "disabled"
        else:
            decision = "static"
            if self.dynamic:
                if not self.plans:
                    decision = "no_matching_shape"
                elif self.predict and choose(self.plans, 1, self.full_ms)[0] is None:
                    decision = "cost"
                else:
                    windows = [i for i, flag in enumerate(self._changed(x)) if flag]
                    changed = sum(self.widths[i] for i in windows)
                    plan, decision = choose(self.plans, changed, self.full_ms)
            if plan:
                local = self._update(x, windows, plan)
                mode, active = "partial", len(windows)
            else:
                local = (self.prefix_graph or self._prefix)(x)
                mode = "refresh"
            output = (self.suffix_graph or self._tail)(local)
            if self.verify:
                native = self.dense(x, grid_thw=grid_thw)
                verified = torch.equal(native, output)
                if not verified:
                    output, mode = native, "fallback"
                    self.disabled_reason = "embedding_mismatch"
            self.local = local
        if self.disabled_reason:
            self.local = self.prefix_graph = self.suffix_graph = None
            self.masks = None
        self.bucket = plan.rows if plan else None
        self.full_down_projection = bool(plan and plan.expand_down)
        self.raw, self.output, self.signature = x.clone(), output.clone(), signature
        self.metrics = self._stats(
            mode, active if mode == "partial" else len(self.widths), compared
        )
        self.metrics.update(
            verified=verified,
            decision=decision,
            changed_rows=changed,
            padding_rows=plan.rows - changed if plan else 0,
        )
        return output

    def _stats(self, mode, active, compared):
        stats = super()._stats(mode, active, compared)
        mask_bytes = sum(nbytes(m) for m in self.masks) if self.masks else 0
        stats["snapshot_bytes"] += mask_bytes
        stats.update(
            attention_kind=self.attention_kind,
            mask_bytes=mask_bytes,
            cache_policy=self.mode,
            verify_requested=self.verify,
            predicted_full_ms=self.full_ms,
            plans=[
                {"rows": p.rows, "expand_down": p.expand_down, "ms": p.cost_ms} for p in self.plans
            ],
        )
        return stats
