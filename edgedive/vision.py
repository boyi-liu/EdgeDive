"""Shared single-stream vision policies for RGB agents. Imports are CPU-only."""

from contextlib import ExitStack, contextmanager

FAST_MODES = ("layout", "dynamic", "predict", "fused", "combined", "graph", "auto")
FUSED_MODES = ("fused", "combined", "graph", "auto")


def resolve(device, cache, fast_vision, verify_vision, *, window):
    """Keep the historical meaning of --window-cache for each adapter."""
    if fast_vision is not None:
        if fast_vision not in FAST_MODES or cache:
            raise ValueError("choose one vision mode")
        if fast_vision in FUSED_MODES and not str(device).startswith("cuda"):
            raise ValueError("fused vision requires CUDA and Triton")
        return fast_vision
    if verify_vision:
        raise ValueError("verification requires a fast vision mode")
    if not cache:
        return "native"
    if cache is True:
        return window
    if cache in ("identical", "calibrated"):
        return cache
    raise ValueError("unknown vision cache")


def make_policy(tower, mode, *, verify=False):
    """Bind the unmodified encoder. Installation is a separate step."""
    if verify and mode not in FAST_MODES:
        raise ValueError("verification requires a fast vision mode")
    if mode == "native":
        return None
    if not hasattr(tower, "get_window_index"):
        raise ValueError("vision reuse requires the Qwen2.5-VL vision encoder")
    if mode in FAST_MODES:
        from .fast import FastVision

        return FastVision(tower, mode, verify=verify)
    if mode in ("identical", "legacy"):
        from .windows import WindowCache

        return WindowCache(tower, identical_only=mode == "identical")
    if mode in ("guarded", "calibrated"):
        from .precision import CalibratedWindowCache

        return CalibratedWindowCache(tower, verify=mode == "guarded")
    if mode == "host":
        return HostBounds(tower)
    raise ValueError(f"unknown vision mode {mode}")


class HostBounds:
    """Diagnostic baseline for the 4.51 masked implementation. No cross-frame state."""

    def __init__(self, tower):
        from .fastops import attention_kind

        if attention_kind(tower) != "masked":
            raise ValueError("host bounds needs masked Qwen2.5-VL SDPA")
        self.vision, self.dense = tower, tower.forward
        self.reset()

    def reset(self):
        self.metrics = {}

    def install(self):
        self.vision.forward = self.forward
        return self

    def uninstall(self):
        self.vision.forward = self.dense
        self.reset()

    def forward(self, *args, **kwargs):
        # The upstream tower shares two boundary tensors across all blocks.
        # Transfer each once per observation. Leave native mask construction intact.
        bounds = {}

        def move(module, inputs, options):
            offsets = options["cu_seqlens"]
            if offsets not in bounds:
                bounds[offsets] = offsets.cpu()
            options["cu_seqlens"] = bounds[offsets]
            return inputs, options

        with ExitStack() as hooks:
            for block in self.vision.blocks:
                hooks.enter_context(block.register_forward_pre_hook(move, with_kwargs=True))
            result = self.dense(*args, **kwargs)
        if not bounds:
            raise ValueError("missing SDPA boundaries")
        self.metrics = {"vision_mode": "host", "boundary_tensors": len(bounds)}
        return result


class VisionAgent:
    """Adapters supply the tower and the task head. A policy owns one stream."""

    cache = None

    @property
    def vision_tower(self):
        raise NotImplementedError

    def configure_vision(self, mode="native", *, verify=False):
        """Replace the current policy and discard its state. Call between streams."""
        if self.cache is not None:
            self.cache.uninstall()
            self.cache = None
        if mode != "native" or verify:
            policy = make_policy(self.vision_tower, mode, verify=verify)
            self.cache = policy.install()
        return self

    def reset_vision(self):
        if self.cache is not None:
            self.cache.reset()

    def with_metrics(self, result):
        if self.cache is not None:
            result.metrics.update(self.cache.metrics)
        return result


@contextmanager
def variants(agent, modes, *, verify=False):
    """Switch independent per-mode snapshots on one native model, always restoring it."""
    if agent.cache is not None:
        raise ValueError("paired evaluation needs a native agent")
    if not modes or len(modes) != len(set(modes)):
        raise ValueError("expected unique vision modes")
    tower = agent.vision_tower
    original = tower.forward
    policies = {
        name: make_policy(
            tower,
            "calibrated" if name == "v11" else name,
            verify=verify and name in FAST_MODES,
        )
        for name in modes
    }

    def activate(name):
        agent.cache = policies[name]
        tower.forward = agent.cache.forward if agent.cache is not None else original

    try:
        yield activate
    finally:
        tower.forward = original
        agent.cache = None
        for policy in policies.values():
            if policy is not None:
                policy.reset()
        policies.clear()
