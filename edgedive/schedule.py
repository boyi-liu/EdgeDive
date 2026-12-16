"""Budget input work in logical bytes. Hardware counters are independent measurements."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Policy:
    mode: str = "fifo"
    gbps: float = 1.0
    pass_bytes: int = 0
    max_gap_ms: float = 200.0
    stride: int = 2
    event_threshold: float = 0.08
    event_hold_ms: float = 0.0

    def __post_init__(self):
        if self.mode not in ("fifo", "latest", "stride", "budget"):
            raise ValueError("unknown policy")
        if not (
            math.isfinite(self.gbps)
            and self.gbps > 0
            and math.isfinite(self.max_gap_ms)
            and self.max_gap_ms > 0
            and 0 <= self.event_threshold <= 1
            and self.pass_bytes >= 0
            and self.stride >= 1
            and math.isfinite(self.event_hold_ms)
            and self.event_hold_ms >= 0
            and (self.event_hold_ms == 0 or self.mode == "budget")
        ):
            raise ValueError("invalid bandwidth, stride, event threshold or refresh interval")


class EventProbe:
    """Observe adjacent thumbnails even while the main model is busy."""

    def __init__(self, policy):
        self.policy = policy
        self.last = None
        self.until = -math.inf

    def mark(self, frame):
        if not self.policy.event_hold_ms:
            return False
        h, w, _ = frame.rgb.shape
        previous = self.last
        self.last = frame.rgb[:: max(1, h // 80), :: max(1, w // 80)].copy()
        if previous is None or frame.pts_ms < self.until:
            return False
        if previous.shape == self.last.shape:
            diff = np.any(previous != self.last, axis=2)
            if not diff.any() or diff.mean() < self.policy.event_threshold:
                return False
        self.until = frame.pts_ms + self.policy.event_hold_ms
        return True


class Scheduler:
    """A single-stream leaky bucket with explicit freshness overrides.

    Debt represents work already admitted, drained at the requested bandwidth.
    No credits accrue during idle periods. The last observation is the last one
    actually admitted, even when intermediate frames are discarded.
    """

    def __init__(self, policy):
        self.policy = policy
        self.debt = 0.0
        self.last_clock = 0.0
        self.last_capture = None
        self.last_rgb = None

    def decide(self, f, start_ms, superseded=False, marked=False):
        p = self.policy
        info = {"charge_bytes": 0}
        charge = p.pass_bytes + f.rgb.nbytes
        if p.mode == "stride" and f.index % p.stride:
            return "stride", info
        retained = marked and p.event_hold_ms > 0 and start_ms - f.pts_ms <= p.event_hold_ms
        if p.mode in ("latest", "budget") and superseded and not retained:
            return "superseded", info
        if p.mode != "budget":
            return "admit", {"charge_bytes": charge}
        rate = p.gbps * 1e6
        self.debt = max(0.0, self.debt - (start_ms - self.last_clock) * rate)
        self.last_clock = start_ms
        previous = self.last_rgb
        is_new = previous is None or previous.shape != f.rgb.shape
        if is_new:
            change = 1.0
        else:
            # Compare to last admitted state, so slow drift accumulates.
            change = float(
                np.count_nonzero(np.any(f.rgb != previous, axis=-1))
                / (f.rgb.shape[0] * f.rgb.shape[1])
            )
        info.update(change=change, debt_bytes=self.debt)
        reason = "admit"
        if retained:
            reason = "retained"
        elif is_new:
            reason = "initial"
        elif f.pts_ms - self.last_capture >= p.max_gap_ms:
            reason = "refresh"
        elif change == 0.0:
            return "identical", info
        elif change >= p.event_threshold:
            reason = "event"
        elif self.debt > 0.5:
            return "budget", info
        self.debt += charge
        self.last_rgb = f.rgb.copy()
        self.last_capture = f.pts_ms
        info.update(charge_bytes=charge)
        return reason, info
