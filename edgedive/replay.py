"""Offline replay on a virtual capture clock with measured backend service times."""

import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import __version__
from .schedule import EventProbe, Policy, Scheduler

DEFAULT_POLICY = Policy()


def replay(frames, backend, clock=time.perf_counter, policy=DEFAULT_POLICY):
    available = 0.0
    scheduler = Scheduler(policy)
    probe = EventProbe(policy)
    stream = iter(frames)
    current = next(stream, None)
    while current is not None:
        f = current
        current = next(stream, None)
        if current is not None and (current.pts_ms < f.pts_ms or current.index <= f.index):
            raise ValueError("timestamps must be monotonic and indices strictly increasing")
        start = max(available, f.pts_ms)
        superseded = current is not None and current.pts_ms <= start
        before = clock()
        reason, info = scheduler.decide(f, start, superseded, probe.mark(f))
        decision = clock() if policy.mode == "budget" else before
        admitted = info["charge_bytes"] > 0
        result = backend.infer(f.rgb) if admitted else None
        end = clock()
        service = (end - decision) * 1000 if admitted else 0.0
        available = start + (end - before) * 1000
        yield {
            "index": f.index,
            "pts_ms": f.pts_ms,
            "start_ms": start,
            "admitted": admitted,
            "reason": reason,
            "schedule_ms": (decision - before) * 1000,
            "service_ms": service,
            "age_ms": available - f.pts_ms if admitted else None,
            "input_bytes": f.rgb.nbytes,
            "policy_metrics": info,
            "metrics": result.metrics if result else {},
            "output": result.output if result else None,
        }


def summary(rows):
    if not rows:
        raise ValueError("no frames")
    finished = [r for r in rows if r["admitted"]]
    overwritten = sum(r.get("overwritten", 0) for r in rows)
    result = {
        "received": len(rows) + overwritten,
        "processed": len(finished),
        "dropped": len(rows) + overwritten - len(finished),
        "input_bytes": sum(r["input_bytes"] + r.get("overwritten_bytes", 0) for r in rows),
        "charge_bytes": sum(r["policy_metrics"]["charge_bytes"] for r in rows),
        "schedule_ms": sum(r["schedule_ms"] for r in rows),
    }
    result["reasons"] = {
        k: sum(r["reason"] == k for r in rows) for k in sorted({r["reason"] for r in rows})
    }
    if overwritten:
        result["reasons"]["overwritten"] = overwritten
    for col in ("service_ms", "age_ms"):
        for q in (50, 95):
            result[f"p{q}_{col}"] = (
                float(np.percentile([r[col] for r in finished], q)) if finished else None
            )
    times = [rows[0]["pts_ms"]] + [r["pts_ms"] for r in finished] + [rows[-1]["pts_ms"]]
    result["max_capture_gap_ms"] = max(np.diff(times).tolist())
    return result


def record(directory, config, backend, frames, policy=DEFAULT_POLICY, *, live=False, pace=True):
    from .live import stream

    mode = ("paced" if pace else "arrival") if live else "offline-measured-service"
    observations = (
        stream(frames, backend, policy, pace=pace)
        if live
        else replay(frames, backend, policy=policy)
    )
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=False)
    meta = {
        "version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.system(),
        "architecture": platform.machine(),
        "backend": backend.name,
        "clock": mode,
        "config": config,
        "policy": asdict(policy),
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    rows = []
    with (out / "frames.jsonl").open("w") as trace:
        for row in observations:
            trace.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append({k: v for k, v in row.items() if k not in ("metrics", "output")})
    report = summary(rows)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
