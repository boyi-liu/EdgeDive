"""Offline replay on a virtual capture clock with measured backend service times."""

import json
import platform
import time
from pathlib import Path

import numpy as np

from . import __version__


def replay(frames, backend, clock=time.perf_counter):
    available = 0.0
    previous = -1.0
    for f in frames:
        if f.pts_ms < previous:
            raise ValueError("timestamps must be monotonic")
        previous = f.pts_ms
        start = max(available, f.pts_ms)
        before = clock()
        result = backend.infer(f.rgb)
        service = (clock() - before) * 1000
        available = start + service
        yield {
            "index": f.index,
            "pts_ms": f.pts_ms,
            "start_ms": start,
            "service_ms": service,
            "age_ms": available - f.pts_ms,
            "input_bytes": f.rgb.nbytes,
            "metrics": result.metrics,
            "output": result.output,
        }


def summary(rows):
    if not rows:
        raise ValueError("no frames")
    result = {"processed": len(rows), "input_bytes": sum(r["input_bytes"] for r in rows)}
    for col in ("service_ms", "age_ms"):
        for q in (50, 95):
            result[f"p{q}_{col}"] = float(np.percentile([r[col] for r in rows], q))
    return result


def record(directory, config, backend, frames):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=False)
    meta = {
        "version": __version__,
        "python": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "backend": backend.name,
        "clock": "offline-measured-service",
        "config": config,
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    rows = []
    with (out / "frames.jsonl").open("w") as trace:
        for row in replay(frames, backend):
            trace.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append({k: v for k, v in row.items() if k not in ("metrics", "output")})
    report = summary(rows)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
