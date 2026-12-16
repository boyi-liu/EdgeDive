"""Interleaved, paired StarVLA latency and action checks. No action dispatch."""

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from . import __version__
from .agents import FAST_MODES, StarVLA
from .sources import synthetic, video


def order(modes, frame, repeat):
    """Rotate by frame and reverse on odd passes to reduce ordering bias."""
    items = modes[::-1] if repeat % 2 else modes
    offset = (frame + repeat) % len(items)
    return items[offset:] + items[:offset]


def error(reference, candidate):
    a, b = (np.asarray(r, dtype=float) for r in (reference, candidate))
    if a.shape != b.shape or a.ndim != 2 or not a.size or not np.isfinite([a, b]).all():
        raise ValueError("invalid or unpaired action chunk")
    return float(np.abs(a - b).max())


def summary(records):
    if len(records) < 2 or records[0]["frame"] != 0:
        raise ValueError("need a first observation and at least one subsequent frame")
    warm = records[1:]
    times = [x["ms"] for x in warm]
    return {
        "frames": len(records),
        "first_ms": records[0]["ms"],
        "warm_p50_ms": float(np.median(times)),
        "warm_p95_ms": float(np.percentile(times, 95)),
        "warm_sum_ms": sum(times),
        "total_ms": sum(times) + records[0]["ms"],
        "partial": sum(r["path"] == "partial" for r in warm),
        "identical": sum(r["path"] == "identical" for r in warm),
        "cost_skip": sum(r["decision"] == "cost" for r in warm),
        "verified": sum(r["verified"] is True for r in warm),
        "disabled": sum(bool(r["disabled"]) for r in records),
        "matches": sum(r["max_abs"] == 0 for r in records),
        "max_abs": max(r["max_abs"] for r in records),
    }


def trial(agent, frames, modes, repeat, directory, verify):
    from .fast import FastVision
    from .precision import CalibratedWindowCache

    directory.mkdir(parents=True, exist_ok=False)
    tower = agent.model.qwen_vl_interface.model.visual
    original = tower.forward
    # All wrappers bind the same native function before any is installed.
    variants = {"native": None}
    for name in modes:
        if name == "v11":
            variants[name] = CalibratedWindowCache(tower, verify=False)
        elif name != "native":
            variants[name] = FastVision(tower, name, verify=verify)
    digest = hashlib.sha256()
    rows = {k: [] for k in modes}
    try:
        with (directory / "frames.jsonl").open("w") as trace:
            for frame in frames:
                digest.update(str(frame.rgb.shape).encode())
                digest.update(frame.rgb.tobytes())
                paired = {}
                for position, name in enumerate(order(modes, frame.index, repeat)):
                    agent.cache = variants[name]
                    tower.forward = agent.cache.forward if agent.cache else original
                    start = time.perf_counter_ns()
                    result = agent.infer(frame.rgb)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    paired[name] = (position, elapsed, result)
                ref = paired["native"][2].output["actions"]
                for name, (position, elapsed, result) in paired.items():
                    m = result.metrics
                    if name != "native" and "vision_mode" not in m:
                        raise ValueError(f"{name} did not run the single-view vision path")
                    if (
                        verify
                        and name in FAST_MODES
                        and m["vision_mode"] in ("partial", "refresh")
                        and m.get("verified") is not True
                    ):
                        raise ValueError(f"{name} skipped verification")
                    actions = result.output["actions"]
                    record = {
                        "frame": frame.index,
                        "position": position,
                        "ms": elapsed,
                        "path": m.get("vision_mode", "dense"),
                        "decision": m.get("decision", ""),
                        "bucket": m.get("bucket_rows"),
                        "verified": m.get("verified"),
                        "disabled": m.get("disabled_reason"),
                        "max_abs": error(ref, actions),
                    }
                    rows[name].append(record)
                    trace.write(
                        json.dumps(
                            {**record, "mode": name, "actions": actions, "metrics": m},
                            allow_nan=False,
                        )
                        + "\n"
                    )
                trace.flush()
    finally:
        tower.forward = original
        agent.cache = None
    return [dict(mode=name, **summary(rows[name]), rgb_sha256=digest.hexdigest()) for name in modes]


def run(args):
    import torch
    import transformers

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    meta = {
        "edgedive": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "command": vars(args),
    }
    (root / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    prompt = "Pick up the red block."
    agent = StarVLA.load(args.model, "cuda", prompt, base_vlm=args.base_vlm)
    agent.infer(next(synthetic(1, size=320)).rgb)
    modes = ["native", *args.modes]
    cases = [(f"motion-{seed}", prompt, seed, None) for seed in args.seeds]
    cases.extend((f"clip-{i}", text, None, path) for i, (path, text) in enumerate(args.clip))
    failed = []
    hashes = {}
    with (root / "matrix.csv").open("w", newline="") as f:
        writer = None
        for repeat in range(args.repeats):
            for name, instruction, seed, path in cases:
                agent.prompt = instruction
                source = (
                    video(path, args.clip_limit or args.frames)
                    if path
                    else synthetic(args.frames, size=320, seed=seed, scenario="robot")
                )
                rows = trial(agent, source, modes, repeat, root / name / str(repeat), args.verify)
                for r in rows:
                    row = dict(case=name, repeat=repeat, **r)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    if hashes.setdefault(name, r["rgb_sha256"]) != r["rgb_sha256"]:
                        raise ValueError("inputs differ between repeats")
                    if r["matches"] != r["frames"] or r["disabled"]:
                        failed.append([name, repeat, r["mode"]])
                f.flush()
                print(
                    name,
                    repeat,
                    rows[0]["frames"],
                    "frames, warm medians",
                    {r["mode"]: round(r["warm_p50_ms"], 2) for r in rows},
                    "failures",
                    failed,
                    flush=True,
                )
    (root / "validation.json").write_text(json.dumps({"failed": failed}) + "\n")
    if failed:
        raise SystemExit("action differences or disabled cache detected")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--base-vlm", required=True)
    cli.add_argument("--seeds", type=int, nargs="*", default=[7])
    cli.add_argument("--clip", nargs=2, action="append", default=[], metavar=("VIDEO", "PROMPT"))
    cli.add_argument("--frames", type=int, default=17)
    cli.add_argument("--clip-limit", type=int, help="optional separate limit for each video")
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument(
        "--modes", nargs="+", choices=("v11", *FAST_MODES), default=["v11", *FAST_MODES]
    )
    cli.add_argument(
        "--verify", action="store_true", help="also check every v1.2 update against native vision"
    )
    args = cli.parse_args()
    if (
        args.frames < 2
        or (args.clip_limit is not None and args.clip_limit < 2)
        or args.repeats < 1
        or len(set(args.modes)) != len(args.modes)
        or len(set(args.seeds)) != len(args.seeds)
        or not (args.seeds or args.clip)
    ):
        cli.error("use unique modes and seeds, at least one sequence, two frames and one repeat")
    run(args)


if __name__ == "__main__":
    main()
