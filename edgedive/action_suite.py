"""Compare native StarVLA actions with the legacy, calibrated and guarded paths."""

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np

from . import __version__
from .agents import StarVLA
from .compare import compare
from .replay import record
from .sources import synthetic, video


def fingerprint(frames, digest):
    for frame in frames:
        digest.update(str(frame.rgb.shape).encode())
        digest.update(frame.rgb.tobytes())
        yield frame


def action_stats(ref, candidate):
    pairs = list(compare(ref, candidate))
    if not pairs or any(p["kind"] != "normalized_chunk" for p in pairs):
        raise ValueError("expected paired action chunks")
    counts = Counter(p["vision_mode"] for p in pairs)
    rows = [r["metrics"] for r in candidate]
    errors = np.stack(
        [
            np.asarray(a["output"]["actions"]) - np.asarray(b["output"]["actions"])
            for a, b in zip(ref, candidate, strict=True)
        ]
    )
    return {
        "frames": len(pairs),
        "scalars": errors.size,
        "exact_chunks": sum(p["exact"] for p in pairs),
        "max_abs": float(np.abs(errors).max()),
        "mae": float(np.abs(errors).mean()),
        "partial": counts["partial"],
        "identical": counts["identical"],
        "refresh": counts["refresh"],
        "verified_updates": sum(m.get("verified") is True for m in rows),
        "fallbacks": counts["fallback"],
        "disabled_frames": sum(bool(m.get("disabled_reason")) for m in rows),
        "bucket_rows": rows[0].get("bucket_rows"),
        "full_down_projection": rows[0].get("full_down_projection"),
    }


def run(args):
    import torch
    import transformers

    from .precision import CalibratedWindowCache
    from .windows import WindowCache

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    config = {
        "edgedive": __version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "python": platform.python_version(),
        "arguments": vars(args),
    }
    (root / "environment.json").write_text(json.dumps(config, indent=2) + "\n")
    prompt = "Pick up the red block."
    agent = StarVLA.load(args.model, "cuda", prompt, base_vlm=args.base_vlm)
    tower = agent.model.qwen_vl_interface.model.visual
    agent.infer(next(synthetic(1, size=320)).rgb)
    cases = [(f"motion-{seed}", prompt, seed, None) for seed in args.seeds]
    cases.extend((f"clip-{i}", text, None, path) for i, (path, text) in enumerate(args.clip))
    modes = ["dense", "legacy", "calibrated", "guarded"]
    failures = []
    with (root / "matrix.csv").open("w", newline="") as file:
        writer = None
        for i, (name, text, seed, clip) in enumerate(cases):
            agent.prompt = text
            outputs, timing, digests = {}, {}, {}
            offset = i % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                agent.cache = None
                if mode == "legacy":
                    agent.cache = WindowCache(tower).install()
                elif mode != "dense":
                    agent.cache = CalibratedWindowCache(tower, verify=mode == "guarded").install()
                folder = root / name / mode
                frames = (
                    video(clip, args.clip_limit)
                    if clip
                    else synthetic(args.frames, size=320, scenario="robot", seed=seed)
                )
                digest = hashlib.sha256()
                try:
                    timing[mode] = record(
                        folder,
                        {"mode": mode, "case": name, "prompt": text},
                        agent,
                        fingerprint(frames, digest),
                    )
                finally:
                    if agent.cache:
                        agent.cache.uninstall()
                digests[mode] = digest.hexdigest()
                outputs[mode] = [
                    json.loads(s) for s in (folder / "frames.jsonl").read_text().splitlines()
                ]
                print(name, mode, len(outputs[mode]), "frames", flush=True)
            if len(set(digests.values())) != 1:
                raise ValueError("decoded inputs changed across runs")
            for mode in modes:
                stats = action_stats(outputs["dense"], outputs[mode])
                row = {
                    "case": name,
                    "mode": mode,
                    **stats,
                    "p50_ms": timing[mode]["p50_service_ms"],
                    "rgb_sha256": digests[mode],
                }
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                if mode in ("guarded", "calibrated") and stats["exact_chunks"] != stats["frames"]:
                    failures.append([name, mode])
    (root / "validation.json").write_text(json.dumps({"differences": failures}) + "\n")
    if failures:
        raise SystemExit(f"action drift in {failures}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--base-vlm", required=True)
    cli.add_argument("--seeds", type=int, nargs="+", default=[7, 37, 119])
    cli.add_argument("--frames", type=int, default=48, help="synthetic frames per seed")
    cli.add_argument("--clip", nargs=2, action="append", default=[], metavar=("VIDEO", "PROMPT"))
    cli.add_argument("--clip-limit", type=int, default=1000)
    args = cli.parse_args()
    if min(args.frames, args.clip_limit) < 1 or len(set(args.seeds)) != len(args.seeds):
        cli.error("use positive frame counts and unique seeds")
    run(args)


if __name__ == "__main__":
    main()
