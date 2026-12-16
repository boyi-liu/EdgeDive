"""Reproducible sweeps for model parity, queue behavior, and update locality."""

import argparse
import csv
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import __version__
from .backends import Qwen
from .replay import record
from .schedule import Policy
from .sources import Frame, synthetic


def tiles(frames, size, change_fraction, layout, seed):
    """Flip a precise fraction of 64x64 input windows between consecutive observations."""
    if size % 64 or size < 64 or not 0 <= change_fraction <= 1:
        raise ValueError("tile sweep requires a multiple of 64 and a fraction in [0,1]")
    rng = np.random.default_rng(seed)
    side = size // 64
    n = side**2
    k = round(n * change_fraction)
    image = rng.integers(0, 256, (side, 64, side, 64, 3), dtype=np.uint8)
    for i in range(frames):
        if i:
            idx = (
                (np.arange(k) + i) % n
                if layout == "contiguous"
                else rng.choice(n, k, replace=False)
            )
            image[idx // side, :, idx % side, :, :] ^= np.uint8(255)
        yield Frame(i, 1000 * i / 30, image.reshape(size, size, 3).copy())


def cases(size, frames, seed, full, gbps, charge, events=False):
    for scene in ("gui", "robot"):
        for mode, cache in [
            ("fifo", False),
            ("fifo", True),
            ("stride", True),
            ("latest", True),
            ("budget", True),
        ]:
            yield (
                scene,
                mode,
                cache,
                Policy(mode, gbps, charge),
                synthetic(frames, 30, size, scene, seed),
            )
    if events:
        for hold in (0, 250):
            policy = Policy("budget", gbps, charge, event_threshold=0.01, event_hold_ms=hold)
            yield "gui", f"event-{hold}", True, policy, synthetic(frames, 30, size, "gui", seed)
    if full:
        for layout in ("contiguous", "random"):
            for fraction in (0, 0.05, 0.25, 0.5, 0.75, 1):
                for cache in (False, True):
                    yield (
                        f"{layout}-{fraction:g}",
                        "fifo",
                        cache,
                        Policy(pass_bytes=charge),
                        tiles(frames, size, fraction, layout, seed),
                    )
        for rate in (5, 15, 60):
            for cache in (False, True):
                yield (
                    f"robot-{rate}fps",
                    "latest",
                    cache,
                    Policy("latest", gbps, charge),
                    synthetic(frames, rate, size, "robot", seed),
                )


def copy_probe(torch, device):
    """Effective copy throughput. This includes read and write payloads only."""
    a = torch.ones(16 * 1024 * 1024, device=device, dtype=torch.float32)
    b = torch.empty_like(a)

    def sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        elif device == "mps":
            torch.mps.synchronize()

    b.copy_(a)
    sync()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(10):
            b.copy_(a)
        sync()
        samples.append(20 * a.numel() * a.element_size() / 1e9 / (time.perf_counter() - start))
    return samples


def run(args):
    import torch
    import transformers

    from .windows import MiniVision

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    cuda = args.device.startswith("cuda")
    meta = {
        "args": vars(args),
        "command": sys.argv,
        "edgedive": __version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(args.device) if cuda else args.device,
    }
    if args.copy_probe:
        meta["copy_read_plus_write_gbps"] = copy_probe(torch, args.device)
    (root / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    backend = (
        Qwen(args.model, args.device, args.prompt, args.tokens, True)
        if args.model
        else MiniVision(args.device, True, args.seed)
    )
    cache = backend.cache
    network = backend.model if args.model else backend.vision
    charge = args.pass_bytes
    if charge is None:
        charge = sum(t.numel() * t.element_size() for t in network.parameters())
    base = next(synthetic(1, size=args.size, seed=args.seed)).rgb
    for enabled in (False, True):
        cache.enabled = enabled
        backend.infer(base)
    failures = []
    fields = [
        "repeat",
        "scenario",
        "policy",
        "cache",
        "received",
        "processed",
        "dropped",
        "p50_service_ms",
        "p95_service_ms",
        "p95_age_ms",
        "max_capture_gap_ms",
        "charge_bytes",
        "peak_allocated_bytes",
        "matches_dense",
        "transient_frames_seen",
    ]
    with (root / "matrix.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for rep in range(args.repeats):
            references = {}
            for scenario, mode, enabled, policy, source in cases(
                args.size, args.frames, args.seed, args.full, args.gbps, charge, args.events
            ):
                case = f"{rep:02}-{scenario}-{mode}-{'reuse' if enabled else 'dense'}"
                folder = root / case
                # Dense calls bypass the cache wrapper, including its input comparisons.
                cache.uninstall()
                cache.enabled = enabled
                if enabled:
                    cache.install()
                if cuda:
                    torch.cuda.reset_peak_memory_stats(args.device)
                report = record(
                    folder,
                    {
                        **vars(args),
                        "policy": asdict(policy),
                        "cache": enabled,
                        "scenario": scenario,
                    },
                    backend,
                    source,
                    policy,
                )
                rows = [
                    json.loads(row) for row in (folder / "frames.jsonl").read_text().splitlines()
                ]
                out = {r["index"]: r["output"] for r in rows if r["admitted"]}
                matches = ""
                if mode == "fifo" and not enabled:
                    references[scenario] = out
                if enabled and scenario in references:
                    truth = references[scenario]
                    matches = sum(
                        1
                        for i, val in out.items()
                        if (
                            val == truth[i]
                            if args.model
                            else np.allclose(val, truth[i], atol=1e-5, rtol=1e-4)
                        )
                    )
                    if matches != len(out):
                        failures.append(case)
                row = {k: report[k] for k in fields if k in report}
                row.update(
                    repeat=rep,
                    scenario=scenario,
                    policy=mode,
                    cache=enabled,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device)
                    if cuda
                    else "",
                    matches_dense=matches,
                    transient_frames_seen=sum(i % 18 == 11 for i in out)
                    if scenario == "gui"
                    else "",
                )
                writer.writerow(row)
                file.flush()
                print(case, report["processed"], "processed", flush=True)
    (root / "validation.json").write_text(json.dumps({"disagreements": failures}, indent=2) + "\n")
    if failures:
        raise SystemExit(f"output differences require review: {failures}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--size", type=int, default=320)
    cli.add_argument("--frames", type=int, default=36)
    cli.add_argument("--seed", type=int, default=7)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument(
        "--full",
        action="store_true",
        help="also sweep locality and input rates on the mini encoder",
    )
    cli.add_argument("--copy-probe", action="store_true")
    cli.add_argument(
        "--events", action="store_true", help="paired 0/250 ms event retention comparison"
    )
    cli.add_argument("--model", help="optional local Qwen2.5-VL checkpoint")
    cli.add_argument(
        "--prompt", default="Identify the color of the small moving square in one word."
    )
    cli.add_argument("--tokens", type=int, default=4)
    cli.add_argument("--gbps", type=float, default=1.0, help="logical admission budget in GB/s")
    cli.add_argument("--pass-bytes", type=int)
    args = cli.parse_args()
    if min(args.repeats, args.frames, args.tokens) < 1 or args.size < 64 or args.size % 64:
        cli.error(
            "positive repetitions, frames and tokens, and a size divisible by 64 are required"
        )
    if args.model and args.full:
        cli.error("the controlled 64-pixel window sweep only applies to the mini encoder")
    run(args)


if __name__ == "__main__":
    main()
