"""Time a CUDA streaming kernel alone and during StarVLA inference.

This measures effective throughput of the probe. Device DRAM counter collection
is a separate experiment in edgedive.counters.
"""

import argparse
import csv
import json
import math
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import __version__
from .sources import synthetic, video


def throughput(read_bytes, written_bytes, duration_ms):
    if min(read_bytes, written_bytes) < 0 or not math.isfinite(duration_ms) or duration_ms <= 0:
        raise ValueError("invalid payload or elapsed time")
    return (read_bytes + written_bytes) / (duration_ms * 1e6)


class ScaleProbe:
    """A contiguous FP32 multiply. One read and one write per element per pass."""

    def __init__(self, mib, passes):
        import torch

        self.torch = torch
        self.passes = passes
        self.payload = mib * 2**20 * passes
        generator = torch.Generator(device="cuda").manual_seed(7)
        self.src = torch.rand(mib * 2**18, device="cuda", dtype=torch.float32, generator=generator)
        self.dst = torch.empty_like(self.src)
        self.stream = torch.cuda.Stream()
        self.begin, self.end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        self.stream.wait_stream(torch.cuda.current_stream())
        for _ in range(4):
            self.sample()
        self.validate()

    def validate(self):
        if not self.torch.equal(self.dst, self.src * 0.5):
            raise RuntimeError("CUDA probe produced an incorrect result")

    def sample(self):
        with self.torch.cuda.stream(self.stream):
            self.begin.record()
            for _ in range(self.passes):
                self.torch.mul(self.src, 0.5, out=self.dst)
            self.end.record()
        self.end.synchronize()
        return self.begin.elapsed_time(self.end)


def summarize(durations, payload):
    if not durations:
        raise ValueError("no complete samples inside inference calls")
    rates = [throughput(payload, payload, ms) for ms in durations]
    return {
        "samples": len(rates),
        "p10_gbps": float(np.percentile(rates, 10)),
        "p50_gbps": float(np.median(rates)),
        "p90_gbps": float(np.percentile(rates, 90)),
        "aggregate_gbps": throughput(payload * len(rates), payload * len(rates), sum(durations)),
    }


def assign(samples, spans):
    """Reject measurements crossing an inference call boundary in host time."""
    assigned = []
    i = 0
    for start, end, ms in samples:
        while i < len(spans) and spans[i][1] < start:
            i += 1
        if i < len(spans) and spans[i][0] <= start and end <= spans[i][1]:
            assigned.append((i, ms))
    return assigned


def infer_sequence(agent, frames, interval_s, probe=None):
    stop = threading.Event()
    ready = threading.Event()
    samples, errors, spans, predictions = [], [], [], []
    modes = Counter()

    def worker():
        try:
            with probe.torch.cuda.device(probe.stream.device):
                ready.set()
                while not stop.is_set():
                    start = time.perf_counter_ns()
                    duration = probe.sample()
                    samples.append((start, time.perf_counter_ns(), duration))
                    stop.wait(interval_s)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
            ready.set()

    if agent.cache:
        agent.cache.reset()
    if probe:
        thread = threading.Thread(target=worker, name="edgedive-bandwidth")
        thread.start()
        ready.wait()
    try:
        for frame in frames:
            if errors:
                raise errors[0]
            start = time.perf_counter_ns()
            result = agent.infer(frame.rgb)
            spans.append((start, time.perf_counter_ns()))
            predictions.append(result.output)
            modes[result.metrics.get("vision_mode", "dense")] += 1
    finally:
        if probe:
            stop.set()
            thread.join()
    if errors:
        raise errors[0]
    if not spans:
        raise ValueError("no inference frames")
    service = [(end - start) / 1e6 for start, end in spans]
    selected = assign(samples, spans)
    return predictions, service, selected, len(samples) - len(selected), dict(modes)


def run(args):
    import torch

    if not torch.cuda.is_available():
        raise ValueError("the bandwidth probe requires a CUDA device")
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    meta = {
        "edgedive": __version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "command": vars(args),
        "measurement": "effective_gbps",
        "kernel": "fp32_scale",
        "timing": "cuda_event",
    }
    (root / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    agent = None

    def frames():
        if args.video:
            return video(args.video, args.frames)
        return synthetic(args.frames, size=320, scenario="robot")

    if args.starvla:
        from .agents import StarVLA

        agent = StarVLA.load(
            args.starvla,
            "cuda",
            args.prompt,
            cache=args.calibrated and "calibrated",
            base_vlm=args.base_vlm,
        )
        agent.infer(next(frames()).rgb)
    probe = ScaleProbe(args.mib, args.passes)
    interval = args.interval_ms / 1000
    matrix = []
    with (root / "samples.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "repeat",
                "condition",
                "frame",
                "read_bytes",
                "write_bytes",
                "cuda_ms",
                "effective_gbps",
            ]
        )
        for rep in range(args.repeats):
            reference = None
            conditions = ["probe_only"]
            if agent:
                conditions += ["inference_only", "concurrent"]
            # Rotate the order so that each condition starts once in three rounds.
            shift = rep % len(conditions)
            for condition in conditions[shift:] + conditions[:shift]:
                row = {"repeat": rep, "condition": condition, "excluded": 0}
                if condition == "probe_only":
                    samples = []
                    for _ in range(args.samples):
                        samples.append(("", probe.sample()))
                        time.sleep(interval)
                else:
                    active = probe if condition == "concurrent" else None
                    outputs, times, samples, excluded, modes = infer_sequence(
                        agent, frames(), interval, active
                    )
                    if reference is not None and outputs != reference:
                        raise ValueError("predictions changed under the bandwidth probe")
                    reference = outputs
                    row.update(
                        frames=len(times),
                        vision_modes=modes,
                        service_p50_ms=float(np.median(times)),
                        service_p95_ms=float(np.percentile(times, 95)),
                        excluded=excluded,
                    )
                if condition != "inference_only":
                    row.update(summarize([ms for _, ms in samples], probe.payload))
                    for frame, ms in samples:
                        w.writerow(
                            [
                                rep,
                                condition,
                                frame,
                                probe.payload,
                                probe.payload,
                                ms,
                                throughput(probe.payload, probe.payload, ms),
                            ]
                        )
                matrix.append(row)
                print(json.dumps(row), flush=True)
                f.flush()
    probe.validate()
    (root / "summary.json").write_text(json.dumps(matrix, indent=2, allow_nan=False) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True)
    cli.add_argument("--mib", type=int, default=256, help="MiB per buffer, two buffers")
    cli.add_argument("--passes", type=int, default=2)
    cli.add_argument("--interval-ms", type=float, default=20, help="pause after each probe sample")
    cli.add_argument("--samples", type=int, default=32, help="probe-only samples per repeat")
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--starvla", help="optional local StarVLA Qwen-OFT checkpoint")
    cli.add_argument("--base-vlm")
    cli.add_argument(
        "--calibrated", action="store_true", help="use calibrated StarVLA window reuse"
    )
    cli.add_argument("--video", help="optional local foreground recording")
    cli.add_argument("--frames", type=int, default=16)
    cli.add_argument("--prompt", default="Pick up the red block.")
    args = cli.parse_args()
    if (
        min(args.mib, args.passes, args.samples, args.repeats, args.frames) < 1
        or not math.isfinite(args.interval_ms)
        or args.interval_ms < 0
    ):
        cli.error("use positive sizes and counts and a nonnegative interval")
    if not args.starvla and (args.base_vlm or args.calibrated or args.video):
        cli.error("foreground options require --starvla")
    try:
        run(args)
    except (OSError, ValueError, ImportError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
