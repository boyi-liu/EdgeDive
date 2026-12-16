"""CUDA interference probe with fixed foreground work and a paced RGB conversion."""

import argparse
import csv
import json
import math
import threading
import time
from pathlib import Path

import numpy as np


def rate_order(repeat):
    rates = [0, 5, 15, 30, 60]
    i = (repeat * 2) % len(rates)
    return rates[i:] + rates[:i]


def sample(backend, frame, rate, requests, convert):
    stop = threading.Event()
    ready = threading.Event()
    completed = []
    errors = []

    def producer():
        try:
            step = 1.0 / rate
            tick = time.perf_counter()
            while not stop.is_set():
                convert()
                now = time.perf_counter()
                completed.append(now)
                ready.set()
                # Never issue a burst to make up for expired deadlines.
                tick += step * max(1, math.ceil((now - tick) / step))
                stop.wait(max(0.0, tick - time.perf_counter()))
        except Exception as error:  # noqa: BLE001 - forward error across thread boundary
            errors.append(error)
            ready.set()

    worker = threading.Thread(target=producer, daemon=True)
    timings = []
    if rate:
        worker.start()
        ready.wait()
    start = time.perf_counter()
    try:
        for _ in range(requests):
            if errors:
                raise errors[0]
            before = time.perf_counter()
            backend.infer(frame)
            timings.append(1000 * (time.perf_counter() - before))
        end = time.perf_counter()
    finally:
        stop.set()
        if rate:
            worker.join()
    if errors:
        raise errors[0]
    frames = sum(start <= t <= end for t in completed)
    return timings, frames / (end - start)


def main():
    import torch

    from .backends import Qwen
    from .sources import synthetic

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--requests", type=int, default=12)
    cli.add_argument("--repeats", type=int, default=3)
    args = cli.parse_args()
    if min(args.requests, args.repeats) < 1:
        cli.error("positive counts required")
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    model = Qwen(args.model, "cuda", "Name the color of the square.", 4)
    image = next(synthetic(1, size=320)).rgb
    stream = torch.cuda.Stream()
    rgb = torch.full((1080, 1920, 3), 101, dtype=torch.uint8, device="cuda")
    target = torch.empty((3, 1080, 1920), device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()

    def convert():
        with torch.cuda.stream(stream):
            target.copy_(rgb.permute(2, 0, 1))
            target.mul_(1.0 / 255)
        stream.synchronize()

    convert()
    for _ in range(3):
        model.infer(image)
    with (root / "contention.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["repeat", "target_fps", "achieved_fps", "p50_ms", "p95_ms", "service_ms"])
        for i in range(args.repeats):
            for rate in rate_order(i):
                times, actual = sample(model, image, rate, args.requests, convert)
                writer.writerow(
                    [i, rate, actual, *np.percentile(times, [50, 95]), json.dumps(times)]
                )
                handle.flush()
                print(i, rate, round(actual, 1), flush=True)


if __name__ == "__main__":
    main()
