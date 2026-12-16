"""Audit paired performance traces and report service time without loading a model."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .performance import error, order

FIELDS = (
    "case",
    "repeat",
    "frame",
    "position",
    "mode",
    "ms",
    "path",
    "decision",
    "bucket",
    "max_abs",
)


def audit(root):
    """Check all paired actions again before exporting timings without raw predictions."""
    if json.loads((root / "validation.json").read_text())["failed"]:
        raise ValueError("failed performance run")
    args = json.loads((root / "environment.json").read_text())["command"]
    modes = ["native", *args["modes"]]
    cases = [f"motion-{seed}" for seed in args["seeds"]]
    cases += [f"clip-{i}" for i in range(len(args["clip"]))]
    with (root / "matrix.csv").open() as f:
        matrix = list(csv.DictReader(f))
    expected = {(c, r, m) for c in cases for r in range(args["repeats"]) for m in modes}
    if (
        len(matrix) != len(expected)
        or {(row["case"], int(row["repeat"]), row["mode"]) for row in matrix} != expected
    ):
        raise ValueError("incomplete matrix")
    rows = []
    for case in cases:
        group = [m for m in matrix if m["case"] == case]
        if len({(m["frames"], m["rgb_sha256"]) for m in group}) != 1:
            raise ValueError("unpaired inputs")
        count = int(group[0]["frames"])
        for repeat in range(args["repeats"]):
            path = root / case / str(repeat) / "frames.jsonl"
            with path.open() as stream:
                for frame in range(count):
                    batch = [json.loads(next(stream, "")) for _ in modes]
                    names = [r["mode"] for r in batch]
                    if names != order(modes, frame, repeat):
                        raise ValueError("incorrect execution order")
                    reference = batch[names.index("native")]["actions"]
                    for index, row in enumerate(batch):
                        if (row["frame"], row["position"]) != (frame, index) or row["disabled"]:
                            raise ValueError("incorrect index or disabled optimization")
                        if error(reference, row["actions"]) != 0 or row["max_abs"] != 0:
                            raise ValueError("action mismatch")
                        rows.append(
                            {"case": case, "repeat": repeat, **{k: row[k] for k in FIELDS[2:]}}
                        )
                if stream.read().strip():
                    raise ValueError("extra records")
    return rows


def report(rows):
    """Pool frames before computing percentiles. Compare sums for equal work."""
    samples = {}
    for row in rows:
        key = (row["case"], int(row["repeat"]), int(row["frame"]))
        ms = float(row["ms"])
        mode = samples.setdefault(row["mode"], {})
        if key in mode or ms <= 0 or not np.isfinite(ms) or float(row["max_abs"]) != 0:
            raise ValueError("invalid timing, action difference or duplicate")
        mode[key] = ms
    if "native" not in samples:
        raise ValueError("missing native baseline")
    native = samples["native"]
    first = [k for k in native if k[2] == 0]
    warm = [k for k in native if k[2] > 0]
    for c, r, i in native:
        required = i - 1 if i > 0 else 1
        if i < 0 or (c, r, required) not in native:
            raise ValueError("expected a complete trace with at least two frames")
    result = []
    for name, times in samples.items():
        if times.keys() != native.keys():
            raise ValueError("unpaired observations")
        x = [times[k] for k in warm]
        result.append(
            {
                "mode": name,
                "warm_frames": len(warm),
                "first_p50_ms": float(np.median([times[k] for k in first])),
                "warm_mean_ms": float(np.mean(x)),
                "warm_p50_ms": float(np.median(x)),
                "warm_p95_ms": float(np.percentile(x, 95)),
                "warm_speedup": sum(native[k] for k in warm) / sum(x),
                "total_speedup": sum(native.values()) / sum(times.values()),
            }
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "source", type=Path, help="performance result directory or exported latency CSV"
    )
    cli.add_argument(
        "--export", type=Path, help="new CSV for audited traces, excludes prompts and actions"
    )
    args = cli.parse_args()
    if args.source.is_dir():
        rows = audit(args.source)
    else:
        if args.export:
            cli.error("--export requires original traces")
        with args.source.open() as f:
            rows = list(csv.DictReader(f))
    result = report(rows)
    if args.export:
        with args.export.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)


if __name__ == "__main__":
    main()
