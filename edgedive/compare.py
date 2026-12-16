"""Check paired predictions on the same observations and report per-frame drift."""

import argparse
import csv
import json
import sys
from itertools import zip_longest
from pathlib import Path

import numpy as np


def compare(left, right):
    """Compare agent outputs, refusing to silently discard unpaired or skipped frames."""
    for a, b in zip_longest(left, right):
        if not a or not b or (a["index"], a["pts_ms"]) != (b["index"], b["pts_ms"]):
            raise ValueError("different frame sequences")
        if not a["admitted"] or not b["admitted"]:
            raise ValueError("requires two all-frame runs")
        x, y = a["output"], b["output"]
        if not isinstance(x, dict) or not isinstance(y, dict) or x.get("kind") != y.get("kind"):
            raise ValueError("different or unsupported agent outputs")
        kind = x["kind"]
        if kind == "abstain":
            error = 0.0
        elif kind in ("point", "normalized_chunk"):
            key = "xy" if kind == "point" else "actions"
            p, q = (np.asarray(v[key], dtype=float) for v in (x, y))
            if p.shape != q.shape or not p.size or not np.isfinite([p, q]).all():
                raise ValueError("incompatible or nonfinite outputs")
            error = float(np.abs(p - q).max())
        else:
            raise ValueError("unsupported agent output")
        yield {
            "index": a["index"],
            "kind": kind,
            "vision_mode": b["metrics"].get("vision_mode", "dense"),
            "exact": x == y,
            "pixel_match": x["pixel"] == y["pixel"] if kind == "point" else "",
            "max_abs": error,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    writer = None
    matches = True
    with (
        (args.reference / "frames.jsonl").open() as ref,
        (args.candidate / "frames.jsonl").open() as candidate,
    ):
        for row in compare(map(json.loads, ref), map(json.loads, candidate)):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            matches &= row["exact"]
    if writer is None:
        parser.error("empty traces")
    if not matches:
        raise SystemExit("agent outputs differ")


if __name__ == "__main__":
    main()
