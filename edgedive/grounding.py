"""Paired GUI-Actor click replay on a local ScreenSpot-v2 archive. No input dispatch."""

import argparse
import csv
import hashlib
import json
import platform
import zipfile
from pathlib import Path

import numpy as np

from . import __version__
from .agents import GUIActor
from .performance import measure, order
from .vision import FAST_MODES, variants

MODES = ("host", "identical", *FAST_MODES)


def click(output, box, shape):
    """Report integer click hits on the original image. Count abstentions as misses."""
    height, width = shape[:2]
    left, top, w, h = box
    if not (0 <= left < left + w <= width and 0 <= top < top + h <= height):
        raise ValueError("invalid target box")
    if output["kind"] == "abstain":
        return {"x": None, "y": None, "u": None, "v": None, "hit": 0}
    if output["kind"] != "point":
        raise ValueError("expected a point or abstention")
    x, y = output["pixel"]
    u, v = output["xy"]
    if not (
        0 <= u <= 1
        and 0 <= v <= 1
        and (x, y) == (min(int(u * width), width - 1), min(int(v * height), height - 1))
    ):
        raise ValueError("invalid click coordinates")
    return {"x": x, "y": y, "u": u, "v": v, "hit": int(left <= x < left + w and top <= y < top + h)}


def observations(rgb, box, workload):
    """Optionally add two small deterministic changes and one unchanged observation."""
    yield "screen", rgb
    if workload == "screens":
        return
    left, top, w, h = box
    height, width = rgb.shape[:2]
    side = 12
    spots = []
    for x in (8, width - side - 8):
        for y in (8, height - side - 8):
            if x + side <= left or y + side <= top or x >= left + w or y >= top + h:
                spots.append((x, y))
    if min(height, width) < 64 or len(spots) < 2:
        raise ValueError("need two unobstructed corners")
    for x, y in spots[:2]:
        update = rgb.copy()
        update[y : y + side, x : x + side] = 255
        update[y + 2 : y + side - 2, x + 2 : x + side - 2] = 0
        yield "marker", update
    yield "repeat", update


def screens(root, source, resolution, limit, workload):
    from PIL import Image

    labels = json.loads((root / f"screenspot_{source}_v2.json").read_text())
    with zipfile.ZipFile(root / "screenspotv2_image.zip") as archive:
        count = 0
        for i, label in enumerate(labels):
            with (
                archive.open("screenspotv2_image/" + label["img_filename"]) as stream,
                Image.open(stream) as image,
            ):
                if image.size != tuple(resolution):
                    continue
                rgb = np.array(image.convert("RGB"))
            for event, pixels in observations(rgb, label["bbox"], workload):
                yield i, label, event, pixels
            count += 1
            if limit and count == limit:
                break
        if count < 2 or (limit and count < limit):
            raise ValueError(f"only {count} matching screenshots")


def replay(agent, source, modes, repeat, verify):
    """Retain the visual state when instructions change. Always rerun the pointer head."""
    with variants(agent, modes, verify=verify) as activate:
        for frame, (sample, label, event, rgb) in enumerate(source):
            agent.prompt = label["instruction"]
            digest = hashlib.sha256(rgb.tobytes()).hexdigest()
            paired = measure(agent, rgb, order(modes, frame, repeat), activate, verify)
            for name, (position, ms, result) in paired.items():
                m = result.metrics
                yield {
                    "repeat": repeat,
                    "frame": frame,
                    "sample": sample,
                    "type": label["data_type"],
                    "event": event,
                    "width": rgb.shape[1],
                    "height": rgb.shape[0],
                    "left": label["bbox"][0],
                    "top": label["bbox"][1],
                    "box_w": label["bbox"][2],
                    "box_h": label["bbox"][3],
                    "rgb_sha256": digest,
                    "mode": name,
                    "position": position,
                    "ms": ms,
                    "path": m.get("vision_mode", "dense"),
                    "decision": m.get("decision", ""),
                    "verified": int(m.get("verified") is True),
                    "disabled": m.get("disabled_reason") or "",
                    "mask_bytes": m.get("mask_bytes", 0),
                    "snapshot_bytes": m.get("snapshot_bytes", 0),
                    **click(result.output, label["bbox"], rgb.shape),
                }


def summarize(rows):
    """Compute accuracy against boxes separately from agreement with native predictions."""
    modes = {}
    inputs = {}
    for r in rows:
        i, j = int(r["repeat"]), int(r["frame"])
        t = float(r["ms"])
        group = modes.setdefault(r["mode"], {})
        if (i, j) in group or i < 0 or j < 0 or not np.isfinite(t) or t <= 0:
            raise ValueError("invalid or duplicate measurement")
        identity = tuple(
            r[k]
            for k in (
                "sample",
                "type",
                "event",
                "width",
                "height",
                "left",
                "top",
                "box_w",
                "box_h",
                "rgb_sha256",
            )
        )
        if inputs.setdefault(j, identity) != identity:
            raise ValueError("different observations")
        coords = [r[k] for k in ("x", "y", "u", "v")]
        point = {"kind": "abstain"}
        if any(x not in ("", None) for x in coords):
            point = {
                "kind": "point",
                "pixel": [int(x) for x in coords[:2]],
                "xy": [float(x) for x in coords[2:]],
            }
        checked = click(
            point,
            [int(r[k]) for k in ("left", "top", "box_w", "box_h")],
            (int(r["height"]), int(r["width"])),
        )
        if int(r["hit"]) != checked["hit"]:
            raise ValueError("incorrect click score")
        group[i, j] = (r, checked, t)
    if "native" not in modes or len(modes) < 2:
        raise ValueError("missing native baseline or candidate")
    native = modes["native"]
    passes = 1 + max(k[0] for k in native)
    if len(inputs) < 2 or len(native) != passes * len(inputs) or max(inputs) + 1 != len(inputs):
        raise ValueError("incomplete reference stream")
    if any(group.keys() != native.keys() for group in modes.values()):
        raise ValueError("unpaired clicks")
    initial = sorted(modes, key=lambda name: int(modes[name][0, 0][0]["position"]))
    if initial[0] != "native":
        raise ValueError("expected native first on the initial observation")
    for i, j in native:
        for pos, name in enumerate(order(initial, j, i)):
            if int(modes[name][i, j][0]["position"]) != pos:
                raise ValueError("unexpected execution order")
    warm = [k for k in native if k[1] > 0]
    first = [k for k in native if k[1] == 0]
    report = []
    for name, group in modes.items():
        sample = [group[k][2] for k in warm]
        points = [
            k
            for k, (_, p, _) in group.items()
            if p["x"] is not None and native[k][1]["x"] is not None
        ]
        report.append(
            {
                "mode": name,
                "frames": len(group),
                "hits": sum(p["hit"] for _, p, _ in group.values()),
                "abstain": sum(p["x"] is None for _, p, _ in group.values()),
                "exact": sum(p == native[k][1] for k, (_, p, _) in group.items()),
                "paired_points": len(points),
                "same_pixel": sum(
                    all(group[k][1][c] == native[k][1][c] for c in ("x", "y")) for k in points
                ),
                "max_pixel_shift": max(
                    (
                        float(np.hypot(*(group[k][1][c] - native[k][1][c] for c in ("x", "y"))))
                        for k in points
                    ),
                    default=None,
                ),
                "disabled": sum(bool(r["disabled"]) for r, _, _ in group.values()),
                "verified": sum(int(r["verified"]) for r, _, _ in group.values()),
                "identical": sum(r["path"] == "identical" for r, _, _ in group.values()),
                "partial": sum(r["path"] == "partial" for r, _, _ in group.values()),
                "first_mean_ms": float(np.mean([group[k][2] for k in first])),
                "warm_mean_ms": float(np.mean(sample)),
                "warm_p50_ms": float(np.median(sample)),
                "warm_p95_ms": float(np.percentile(sample, 95)),
                "warm_speedup": sum(native[k][2] for k in warm) / sum(sample),
                "total_speedup": sum(t for _, _, t in native.values())
                / sum(t for _, _, t in group.values()),
            }
        )
    return report


def run(args):
    import torch
    import transformers

    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=False)
    meta = {
        "edgedive": __version__,
        "command": vars(args),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(),
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
    }
    (folder / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")

    def source():
        return screens(
            Path(args.dataset), args.platform, args.resolution, args.limit, args.workload
        )

    _, label, _, rgb = next(source())
    agent = GUIActor.load(args.model, "cuda", label["instruction"])
    agent.infer(rgb)
    modes = ["native", *args.modes]
    path = folder / "clicks.csv"
    with path.open("x", newline="") as f:
        writer = None
        for repeat in range(args.repeats):
            for row in replay(agent, source(), modes, repeat, args.verify):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                if row["position"] == len(modes) - 1:
                    f.flush()
                    if row["frame"] % 5 == 0:
                        print("pass", repeat, "frame", row["frame"], flush=True)
    with path.open() as f:
        return summarize(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("report", help="rescore clicks and compare with native")
    check.add_argument("csv", type=Path)
    cmd = commands.add_parser("run", help="replay RGB observations through GUI-Actor")
    cmd.add_argument("--dataset", required=True)
    cmd.add_argument("--model", required=True)
    cmd.add_argument("--out", required=True)
    cmd.add_argument("--platform", choices=("desktop", "web", "mobile"), default="desktop")
    cmd.add_argument(
        "--resolution", type=int, nargs=2, default=[960, 540], metavar=("WIDTH", "HEIGHT")
    )
    cmd.add_argument("--workload", choices=("screens", "stream"), default="screens")
    cmd.add_argument("--limit", type=int, help="first N matching annotations")
    cmd.add_argument("--modes", nargs="+", choices=MODES, default=["host", "layout", "graph"])
    cmd.add_argument("--repeats", type=int, default=1)
    cmd.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        if (
            (args.limit is not None and args.limit < 2)
            or args.repeats < 1
            or len(set(args.modes)) != len(args.modes)
        ):
            parser.error("need unique modes, at least two samples and one pass")
        report = run(args)
        (Path(args.out) / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    else:
        with args.csv.open() as f:
            report = summarize(csv.DictReader(f))
    for row in report:
        print(json.dumps(row, allow_nan=False))
    if any(x["disabled"] or x["exact"] != x["frames"] for x in report):
        raise SystemExit("disabled optimization or click drift")


if __name__ == "__main__":
    main()
