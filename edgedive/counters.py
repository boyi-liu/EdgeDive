"""Read Nsight Compute DRAM counters for a single CUDA inference request."""

import argparse
import csv
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

METRICS = ("dram__bytes_read.sum", "dram__bytes_write.sum", "gpu__time_duration.sum")


class ProfileFrame:
    """Bracket a single FIFO request, leaving model load and warm-up outside the range."""

    def __init__(self, backend, device, frame):
        self.backend, self.device, self.frame = backend, device, frame
        self.name = backend.name
        self.calls = 0

    def infer(self, rgb):
        import torch

        self.calls += 1
        if self.calls != self.frame + 1:
            return self.backend.infer(rgb)
        with torch.cuda.device(self.device):
            torch.cuda.synchronize()
            with torch.cuda.profiler.profile():
                result = self.backend.infer(rgb)
                torch.cuda.synchronize()
        return result


def _base_number(value):
    value = value.strip()
    if not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", value):
        raise ValueError("missing or malformed counter value")
    number = float(value.replace(",", ""))
    if not math.isfinite(number):
        raise ValueError("nonfinite metric")
    return number


def parse_raw(text):
    """Require a complete raw page in base units. A missing metric is never a zero."""
    if "ERR_NVGPUCTRPERM" in text:
        raise PermissionError("ERR_NVGPUCTRPERM")
    if "==ERROR==" in text:
        raise ValueError("profiler reported an error")
    columns = units = None
    totals = [0.0] * 3
    count = 0
    for row in csv.reader(io.StringIO(text), strict=True):
        if not row or row[0].startswith("=="):
            continue
        if row[0] == "ID":
            columns = [row.index(key) for key in METRICS]
            units = None
            continue
        if columns is None:
            continue
        if len(row) <= max(columns):
            raise ValueError("truncated counter row")
        values = [row[i] for i in columns]
        if units is None:
            units = [s.strip().lower() for s in values]
            if any(u not in ("byte", "bytes", "b") for u in units[:2]) or units[2] not in (
                "nsecond",
                "ns",
                "nanosecond",
            ):
                raise ValueError("expected byte and nanosecond base units")
            continue
        if not row[0].isdigit():
            raise ValueError("unexpected profiler record")
        r, w, ns = map(_base_number, values)
        if ns <= 0:
            raise ValueError("invalid kernel duration")
        for i, value in enumerate((r, w, ns)):
            totals[i] += value
        count += 1
    if not count or units is None:
        raise ValueError("no complete kernel records")
    read, written, ns = totals
    return {
        "source": "ncu",
        "status": "measured",
        "kernels": count,
        "read_bytes": read,
        "write_bytes": written,
        "kernel_duration_sum_ns": ns,
        "kernel_dram_gbps": (read + written) / ns,
    }


def unavailable(reason):
    return {
        "source": "ncu",
        "status": reason,
        "kernels": None,
        "read_bytes": None,
        "write_bytes": None,
        "kernel_duration_sum_ns": None,
        "kernel_dram_gbps": None,
    }


def profile(root, frame, args):
    root.mkdir(parents=True, exist_ok=False)
    profiler = shutil.which("ncu")
    if not profiler:
        return unavailable("ncu_missing")
    raw = root / "raw.csv"
    log = root / "profiler.log"
    cmd = [profiler]
    # Debian packages can store sections separately from the CLI binary.
    sections = Path("/usr/lib/nsight-compute/sections")
    if profiler == "/usr/bin/ncu" and sections.is_dir():
        cmd += ["--section-folder", str(sections)]
    # A restricted driver can reject even metric enumeration. Check before
    # injecting the profiler into Python or loading a multi-GB checkpoint.
    env = dict(os.environ, LC_ALL="C")
    query = cmd + [
        "--query-metrics",
        "--devices",
        "0",
        "--query-metrics-mode",
        "suffix",
        "--metrics",
        ",".join(m.removesuffix(".sum") for m in METRICS),
    ]
    (root / "query.json").write_text(json.dumps(query, indent=2) + "\n")
    query_log = root / "query.log"
    with query_log.open("w") as f:
        subprocess.run(query, stdout=f, stderr=subprocess.STDOUT, env=env, check=False)
    if "ERR_NVGPUCTRPERM" in query_log.read_text(errors="replace"):
        return unavailable("permission_denied")
    cmd += [
        "--profile-from-start",
        "off",
        "--cache-control",
        "none",
        "--clock-control",
        "none",
        "--apply-rules",
        "no",
        "--csv",
        "--page",
        "raw",
        "--print-units",
        "base",
        "--metrics",
        ",".join(METRICS),
        "--log-file",
        str(raw),
        sys.executable,
        "-m",
        "edgedive",
        "bench",
        *args,
        "--device",
        "cuda",
        "--policy",
        "fifo",
        "--frames",
        str(frame + 1),
        "--profile-frame",
        str(frame),
        "--out",
        str(root / "target"),
    ]
    (root / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    with log.open("w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=False)
    text = raw.read_text(errors="replace") if raw.exists() else ""
    logs = log.read_text(errors="replace")
    if "ERR_NVGPUCTRPERM" in text or "ERR_NVGPUCTRPERM" in logs:
        return unavailable("permission_denied")
    if "cudaGetDeviceCount" in logs and "Error 36:" in logs:
        return unavailable("cuda_api_unsupported")
    if p.returncode or "==ERROR==" in logs or not (root / "target/summary.json").is_file():
        return unavailable("profile_failed")
    try:
        return parse_raw(text)
    except (csv.Error, ValueError):
        return unavailable("invalid_counters")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="cmd", required=True)
    commands.add_parser("parse").add_argument("csv", type=Path)
    p = commands.add_parser("profile")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--frame", type=int, default=1, help="zero-based FIFO frame to measure")
    p.add_argument("bench", nargs=argparse.REMAINDER, help="pass bench options after --")
    args = cli.parse_args()
    if args.cmd == "parse":
        try:
            result = parse_raw(args.csv.read_text())
        except (ValueError, OSError, csv.Error) as error:
            cli.error(str(error))
    else:
        if args.frame < 0 or not args.bench or args.bench[0] != "--":
            cli.error("use a nonnegative frame and provide bench options after --")
        result = profile(args.out, args.frame, args.bench[1:])
        (args.out / "counters.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["status"] != "measured":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
