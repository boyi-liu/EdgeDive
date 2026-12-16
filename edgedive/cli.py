"""Command-line replay harness."""

import argparse
import json

from . import __version__
from .backends import Qwen, Reference
from .replay import record
from .sources import synthetic, video


def main(argv=None):
    parser = argparse.ArgumentParser(prog="edgedive")
    parser.add_argument("--version", action="version", version=__version__)
    cmd = parser.add_subparsers(required=True).add_parser("bench")
    cmd.add_argument("--out", required=True, help="new directory for this run")
    src = cmd.add_mutually_exclusive_group()
    src.add_argument("--scenario", choices=("gui", "robot"), default="gui")
    src.add_argument("--video", help="local video file")
    cmd.add_argument("--fps", type=float)
    cmd.add_argument("--frames", type=int, default=60)
    cmd.add_argument("--size", type=int, default=224)
    cmd.add_argument("--seed", type=int, default=7)
    cmd.add_argument("--backend", choices=("reference", "qwen", "mini"), default="reference")
    cmd.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    cmd.add_argument("--model", help="local Qwen2.5-VL checkpoint directory")
    cmd.add_argument("--prompt", default="Describe the visible target in one sentence.")
    cmd.add_argument("--tokens", type=int, default=16)
    cmd.add_argument("--window-cache", action="store_true")
    args = parser.parse_args(argv)
    if min(args.frames, args.tokens) < 1:
        parser.error("frames and tokens must be positive")
    try:
        if args.video:
            frames = video(args.video, args.frames, args.fps)
        else:
            frames = synthetic(
                args.frames,
                30 if args.fps is None else args.fps,
                args.size,
                args.scenario,
                args.seed,
            )
        if args.backend == "qwen":
            if not args.model:
                parser.error("qwen requires --model")
            backend = Qwen(args.model, args.device, args.prompt, args.tokens, args.window_cache)
        elif args.backend == "mini":
            from .windows import MiniVision

            backend = MiniVision(args.device, args.window_cache, args.seed)
        elif args.window_cache:
            parser.error("window cache requires mini or qwen")
        else:
            backend = Reference()
        print(json.dumps(record(args.out, vars(args), backend, frames), indent=2))
    except (ValueError, OSError, ImportError) as e:
        parser.error(str(e))
