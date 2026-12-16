"""Command-line replay harness."""

import argparse
import json

from . import __version__
from .backends import Qwen, Reference
from .replay import record
from .schedule import Policy
from .sources import camera, synthetic, video
from .vision import FAST_MODES


def main(argv=None):
    parser = argparse.ArgumentParser(prog="edgedive")
    parser.add_argument("--version", action="version", version=__version__)
    cmd = parser.add_subparsers(required=True).add_parser("bench")
    cmd.add_argument("--out", required=True, help="new directory for this run")
    src = cmd.add_mutually_exclusive_group()
    src.add_argument("--scenario", choices=("gui", "robot"), default="gui")
    src.add_argument("--video", help="local video file")
    src.add_argument("--camera", type=int, help="explicitly open a camera by index in live mode")
    cmd.add_argument("--live", action="store_true", help="run a paced or real camera producer")
    cmd.add_argument("--fps", type=float)
    cmd.add_argument("--frames", type=int, default=60)
    cmd.add_argument("--size", type=int, default=224)
    cmd.add_argument("--seed", type=int, default=7)
    cmd.add_argument(
        "--backend",
        choices=("reference", "qwen", "mini", "gui-actor", "starvla", "marker-gui", "marker-robot"),
        default="reference",
    )
    cmd.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    cmd.add_argument(
        "--profile-frame", type=int, help="bracket a zero-based CUDA FIFO frame for profiling"
    )
    cmd.add_argument("--model", help="local checkpoint directory or StarVLA checkpoint file")
    cmd.add_argument("--prompt", default="Describe the visible target in one sentence.")
    cmd.add_argument("--tokens", type=int, default=16)
    reuse = cmd.add_mutually_exclusive_group()
    reuse.add_argument(
        "--identical-cache",
        action="store_true",
        help="reuse visual embeddings only for identical preprocessed inputs",
    )
    reuse.add_argument(
        "--window-cache",
        action="store_true",
        help="partial updates, checked against native vision on StarVLA only",
    )
    reuse.add_argument(
        "--calibrated-cache",
        action="store_true",
        help="StarVLA only, calibrate once per layout and skip per-update verification",
    )
    reuse.add_argument(
        "--fast-vision",
        choices=FAST_MODES,
        help="opt in to calibrated GUI-Actor or StarVLA SDPA acceleration, see docs/performance.md",
    )
    cmd.add_argument(
        "--verify-vision",
        action="store_true",
        help="check each fast update against native vision and fall back on mismatch",
    )
    cmd.add_argument("--base-vlm", help="local StarVLA base model directory")
    cmd.add_argument("--policy", choices=("fifo", "latest", "stride", "budget"), default=None)
    cmd.add_argument("--stride", type=int, default=2)
    cmd.add_argument(
        "--bandwidth-gbps", type=float, default=1.0, help="logical GB/s budget (decimal bytes)"
    )
    cmd.add_argument(
        "--pass-bytes",
        type=int,
        default=None,
        help="set logical bytes per call instead of parameter bytes",
    )
    cmd.add_argument("--max-gap-ms", type=float, default=200.0)
    cmd.add_argument("--event-threshold", type=float, default=0.08)
    cmd.add_argument(
        "--event-hold-ms",
        type=float,
        default=0.0,
        help="retain one salient observation under budget scheduling",
    )
    args = parser.parse_args(argv)
    if args.fast_vision and args.backend not in ("gui-actor", "starvla"):
        parser.error("--fast-vision requires GUI-Actor or StarVLA")
    if args.verify_vision and not args.fast_vision:
        parser.error("--verify-vision requires --fast-vision")
    cache = "identical" if args.identical_cache else args.window_cache
    if args.calibrated_cache:
        if args.backend != "starvla":
            parser.error("--calibrated-cache requires StarVLA")
        cache = "calibrated"
    args.policy = args.policy or ("latest" if args.live else "fifo")
    if args.profile_frame is not None and (
        not args.device.startswith("cuda")
        or args.live
        or args.policy != "fifo"
        or args.backend not in ("mini", "qwen", "starvla", "gui-actor")
        or not 0 <= args.profile_frame < args.frames
    ):
        parser.error("profiling needs an in-range CUDA inference frame under offline FIFO")
    if args.live and args.policy not in ("budget", "latest"):
        parser.error("live mode supports latest or budget")
    if args.camera is not None and (not args.live or args.camera < 0 or args.fps is not None):
        parser.error("choose --live with a nonnegative camera index and no FPS override")
    if args.base_vlm and args.backend != "starvla":
        parser.error("--base-vlm applies to StarVLA only")
    if min(args.frames, args.tokens) < 1:
        parser.error("frames and tokens must be positive")
    try:
        if args.camera is not None:
            frames = camera(args.camera, args.frames)
        elif args.video:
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
            backend = Qwen(args.model, args.device, args.prompt, args.tokens, cache)
        elif args.backend == "mini":
            from .windows import MiniVision

            backend = MiniVision(args.device, cache, args.seed)
        elif args.backend in ("gui-actor", "starvla"):
            from .agents import GUIActor, StarVLA

            if not args.model:
                parser.error("an agent requires --model with a local checkpoint")
            if args.backend == "gui-actor":
                backend = GUIActor.load(
                    args.model,
                    args.device,
                    args.prompt,
                    cache,
                    fast_vision=args.fast_vision,
                    verify_vision=args.verify_vision,
                )
            else:
                backend = StarVLA.load(
                    args.model,
                    args.device,
                    args.prompt,
                    cache,
                    args.base_vlm,
                    fast_vision=args.fast_vision,
                    verify_vision=args.verify_vision,
                )
        elif cache:
            parser.error("visual reuse requires a Qwen vision backend")
        elif args.backend.startswith("marker-"):
            from .agents import Marker

            backend = Marker(robot=args.backend == "marker-robot")
        else:
            backend = Reference()
        weights = getattr(backend, "model", getattr(backend, "vision", None))
        if args.pass_bytes is None:
            args.pass_bytes = (
                0
                if weights is None
                else sum(p.numel() * p.element_size() for p in weights.parameters())
            )
        policy = Policy(
            args.policy,
            args.bandwidth_gbps,
            args.pass_bytes,
            args.max_gap_ms,
            args.stride,
            args.event_threshold,
            args.event_hold_ms,
        )
        if args.profile_frame is not None:
            from .counters import ProfileFrame

            backend = ProfileFrame(backend, args.device, args.profile_frame)
        print(
            json.dumps(
                record(
                    args.out,
                    vars(args),
                    backend,
                    frames,
                    policy,
                    live=args.live,
                    pace=args.camera is None,
                ),
                indent=2,
            )
        )
        if args.profile_frame is not None and backend.calls <= args.profile_frame:
            parser.error("source ended before the requested profiling frame")
    except (ValueError, OSError, ImportError) as e:
        parser.error(str(e))
