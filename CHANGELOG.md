# Changelog

## v1.3.1

* Exercise both successful and rejected window calibration on CPUs with different numerical kernels. Test pricing and partial updates with a deterministic local prefix while checking the original random model against native vision. Run both CI environments independently. Inference and the v1.3 measurements are unchanged.

## v1.3.0

* Share the `VisionAgent` interface, seven fast vision modes, snapshot lifecycle and optional embedding verification across GUI-Actor and StarVLA. Native inference remains the default.
* Support both masked and split Qwen2.5-VL SDPA implementations. Count the cached attention masks in snapshot memory. Add independent `gui` and `qwen` test environments.
* Add a [GUI grounding benchmark](docs/results/v1.3/README.md) with a host-offset control, per-observation timings, pixel agreement and annotated target scoring. Recheck StarVLA on the same 577 observations as v1.2.

## v1.2.0

* Add opt-in single-view StarVLA fast paths for cached SDPA layouts, calibrated dynamic window groups, measured cache cost prediction, fused Q/K rotary embedding and CUDA Graph replay. Native inference remains the default.
* Add `--verify-vision` to compare changed embeddings before action prediction and fall back to the native result on drift. See the [mode guide](docs/performance.md).
* Add an interleaved benchmark with paired action checks, a NumPy-only latency report and [shared A100 results](docs/results/v1.2/README.md) that separate setup costs from steady-state inference.

## v1.1.0

* StarVLA now calibrates token counts against native local activations. Its `--window-cache` option verifies every partial embedding before action prediction and falls back to native vision on a mismatch. This changes its cost relative to v1.0. Other backends retain their original window behavior.
* Add `--calibrated-cache` for experimental StarVLA updates without the second vision pass. Add a paired action suite with per-input hashes and exact chunk checks.
* Add CUDA event measurements for an independent streaming probe, with optional concurrent StarVLA calls. Add single-frame Nsight Compute collection, raw CSV parsing and explicit missing-data reports.
* Publish [A100 results](docs/results/v1.1/README.md) for recorded LIBERO demonstrations and synthetic motion. Direct HBM counters were restricted on the test host.

## v1.0.0

* Run a bounded live producer with files, fixtures or an explicitly selected camera. Optionally retain one short visual event.
* Use identical-input reuse or experimental window updates on Qwen2.5-VL, GUI-Actor and StarVLA Qwen-OFT. Keep the full patch projection shape to reduce numerical drift on CUDA.
* Compare matched point and action traces. The [A100 evaluation](docs/results/README.md) reports both the observed latency changes and the downstream differences with window reuse.
* Reproduce window and scheduling sweeps, concurrent video conversion and event retention checks. Add CPU vision tests to CI.

## v0.4.0

Added GUI-Actor and StarVLA integration adapters plus offline markers for output contract checks.

## v0.3.0

Added four admission policies, logical-byte budgets, scene and gap overrides, and a reason for every dropped frame.

## v0.2.0

Added single-snapshot window reuse before global attention, a small Qwen vision fixture and dense equivalence checks.

## v0.1.0

Added offline replay, timestamped JSONL output, deterministic fixtures, video decoding and a local Qwen2.5-VL baseline.
