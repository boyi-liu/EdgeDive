# Changelog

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
