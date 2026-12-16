# EdgeDive

[![test](https://github.com/boyi-liu/EdgeDive/actions/workflows/test.yml/badge.svg)](https://github.com/boyi-liu/EdgeDive/actions/workflows/test.yml)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**How old is the observation when an agent finishes its decision?** EdgeDive replays RGB streams at a specified capture rate, measures inference, and keeps the queueing delay visible. The initial target is a shared-memory edge device. A CUDA server is useful for checking the algorithms separately.

## Quick start

Use Python 3.10 or newer in a virtual environment.

```bash
git clone https://github.com/boyi-liu/EdgeDive.git
cd EdgeDive
python -m pip install -e .
edgedive bench --scenario gui --frames 60 --out runs/first
```

This smoke test uses a generated RGB stream and a channel mean. It checks the measurement pipeline. For real inference with a local Qwen2.5-VL checkpoint and a video, use the optional dependencies.

```bash
python -m pip install -e '.[qwen,video]'
edgedive bench --video sample.mp4 --backend qwen --model ./checkpoints/Qwen2.5-VL-3B-Instruct \
  --device cuda --frames 30 --tokens 8 --out runs/qwen
```

The model receives one RGB observation per request. It uses local safetensors, greedy decoding and no conversation history. Set a suitable device and image resolution for the available memory. Prompts and outputs may contain private data. Keep runs local.

## Reading a run

* `config.json` records the runtime, input parameters and backend.
* `frames.jsonl` contains frame index, capture time, service start, measured inference duration, age at completion and output.
* `summary.json` reports median and P95 latency. Input bytes count decoded RGB payload only.

Replay uses a virtual capture clock. Frame arrival times follow the declared FPS or the file's nominal FPS. The inference call includes preprocessing and host-visible results. File decoding, model loading and trace I/O are excluded. Cold first inference is included. A long queue increases observation age even at a stable service time. See [measurement protocol](docs/measurement.md).

## Roadmap

| Version | Capability |
| --- | --- |
| v0.1 | Timestamped replay, Qwen2.5-VL baseline and per-frame traces |
| v0.2 | Incremental visual encoding and cache accounting |
| v0.3 | Bandwidth and freshness scheduling |
| v0.4 | GUI and robot observation adapters |
| v1.0 | Portable live runtime and release validation |

Run `python -m unittest discover -v` from this checkout. EdgeDive code uses the [MIT license](LICENSE). External model weights and datasets retain their own terms.

## Try local window reuse

```bash
python -m pip install -e '.[qwen]'
edgedive bench --backend mini --scenario gui --frames 16 --window-cache --out runs/windows
```

The mini backend runs a seeded, randomly initialized Qwen2.5 vision transformer. Use it for architecture and equivalence checks only. Use dimensions divisible by 16. Add `--window-cache` to a Qwen run to apply the same mechanism to trained weights. Compare with the same invocation without the flag. See [cache semantics](docs/cache.md).

## Compare admission policies

```bash
for policy in fifo stride latest budget; do
  edgedive bench --scenario robot --frames 120 --policy "$policy" \
    --bandwidth-gbps 5 --pass-bytes 300000000 --out "runs/$policy"
done
```

This example simulates a 300 MB per-call charge for the lightweight reference backend. The budget is in decimal GB/s. Inspect `reasons`, `max_capture_gap_ms`, `dropped` and `p95_age_ms` together. A missing output is a skipped inference. Read the [accounting assumptions](docs/measurement.md#admission-policies) before interpreting a comparison.

## GUI and robot adapters

```bash
edgedive bench --backend marker-gui --scenario gui --frames 16 --out runs/points
edgedive bench --backend marker-robot --scenario robot --frames 16 --out runs/chunks
```

These two fixtures find the centroid of a red square. The first returns a point and the second returns a normalized image displacement. For trained policies see the [GUI-Actor and StarVLA guide](docs/agents.md). The adapters emit predictions to the caller. They have no desktop or hardware actuator.
