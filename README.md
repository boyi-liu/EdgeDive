<h1 align="center"><img src="docs/assets/edgedive.svg" alt="EdgeDive" width="100%"></h1>

<p align="center">
  <strong>Streaming visual inference and benchmarking for GUI agents and robots</strong>
</p>

<p align="center">
  <a href="https://github.com/boyi-liu/EdgeDive/releases/latest"><img alt="GitHub release" src="https://img.shields.io/github/v/release/boyi-liu/EdgeDive?color=0d8979"></a>
  <a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-326891"></a>
  <a href="https://github.com/boyi-liu/EdgeDive/actions/workflows/test.yml"><img alt="Core tests" src="https://github.com/boyi-liu/EdgeDive/actions/workflows/test.yml/badge.svg"></a>
  <a href="https://github.com/boyi-liu/EdgeDive/actions/workflows/vision.yml"><img alt="Vision tests" src="https://github.com/boyi-liu/EdgeDive/actions/workflows/vision.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-416181"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a><br>
  <a href="#quick-start">Quick start</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#examples">Examples</a> · <a href="#documentation">Documentation</a>
</p>

At 30 FPS, six frames arrive during a 200 ms inference call. **Which frame should the agent see next?**

EdgeDive is a Python runtime for streaming inference on devices with limited memory bandwidth. Replay a video with different byte budgets and frame selection policies. Track how old each image is when the model responds, which events reach it, and whether reusing visual features changes its actions.

![An RGB stream passes through frame selection and optional vision reuse. EdgeDive records text, click coordinates or action sequences.](docs/assets/pipeline.svg)

## Quick start

Start in a Python 3.10+ virtual environment. The core package only requires NumPy. This 16-frame desktop replay needs no model weights, camera or GPU.

```bash
git clone https://github.com/boyi-liu/EdgeDive.git
cd EdgeDive
python -m pip install -e .
edgedive bench --scenario gui --backend marker-gui --frames 16 --out runs/points
```

The first line of `runs/points/frames.jsonl` gives the red square’s center in the `output` field. `xy` holds normalized coordinates and `pixel` holds the position in the 224 × 224 image.

```json
{
  "kind": "point",
  "xy": [0.1875, 0.5625],
  "pixel": [42, 126]
}
```

Each run needs a fresh output directory. The adapters return predictions only. They never click or drive hardware.

| File | What to inspect |
| --- | --- |
| `config.json` | Input, model, clock and scheduling settings |
| `frames.jsonl` | Frame timestamps, admission decisions, cache activity and predictions |
| `summary.json` | `p95_age_ms` alongside `processed`, `dropped` and `max_capture_gap_ms` |

**Observation age** starts at capture and ends when the prediction is ready. A low age can hide missed events. In the [single-frame notification experiment](docs/results/README.md#what-latency-alone-hides), holding events for 250 ms let the model see the flash in 3/3 runs, up from 0/3. Median P95 age rose from 281 to 527 ms.

## Benchmarks

### StarVLA · Did the actions change?

On a shared A100, both v1.1 cache modes matched **577 of 577** native action sequences across three synthetic streams and three recorded LIBERO demonstrations. Each match required all 56 normalized values in the 8 × 7 sequence to agree exactly. The original v1.0 window algorithm matched 13 of 577.

![Each cache mode used 368 partial updates, 203 full refreshes and 6 calibrations. In the three LIBERO recordings, guarded mode took longer than native inference.](docs/assets/starvla-v1.1.svg)

Guarded mode checks every partial update with an extra vision pass. Calibrated mode skips that pass after calibration. On episode 1000, the median fell from **246.24 to 217.98 ms**. The other two recordings stayed close to native latency. With one pass per mode and varying GPU load, these timings cannot establish a general speedup. The offline comparison measures numerical agreement only. Robot task success remains untested.

[Full-size chart](docs/assets/starvla-v1.1.svg) · [Experiment and reproduction commands](docs/results/v1.1/README.md) · [Action data](docs/results/v1.1/actions.csv) · [Clip manifest](docs/results/v1.1/episodes.csv)

### Qwen2.5-VL · When did reuse help?

| Synthetic stream | Full inference | Window reuse | Exact text matches |
| --- | ---: | ---: | ---: |
| Sparse UI changes | 271.82 ms | **153.73 ms** | 48/48 |
| Continuous motion | 282.26 ms | **252.07 ms** | 48/48 |

The sparse stream contains many repeated frames, so it can reuse entire embeddings. The [v1.0 trial](docs/results/README.md#local-window-reuse) used Qwen2.5-VL-3B-Instruct, 320 × 320 inputs and FIFO on a shared A100. Each run processed 16 frames. The table reports the median of three per-run P50 service times. Short answers alone cannot establish action agreement.

## Examples

<details>
<summary><strong>Schedule a live stream under a byte budget</strong></summary>

```bash
edgedive bench --scenario robot --live --policy budget --frames 60 \
  --pass-bytes 300000000 --bandwidth-gbps 5 \
  --event-threshold 0.01 --event-hold-ms 250 --out runs/live
```

This uses the lightweight reference backend. The scheduler charges 300 MB plus decoded RGB bytes per admitted call against a soft 5 GB/s budget. This setting controls frame selection. Physical memory traffic requires a separate measurement.

Offline replay uses a virtual clock and supports `fifo`, `stride`, `latest` and `budget`. Live mode supports `latest` and `budget`, with one pending image and an optional event slot. To use a camera, install the `video` extra and replace `--scenario robot` with `--camera 0`.

</details>

<details>
<summary><strong>Compare visual reuse on CPU, Apple MPS or NVIDIA CUDA</strong></summary>

```bash
python -m pip install -e '.[qwen,video]'
edgedive bench --backend mini --scenario gui --frames 16 \
  --window-cache --out runs/mini
```

`mini` is a randomly initialized vision transformer for functional checks. CPU is the default. Add `--device mps` on Apple Silicon or `--device cuda` on NVIDIA. The Apple GPU checks cover functionality only.

For a trained model, set `QWEN` to a local Qwen2.5-VL-3B-Instruct directory and supply a recording. Each request receives one image.

```bash
edgedive bench --video sample.mp4 --backend qwen --model "$QWEN" \
  --device cuda --frames 30 --tokens 8 --out runs/dense
edgedive bench --video sample.mp4 --backend qwen --model "$QWEN" \
  --device cuda --frames 30 --tokens 8 --identical-cache --out runs/reuse
```

</details>

<details>
<summary><strong>Validate GUI-Actor points and StarVLA action sequences</strong></summary>

Start with the [agent setup guide](docs/agents.md). Use separate upstream environments for GUI-Actor and StarVLA. Choose one cache option per run.

| Option | Behavior |
| --- | --- |
| `--identical-cache` | Reuse the visual embedding when the preprocessed input matches exactly. |
| `--window-cache` | Refresh changed windows. StarVLA verifies each partial embedding against native vision and falls back on a mismatch. Other backends omit this check. |
| `--calibrated-cache` | StarVLA only. Calibrate per layout, then skip per-update verification. Recheck accuracy on your target inputs. |

Use `python -m edgedive.action_suite` for a paired StarVLA trial. If you already have two runs that processed every frame with the same model, input and prompt, compare their traces. The command reports per-frame errors and exits nonzero on a mismatch.

```bash
python -m edgedive.compare runs/robot-dense runs/robot-calibrated
```

</details>

<details>
<summary><strong>Measure effective bandwidth and inspect DRAM counters</strong></summary>

```bash
python -m pip install -e '.[torch]'
python -m edgedive.bandwidth --out runs/bw --mib 256 --passes 2 --repeats 3
```

The [CUDA probe](docs/bandwidth.md) times a separate FP32 streaming kernel. Median effective bandwidth was **1,733 GB/s** alone and **1,725 GB/s** during StarVLA calls. The probe cannot tell you how many HBM bytes the model transferred.

With the `qwen` extra and Nsight Compute access, profile a single request. The shared A100 denied counter access, so the [published report](docs/results/v1.1/counters.json) keeps hardware measurements null.

```bash
python -m edgedive.counters profile --out runs/counters --frame 1 -- \
  --backend mini --size 320 --scenario robot --window-cache
```

</details>

## Documentation

[Measurement protocol](docs/measurement.md) · [Vision cache](docs/cache.md) · [Agent adapters](docs/agents.md) · [Bandwidth](docs/bandwidth.md) · [Changelog](CHANGELOG.md)

For a contribution, follow the [development guide](CONTRIBUTING.md) and run `python -m unittest discover -v`. When [reporting a problem](https://github.com/boyi-liu/EdgeDive/issues), include the backend, device, version and a minimal reproduction. Keep raw traces, private screens and prompts local.

EdgeDive is [MIT licensed](LICENSE). External checkpoints and datasets retain their own terms.
