# EdgeDive

[![Core tests](https://github.com/boyi-liu/EdgeDive/actions/workflows/test.yml/badge.svg)](https://github.com/boyi-liu/EdgeDive/actions/workflows/test.yml)
[![Vision tests](https://github.com/boyi-liu/EdgeDive/actions/workflows/vision.yml/badge.svg)](https://github.com/boyi-liu/EdgeDive/actions/workflows/vision.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[简体中文](README.zh-CN.md) · [v1.1 results](docs/results/v1.1/README.md) · [Releases](https://github.com/boyi-liu/EdgeDive/releases)

**How old is the image by the time an agent makes a decision?** EdgeDive is a Python runtime and benchmark for streaming visual inference on memory-constrained devices. It lets you control which frames reach the model, reuse visual features and check whether predictions change.

A desktop agent and a robot policy can share the same RGB input, scheduler, vision cache and trace format. The adapters return predictions only.

```text
RGB stream  →  bounded queue  →  frame selection  →  vision encoder  →  text / point / action chunk
                latest + event    byte budget         optional reuse
```

## Run without weights

Use Python 3.10+ in a virtual environment. The core depends only on NumPy.

```bash
git clone https://github.com/boyi-liu/EdgeDive.git
cd EdgeDive
python -m pip install -e .
edgedive bench --scenario gui --backend marker-gui --frames 16 --out runs/points
edgedive bench --scenario robot --live --policy budget --pass-bytes 300000000 \
  --bandwidth-gbps 5 --frames 60 --out runs/live
```

The first command locates a synthetic red square. The second paces a 30 FPS stream and charges the reference backend 300 MB per admitted call plus RGB bytes. The budget is a scheduling model in decimal GB/s. It does not measure DRAM bandwidth.

Each run creates a new directory with `config.json`, `frames.jsonl` and `summary.json`. Read `p95_age_ms` together with `processed`, `dropped` and `max_capture_gap_ms`. A model can deliver fresh observations while missing a short event.

## GUI-Actor and StarVLA share one vision interface in v1.3

Both adapters now support `--fast-vision`, `--verify-vision` and the same seven policies. On 109 distinct 960 × 540 Windows screenshots from ScreenSpot-v2, GUI-Actor hit **96/109** targets with both native and optimized vision. Every predicted point and pixel matched, including the misses.

On one shared A100, `graph` averaged **373.69 ms** after the first call. That was 9.63× faster than the pinned masked SDPA implementation and **1.18×** faster than moving the window boundaries to the CPU. Including setup, those ratios were 8.52× and 1.04×. These results depend on the SDK and GPU load. The timing run omitted per-update verification.

[Shared interface](docs/performance.md) · [Click accuracy, latency, masks and reproduction](docs/results/v1.3/README.md)

```bash
python -m edgedive.grounding report docs/results/v1.3/desktop.csv
```

## StarVLA v1.2 · How much faster is inference?

On the shared A100, `--fast-vision graph` reduced mean steady-state policy time from **258.7 to 129.2 ms** (2.00× native, 1.82× v1.1 calibrated). Including setup on 19-frame streams, `--fast-vision layout` was fastest at 1.67× native. All seven modes matched 577/577 native action chunks on the evaluation set. Timing excludes the extra native pass enabled by `--verify-vision`. Use that check on new inputs.

[Choose a mode](docs/performance.md) · [A100 comparisons and CSV files](docs/results/v1.2/README.md)

```bash
python -m edgedive.latency docs/results/v1.2/latency.csv
```

## Compare visual reuse

```bash
python -m pip install -e '.[qwen,video]'
edgedive bench --backend mini --scenario gui --size 224 --frames 16 \
  --window-cache --out runs/mini
```

The mini backend is a small, randomly initialized Qwen2.5 vision transformer for checking the algorithm. It runs on CPU by default. Use `--device mps` on an Apple GPU or `--device cuda` on NVIDIA. For a trained model, point `QWEN` to local Qwen2.5-VL-3B-Instruct weights and supply a video.

```bash
edgedive bench --video sample.mp4 --backend qwen --model "$QWEN" \
  --device cuda --frames 30 --tokens 8 --out runs/dense
edgedive bench --video sample.mp4 --backend qwen --model "$QWEN" \
  --device cuda --frames 30 --tokens 8 --identical-cache --out runs/reuse
```

| Control | Effect |
| --- | --- |
| `--live` | Pace file or fixture playback, or read an explicitly selected `--camera 0`. Keep one pending image. |
| `--policy` | Compare FIFO, stride, latest and budget offline. Live mode supports latest and budget. |
| `--event-hold-ms 250` | Under budget scheduling, reserve one additional slot for a short scene change. |
| `--identical-cache` | Reuse the visual embedding only on identical preprocessed inputs. |
| `--window-cache` | Refresh affected windows. On StarVLA, calibrate and compare each partial embedding with native vision before action prediction. Other models use experimental unchecked updates. |
| `--calibrated-cache` | StarVLA only. Calibrate per layout and omit per-update native verification. Check action error on your own inputs. |

Without `--live`, replay uses a virtual capture clock and measured inference durations. Each request uses one image. Check [measurement details](docs/measurement.md), [cache behavior](docs/cache.md) and [GUI-Actor and StarVLA setup](docs/agents.md) before comparing runs.

## Measure bandwidth on CUDA

```bash
python -m pip install -e '.[torch]'
python -m edgedive.bandwidth --out runs/bw --mib 256 --passes 2 --repeats 3
```

This measures the effective rate of an FP32 streaming kernel using CUDA events. It can also run alongside StarVLA inference. To measure DRAM traffic directly on a host with profiling access and the Qwen extra, run

```bash
python -m edgedive.counters profile --out runs/counters --frame 1 -- \
  --backend mini --size 320 --scenario robot --window-cache
```

The [bandwidth guide](docs/bandwidth.md) explains both measurements. On the shared A100, Nsight Compute denied access. Hardware-counter fields remain null. The probe's effective rate cannot reveal how many HBM bytes the model transferred.

## Check the policy output

The v1.0 window cache changed seven of eight StarVLA action chunks in an initial motion test. Both new modes matched all eight saved native predictions while performing seven partial updates. In the [A100 comparison](docs/results/v1.1/README.md), both new modes matched **577/577** native 8×7 action chunks across three synthetic streams and three recorded LIBERO demonstrations. The v1.0 algorithm matched 13/577 exactly. Each new mode made 368 partial updates, 203 native refreshes and six initial calibrations. No mismatch fallback was triggered. The comparison evaluates agreement with the policy. Task success was outside its scope. Guarded checks add a native vision pass, and the measurements do not establish a general speedup.

Use `python -m edgedive.action_suite` for a paired trial or `python -m edgedive.compare REFERENCE CANDIDATE` for matching offline agent traces. Start with the [agent guide](docs/agents.md).

## Earlier VLM measurements

Qwen2.5-VL-3B-Instruct, 320×320 synthetic inputs, FIFO, shared A100, three runs of 16 frames each. Each time is the median of the three per-run median service times. The window mode also reuses complete embeddings for repeated frames.

| Stream | Dense | Window cache | Matching short answers |
| --- | ---: | ---: | ---: |
| Sparse UI changes | 271.82 ms | 153.73 ms | 48/48 |
| Continuous motion | 282.26 ms | 252.07 ms | 48/48 |

The [v1.0 evaluation](docs/results/README.md) also covers short events and concurrent video conversion. Shared GPU load varied too much to isolate bandwidth contention. Apple GPU validation covers functionality only.

## Development

Run `python -m unittest discover -v` after installing the relevant extras. See [contributing](CONTRIBUTING.md) and the [changelog](CHANGELOG.md). Open work includes on-device DRAM measurements and closed-loop task evaluation.

EdgeDive code is [MIT licensed](LICENSE). External checkpoints and datasets retain their own terms. Prompts, screenshots and predictions may be sensitive. Keep raw runs local.
