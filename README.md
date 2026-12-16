# EdgeDive

[![Core tests](https://github.com/boyi-liu/EdgeDive/actions/workflows/test.yml/badge.svg)](https://github.com/boyi-liu/EdgeDive/actions/workflows/test.yml)
[![Vision tests](https://github.com/boyi-liu/EdgeDive/actions/workflows/vision.yml/badge.svg)](https://github.com/boyi-liu/EdgeDive/actions/workflows/vision.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[简体中文](README.zh-CN.md) · [Results](docs/results/README.md) · [Releases](https://github.com/boyi-liu/EdgeDive/releases)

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
| `--window-cache` | Experimentally refresh changed windows before global attention. Numerical differences can propagate into actions. |

Without `--live`, replay uses a virtual capture clock and measured inference durations. Each request uses one image. Check [measurement details](docs/measurement.md), [cache behavior](docs/cache.md) and [GUI-Actor and StarVLA setup](docs/agents.md) before comparing runs.

## Initial observations

Qwen2.5-VL-3B-Instruct, 320×320 synthetic inputs, FIFO, shared A100, three runs of 16 frames each. Each time is the median of the three per-run median service times. The window mode also reuses complete embeddings for repeated frames.

| Stream | Dense | Window cache | Matching short answers |
| --- | ---: | ---: | ---: |
| Sparse UI changes | 271.82 ms | 153.73 ms | 48/48 |
| Continuous motion | 282.26 ms | 252.07 ms | 48/48 |

**Check downstream predictions.** Partial window updates preserved the eight GUI click pixels in a separate check but changed seven of eight StarVLA action chunks. The [evaluation and CSVs](docs/results/README.md) also cover short events and concurrent video conversion. Shared GPU load varied too much to isolate bandwidth contention. Apple GPU validation covers functionality only.

## Development

Run `python -m unittest discover -v` after installing the relevant extras. See [contributing](CONTRIBUTING.md) and the [changelog](CHANGELOG.md). Current priorities are device-level bandwidth measurements, real recorded streams and evaluation of downstream task quality.

EdgeDive code is [MIT licensed](LICENSE). External checkpoints and datasets retain their own terms. Prompts, screenshots and predictions may be sensitive. Keep raw runs local.
