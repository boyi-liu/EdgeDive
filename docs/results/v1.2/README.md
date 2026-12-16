# EdgeDive v1.2 · What sped up StarVLA?

**The biggest gains came from reusing the attention layout and replaying fixed-shape work.** On a shared A100, `graph` reduced mean steady-state time per observation from 258.72 to 129.25 ms. That is **2.00×** against native and **1.82×** against the v1.1 calibrated baseline in the same run. For the 19-frame sequences including startup, `layout` was fastest at **1.67×** against native. The best choice depends on how often the layout changes.

These are measurements of the full single-view policy call on this host. All [seven opt-in modes](../../performance.md) produced exactly the same action values as native on the six evaluation streams. The results cover offline agreement. No task success, robot motion, on-device latency or physical memory traffic was measured.

## Same-frame comparison

We ran three passes over four sequences, using the first 19 frames of each. The table pools 216 subsequent calls and 12 first observations **per mode**. Latency columns are in milliseconds. `Warm ×` divides native time summed over subsequent calls by the corresponding sum for a mode. `All ×` includes the first observation of every sequence. The last column counts partial updates on the 216 subsequent calls.

| Mode | First P50 | Warm mean | Warm P50 | Warm P95 | Warm × | All × | Partial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 266.83 | 258.72 | 251.88 | 323.91 | 1.00 | 1.00 | 0 |
| v1.1 calibrated | 482.70 | 235.06 | 229.25 | 315.74 | 1.10 | 1.05 | 144 |
| `layout` | 338.11 | 145.48 | 142.95 | 183.42 | 1.78 | **1.67** | 0 |
| `dynamic` | 402.76 | 148.05 | 144.21 | 186.62 | 1.75 | 1.60 | 204 |
| `predict` | 557.58 | 144.97 | 142.12 | 183.92 | 1.78 | 1.56 | 18 |
| `fused` | 386.09 | 142.87 | 140.17 | 178.09 | 1.81 | 1.65 | 0 |
| `combined` | 535.82 | 141.99 | 139.82 | 174.41 | 1.82 | 1.59 | 18 |
| `graph` | 914.82 | **129.25** | **126.24** | **168.73** | **2.00** | 1.53 | 0 |
| `auto` | 1,036.86 | 129.91 | 126.43 | 171.32 | 1.99 | 1.46 | 18 |

[Per-frame timings and decisions](latency.csv) · [Per-sequence results with input hashes](ablation.csv) · [Calibration costs](calibration.csv)

### What each change contributed

Percentages below compare mean times for the same subsequent observations. Small differences on a shared GPU can reflect changing load. The three passes test repeatability on the same inputs. They are not independent samples of deployment conditions.

| Comparison | Mean latency change | Interpretation |
| --- | ---: | --- |
| Native → `layout` | −43.77% | Reuse permutations, positions and host attention lengths with an equivalent SDPA execution path. All changed frames run full vision. |
| `layout` → `dynamic` | +1.77% | A second exact group size increased coverage. Gathering, padding and writing back state still take time. Slower in all three passes. |
| `dynamic` → `predict` | −2.08% | Rejected most partial updates. The effect reversed in one of three passes. Only 0.35% lower than `layout`. |
| `layout` → `fused` | −1.79% | Fusing Q/K rotary embedding reduced latency by 1.41–2.35% across passes. |
| `layout` → `combined` | −2.40% | All three requested changes together. The overall speedup against native was 1.82×. |
| `fused` → `graph` | −9.54% | Replaying the prefix and suffix lowered repeated execution cost after capture. |
| `combined` → `auto` | −8.51% | Replaying the full refresh path also helped with prediction enabled. |

`graph` measured 2.03×, 2.01× and 1.96× over native by pass. On the three recorded clips alone it measured 2.00×. `auto` averaged 0.51% higher latency than `graph`, within the observed variation. Neither path had any identical-image hits. Their first-call costs include calibration, graph warm-up and capture. The mean setup difference between `graph` and `layout` was 558 ms, while steady-state savings averaged 16.24 ms per frame. A simple constant-cost estimate puts the crossover near frame 36. This extrapolation is sensitive to load, resolution and compiler cache state.

### Why did the predictor often choose a full refresh?

Both 256- and 320-row batches matched the initial local activations. In the sweep `dynamic` chose 256 rows 144 times and 320 rows 60 times. Twelve changes exceeded capacity. On the 324-row recorded inputs both sizes required the MLP output projection to retain its original shape. On the 484-row synthetic stream neither did.

For the nine recorded calibrations of `predict` the median full prefix took 10.89 ms. The 256- and 320-row alternatives took 13.44 and 13.64 ms, including scanning and moving state. The graph-backed prefix in `auto` took 7.64 ms on the same layouts. Each of `predict`, `combined` and `auto` declined the partial path 198 times out of 216 and selected it 18 times on a synthetic stream. Each activation followed the 5% margin rule. A calibration based on three samples can vary across repetitions.

## Action agreement

The [accuracy matrix](accuracy.csv) uses the full [v1.1 set](../v1.1/README.md#action-agreement). It includes 144 synthetic frames from seeds 7, 37 and 119 and 433 frames from three simulated LIBERO demonstrations (214, 92 and 127 frames). The six input hashes matched the archived v1.1 hashes. We ran two batches with their own native calls on a second shared A100. Their timings do not enter the table above.

| Mode | Exact chunks | Partial | Full refresh | Rejected on cost |
| --- | ---: | ---: | ---: | ---: |
| `layout` | 577/577 | 0 | 571 | 0 |
| `dynamic` | 577/577 | 564 | 7 | 0 |
| `predict` | 577/577 | 0 | 571 | 571 |
| `fused` | 577/577 | 0 | 571 | 0 |
| `combined` | 577/577 | 0 | 571 | 571 |
| `graph` | 577/577 | 0 | 571 | 0 |
| `auto` | 577/577 | 0 | 571 | 571 |

Cost rejections are a subset of full refreshes. In this separate accuracy run the predictor rejected partial processing on all 571 changed inputs in each mode that used it. Only `dynamic` measured agreement after partial updates throughout this full corpus.

Each mode returned 577 normalized 8 × 7 action chunks, or 32,312 scalar values. We rechecked the raw traces for shape, finite values and exact equality with both the paired native output and the archived v1.1 native actions. Across seven modes, all 4,039 chunks matched, maximum absolute error was zero and no cache was disabled. Each mode began with six native calibrations. This corpus cannot rule out drift on new inputs. To fingerprint a trace, `actions_sha256` hashes the contiguous **[frames, 8, 7]** array encoded as little-endian float64 in C order.

### Cost of checking every update

In a separate [guarded run](guarded.csv) on the timing GPU, we compared `dynamic` and `graph` with a fresh native baseline. The same four 19-frame inputs ran three times in rotating order. All 432 changed updates passed a full embedding check. All 456 candidate chunks matched. Verification added a second vision pass on changes and removed the observed speed advantage.

| Mode | Warm mean (ms) | Warm P50 (ms) | Warm P95 (ms) | Warm × | All × |
| --- | ---: | ---: | ---: | ---: | ---: |
| `native` | 251.92 | 251.98 | 318.29 | 1.00 | 1.00 |
| `dynamic` | 300.39 | 300.82 | 365.95 | 0.84 | 0.82 |
| `graph` | 280.09 | 284.89 | 351.95 | 0.90 | 0.81 |

An additional short check ran all seven modes with verification on five synthetic frames and five frames from episode 500. All 56 changed embeddings matched before action prediction. An eight-frame `edgedive bench --fast-vision auto --verify-vision` trace also matched the original native CLI trace. These checks overlap the evaluation inputs and add no new examples to the 577-frame count.

## Protocol and limitations

* The [StarVLA SDK](../../agents.md#robot-observation-replay) used the original [Qwen2.5-VL-OFT-LIBERO-4in1 weights](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1/tree/a60fff4173dc3732796df370a15a9a2db7bd7e5e) and the same task instruction per input. The vision tower used BF16 and SDPA. We used Python 3.10.12, PyTorch 2.8.0, CUDA 12.8, Triton 3.4.0, Transformers 4.57.6, OpenCV 4.11.0 and NumPy 1.26.3.
* All nine timing variants shared a loaded model on one A100-SXM4-80GB. Each received the same RGB array in FIFO order, one call at a time. Order rotated every frame and reversed on the middle pass. Each mode occupied every position twice in 18 subsequent frames per sequence. One native warm-up ran before the suite. Each new sequence and repetition began with fresh wrappers. Process-wide caches could remain warm.
* A host monotonic clock surrounded `agent.infer(rgb)` through the return of CPU action values, including image preprocessing, vision, language processing and the action head. Model loading, decoding the input file, switching wrappers, equality checks of returned actions and writing results were outside the timer. The primary timing suite omits per-update native embedding verification. All 2,052 calls were checked for action agreement with paired native observations.
* Other clients were active. No claim about hardware saturation follows from these measurements. [Direct HBM counters were restricted](../v1.1/README.md#memory-measurements) on the test host. No hardware settings were changed.

## Reproduce

Install the [tested environment](../../performance.md) and follow the [download and checksum instructions](../v1.1/README.md#reproduce) to create `runs/libero`. The [clip manifest](../v1.1/episodes.csv) identifies each prompt and file. LIBERO simulated demonstrations by the [LIBERO project](https://github.com/Lifelong-Robot-Learning/LIBERO), via [Physical Intelligence](https://huggingface.co/datasets/physical-intelligence/libero), were encoded as LeRobot v2 videos by [Sensho](https://huggingface.co/datasets/Sensho/libero-lerobot-v2/tree/11f97de14817f739156aa0fb97370e3fa5189e0c) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We decoded the agent view to RGB and applied the model's preprocessing. The repository contains timing data, aggregate results and hashes only.

```bash
# Recompute the published timing summary with just the core package.
python -m edgedive.latency docs/results/v1.2/latency.csv
python -m edgedive.latency docs/results/v1.2/guarded.csv

# Run with a local checkpoint on CUDA.
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
run_starvla_suite() {
  python -m edgedive.performance \
    --model "$STAR_ROOT/checkpoints/steps_30000_pytorch_model.pt" --base-vlm "$QWEN" \
    --clip runs/libero/clip-0.mp4 "put the white mug on the left plate and put the yellow and white mug on the right plate" \
    --clip runs/libero/clip-1.mp4 "put the bowl on the stove" \
    --clip runs/libero/clip-2.mp4 "pick up the tomato sauce and place it in the basket" "$@"
}
run_starvla_suite --seeds 7 --frames 19 --repeats 3 --out runs/speed
run_starvla_suite --seeds 7 --frames 19 --repeats 3 --verify --modes dynamic graph --out runs/guard
run_starvla_suite --seeds 7 37 119 --frames 48 --clip-limit 1000 --repeats 1 \
  --modes dynamic combined auto --out runs/actions-a
run_starvla_suite --seeds 7 37 119 --frames 48 --clip-limit 1000 --repeats 1 \
  --modes layout predict fused graph --out runs/actions-b
python -m edgedive.latency runs/speed --export runs/timings.csv
```

Source revisions for the [main sweep and first accuracy batch](https://github.com/boyi-liu/EdgeDive/commit/035c21f6aa642eb5158efc969f699a1f1048c4a3), [second batch and CLI checks](https://github.com/boyi-liu/EdgeDive/commit/b887859e2cd266524e19f971597504662fd3e22b) and [guarded sweep](https://github.com/boyi-liu/EdgeDive/commit/e43fab1850a5cfd7806c3d12a93c30d89d2c5a87) record the exact code used. Later changes added CLI wiring, audit checks and reporting without changing the timed numerical kernels.
