# v1.0 A100 validation · 16 December 2026

For the updated StarVLA cache, recorded LIBERO observations and bandwidth probe, see the [v1.1 evaluation](v1.1/README.md).

**Scope.** Single shared NVIDIA A100-SXM4-80GB, CUDA 12.8, PyTorch 2.8.0, Python 3.10.12. Other jobs were active, with pronounced timing variation. These are reproduction traces for this workload. They do not predict bandwidth, power or latency on an M1 Pro. The synthetic streams contain a red square on a textured background. The GUI fixture moves every fourth frame and flashes a small cyan notification on frame 11. The robot fixture moves every frame. Neither is a task-success benchmark.

## Local window reuse

The [trained model matrix](qwen.csv) used Qwen2.5-VL-3B-Instruct in FP16, 320×320 inputs at 30 FPS, seed 7, a fixed color question, greedy generation capped at four tokens, 16 frames per run and three repeats. Transformers 4.57.6. Both paths were warmed before measurement and each run started with an empty snapshot. Results below are medians across repeats of each run's median service time. Service covers preprocessing, generation and materializing the answer. The suite uses a virtual capture clock.

| Stream | Full execution | Cached | Matched decoded text |
| --- | ---: | ---: | ---: |
| Sparse GUI | 271.82 ms | 153.73 ms | 48/48 |
| Continuous motion | 282.26 ms | 252.07 ms | 48/48 |

The GUI fixture has many identical frames. It is a favorable case for reusing the entire visual embedding. Matching a short color answer cannot establish equivalence of all features or downstream decisions. Timing order is fixed within a repetition. Treat the results as observations on a busy server.

The [window sweep](windows.csv) covers 120 cases including contiguous and randomly distributed tile changes, two scene types and three additional input rates. It uses the four-layer random vision fixture with Transformers 4.57.5. Each comparison checks the four-component output sketch against corresponding dense observations. Separate tests compare full hidden tensors. The fraction in a case name is the requested change, rounded to a whole number of the 25 windows. Even dense timings fluctuated substantially. Do not infer a universal cache break-even point. Both matrices ran on [6892c92](https://github.com/boyi-liu/EdgeDive/commit/6892c927addf03ee810a223e87462eb0f9b6c66c).

## What latency alone hides

In the first matrix the stride, latest and budget modes all missed the single-frame notification on all three repeats. We added one optional time-limited slot, then compared identical 1% thumbnail change thresholds with retention off and on. The [follow-up matrix](events.csv) uses [40c7496](https://github.com/boyi-liu/EdgeDive/commit/40c74961e4be94bea6923fe6ff731358057cb556) and the same model and fixture. The threshold was chosen after observing the failure.

| Hold time | Flash frames admitted | Median frames processed out of 16 | Median of run P95 ages |
| --- | ---: | ---: | ---: |
| 0 ms | 0/3 | 3 | 280.52 ms |
| 250 ms | 3/3 | 4 | 526.68 ms |

A retained frame reached the model. The question asked about color, so these counts do not indicate whether the model understood the notification. The extra inference increased age. The hold time limits eligibility at dispatch and does not bound completion time. Event retention is off by default.

## Concurrent memory traffic

The [conversion probe](contention.csv) used [d1d89f6](https://github.com/boyi-liu/EdgeDive/commit/d1d89f6ebc57a867040f43438182434b5edf803d). It repeated a fixed 320×320 image question while a second CUDA stream converted a resident 1080p RGB tensor to channel-first FP16 and scaled it at a requested frequency. It excludes camera capture and video decoding. Rates rotate by repeat. Each cell contains 10 foreground timings, with three repeats.

| Requested FPS | Median achieved FPS | Median of run P50 | Median of run P95 |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 383.53 ms | 386.43 ms |
| 5 | 4.79 | 380.41 ms | 394.13 ms |
| 15 | 14.91 | 382.62 ms | 391.56 ms |
| 30 | 29.89 | 386.88 ms | 394.94 ms |
| 60 | 59.90 | 391.07 ms | 413.39 ms |

Baseline P50 ranged from 247 to 391 ms across repeats. This noise exceeds the observed median shift. **The experiment does not isolate a bandwidth bottleneck.** The copy probe measures payload throughput only. The CSV byte charge models one parameter footprint plus RGB per pass. It does not measure device memory traffic. Peak bytes are PyTorch allocator statistics.

## Reproduce

Run each command in a new output directory. Substitute a local model directory for the environment variable. The CUDA job should be isolated for performance claims.

```bash
python -m pip install -e '.[qwen,video]'
python -m edgedive.suite --device cuda --size 320 --frames 24 --repeats 3 --full --copy-probe --out runs/windows
python -m edgedive.suite --device cuda --model "$QWEN" --size 320 --frames 16 --repeats 3 --gbps 40 --tokens 4 --out runs/qwen
python -m edgedive.suite --device cuda --model "$QWEN" --events --size 320 --frames 16 --repeats 3 --gbps 40 --tokens 4 --out runs/events
python -m edgedive.contention --model "$QWEN" --requests 10 --repeats 3 --out runs/conversion
```

Matrix rows for latest-only rate sweeps have no paired FIFO baseline for that capture rate. Their match-count field is empty by design. The suite stores every frame decision in its own case directory. The public CSVs omit hostnames, paths and device identifiers.

## Agent predictions

The [per-frame comparisons](agents.csv) apply each mode to the same eight observations for each trained model. Runs used [fde8ebe](https://github.com/boyi-liu/EdgeDive/commit/fde8ebeeaa466a66506627a3b25e40903da8421f), one RGB view, 320×320 synthetic inputs, FIFO, seed 7 and the [documented prompts and SDKs](../agents.md). The models used [GUI-Actor weights at 5fb9734](https://huggingface.co/microsoft/GUI-Actor-3B-Qwen2.5-VL/tree/5fb97348752cb3d50be9709f47d9ae6c99725949) and [StarVLA weights at a60fff4](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1/tree/a60fff4173dc3732796df370a15a9a2db7bd7e5e). Both used BF16 visual computation.

| Prediction | Cache mode | Full embedding hits | Exact output matches | Largest absolute difference |
| --- | --- | ---: | ---: | ---: |
| GUI-Actor normalized point | Identical only | 6/8 | 8/8 | 0 |
| GUI-Actor normalized point | Windows | 6/8 | 4/8 | 0.000234 |
| StarVLA normalized 8×7 chunk | Identical only | 0/8 | 8/8 | 0 |
| StarVLA normalized 8×7 chunk | Windows | 0/8 | 1/8 | 0.064412 |

GUI-Actor predicted the same click pixels under all modes. All eight fell inside the red square, which occupied just two distinct positions. Subpixel changes occurred on the one partial update and persisted through three identical observations. In the moving scene, the conservative mode ran the native visual encoder on every frame. It has no reuse benefit in this case.

A separate StarVLA diagnostic on the second frame reproduced the dense prediction twice and matched it with a cold cache. A partial update of one of nine windows changed the result. [The layer comparison](../cache.md#numerical-behavior) explains the first observed divergence. The maximum error is in normalized model coordinates. No robot, simulator or user interface was controlled. These checks cannot measure task success or physical error.
