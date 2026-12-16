# EdgeDive v1.1 · StarVLA and memory bandwidth

**Question.** Can a window update preserve a trained policy's action chunk when the input moves? How much effective bandwidth does a separate streaming kernel achieve during these calls?

We tested the Qwen2.5-VL-OFT-LIBERO-4in1 checkpoint with the [pinned StarVLA SDK and environment](../../agents.md). The policy took a single RGB view and the recorded task instruction. Runs used shared A100-SXM4-80GB hardware with CUDA 12.8, PyTorch 2.8.0, Transformers 4.57.6, OpenCV 4.11.0, NumPy 1.26.3 and Python 3.10.12. The vision tower used BF16 and SDPA. Other GPU clients were active. All predictions were evaluated offline.

## Action agreement

The [matrix](actions.csv) compares four modes on the same decoded inputs. Each prediction contains eight steps of seven normalized values. A chunk matches only when every value equals the native prediction. Each trace uses FIFO. A SHA-256 digest over image shapes and decoded RGB bytes matches across the four modes for each input. One warm-up prediction runs before the suite. Each mode starts with an empty snapshot and the order rotates across inputs.

| Input | v1.0 exact chunks | v1.0 max error | Calibrated exact | Guarded exact | Partial updates | Native refreshes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Motion seed 7 | 2/48 | 0.066234 | 48/48 | 48/48 | 46 | 1 |
| Motion seed 37 | 2/48 | 0.057474 | 48/48 | 48/48 | 46 | 1 |
| Motion seed 119 | 2/48 | 0.053802 | 48/48 | 48/48 | 46 | 1 |
| LIBERO 0 | 5/214 | 0.230541 | 214/214 | 214/214 | 90 | 123 |
| LIBERO 500 | 1/92 | 0.108702 | 92/92 | 92/92 | 45 | 46 |
| LIBERO 1000 | 1/127 | 0.097385 | 127/127 | 127/127 | 95 | 31 |
| **All observations** | **13/577** | **0.230541** | **577/577** | **577/577** | **368** | **203** |

**What changed.** The v1.0 algorithm changed the matrix shapes of local transformer blocks when it selected a small subset of windows. A first diagnostic on the synthetic motion fixture reproduced the action drift and traced a difference to the QKV projection. Retaining the complete patch-convolution shape alone had been insufficient. In the follow-up, a calibrated group of 256 rows matched the native local prefix on a 484-row input.

The recorded clips have a different 324-row layout. The first calibration attempt rejected all smaller groups and used native vision for all 433 recorded frames. The final algorithm also tries retaining the 324-row shape just for the MLP output projection. Calibration requires equality across every local row, including the incomplete edge windows. [Implementation and fallback behavior](../../cache.md#starvla-precision-checks-in-v11) explain why some inputs trigger a native refresh.

Each v1.1 mode used 368 partial updates, 203 native refreshes and six initial calibrations. There were no whole-image hits, disabled frames or mismatch fallbacks. All 368 guarded candidates also matched the full visual embedding before the policy received it. The calibrated-only path matched 32,312 action values, including 20,608 values returned after partial updates. An independent CLI check against the archived v1.0 eight-frame dense trace matched all eight chunks in each mode. Those frames duplicate the beginning of the seed-7 stream and are excluded from the total.

A guarded update also evaluates native vision to check the candidate before action prediction. This is a verification cost. The calibrated-only path omits that check after calibration. Exact agreement here cannot establish numerical equality on unknown inputs. None of these measurements evaluates task success, closed-loop stability or physical robot motion.

### Latency on the three recordings

The table shows per-frame median service times in milliseconds for one pass per mode. The extra verification pass was costly. The calibrated-only result varied by clip. With the changing load on the shared GPU these timings cannot establish a general speedup.

| Episode | Native | Legacy | Calibrated | Guarded |
| --- | ---: | ---: | ---: | ---: |
| 0 | 243.30 | 206.57 | 241.79 | 304.69 |
| 500 | 241.51 | 207.24 | 243.77 | 310.53 |
| 1000 | 246.24 | 208.46 | 217.98 | 350.45 |

## Memory measurements

The [counter report](counters.json) records `permission_denied`. NVIDIA Nsight Compute 2021.3.1 returned `ERR_NVGPUCTRPERM` both when enumerating metrics and on a standalone CUDA kernel. A separate attempt to inject this older profiler into the PyTorch runtime also produced CUDA API error 36. The wrapper checks permission before loading the target and distinguishes API errors from access restrictions. We verified the parser independently by exporting a [public Nsight report](https://github.com/LakyG/ece408/blob/108c5eb441ae1eb5aa720664558db79f30e72f49/build/analysis_file.ncu-rep) to raw CSV and checking sums across all six kernel records. That separate workload contributes no data to our A100 results. Successful collection of physical HBM byte counts remains unverified on this host. No driver settings were changed.

The [CUDA event samples](bandwidth-samples.csv) and [run summaries](bandwidth.json) measure a separate FP32 streaming multiply on the same GPU. Each sample requests two passes over 256 MiB of source data and 256 MiB of destination data, for 1 GiB of total payload. We used four warm-ups, 20 ms pauses and three repetitions in rotated order. The model was resident in all conditions. The foreground workload was calibrated StarVLA on the first 24 frames of episode 500. Inclusion in the concurrent group required that an entire synchronized sample fit within one host inference call.

| Repeat | Probe only, GB/s | Concurrent, GB/s | Concurrent samples | Inference alone, ms | With probe, ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1733.18 | 1724.63 | 252 | 253.44 | 245.05 |
| 2 | 1734.62 | 1724.63 | 260 | 249.35 | 244.20 |
| 3 | 1733.18 | 1724.63 | 256 | 258.98 | 255.25 |

Each table entry for throughput and latency is the within-run median. Across the three repetitions the median probe rate was 1,733.18 GB/s alone and 1,724.63 GB/s during inference. Foreground median service times were 253.44 ms without the probe and 245.05 ms alongside it. Adding the probe left all 72 paired action chunks unchanged across the three runs of 24 frames.

This is the probe's effective bandwidth under load. It cannot quantify the model's HBM traffic or establish that inference was memory-bound. The GPU was shared, the probe consumes resources and a host call can include CPU work. The [measurement guide](../../bandwidth.md) defines the metrics, timing window and profiler requirements.

## Reproduce

Use the environment in the [StarVLA instructions](../../agents.md#robot-observation-replay) and set `STAR_ROOT` and `QWEN` to local paths. The [model weights](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1/tree/a60fff4173dc3732796df370a15a9a2db7bd7e5e) are external. The synthetic scenarios use 48 frames each, size 320, seeds 7, 37 and 119, and a red-block instruction. The [clip manifest](episodes.csv) gives the three inputs, prompts, lengths, pinned URLs and SHA-256 hashes.

**Dataset attribution.** LIBERO simulated demonstrations by the [LIBERO project](https://github.com/Lifelong-Robot-Learning/LIBERO), via [Physical Intelligence](https://huggingface.co/datasets/physical-intelligence/libero), encoded in LeRobot v2 MP4 format by [Sensho](https://huggingface.co/datasets/Sensho/libero-lerobot-v2/tree/11f97de14817f739156aa0fb97370e3fa5189e0c), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We decoded the agent-view videos to RGB and used the policy's own preprocessing. Only aggregate measurements and input identifiers are distributed here.

Run from the repository root. The first snippet retrieves the three small clips into a new ignored directory and checks the hashes before decoding.

```bash
python - <<'PY'
import csv, hashlib, pathlib, urllib.request
root = pathlib.Path("runs/libero")
root.mkdir(parents=True, exist_ok=False)
with open("docs/results/v1.1/episodes.csv") as f:
    for row in csv.DictReader(f):
        with urllib.request.urlopen(row["url"], timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(row["case"])
        (root / (row["case"] + ".mp4")).write_bytes(data)
PY
```

```bash
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
MODEL="$STAR_ROOT/checkpoints/steps_30000_pytorch_model.pt"
python -m edgedive.action_suite --out runs/actions --model "$MODEL" --base-vlm "$QWEN" \
  --clip runs/libero/clip-0.mp4 "put the white mug on the left plate and put the yellow and white mug on the right plate" \
  --clip runs/libero/clip-1.mp4 "put the bowl on the stove" \
  --clip runs/libero/clip-2.mp4 "pick up the tomato sauce and place it in the basket"
python -m edgedive.bandwidth --out runs/stream --mib 256 --passes 2 \
  --interval-ms 20 --samples 64 --repeats 3 --frames 24 \
  --starvla "$MODEL" --base-vlm "$QWEN" --video runs/libero/clip-1.mp4 \
  --prompt "put the bowl on the stove" --calibrated
```

The [action trial](https://github.com/boyi-liu/EdgeDive/commit/6d59e87143205dd9d9b9e931207fd499a0fe3c3f) and [bandwidth trial](https://github.com/boyi-liu/EdgeDive/commit/887dc31f02d476df768184cf7db142c455e11657) identify the exact source revisions. See the [v1.0 data](../README.md) for the original eight-frame test.
