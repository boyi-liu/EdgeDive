# StarVLA inference modes

Use these modes for a **single frozen Qwen2.5-VL-OFT vision tower, one RGB view and one serial stream**. The text model, policy head, prompt and normalization are unchanged. Native inference remains the default. These options are separate from the v1.1 [cache controls](cache.md).

## Choose a starting point

* For a short replay or frequent changes of resolution, try `--fast-vision layout`. It avoids graph capture and timing calibration.
* For a long stream with stable shapes on CUDA, try `--fast-vision graph`. Count capture time when evaluating the first decision. Reserve memory for graph pools.
* For a new checkpoint, precision, input distribution or device, first run **`--verify-vision`** with the selected mode. This evaluates native vision on each changed update. Leave it enabled when exact online comparison is required. The [paired timings](results/v1.2/README.md) omit this extra pass.

Use the [StarVLA setup](agents.md#robot-observation-replay). The tested stack used SDPA, PyTorch 2.8.0 with CUDA 12.8, Transformers 4.57.6 and Triton 3.4.0. The fused paths need a compatible Triton installation and NVIDIA GPU. The first compilation may require a C compiler and development headers matching the active Python. Keep the compiler cache and image sizes consistent across trials.

```bash
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
MODEL="$STAR_ROOT/checkpoints/steps_30000_pytorch_model.pt"
replay_starvla() {
  edgedive bench --device cuda --backend starvla --model "$MODEL" --base-vlm "$QWEN" \
    --scenario robot --frames 8 --size 320 --prompt "Pick up the red block." "$@"
}
replay_starvla --out runs/native
replay_starvla --fast-vision graph --verify-vision --out runs/checked
replay_starvla --fast-vision graph --out runs/fast
python -m edgedive.compare runs/native runs/checked
python -m edgedive.compare runs/native runs/fast
```

For Python, use `StarVLA.load(checkpoint, "cuda", prompt, base_vlm=base, fast_vision="graph", verify_vision=True)`. The CLI accepts one reuse option at a time. Each run needs a new output directory.

## What each mode does

| `--fast-vision` | How changed observations are processed |
| --- | --- |
| `layout` | Cache the window permutation, rotary tables and attention lengths. Run full vision with precomputed SDPA spans. |
| `dynamic` | Add calibrated batch sizes. Choose the smallest valid size covering all changed windows. |
| `predict` | Add a measured time model. Compare all feasible sizes against the full local prefix. |
| `fused` | Use `layout` with a Triton kernel for joint query and key rotation. |
| `combined` | Use `predict` with the same fused rotation. |
| `graph` | Use `fused` with separate CUDA Graphs for the full local prefix and the global suffix. |
| `auto` | Use `combined` with the two graphs. Compare partial updates with the captured full prefix. |

**Layout reuse.** Compute the exact SDPA split lengths once on the host. Each local window still has its own attention span. Global attention uses the entire image. This avoids regenerating split sizes from device tensors inside each block. No attention mask, reduced-resolution image or token pruning is substituted.

**Dynamic windows.** Compare preprocessed patches exactly. Include every local window containing a change, including incomplete windows at image boundaries. Try row counts of 1, 2, 4, 5, 8 and 12 times the largest window, excluding sizes at or above the full grid. Check each shape against all local rows of the first frame. Where necessary retain the full row count for the MLP output projection. Padding has its own attention span. If a group fits, run the full patch projection, gather its rows, run the local blocks and write the results into a copy of the previous local state. Recompute all blocks from the first global layer onward. If no group fits, refresh the complete state.

**Cache benefit prediction.** For each accepted row count, time the first packed group three times during calibration. Include the patch change scan, full patch projection, gather, padding, local blocks, clone and scatter. Rotate the trial order and synchronize the device at timing boundaries. Compare the median with the median cost of the full prefix, using graph replay when enabled. The common suffix cancels. Reject a partial update unless its predicted cost is below 95% of full cost. If no size qualifies, skip the window scan. The whole-input equality check still runs. This model measures one representative group per size. Window count, contention and load can change afterward. Reset or recalibrate when conditions change.

**Fusion and replay.** A single [Triton kernel](../edgedive/rotary.py) reads Q and K from the packed projection. It rotates both with FP32 intermediates, disables multiply-add contraction for this kernel and casts back on store. V is unchanged. [CUDA Graphs](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) use fixed input buffers. Capture follows three side-stream warm-ups. Each replay copies in its input and returns a clone, since future replays write the same buffers. The two-graph split lets a partial prefix feed the captured suffix.

## Check the trace

A layout's first output is native. The fast full prefix and final embedding must both match the native tensors exactly before updates are enabled. Calibration cannot guarantee later matches. With `--verify-vision` an embedding mismatch returns the native tensor **before** action prediction and disables acceleration for the layout. An identical input reuses the saved embedding. Training, gradients, multiple images and multi-step temporal grids bypass the wrapper. Clear the cache when changing weights or preprocessing. A new grid, device, input dtype or autocast dtype forces calibration.

Inspect the `metrics` field in `frames.jsonl`. `vision_mode` gives the executed path. `decision` explains a refresh or selection. `capacity` means insufficient space, `cost` means a predicted loss or insufficient margin and `profit` means the measured estimate favored reuse. A null `changed_rows` can mean the scan was avoided. `plans` lists valid sizes, projection handling and estimated milliseconds. `predicted_full_ms` is the local baseline. `verified` describes an actual per-update comparison. Check `disabled_reason` even if actions agree. `snapshot_bytes` excludes graph buffers, allocator pools and temporary tensors. It does not measure physical HBM traffic.

## Measure on your own stream

```bash
python -m edgedive.performance --model "$MODEL" --base-vlm "$QWEN" \
  --seeds 7 --frames 19 --repeats 3 --out runs/paired
python -m edgedive.latency runs/paired --export runs/paired-times.csv
python -m edgedive.latency runs/paired-times.csv
```

The benchmark always includes native inference. Select variants with `--modes layout graph` or use the default set, which includes the v1.1 calibrated baseline. Add `--clip VIDEO PROMPT` once per recording. Supplying `--seeds` with no values disables synthetic inputs. `--verify` adds the native embedding check to the v1.2 paths. The separate native action comparison runs in every trial. An output difference or disabled cache makes the run exit unsuccessfully.

The directory includes `environment.json`, `matrix.csv`, `validation.json` and per-trial `frames.jsonl`. Raw traces include actions and the environment file can contain local paths. The latency exporter reads these files, checks execution order and rechecks every action against native before writing a timing-only CSV. An exported CSV can reproduce the timing summary without PyTorch or a checkpoint. It cannot independently validate actions once the predictions are removed.
