# What the vision cache reuses

Each frozen Qwen2.5-VL vision tower owns one snapshot per serial stream. All cache modes compare preprocessed patch rows on the device and reuse the final visual embedding for an identical input. Text decoding and action prediction still run. The default is dense execution without a cache.

| Option | Behavior when an input changes | State retained |
| --- | --- | --- |
| `--identical-cache` | Run the original vision forward with the complete input | Input and final embedding |
| `--window-cache` | Refresh affected attention windows, then recompute the global suffix. StarVLA also calibrates and checks the result against native vision. | Input, local hidden state, embedding and window layout |
| `--calibrated-cache` | StarVLA only. Use the calibrated layout without the per-update native check. | Same as window mode |
| `--fast-vision MODE` | GUI-Actor and StarVLA. [Reuse SDPA layouts, select calibrated windows, fuse rotary embedding or replay graphs](performance.md). Add `--verify-vision` to check each changed update. | Layout, input, local state, embedding, optional attention masks and CUDA Graph buffers |

## Experimental window updates

A change to one patch can influence its entire local window. The encoder's permutation maps patch rows to windows and handles partial windows at the image boundaries. The cache preserves the full patch projection shape, then runs blocks before the first full attention layer on the affected windows. It scatters these results into the previous local state. The first global block and every subsequent block see the complete updated state.

### Numerical behavior

An early experiment projected only selected patches. In a CUDA test the reduced convolution batch changed the result beyond tolerance. Disabling TF32 in the diagnostic eliminated the observed difference. Preserving projection shape fixed the original fixture without relaxing the test.

Reduced shapes in later blocks can still affect numerical results. In a BF16 StarVLA run, the projection matched the full pass, yet the first local attention output differed by up to 0.00390625 on the changed window. Disabling reduced-precision accumulation alone did not recover the full model's actions. See the [trained-agent comparison](results/README.md#agent-predictions). Validate the intended precision, model and task before trading accuracy for latency.

## StarVLA precision checks in v1.1

The new path targets the Qwen2.5-VL tower in Qwen-OFT. A different number of token rows can change the matrix multiplication used on the accelerator. A numerically different visual embedding can change downstream BF16 action predictions. There is no model retraining or threshold on action error.

1. On the first input of a layout, call native vision and capture the hidden tensor entering its first global block. The policy receives the native embedding.
2. Try local batches starting at the maximum window length and doubling while smaller than the complete grid. Pack whole windows and put padding in an isolated attention span. Compare every real row at the global boundary with the native tensor using `torch.equal`.
3. If no candidate matches, retry with the MLP output projection padded to the native row count. This preserves the larger projection shape while attention, gate and up projections run on the smaller batch. If all candidates fail, switch to identical-only reuse until reset or a layout change.
4. On later changes, refresh the selected windows in one batch of the calibrated size. If the changed rows exceed that size, refresh the full snapshot using native vision. An exact input hit can return the stored embedding.
5. In guarded mode (`--window-cache` on StarVLA), also run native vision on every partial update. Compare the complete visual embeddings **before** predicting actions. A difference returns the native embedding, discards the local snapshot and disables further partial updates for that layout. This check costs an extra visual pass. Text and action prediction run once.

Calibration on a single input is empirical. `--calibrated-cache` omits step 5, so a new input can still produce a numerical difference. Revalidate after changing input resolution, precision, backend, checkpoint or hardware. The original unchecked StarVLA implementation is retained only as a comparison in the action suite. Other adapters still use their v1.0 window behavior.

In each trace inspect `vision_mode` for `calibrate`, `partial`, `identical`, `refresh`, `fallback` or `dense`. `verified` is true only after a successful per-update comparison. `disabled_reason` identifies a failed calibration or mismatch. `bucket_rows`, `changed_rows`, `padding_rows` and `full_down_projection` distinguish rows recomputed in a partial update from useful changed rows. The [experiment report](results/v1.1/README.md) gives counts per input.

## Limits and accounting

* Call `reset()` when weights or preprocessing semantics change. A new grid, device, input dtype or autocast dtype invalidates reuse.
* Multi-image batches, multi-step temporal grids, training and gradient-enabled calls bypass the caches. The implementation depends on Qwen2.5-VL internals. See [tested versions](agents.md).
* `snapshot_bytes` counts logical tensor storage retained for the snapshot and layout. `compared_bytes` counts the size of a reference input for a comparison. Physical memory traffic can differ.
* Gathering, comparing and copying state can cost more than a full pass, especially with motion or noisy cameras. Compare end-to-end latency with and without caching.
