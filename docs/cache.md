# What the vision cache reuses

Each frozen Qwen2.5-VL vision tower owns one snapshot per serial stream. Both options compare preprocessed patch rows on the device and reuse the final visual embedding for an identical input. Text decoding and action prediction still run. The default is dense execution without a cache.

| Option | Behavior when an input changes | State retained |
| --- | --- | --- |
| `--identical-cache` | Run the original vision forward with the complete input | Input and final embedding |
| `--window-cache` | Refresh affected attention windows, then recompute the global suffix | Input, local hidden state, embedding and window layout |

## Experimental window updates

A change to one patch can influence its entire local window. The encoder's permutation maps patch rows to windows and handles partial windows at the image boundaries. The cache preserves the full patch projection shape, then runs blocks before the first full attention layer on the affected windows. It scatters these results into the previous local state. The first global block and every subsequent block see the complete updated state.

### Numerical behavior

An early experiment projected only selected patches. In a CUDA test the reduced convolution batch changed the result beyond tolerance. Disabling TF32 in the diagnostic eliminated the observed difference. Preserving projection shape fixed the original fixture without relaxing the test.

Reduced shapes in later blocks can still affect numerical results. In a BF16 StarVLA run, the projection matched the full pass, yet the first local attention output differed by up to 0.00390625 on the changed window. Disabling reduced-precision accumulation alone did not recover the full model's actions. See the [trained-agent comparison](results/README.md#agent-predictions). Validate the intended precision, model and task before trading accuracy for latency.

## Limits and accounting

* Call `reset()` when weights or preprocessing semantics change. A new grid, device, input dtype or autocast dtype invalidates reuse.
* Multi-image batches, multi-step temporal grids, training and gradient-enabled calls bypass both caches. The implementation depends on Qwen2.5-VL internals. See [tested versions](agents.md).
* `snapshot_bytes` counts logical tensor storage retained for the snapshot and layout. `compared_bytes` counts the size of a reference input for a comparison. Physical memory traffic can differ.
* Gathering, comparing and copying state can cost more than a full pass, especially with motion or noisy cameras. Compare end-to-end latency with and without caching.
