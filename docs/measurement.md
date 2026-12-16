# Measurement protocol

A frame captured at time `t` enters a single-server FIFO queue. Service starts at the later of capture and previous completion. Its age at completion is queue delay plus measured service time. No waiting is hidden by dropping frames in FIFO. The input generator has a deterministic seed. File replay uses constant frame rate and ignores per-frame presentation timestamp variations.

For each comparison keep the same hardware, power mode, dependency versions, model revision, precision, inputs, capture rate, prompt and token limit. Use a new output directory per run. Preserve raw traces, report repetitions and separate cold starts. On a shared accelerator record contention. Compare the same frame IDs for numerical correctness. Report missed events separately when frames are skipped.

Decoded payload, logical tensor traffic, peak resident memory and hardware memory-controller traffic are different quantities. Use device counters to establish a bandwidth bottleneck. A server CUDA run cannot establish Apple GPU latency, energy use or unified-memory contention. Synthetic inputs are pipeline fixtures and cannot establish task accuracy.

## Admission policies

| Mode | Behavior |
| --- | --- |
| fifo | Preserve each input. |
| stride | Keep every nth frame by index. |
| latest | If a later frame has already arrived at dispatch, discard this one. |
| budget | Start from latest, suppress exact repeats, and throttle small changes when there is outstanding byte debt. |

A budget admission charges RGB size plus one logical parameter footprint by default. Override the parameter component with `--pass-bytes` from a calibration or to model repeated decoding. For the NumPy reference it defaults to zero. The balance drains by `elapsed_ms × bandwidth_gbps × 10^6` bytes. Large changes relative to the last admitted frame and a maximum capture gap override the budget and incur debt. This is a soft admission policy. Overload can still skip short events and exceed the gap. The change test compares exact RGB values, so camera noise can trigger extra work.

These charges are a workload model. They omit activation traffic, actual cache hits, weight residency and scheduling scans. Use the [separate hardware and effective-bandwidth probes](bandwidth.md) for device measurements. The budget policy includes measured decision overhead in the virtual clock. A simulated lower bandwidth only changes admission, it does not throttle the GPU. Compare admitted ages alongside dropped frames, capture gaps and task accuracy. The policy does not change robot action queues or repeat old commands.

## Live operation

Use `--live` with a file or fixture to schedule production according to PTS. With `--live --camera 0` the capture timestamp is the moment the frame arrives at the application. No camera is opened implicitly. Only latest and budget policies are available live. A producer thread stores one pending image, so slow inference cannot build a queue of full frames. Each delivered row counts its overwritten predecessors. The optional event slot can retain one additional image. Summary percentiles are computed from scalar records over the specified finite run. For an unbounded source consume `edgedive.stream` directly and persist or aggregate its rows as needed.

To retain short changes, use `--policy budget --event-threshold 0.01 --event-hold-ms 250`. A small sampled RGB grid detects adjacent-frame changes. A crossing reserves a frame for up to the specified interval at dispatch. A cooldown avoids repeated reservations during this interval. When protection expires, a newer pending observation wins. On a live source the probe runs on the producer. In offline replay it runs on the virtual dispatch path. These clocks have different overheads. Camera noise, cropping and scene motion affect this heuristic. The slot can increase latency and does not guarantee event coverage.
