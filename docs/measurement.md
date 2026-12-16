# Measurement protocol

A frame captured at time `t` enters a single-server FIFO queue. Service starts at the later of capture and previous completion. Its age at completion is queue delay plus measured service time. No waiting is hidden by dropping frames in FIFO. The input generator has a deterministic seed. File replay uses constant frame rate and ignores per-frame presentation timestamp variations.

For each comparison keep the same hardware, power mode, dependency versions, model revision, precision, inputs, capture rate, prompt and token limit. Use a new output directory per run. Preserve raw traces, report repetitions and separate cold starts. On a shared accelerator record contention. Compare the same frame IDs for numerical correctness. Report missed events separately when frames are skipped.

Decoded payload, logical tensor traffic, peak resident memory and hardware memory-controller traffic are different quantities. Use device counters to establish a bandwidth bottleneck. A server CUDA run cannot establish Apple GPU latency, energy use or unified-memory contention. Synthetic inputs are pipeline fixtures and cannot establish task accuracy.
