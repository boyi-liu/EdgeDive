# Measuring bandwidth

Three different measurements answer different questions.

| Question | Interface | Meaning |
| --- | --- | --- |
| How many bytes reached device DRAM during the selected CUDA kernels? | `python -m edgedive.counters profile` | Hardware counters reported by NVIDIA Nsight Compute, if available |
| How fast does a streaming kernel move its requested payload under this load? | `python -m edgedive.bandwidth` | CUDA event time and the known read and write sizes of the probe |
| How much work should the frame scheduler admit? | `edgedive bench --policy budget` | A user-defined logical charge and a soft budget |

Never substitute GPU memory utilization, allocated bytes, theoretical peak, PCIe traffic or scheduler charges for measured DRAM traffic. The calibration probe runs independently of the scheduler.

## Hardware counters

Install Nsight Compute on a CUDA machine with profiling access. Run a short request on an isolated GPU if possible. Download the optional model dependencies or use the mini vision fixture. In the command below, frame zero warms the model and frame one is profiled. The index is zero-based.

```bash
python -m pip install -e '.[qwen]'
python -m edgedive.counters profile --out runs/hbm --frame 1 -- \
  --backend mini --scenario robot --size 320 --window-cache
```

To profile a trained policy, use the [StarVLA environment](agents.md#robot-observation-replay) and replace the arguments after `--` with the desired backend, prompt, cache and input. For example, in a separate output directory run

```bash
python -m edgedive.counters profile --out runs/hbm-star --frame 1 -- \
  --backend starvla --base-vlm "$QWEN" \
  --model "$STAR_ROOT/checkpoints/steps_30000_pytorch_model.pt" \
  --calibrated-cache --scenario robot --size 320 --prompt "Pick up the red block."
```

The wrapper first queries available metrics on visible GPU 0. An explicit permission denial stops the run before loading any model. Otherwise it selects CUDA, offline FIFO and exactly enough calls to reach the chosen frame. It synchronizes before opening the CUDA profiler range and before closing it. This excludes loading, earlier frames, video decoding and the host scheduler. Inspect the corresponding `target/frames.jsonl` row to see whether the call performed calibration, refresh or partial reuse. Guarded verification launches additional kernels.

The [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) records the raw page with base units. The wrapper requests `dram__bytes_read.sum`, `dram__bytes_write.sum` and `gpu__time_duration.sum`. `counters.json` sums the profiled kernels. `kernel_dram_gbps` divides total bytes by summed kernel nanoseconds, numerically equal to decimal GB/s. This is a duration-weighted kernel rate. A sum of kernel times may double-count overlap and excludes gaps. Separate copy-engine traffic may be absent. Cache state, other GPU clients and profiler replay can affect results. Profiling timings should not be mixed into normal service-time benchmarks.

Keep the raw CSV, command, log and target trace private. To recompute a successful report, run `python -m edgedive.counters parse runs/hbm/raw.csv`. Missing metrics, unsupported scaling and incomplete data are rejected. The profile command returns status 2 on failure and leaves all unavailable numeric fields null. A [counter permission error](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-nsightcompute) is reported as `permission_denied`. If the profiler cannot initialize the CUDA API and reports error 36, the wrapper records `cuda_api_unsupported`. Use a compatible Nsight Compute and CUDA runtime. The tool makes no driver or permission changes.

## Effective bandwidth with CUDA events

```bash
python -m pip install -e '.[torch]'
python -m edgedive.bandwidth --out runs/probe --mib 256 --passes 2 --samples 64 --repeats 3
```

The probe preallocates two FP32 buffers. Each pass scales every element from source to destination. A pair of [CUDA events](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html) on a dedicated stream brackets a group of passes. Allocation, initialization, the pause and host-side output checks are outside the timed interval. Four samples warm up the probe and the destination is verified before and after collection.

For a 256 MiB buffer and two passes, one sample requests 536,870,912 bytes read plus 536,870,912 bytes written. Following the [CUDA effective bandwidth definition](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#effective-bandwidth-calculation), the rate in decimal GB/s equals requested bytes divided by elapsed milliseconds and by one million. The rate can include cache effects or delays from scheduling. Choose buffers larger than the device cache when studying sustained traffic.

Add `--starvla CHECKPOINT --base-vlm BASE` to run the probe alongside model calls. Supply `--video FILE --prompt TEXT` for recorded inputs. With a foreground policy, the script rotates three conditions across repetitions.

* `probe_only` keeps the model resident and issues no inference calls.
* `inference_only` runs the same input without the probe.
* `concurrent` runs inference while a second thread launches probe samples. It waits `--interval-ms` after each completed group. Only samples whose host start and synchronized completion fit inside one inference call enter the summaries. This window can include host preparation. Concurrent kernel execution is not guaranteed.

The inference passes start with empty caches. The script checks equality of the returned action sequences between the two foreground conditions in each repetition. Measurements stop on a difference or if no concurrent samples qualify. The probe itself consumes bandwidth and can affect inference latency.

`samples.csv` contains individual elapsed times and rates. `summary.json` includes within-run percentiles and the total requested bytes divided by total measured time. `config.json` records parameters and versions. Neither the rate nor the difference between rates measures the model's own HBM traffic. See the [A100 validation](results/v1.1/README.md).
