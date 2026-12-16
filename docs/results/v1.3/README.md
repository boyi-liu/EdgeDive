# EdgeDive v1.3 · GUI-Actor click accuracy and inference time

On a shared A100, `graph` returned **the same 109 normalized points and pixels as native GUI-Actor**, including all 13 misses. Both hit **96/109** targets. Mean time after the first observation fell from 3,599.45 to 373.69 ms. This is **9.63×** over the pinned native implementation and **1.18×** over a control that moves the window boundaries to the CPU. The second comparison is especially relevant when an application already avoids reading GPU scalar indices inside its attention loop.

## Unmodified desktop screenshots

Every entry in the [ScreenSpot-v2 desktop annotations](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/blob/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c/screenspot_desktop_v2.json) with an original size of 960 × 540 was included in file order. That yielded 109 distinct Windows screens. Their decoded RGB hashes are distinct. The model applied its own preprocessing. Each image had its own instruction. We did not modify these screenshots, choose tasks by predicted success or drop misses. This resolution-specific study covers a subset of ScreenSpot-v2.

| Mode | First mean (ms) | Warm mean (ms) | Warm P50 (ms) | Warm P95 (ms) | Warm × | All × |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | 4,195.88 | 3,599.45 | 4,152.20 | 4,381.23 | 1.00 | 1.00 |
| `host` | 384.17 | 440.57 | 460.68 | 537.82 | 8.17 | 8.19 |
| `layout` | 4,497.47 | 387.00 | 404.14 | 470.34 | 9.30 | 8.49 |
| `graph` | 5,763.73 | 373.69 | 386.83 | 456.92 | 9.63 | 8.52 |

Both tables report end-to-end per-observation latency. `Warm ×` divides summed native time by the corresponding mode's time after excluding the first observation of each pass. `All ×` includes those first calls, including calibration and graph setup. The desktop run used one pass, so each first-call entry is a single measurement. There were 108 warm calls per mode. With setup included `graph` achieved 8.52× over native and 1.04× over `host`. Its first call took 5.76 seconds. For short sessions check setup time before enabling capture.

**What the baseline measures.** `native` uses the [Transformers 4.51.3 masked SDPA implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L270-L313). The upstream loop slices a device mask with scalar boundaries. The `host` diagnostic uses a block pre-hook to copy each boundary tensor to CPU once per call. It still builds a mask for every block, with no retained image state. Most of the difference from native already appears in this control. The comparison does not isolate CUDA synchronization time.

`layout` retains window order, rotary tables and two boolean masks. `graph` adds the fused Q/K rotation and CUDA Graph replay. Both run all vision blocks on these changed inputs. All 108 subsequent observations per mode were full refreshes. The 2,584-row layout retained 13,354,112 bytes for masks within a 30,372,528-byte snapshot. The masks grow quadratically with row count. These logical counts exclude CUDA Graph pools, model weights, workspaces and allocator overhead. Direct HBM counters [remain restricted](../v1.1/README.md#memory-measurements).

### Click accuracy

| Target | Hits per mode | Top-1 accuracy | Pixel agreement with native |
| --- | ---: | ---: | ---: |
| Text | 53/56 | 94.64% | 56/56 |
| Icon | 43/53 | 81.13% | 53/53 |
| **Total** | **96/109** | **88.07%** | **109/109** |

No mode abstained. The maximum pixel shift was zero. All normalized values were exactly equal. Ten of the 13 misses were icons. The optimized modes preserved those errors.

[Desktop click trace](desktop.csv) contains the zero-based annotation index, observation hash, target box, normalized point, pixel, outcome, mode order and timing. We compare the integer click with the original pixel rectangle, including the top and left edges and excluding the bottom and right edges. An abstention counts as a miss. `exact` requires both normalized coordinates and pixels to match the native output, or both to abstain. `same_pixel` compares only pairs that produced two points. `max_pixel_shift` uses Euclidean distance on those pairs.

The model used the existing EdgeDive GUI prompt with the original dataset instruction and the SDK's placeholder path, taking the first candidate without a verifier model. This protocol measures the installed adapter's top-1 accuracy. It does not reproduce an upstream leaderboard or measure multi-step GUI task completion.

## Controlled stream

The [stream trace](stream.csv) uses the first four of the same screenshots. Each sequence goes through the original image, two positions of a 12 × 12 black-and-white marker outside the target box and one exact repeat of the second marked image. We ran these 16 observations three times, resetting policies between passes. This is a deterministic change pattern on labeled screenshots. It adds no independent tasks to the 109 above.

| Mode | First mean (ms) | Warm mean (ms) | Warm P50 (ms) | Warm P95 (ms) | Warm × | All × |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | 3,867.31 | 3,875.44 | 3,906.26 | 4,097.02 | 1.00 | 1.00 |
| `host` | 495.58 | 479.01 | 488.05 | 552.42 | 8.09 | 8.07 |
| `dynamic` | 4,445.29 | 387.81 | 402.85 | 489.11 | 9.99 | 6.04 |
| `graph` | 5,219.95 | 370.70 | 388.19 | 470.57 | 10.45 | 5.75 |
| `auto` | 5,033.57 | 367.95 | 392.76 | 457.73 | 10.53 | 5.88 |

Each mode hit 36/48 targets across the repeated observations. All normalized coordinates and pixels agreed with native. The fast modes each calibrated three times, reused 12 identical inputs and fully refreshed 33 changed inputs. Neither `dynamic` nor `auto` found a smaller group that matched the native prefix exactly for this layout. They took the `no_matching_shape` branch, with **zero partial updates**. The speedup here reflects the attention implementation, graph replay where enabled and exact-input hits. These data cannot establish a benefit for partial window selection on this GUI layout.

For `graph` the 24 marker changes averaged 405.59 ms, the 12 repeats 268.35 ms and the nine subsequent screen changes 414.13 ms. The three warm means were 396.28, 347.67 and 368.16 ms. The difference between `auto` and `graph` was small compared with this variation. The `host` control was fastest when including setup on these short runs.

## Protocol and checks

* The [GUI-Actor-3B-Qwen2.5-VL weights](https://huggingface.co/microsoft/GUI-Actor-3B-Qwen2.5-VL/tree/5fb97348752cb3d50be9709f47d9ae6c99725949) ran in BF16 with the [pinned SDK](https://github.com/microsoft/GUI-Actor/tree/23f27214d5043bc79dce3523af030364aadc4a0e), Python 3.10.12, PyTorch 2.8.0, CUDA 12.8, Transformers 4.51.3, Triton 3.4.0, Pillow 11.0.0 and NumPy 1.26.3.
* Both studies ran on shared A100-SXM4-80GB GPUs. Each study used one GPU, one resident model, a single RGB view and one in-flight call. Compare modes **within** each study. Other clients were active. Device load especially affects the native scalar reads. After the first call, native desktop times ranged from 440.39 to 4,582.44 ms. Fifteen of 108 were below one second. These ratios are specific to this stack and cannot predict performance on dedicated GPUs, FlashAttention, a different Transformers version or local edge hardware.
* The first input warmed the native model once before timing. Each mode started with an empty snapshot. Order rotated by frame and reversed on odd passes. Each mode appeared equally often in every position after the first observation. The host timer covers PIL conversion, processor, vision, language model and pointer head through CPU return. Loading weights, decoding the ZIP, constructing markers, switching policies, comparing outputs and writing traces are outside the timer.
* For each observation the exact same RGB array and instruction went through every mode. Native output comparison ran outside the timed call. The accelerated timing runs omitted the additional per-update embedding check. Use `--verify-vision` on new data when per-update checking and fallback are required. A matching first-frame calibration alone cannot guarantee future equality.
* In a separate three-screen check with `--modes graph --verify`, the two changed embeddings matched the full native result. These two calls averaged 1,042.49 ms with verification versus 627.68 ms for native in the same check. This tiny sample is a correctness check. All seven fast modes also matched the eight archived synthetic GUI predictions, including the single changed update per mode. The `auto` CLI matched the same trace. No additional tasks enter the primary accuracy denominator.
* [StarVLA regression](starvla.csv) ran `dynamic`, `graph` and `auto` through the shared interface on the [six v1.2 inputs](../v1.2/README.md#action-agreement). Each mode matched all 577 native 8 × 7 normalized action chunks. The decoded input and action hashes matched v1.2, with no disabled caches. `dynamic` ran 564 partial updates. The StarVLA stack used Transformers 4.57.6 and split SDPA. These predictions were offline. No GUI clicks or robot actions were dispatched.

## Reproduce

Rescore the published CSVs with only EdgeDive and NumPy. This recomputes hit flags and coordinate agreement, checks input hashes for consistency, validates execution order and reports timing summaries. The report exits nonzero on click drift or a disabled optimization.

```bash
python -m edgedive.grounding report docs/results/v1.3/desktop.csv
python -m edgedive.grounding report docs/results/v1.3/stream.csv
```

For CUDA replay, use a fresh [GUI-Actor environment](../../agents.md#desktop-grounding) and set `GUI_MODEL` and `GUI_ACTOR_ROOT`. The following downloads the pinned archive and desktop labels into a new directory. The ZIP can be read directly.

```bash
export SCREENS=runs/screenspot
mkdir -p runs
mkdir "$SCREENS"
base=https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c
for name in screenspot_desktop_v2.json screenspotv2_image.zip; do
  curl -fL --retry 3 "$base/$name" -o "$SCREENS/$name"
done
(
  cd "$SCREENS"
  sha256sum --check <<'DIGESTS'
96f494e0b28eead9187c67794b02bde63350b9cb753acc5fc0384fa77c7182a4  screenspot_desktop_v2.json
750555b8b06e3898634c610cd904600feb7ec7ca530e625a00c1416a73d829ee  screenspotv2_image.zip
DIGESTS
)
```

```bash
export PYTHONPATH="$GUI_ACTOR_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
python -m edgedive.grounding run --dataset "$SCREENS" --model "$GUI_MODEL" \
  --modes host layout graph --out runs/gui-desktop
python -m edgedive.grounding run --dataset "$SCREENS" --model "$GUI_MODEL" \
  --workload stream --limit 4 --repeats 3 --modes host dynamic graph auto --out runs/gui-stream
python -m edgedive.grounding run --dataset "$SCREENS" --model "$GUI_MODEL" \
  --limit 3 --verify --modes graph --out runs/gui-checked
```

Use the separate [StarVLA instructions](../v1.2/README.md#reproduce) with `--modes dynamic graph auto` for the 577-frame regression. The [paired timing code](https://github.com/boyi-liu/EdgeDive/commit/febfeaf39900e0fddfe52ded7961c5843b441d0c), [StarVLA regression](https://github.com/boyi-liu/EdgeDive/commit/7d8a05713135ca2fac924233cd85102479f3df81) and [verification checks](https://github.com/boyi-liu/EdgeDive/commit/d992f82d692c94d2d9d8d8d21a317ae6326f6e00) identify measured revisions. Report validation was tightened after the timing run. The timed execution path is unchanged.

**Dataset credit.** Screens and labels came from [OS-Copilot/ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c). The CSVs include a subset of the annotation fields, rearranged and joined with EdgeDive measurements. Those source annotations retain the [Apache 2.0 license](Apache-2.0.txt). Images, prompts, model files and raw system logs are excluded.
