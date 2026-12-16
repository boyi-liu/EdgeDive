# Running trained agents

Both adapters accept a local checkpoint, an instruction and RGB frames. They return predictions to the caller. No pointer or robot driver is included. Begin with the upstream project's environment and install EdgeDive with `python -m pip install -e /path/to/EdgeDive`. Keep the two upstream environments separate. Model weights are external and retain their own licenses.

| Adapter | Source revision | Tested packages on CUDA 12.8 with PyTorch 2.8.0 |
| --- | --- | --- |
| GUI-Actor | [microsoft/GUI-Actor at 23f2721](https://github.com/microsoft/GUI-Actor/tree/23f27214d5043bc79dce3523af030364aadc4a0e) | transformers 4.51.3, qwen-vl-utils 0.0.8, accelerate 1.1.1 |
| StarVLA | [starVLA/starVLA at eb45118](https://github.com/starVLA/starVLA/tree/eb4511803ed87c3f85b3791160d3005e6c0d9c2b) | transformers 4.57.6, qwen-vl-utils 0.0.14, accelerate 1.5.2 |

These versions identify the tested paths. Follow the linked repositories for full dependencies. The `gui` and `qwen` extras pin different Transformers versions. Install them in separate environments. Use new output directories for each run.

## Desktop grounding

Make the upstream `src` directory importable and point `GUI_MODEL` to a local [GUI-Actor-3B-Qwen2.5-VL](https://huggingface.co/microsoft/GUI-Actor-3B-Qwen2.5-VL) directory. The adapter maps the first predicted normalized point to a pixel inside the image bounds. An empty candidate list produces an abstention.

```bash
# From the EdgeDive checkout, in the GUI-Actor environment.
python -m pip install -e '.[gui]'
export PYTHONPATH="$GUI_ACTOR_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
gui_run() {
  edgedive bench --backend gui-actor --model "$GUI_MODEL" --device cuda \
    --scenario gui --size 320 --frames 8 --prompt "Click the red square." "$@"
}
gui_run --out runs/gui-dense
gui_run --identical-cache --out runs/gui-same
gui_run --window-cache --out runs/gui-windows
gui_run --fast-vision graph --verify-vision --out runs/gui-checked
python -m edgedive.compare runs/gui-dense runs/gui-same
python -m edgedive.compare runs/gui-dense runs/gui-checked
```

For a recording replace `--scenario gui` with `--video desktop.mp4`. The upstream model may resize the image. Returned pixels refer to the input resolution.

For the [labeled click evaluation](results/v1.3/README.md), set `GUI_ACTOR_ROOT` to the pinned upstream checkout, `GUI_MODEL` to the checkpoint and `SCREENS` to the directory containing the ScreenSpot-v2 ZIP and JSON files. Use CUDA with the tested Triton stack for graph replay. The first command below requires only the core package.

```bash
python -m edgedive.grounding report docs/results/v1.3/desktop.csv
python -m edgedive.grounding run --dataset "$SCREENS" --model "$GUI_MODEL" \
  --platform desktop --resolution 960 540 --modes host layout graph --out runs/desktop
```

The `host` control moves the two boundary tensors to the CPU once per image in the masked SDPA version. It retains no cross-image state. The seven [fast modes](performance.md) support either agent. The older GUI-Actor `--window-cache` still performs unchecked window updates for compatibility.

## Robot observation replay

Use the [Qwen2.5-VL-OFT-LIBERO-4in1 checkpoint](https://huggingface.co/StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1) with its original directory layout. Set `STAR_ROOT` to the directory containing `config.yaml`, `dataset_statistics.json` and `checkpoints/`. Point `QWEN` to an absolute directory ending in `Qwen2.5-VL-3B-Instruct` for the [base model](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). Use trusted weights with a compatible SDK and keep weights-only deserialization enabled.

```bash
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
robot_run() {
  edgedive bench --backend starvla --device cuda --base-vlm "$QWEN" \
    --model "$STAR_ROOT/checkpoints/steps_30000_pytorch_model.pt" \
    --scenario robot --size 320 --frames 8 --prompt "Pick up the red block." "$@"
}
robot_run --out runs/robot-dense
robot_run --identical-cache --out runs/robot-same
robot_run --window-cache --out runs/robot-guarded
robot_run --calibrated-cache --out runs/robot-calibrated
python -m edgedive.compare runs/robot-dense runs/robot-guarded
python -m edgedive.compare runs/robot-dense runs/robot-calibrated
python -m edgedive.compare runs/robot-dense runs/robot-same
```

CLI replay supplies one RGB view. To provide synchronized views and state in Python, use `agent.predict([front, wrist], state=state)` on a loaded `StarVLA` adapter. Multi-image batches bypass window reuse. Each admitted observation returns one normalized chunk. Skipped observations produce no chunk. There is no interpolation, control or conversion to physical units.

## Check before using partial updates

`python -m edgedive.compare runs/robot-dense runs/robot-calibrated` prints CSV and exits with a nonzero status when outputs differ. It requires all-frame traces with matching frame indices and timestamps. Keep the actual input, model, prompt, preprocessing and device identical. Max absolute error is computed over normalized coordinates or the entire action chunk. Pixel agreement is tracked separately.

The [v1.0 A100 check](results/README.md#agent-predictions) found numerical drift in both trained adapters. Since v1.1, StarVLA's `--window-cache` verifies partial updates against native vision. `--calibrated-cache` is an experimental option for measuring the cost of the calibrated computation without that extra pass. See [cache internals](cache.md) and the [v1.1 results](results/v1.1/README.md).

For faster single-view StarVLA inference see the [v1.2 guide](performance.md). Start with `--fast-vision layout --verify-vision` or use `--fast-vision graph --verify-vision` on CUDA with Triton. The [performance study](results/v1.2/README.md) measures setup, steady-state latency and action agreement. Run `python -m edgedive.performance --help` to compare modes in rotating order.

For a paired experiment in one process, run the following in the StarVLA environment. The optional `--clip FILE PROMPT` can be repeated for recorded observations after installing OpenCV.

```bash
python -m edgedive.action_suite --model "$STAR_ROOT/checkpoints/steps_30000_pytorch_model.pt" \
  --base-vlm "$QWEN" --frames 48 --seeds 7 37 119 --out runs/actions
```

The suite tests native inference, the v1.0 algorithm, calibrated reuse and guarded reuse. It checks frame hashes, indices and timestamps across all modes. Exact output comparison covers every coordinate and time step of every normalized chunk. A mismatch in either new mode exits nonzero. Inspect `matrix.csv` for the number of partial updates and disabled frames, even if the outputs match. A run that only takes the dense path cannot establish a caching benefit.
