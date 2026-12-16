# Running trained agents

Both adapters accept a local checkpoint, an instruction and RGB frames. They return predictions to the caller. No pointer or robot driver is included. Begin with the upstream project's environment and install EdgeDive with `python -m pip install -e /path/to/EdgeDive`. Keep the two upstream environments separate. Model weights are external and retain their own licenses.

| Adapter | Source revision | Tested packages on CUDA 12.8 with PyTorch 2.8.0 |
| --- | --- | --- |
| GUI-Actor | [microsoft/GUI-Actor at 23f2721](https://github.com/microsoft/GUI-Actor/tree/23f27214d5043bc79dce3523af030364aadc4a0e) | transformers 4.51.3, qwen-vl-utils 0.0.8, accelerate 1.1.1 |
| StarVLA | [starVLA/starVLA at eb45118](https://github.com/starVLA/starVLA/tree/eb4511803ed87c3f85b3791160d3005e6c0d9c2b) | transformers 4.57.6, qwen-vl-utils 0.0.14, accelerate 1.5.2 |

These versions identify the tested paths. Follow the linked repositories for full dependencies. The EdgeDive `qwen` extra pins Transformers 4.57.6 and will conflict with the tested GUI-Actor environment. Use new output directories for each run.

## Desktop grounding

Make the upstream `src` directory importable and point `GUI_MODEL` to a local [GUI-Actor-3B-Qwen2.5-VL](https://huggingface.co/microsoft/GUI-Actor-3B-Qwen2.5-VL) directory. The adapter maps the first predicted normalized point to a pixel inside the image bounds. An empty candidate list produces an abstention.

```bash
gui_run() {
  edgedive bench --backend gui-actor --model "$GUI_MODEL" --device cuda \
    --scenario gui --size 320 --frames 8 --prompt "Click the red square." "$@"
}
gui_run --out runs/gui-dense
gui_run --identical-cache --out runs/gui-same
gui_run --window-cache --out runs/gui-windows
python -m edgedive.compare runs/gui-dense runs/gui-same
```

For a recording replace `--scenario gui` with `--video desktop.mp4`. The upstream model may resize the image. Returned pixels refer to the input resolution.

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
robot_run --window-cache --out runs/robot-windows
python -m edgedive.compare runs/robot-dense runs/robot-same
```

CLI replay supplies one RGB view. To provide synchronized views and state in Python, use `agent.predict([front, wrist], state=state)` on a loaded `StarVLA` adapter. Multi-image batches bypass window reuse. Each admitted observation returns one normalized chunk. Skipped observations produce no chunk. There is no interpolation, control or conversion to physical units.

## Check before using partial updates

`python -m edgedive.compare runs/robot-dense runs/robot-windows` prints CSV and exits with a nonzero status when outputs differ. It requires all-frame traces with matching frame indices and timestamps. Keep the actual input, model, prompt, preprocessing and device identical. Max absolute error is computed over normalized coordinates or the entire action chunk. Pixel agreement is tracked separately.

The [A100 check](results/README.md#agent-predictions) found drift from `--window-cache` in both trained adapters. Start with dense execution or `--identical-cache` for output-sensitive workloads. These checks use synthetic inputs and do not assess task performance.
