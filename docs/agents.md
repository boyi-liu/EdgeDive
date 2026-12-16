# Running external agents

Start with the upstream environment for the chosen policy. Install this checkout with `python -m pip install -e /path/to/EdgeDive` there. Keep the agent environments separate from the EdgeDive Qwen extra. For example, GUI-Actor at the revision below pins Transformers 4.51.3 while the window cache targets 4.57.6. Admission policies run above either adapter. The optional visual window cache is restricted to the Qwen and mini backends.

## Desktop grounding

The adapter follows the [GUI-Actor inference API](https://github.com/microsoft/GUI-Actor/blob/23f27214d5043bc79dce3523af030364aadc4a0e/src/gui_actor/inference.py). Install its dependencies, make `gui_actor` importable, and provide a local [Qwen2.5-VL pointer checkpoint](https://huggingface.co/microsoft/GUI-Actor-3B-Qwen2.5-VL).

```bash
edgedive bench --backend gui-actor --model ./checkpoints/GUI-Actor-3B-Qwen2.5-VL \
  --prompt "Locate the close button" --device cuda --video desktop.mp4 --out runs/desktop
```

The first normalized point is mapped to a bounded pixel location on the input frame. A model without a candidate returns an abstention.

## Robot observation replay

Use [StarVLA](https://github.com/starVLA/starVLA/blob/eb4511803ed87c3f85b3791160d3005e6c0d9c2b/starVLA/model/framework/VLM4A/QwenOFT.py) with its own model and dataset configuration. Only load trusted checkpoints. Keep the upstream run directory, statistics and configuration beside its checkpoint. Configure the model's base weights in that environment.

```bash
edgedive bench --backend starvla --model /path/to/run/checkpoints/model.pt \
  --prompt "Locate the block" --device cuda --video tabletop.mp4 --out runs/tabletop
```

CLI replay supplies one RGB view. For a policy requiring multiple views or proprioception call `StarVLA(model, instruction).predict([front, wrist], state=state)` with synchronized inputs. The policy returns one normalized chunk per decision. Skipped observations produce no new chunk. This adapter performs no control, interpolation, calibration or physical-unit conversion.

## Validation boundary

The adapter tests inject deterministic model doubles to check request fields, image sizes, coordinates, missing predictions, finite values and chunk shape. They do not establish model accuracy or checkpoint compatibility. Real checkpoint verification must be reported separately with the upstream revision and model identifier.
