# Numerical response sessions

Use the [text plugin](README.md) to train a voice from a phrase, run a chat prompt or merge sliders. This additional interface is for comparing the decoder's final hidden vector, saving optimizer state and resuming a fit. It follows the shared [response session](https://github.com/HyperGAN/particle-sliders/blob/a4c21265c572ebd41314856df26dfe5f902203f8/packages/particle-sliders-core/src/particle_sliders/response.py) and [native inference](https://github.com/HyperGAN/particle-sliders/blob/a4c21265c572ebd41314856df26dfe5f902203f8/packages/particle-sliders-core/NATIVE-INFERENCE.md) contracts.

The package registers `muse-glimmer-1.5-30b` with four Particle Sliders entry points.

| Entry point under `particle_sliders` | Purpose |
| --- | --- |
| `text_vibe_backends` | Train on matched text histories, calibrate and generate answers |
| `merge_backends` | Combine signed text adapters and preserve each source's routing |
| `response_backends` | Train from an existing Vibe collection, inspect numerical responses and resume a checkpoint |
| `inference_backends` | Evaluate a standalone RAW response export on a new prompt |

## Train and resume

Start with a trusted local Vibe run from this model. The run directory must contain `teachers.json`, `frozen-targets.pt` and `frozen-source.json`. The loader uses Vibe's checks on the model identity, original vibe and file digests before acquiring a GPU. The training checkpoint includes local provenance. Keep it private and use the original package versions and cohort to resume.

```python
import json
import os
from pathlib import Path

from particle_sliders.response import open_response
from muse_glimmer_sliders.backend import BACKEND
from muse_glimmer_sliders.native import response_config

run = Path("runs/musician")
snapshot = os.environ["SNAPSHOT"]
vibe = json.loads((run / "frozen-source.json").read_text())["vibe"]
config = response_config(snapshot, run, cohort="musician-study-1", vibe=vibe)
with open_response(config) as session:
    session.step()
    session.checkpoint(run / "after-one.pt")

with open_response(config, resume=run / "after-one.pt") as session:
    session.train(stop_after=BACKEND.recipe.steps)
    control = session.evaluate(index=0, strength=0)
    adapted = session.evaluate(index=0, strength=1)
    session.export_inference(run / "response.pt")
```

Core owns each update, the checkpoint, the observation scope and the export. The configured total budget is the optimizer schedule horizon. Use `stop_after` for the desired number of updates. The two values can differ. The numerical session uses the same Joint2 initialization, 208 attention projections, fixed particle rate and batch size as Vibe.

## Read a standalone response

A new process only needs the export, the local snapshot and the matching runtime. The response is a float32 tensor of shape `(1, 6656)` at the last position of the formatted input. The supported raw strength range is −2 through +2. There is no calibration step for this numerical experiment.

```python
import os
from particle_sliders.inference import open_inference
from muse_glimmer_sliders.native import runtime

with open_inference(
    "runs/musician/response.pt",
    options=runtime(os.environ["SNAPSHOT"]),
    operation="response",
) as reader:
    result = reader.response(prompt="What is a good first song?", strength=1)
    print(result.shape, reader.selection)
```

Use the calibrated Vibe `.safetensors` file for chat, Studio and signed merges. The `.pt` response artifact has a distinct purpose and format. It cannot resume training or render media.

## Reproduce the checkpoint comparison

The [comparison script](research/check_response.py) reuses the original [short study](research/README.md) and its first 16-update checkpoint at generator rate 0.001 and critic rate 0.009. This test measures the numerical interface independently of the style scores. It requires no judge or writer. Use the same device and pinned packages as the study.

```bash
python research/check_response.py prepare --study runs/kvothe --out runs/response
for phase in first resume replay
do
    python research/check_response.py "$phase" --snapshot "$SNAPSHOT" --out runs/response || break
done
```

The first process checks the neutral response and saves step 1. The next resumes through step 16 and compares the name, dtype and value of every tensor with the uninterrupted Vibe fit. The last process reads only the response export, its expected results and the original model. It checks both vector digests before writing `proof.json`. The local working directory also contains training inputs and checkpoint paths. Keep it private.
