# Numerical response sessions

Use the [text plugin](README.md) to train a voice from a phrase, run a chat prompt or merge sliders. This additional interface is for comparing the decoder's final hidden vector, saving optimizer state and resuming a fit. It follows the shared [response session](https://github.com/HyperGAN/particle-sliders/blob/8320d0a86208b577fb7cd24ee7e7358bcce8d167/packages/particle-sliders-core/src/particle_sliders/response.py) and [native inference](https://github.com/HyperGAN/particle-sliders/blob/8320d0a86208b577fb7cd24ee7e7358bcce8d167/packages/particle-sliders-core/NATIVE-INFERENCE.md) contracts.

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
from particle_sliders.execution.session_worker import deliver_native, export_policy, save_checkpoint
from particle_sliders.export_v2 import EXPORT_V2
from muse_glimmer_sliders.backend import BACKEND
from muse_glimmer_sliders.native import response_config

run = Path("runs/musician")
snapshot = os.environ["SNAPSHOT"]
vibe = json.loads((run / "frozen-source.json").read_text())["vibe"]
config = response_config(snapshot, run, cohort="musician-study-1", vibe=vibe)
with open_response(config) as session:
    session.step()
    save_checkpoint(session, run / "after-one.pt", EXPORT_V2)

with open_response(config, resume=run / "after-one.pt") as session:
    session.train(stop_after=BACKEND.recipe.steps)
    control = session.evaluate(index=0, strength=0)
    policy = export_policy(None, run / "after-one.pt")
    save_checkpoint(session, run / "training.pt", policy)
    deliver_native(session, run / "response.pt", checkpoint=run / "training.pt", policy=policy)
```

The response export uses the same grouped histories and active mixer as the
Vibe fit. Keep `response.pt.export-v2.json` with the delivered weights. The
training checkpoints and their `.export-policy.json` records allow continuation.

Core owns each update, the checkpoint, the observation scope and the export. The configured total budget is the optimizer schedule horizon. Use `stop_after` for the desired number of updates. The two values can differ. The numerical session uses the same Joint2 initialization, 208 attention projections, fixed particle rate and batch size as Vibe.

## Check the training objective

At a shared continuation, let $t$ be the cued final hidden vector, $n$ the neutral vector and $y$ the adapted answer to the neutral input. The condition is the ordered pair $[t,n]$. In each phase the real residual is noise $e$ with standard deviation 0.15. The fake residual is $e + (y-t)$. Adding the target back gives the two candidates $t+e$ and $y+e$. Each phase draws its own noise and shares it across that pair.

The plain Joint2 score of a candidate $a$ is $(J(a,t,n)-J(t,a,n))/2$. This score vanishes at $a=t$. Text uses a continuous vector penalty. The critic update treats the generator output as fixed. Only the generator pass propagates through the adapted candidate. Hidden-state distance and next-token agreement are diagnostics.

The [loss input test](tests/test_backend.py) observes one real update on a tiny randomly initialized Glimmer. At initialization $y=n$, so the test can predict both residuals exactly from the frozen vectors and the seed. It checks the tensors the installed ParticleGAN loss received, the continuous conditions and the gradient paths. Run `pytest -q tests/test_backend.py -k matched_continuous_game`. For the full model, use the [skill](skills/add-particle-slider-model/SKILL.md) with `--fit` to verify the frozen vectors, engine receipt, draws and recorded loss arithmetic.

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

The [comparison script](research/check_response.py) reuses the frozen inputs
from the [short study](research/README.md) and the settings of its second
rate pair. The generator rate is 0.001 and the critic rate is 0.009.
Use the same GPU and pinned packages throughout. These checks need no
writer or judge.

A fixed seed alone did not give byte-identical GPU training runs on the
RTX A6000. Two fresh runs used the same rows and reported identical losses
for update 1. At that point 205 of the 208 up-projection weights already
differed. The largest absolute difference was 0.00015325. This happened
before checkpoint restore. Comparing a resumed run to the earlier,
unrestricted 16-update checkpoint also failed exact equality.

To isolate the effect of resuming, run the following commands in a fresh
output directory. The `control` phase trains an uninterrupted 16-update Vibe
adapter with deterministic PyTorch algorithms. All later phases detect its
receipt and use the same deterministic setting. The script checks exact
tensor equality. It does not use a numerical tolerance.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python research/check_response.py prepare --study runs/kvothe --out runs/response
for phase in control first resume replay
do
    python research/check_response.py "$phase" --snapshot "$SNAPSHOT" --out runs/response || break
done
```

The first response process checks the neutral vector and saves step 1.
The next resumes through step 16 and compares the name, dtype and value of
every tensor with the uninterrupted Vibe fit. The last process reads only
the response export, its expected results and the original model. It checks
both vector digests before writing `proof.json`. The local working directory
also contains training inputs and checkpoint paths. Keep it private.

For a separate comparison to the historical checkpoint, omit `control`
in a new directory. That mode preserves the historical training settings.
Report it separately from the deterministic comparison. Neither test
measures the quality of the character’s replies.

### Measured checkpoint result

The [deterministic GPU comparison](research/response-proof.json) passed on an
RTX A6000 with ParticleGAN 0.18.1 and the pinned Muse Glimmer 1.5 model.
The response session saved update 1, restored it in a fresh process, and
continued to update 16. The resulting 2,089 tensors matched the uninterrupted
Vibe fit across all 208 attention projections. A separate CPU readback
compared all 29,887,696 values byte for byte.

In a fourth process the standalone inference reader reproduced the exact
6,656-element vectors at strengths 0 and 1. The two vectors were different.
The JSON records the model revision, schedule, artifact checksums and both
vector digests. The original unrestricted run remains a failed comparison.

### Unified v21 checkpoint result

We repeated the four-process test on an RTX A6000 with
[ParticleGAN 0.19.0 and Unified v21](research/response-proof-v21.json).
Both the uninterrupted fit and the resumed fit started in the v21 runtime.
After restoring update 1 and finishing update 16, the response session matched
all 2,089 Vibe tensors. An independent CPU readback confirmed the same shape,
dtype and bytes for all 29,887,696 values. The inference-only export reproduced
the two 6,656-element vectors exactly.

The v20 and v21 studies used the same model revision, observation rows, seed,
rates and schedule. Strength zero produced the same vector across releases.
At strength one the two releases produced different vectors. This establishes
repeatability within each pinned training environment. The numerical test
does not measure character quality or support cross-release optimizer resume.

## Replay the first losses on CPU

Use the pinned environment that trained the adapter and its original Studio optimizer directory. The [replay](research/first_loss.py) needs the saved fit, uncalibrated adapter, training trace and frozen examples. It requires no model snapshot, GPU or external judge.

```sh
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python research/first_loss.py --fit "$FIT"
```

The replay uses the installed ParticleGAN components directly. It reconstructs all initial parameters from the recorded seed and the 208 projection dimensions. It checks the initialization record exactly. It redraws each phase’s first batch and noise, takes a fresh critic step, then computes the generator objective at the initial neutral response. It checks both totals, both adversarial terms, the critic penalty and the prior contribution against the training log with relative tolerance 0.0001 and absolute tolerance 0.000000001.

For the supported continuous conditional recipes, the paired term is the loss weight times the mean of $\operatorname{softplus}(s_{\rm real}-s_{\rm fake})$ over matched rows. Subtract this term from the generator adversarial loss to recover the weighted conditional term. The script measures both the full adversarial gradient and the conditional gradient with respect to the adapted response. It also checks ownership of the particle bank and evaluates every position of the learning-rate schedule without taking more optimization steps. See [the measured results](research/RESULTS.md#recomputing-the-first-update-from-the-saved-vectors).
