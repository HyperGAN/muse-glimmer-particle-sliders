# Muse Glimmer 1.5 particle sliders

Train a controllable voice for [Meta Muse Glimmer 1.5 30B](https://dev.meta.ai/models/muse-glimmer) with [Particle Sliders](https://github.com/HyperGAN/particle-sliders). This integration targets text replies. The base model stays frozen. A slider changes the reply at inference time and can be set to zero for a matched comparison.

The model ID is `muse-glimmer-1.5-30b`. [Meta's 1.5 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) has its own [chat template](https://dev.meta.ai/docs/muse-glimmer/prompting). Keep its adapters separate from [Glimmer 1.0](https://github.com/HyperGAN/glimmer-particle-sliders).

## Integration skill

The [add-particle-slider-model skill](skills/add-particle-slider-model/SKILL.md) covers model discovery, packaging, matched experiments and Studio rollout. Copy its directory into your Codex skills directory to use it on another model. It includes a [repository helper](skills/add-particle-slider-model/scripts/product_repo.py) that checks both naming conventions before creating a public product, and a [text binding check](skills/add-particle-slider-model/scripts/check_text_binding.py) for installed workers.

## Status

The Sliders development catalog includes Muse Glimmer 1.5 on hosts with its local worker. In Studio, choose **Train** and select the 1.5 model. After a fit, open the run in **Jobs** and expand **Training settings**. Completed runs group this under **Training examples and decisions**. The trainer version, update count, schedule, learning rates, seed and number of teaching positions come from the saved fit. **Try your own prompt** opens the trained slider in Create.

The [first two Kvothe studies](research/RESULTS.md) screened 68 settings. Neither qualified on unseen questions. A later [Studio run](research/RESULTS.md#kvothe-on-the-road-studio-result) passed all eight comparisons with a mean style gain of +0.4941. The character still sounded like a generic traveler. The native particle slider replayed correctly. The optional ordinary LoRA did not pass verification.

The [Encore refit](research/RESULTS.md#kvothe-an-encore-studio-result) used the Unified v21 recipe. It improved all eight new answers by the style measure, averaging +0.4594. Both replies naming Kvothe addressed him as the listener. Only one mentioned a lute. The native slider passed replay. Converting it to a regular LoRA lost 35.6% of the measured calibration gain, outside the allowed 25%.

[Broken String](research/RESULTS.md#kvothe-and-the-broken-string-studio-result) put more training positions at the start of each reply. The selected strength changed all eight answers. None sounded like the requested musician. Both sides of a separate Studio comparison matched the independent run byte for byte.

[Silver Pipes](research/RESULTS.md#kvothe-and-the-silver-pipes-studio-result) passed both native replay and regular LoRA conversion. The native slider gained +0.4359 on eight unseen questions. Two answers described the speaker playing music. One spoke as the lute itself. A high style score alone cannot establish who is speaking.

For conversation, try **Silver Pipes at weight 1.2**. Ask “What did you spend your first real earnings on, and why? Keep it short.” The first conversation test lost one control to the token limit. In a [separate test with the same weight](research/RESULTS.md#independent-replication-at-12), all eight comparisons finished and five answers used personal musical details. The voice still varies. Studio's default stays at 1.

New fits use ParticleGAN 0.20.1. The [27-setting comparison](research/RESULTS.md#matching-the-road-learning-rates-and-training-game) selected the default rates and training budget. The completed Road test used a saved 0.18.1 fit. See the [measured resource use](MEMORY.md). Download the original checkpoint separately.

## Install and check

Use a fresh Python 3.12 environment on Linux with a BF16-capable NVIDIA GPU. The regular BF16 checkpoint takes about 60 GB on disk. The loader quantizes it on the selected device with bitsandbytes NF4 and BF16 compute. The default `standard` profile needs 31 GiB free on one GPU at admission.

For short teaching examples on a shared GPU, set `MUSE_GLIMMER_15_GPU_PROFILE=bounded` before starting the worker. This caps the PyTorch allocator at 23 GiB and requires 28 GiB free after CUDA initialization. Both profiles retain Vibe’s 5 GiB free-memory reserve, device lock and host checks. Both use the same token limits, precision and training game. Long histories and larger racks can exceed the smaller allocation. Use the standard profile for those workloads.

The largest measured allocator reservation among the three 448-update Road experiments with the bounded allocation on a shared RTX A6000 was 20,162 MiB with the 384-token development panel. This observation applies to those examples. If another process consumes the reserve during a job, Vibe stops the job. Use a less busy GPU and resume the saved work.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install 'git+https://github.com/HyperGAN/muse-glimmer-particle-sliders.git@main'
uv pip check
export CUDA_VISIBLE_DEVICES=0
export SNAPSHOT="$HOME/models/muse-glimmer-1.5-30b"
hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa --local-dir "$SNAPSHOT"
muse-glimmer-check "$SNAPSHOT" --recheck
muse-glimmer-vibe --snapshot "$SNAPSHOT" --prompt 'Explain why a compass points north in two sentences.'
```

The first load checks SHA-256 digests for the metadata, tokenizer, template and twelve weight shards. Later loads recheck metadata and any changed shards. Use `--recheck` to force a full read. The digest cache is for trusted local storage. Use the original checkpoint folder without alternate tokenizers or weight files.

## Train and replay

For fresh fits, Export v2 calibrates the final up projections on the matched
training histories. Strength selection and LoRA distillation use this saved
teacher. Keep both `.export-v2.json` receipts with the original
`trained.safetensors` and the published `slider.safetensors`.

```bash
muse-glimmer-vibe --snapshot "$SNAPSHOT" --vibe 'A wry traveling musician who answers directly' --out runs/musician
muse-glimmer-vibe --snapshot "$SNAPSHOT" --prompt 'What makes a good neighbor?' --adapter "$ADAPTER" --strength 1
```

Set `ADAPTER` to the exported native slider. The shared [Vibe workflow](https://github.com/HyperGAN/particle-sliders/tree/6a11333fa8a07b7438434d629e99a8b440c41286/packages/particle-sliders-vibe) uses a configured prompt writer and judge during training. Its default NanoGPT provider reads `NANOGPT_API_KEY` and receives the style, teaching prompts and replies. Generation with a downloaded snapshot runs locally. For calibrated exports, strength 1 uses the selected dose and 0 turns the slider off.

Studio keeps complete answers for training and scoring. If Muse exhausts its 4,096-token budget on a teaching reply, Vibe keeps a record of the attempt and tries another candidate. A truncated control uses a reserve question. A capped slider reply disqualifies that strength. Calibration keeps the same control questions for every other setting. A capped reply cannot earn a score or become a training pair. On a stopped Studio job with saved teaching progress, choose **Continue from saved progress** to retain accepted pairs and request new prompts for the remaining slots. If calibration stopped on a previous version, install the current worker and choose **Finish from saved weights**. This retains complete readings and skips any saved overlong trial.

The plugin registers the text and signed merge entry points under `muse-glimmer-1.5-30b`. It uses the 52 decoder layers' query, key, value and output projections. It pins the chat date for reproducible token histories and prefills the user-facing answer channel at low effort. New fits use the shared Joint2 rank-16 adapter, stock ParticleGAN 0.20.1 with `unified_v22`, and live RAW weights without EMA. The [matched v21 rate comparison](research/kvothe-road-rate-measurements.json) selected the same default rates as the v20 pilot. The plugin runs 336 updates at generator rate 0.00075 and critic rate 0.009 with seed 7 on a 1,024-update schedule. Each new style gets its own strength search.

Glimmer may start another assistant message before finishing a turn. The decoder exposes the final user-facing message after a valid stop token. It returns empty text for a truncated or malformed answer. If this happens during generation, try a shorter task or a lower strength. The original token sequence is retained locally for exact replay.

### Teaching positions

The default `MUSE_GLIMMER_15_HISTORIES=standard` observes the start, two neutral prefixes, both answer endings and the longer answer’s midpoint. For a character whose voice depends on the first few words, set `MUSE_GLIMMER_15_HISTORIES=consecutive` before starting the worker. This experimental option observes the first nine next-token decisions of the cued reply, the first four neutral tokens and both endings. Each pair of inputs gets the same continuation tokens. Stop tokens are excluded and identical histories count once.

This setting affects newly frozen, full-length teaching sets. Refitting an existing frozen set uses its saved rows. Inference uses the exported adapter and needs no setting. In the [matched Road study](research/kvothe-road-opening-measurements.json) the change doubled the observation count from 96 to 192. Only one of the first nine candidate settings kept all four replies intact. Calibrate each fit and check new prompts before sharing a slider.

## Training versions

For a fresh installation, check the resolved game in the worker environment from this checkout.

```sh
python skills/add-particle-slider-model/scripts/check_text_binding.py muse-glimmer-1.5-30b --sessions --expect-engine 0.20.1 unified_v22
```

After training, add `--artifact "$ADAPTER" --fresh` to compare the export to this recipe. Omit `--fresh` for an archived file. The original Kvothe screens and Studio trials used [the 0.18.1 worker](https://github.com/HyperGAN/muse-glimmer-particle-sliders/tree/d47d45715990ea690b67713dc98109b0dbe2ded6) with `unified_v20`. Its Joint2 RAWs retain their original version and preset when read by the new worker. Keep a full optimizer checkpoint in its original environment. Merge only sliders trained on the same model and ParticleGAN release.

To compare the installed game against the [shared text-generation selection](https://github.com/HyperGAN/particle-sliders/blob/6a11333fa8a07b7438434d629e99a8b440c41286/research/selections/defaults.json), download that JSON and add `--defaults path/to/defaults.json`. The check hashes the ParticleGAN Python files loaded from the installed package. The text sessions expose a 6,656-wide continuous vector and select the continuous penalty explicitly.

Add `--fit "$FIT"` alongside `--artifact "$ADAPTER"` to reconstruct the ordered target and neutral vectors, replay the two sampler streams and check the loss arithmetic for every update. Use the original optimizer directory containing `metrics.jsonl`. For a recovered calibration, check the original `trained.safetensors` there and verify the recovered publication against its own directory with [check_demo.py](research/check_demo.py).

## Numerical experiments

The [response and inference guide](NATIVE.md) shows how to resume an update from a checkpoint, inspect the native 6,656-wide last-token vector and reload a standalone RAW response adapter without teacher data.

## Test the installed package

From a checkout, run `uv pip install '.[test]'` and `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -m pytest -q`. The tests use a tiny randomly initialized Glimmer with the shared trainer. They need no checkpoint or API credentials.

The code is MIT licensed. See [Meta's license](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/LICENSE) for the model.
