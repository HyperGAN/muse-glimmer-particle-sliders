---
name: add-particle-slider-model
description: Add or upgrade a model in HyperGAN Particle Sliders. Build its public product adapter, measure learning rates on native outputs, train a demo slider and qualify the Studio integration. Use for model onboarding such as Muse Glimmer 1.5.
---

# Add a Particle Slider model

## Establish the contract

1. Verify the release and output modality with the model owner. Pin the exact checkpoint revision and inspect the architecture, tokenizer, chat format, precision and license. Give incompatible revisions distinct model IDs. Preserve older adapters and aliases.
2. Check current HyperGAN repos and branches. Use the prevailing `<model>-particle-sliders` spelling for a new product unless directed otherwise. Check for an existing product before creating a public repo. Publish only when authorized. Commit and push working increments including the skill when requested. Keep weights, private app code, credentials and raw user data out of the public tree.
3. Compare [Anima](https://github.com/HyperGAN/anima-particle-sliders) and a product of the same modality against the [shared packages](https://github.com/HyperGAN/particle-sliders/tree/develop/packages) pinned by the target app. Use the matching entry points. For text, register a `particle_sliders.text_vibe_backends` TextBackend, a compatible `particle_sliders.merge_backends` provider and a CLI delegating to `particle_sliders_vibe.text_cli`. Bind the actual projection names, recipe, resource limits and model identity. Leave shared training, calibration, serialization and merging in the shared libraries.
4. Test an installed wheel. Check discovery, native conditioning, invalid snapshots and cross-model rejection. On real hardware compare baseline and zero strength, run an update, and reload the exported adapter in a fresh process. A CPU fixture verifies plumbing only.

## Tune before the demo

Choose a visible effect with disjoint training, selection and confirmation prompts. Freeze matched neutral and cued teacher replies once. Compare generator and critic rates and an update budget on the same examples with a fixed seed, horizon and formulation. Record the exact recipe, output digests and resource use. Stop unstable arms. Rank the effect in complete, uncued ON and OFF outputs, report breakage and check task fidelity. Use loss and hidden-state probes for diagnosis. Reserve the untouched prompts for confirmation. The [Muse Glimmer 1.5 example](https://github.com/HyperGAN/muse-glimmer-particle-sliders/tree/main/research) includes a fixed text panel and reproducible CLI.

Use a private staging instance or a restricted native worker to train a useful demonstration under the intended demo account while the public picker stays disabled. Transfer the selected training recipe. Let the demo calibrate its own strength. The raw dose from the screen and a calibrated export’s strength 1 can differ. Verify ownership and job completion, compare downloaded and reloaded artifacts, and check that zero restores baseline. A simulated run cannot qualify the native model. Confirm a visible effect on unseen prompts and keep failures in the record.

## Enable in Studio

Use the target app's current development branch and release workflow. Wire the catalog, native worker, runtime check, stages, sampler, merge path and documentation together. Keep unsupported runtimes unavailable and old model routes intact. Enable the model only after successful native qualification and demo verification. Test the picker, job creation, training, artifact download and replay. Report links to the code, evidence and demo, distinguishing branch, merge and deployment status.
