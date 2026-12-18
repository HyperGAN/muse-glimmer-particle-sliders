# Muse Glimmer 1.5 particle sliders

Train a controllable voice for [Meta Muse Glimmer 1.5 30B](https://dev.meta.ai/models/muse-glimmer) with [Particle Sliders](https://github.com/HyperGAN/particle-sliders). This integration targets text replies. The base model stays frozen. A slider changes the reply at inference time and can be set to zero for a matched comparison.

The model ID is `muse-glimmer-1.5-30b`. [Meta's 1.5 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) has its own [chat template](https://dev.meta.ai/docs/muse-glimmer/prompting). Keep its adapters separate from [Glimmer 1.0](https://github.com/HyperGAN/glimmer-particle-sliders).

## Integration skill

The [add-particle-slider-model skill](skills/add-particle-slider-model/SKILL.md) covers model discovery, packaging, matched experiments and Studio rollout. Copy its directory into your Codex skills directory to use it on another model.

## Status

Native qualification is in progress. This repository does not include the base weights.
