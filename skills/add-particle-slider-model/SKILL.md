---
name: add-particle-slider-model
description: Add or upgrade a model in HyperGAN Particle Sliders. Build its public product adapter, measure learning rates on native outputs, train a demo slider and qualify the Studio integration. Use for model onboarding such as Muse Glimmer 1.5.
---

# Add a Particle Slider model

## Establish the contract

1. Verify the release and output modality with the model owner. Pin the exact checkpoint revision and inspect the architecture, tokenizer, chat format, precision and license. Give incompatible revisions distinct model IDs. Preserve older adapters and aliases.
2. Check current HyperGAN repos and branches. Use the prevailing `<model>-particle-sliders` spelling for a new product unless directed otherwise. Check for an existing product before creating a public repo. Publish only when authorized. Commit and push working increments including the skill when requested. Keep base weights, private app code, credentials and raw user data out of the public tree.
3. Compare [Anima](https://github.com/HyperGAN/anima-particle-sliders) and a product of the same modality against the [shared packages](https://github.com/HyperGAN/particle-sliders/tree/develop/packages) pinned by the target app. Use the matching entry points. For text, register a `particle_sliders.text_vibe_backends` TextBackend, a compatible `particle_sliders.merge_backends` provider and a CLI delegating to `particle_sliders_vibe.text_cli`. Bind the actual projection names, recipe, resource limits and model identity. Leave shared training, calibration, serialization and merging in the shared libraries.
4. Test an installed wheel. Check discovery, native conditioning, invalid snapshots and cross-model rejection. On real hardware compare baseline and zero strength, run an update, and reload the exported adapter in a fresh process. A CPU fixture verifies plumbing only.

## Publish and check the product

For an authorized public integration, create the new repository under the requested owner after checking for duplicates and inspecting at least two recent products. Publish the package and its tested install command together. Use the owner’s branch convention. HyperGAN products usually have a public `main` branch and a `develop` branch for release verification. Verify both refs in the new repository before depending on them. Pin the exact shared-library revision for every qualification run.

Run the repository helper from the skill directory with an authenticated GitHub CLI. Use the model stem without the suffix. It counts active public HyperGAN products, excludes forks and the proposed product, checks both spellings and reports the URL. For Muse Glimmer the following command finds the existing public repository.

```sh
python scripts/product_repo.py muse-glimmer
```

For a new model with authorization to publish, use `python scripts/product_repo.py "$SLUG" --create`. This creates an empty public repository when the plan says `planned`. It never pushes files or changes an existing repo. Inspect an existing name or an archived product before deciding how to proceed. For a newly created product, review the tracked files, set the returned URL as the remote, commit the source and skill, then publish both branches with `git push --atomic origin HEAD:main HEAD:develop`. Confirm both tips with `git ls-remote --heads origin main develop`.

For a text plugin, run the following from the installed skill directory using the worker environment. Supply the actual model ID and paths. Omit the catalog until staged and the artifact until trained.

```sh
python scripts/check_text_binding.py "$MODEL" --catalog "$STUDIO/models.json" --artifact "$SLIDER"
```

Check the current shared core’s fresh training instructions and the product’s own pins separately. Older deployments may still require an earlier game for replay. Read the actual recipe, projection layout, weights policy and training release from a completed fit. Verify the profile in the catalog and native code. A model name or matching rank alone cannot establish the formulation.

For a fresh Muse Glimmer 1.5 fit with the 0.19.0 core, add `--expect-engine 0.19.0 unified_v21 --fresh` to the command above. Use the release and preset selected for the product. Omit `--fresh` when testing replay of an archived file. Keep full optimizer checkpoints on their original runtime.

For a Joint2 text run on 0.18.1 or 0.19.0, add `--fit "$FIT"` with the fit directory and `--artifact` with its trained RAW or native publication. The helper hashes the ordered observations and rebuilds each critic condition from the frozen vectors. Joint2 puts the absolute target first and the neutral vector second. Swapping the halves or passing a difference changes the digest. Use `--sessions` to compare their width with the model’s response contract.

For **Finish from saved weights**, use the final job’s directory as `--fit` and add `--optimizer-fit "$ORIGINAL_FIT"` when the final job has no optimizer trace. Follow the parent links back to the job with `metrics.jsonl`. The helper checks the published file against the final receipt. It then compares the complete fit record, trained weights, teaching file, frozen manifest and frozen targets byte for byte before reading the original trace. A fresh optimizer on the same teachers needs its own trace.

The same check regenerates both shuffled row streams from the seed and checks the recorded losses at float32 precision. The generator adds prior regularization to its adversarial term. The critic adds the penalty to its adversarial term. Inspect how often each row was drawn and each extra term was nonzero. These checks verify the saved inputs, arithmetic and sampling history. Use a separate matched update and resume test to check gradients and optimizer state.

Compare the recorded critic probe phase with the amortization counter. Count full probes separately from nonzero penalty terms. For a zero-initialized text adapter, [replay the first loss](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/main/research/first_loss.py) from the saved neutral and target vectors. Verify the initial tensors, both independent noise draws, the critic step and the conditional response gradient. Check the optimizer’s generator, critic and particle groups across the entire schedule. These tests cover the first objective and the scheduled rates. Use held-out answers to assess transfer.

To verify the selected game, supply `--defaults "$PARTICLE_SLIDERS/research/selections/defaults.json"` from a pinned checkout of the shared repository. Record that commit with the experiment. This checks the text-generation candidate, training release, preset, source profile, installed Python source digest and live weight policy. If the product uses another release, identify the difference explicitly. The selection describes training. Continue to check historical adapters against their own saved geometry. With `--sessions`, verify the resolved penalty domain as well as the response shape.

For a fresh paired fit the check compares the embedded training receipt with the core's pinned source profile, commit, wheel and source hashes. It also requires both training data digests. For a matched experiment, compare the actual row and condition digests across the runs and verify that the generator and critic drew the same examples at each update. Check the live formulation in the metrics as well. These consistency checks do not authenticate the artifact.

This checks the entry points, installed training defaults, target list and artifact header. Compare the installed runtime with the artifact’s ParticleGAN version and optimizer preset. A runtime may replay an older release while training new sliders differently. Keep each learning-rate study on one pinned engine. Check `calibrated`, `alpha` and `confirmation` separately. A trainer can finish with confirmation still marked `not-run`. Always compare native replies and measure held-out prompts. Record the model revision and runtime in the run report.

When adding numerical response sessions, also register `particle_sliders.response_backends` and `particle_sliders.inference_backends`. Include `--sessions` in the check above. See the [Glimmer example](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/main/NATIVE.md). Keep the native response shape and let Core own the updates. Resume from a checkpoint, compare the tensors against an uninterrupted Vibe fit, then open an inference-only export without teachers. Verify strength zero and a nonzero response. Keep the calibrated chat artifact separate from the numerical response export.

## Tune before the demo

Inspect native token boundaries before scoring. On chat models, test a second assistant message, a private recipient, and an incomplete channel transition. Show only the final answer to readers and judges. If the recipient can change mid-reply, stream counts until the answer is validated. Keep generated token IDs for exact replay. Rerun affected comparisons if decoding changes.

Choose a visible effect with disjoint training, selection and confirmation prompts. Freeze matched neutral and cued teacher replies once. Compare generator and critic rates and an update budget on the same examples with a fixed seed, horizon and formulation. Record the exact recipe, output digests and resource use. Stop unstable arms. Rank the effect in complete, uncued ON and OFF outputs, report breakage and check task fidelity. Use loss and hidden-state probes for diagnosis. Reserve the untouched prompts for confirmation. The [Muse Glimmer 1.5 example](https://github.com/HyperGAN/muse-glimmer-particle-sliders/tree/main/research) includes a fixed text panel and reproducible CLI.

Check [next-token probes](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/main/research/decisions.py) with a slider whose saved multiplier differs from 1. Vibe’s `reply` takes a user weight and applies calibration. Direct calls to `mixer.scales` take the raw dose. Use `effective_dose(weight, alpha)` exactly once and check the multiplier inside the forward pass. Compare the plain, cued and adapted choices after the same prefix. For a changing schedule, replay each position with its own strength or restrict the probe to constant schedules.

## Train through Studio and verify both links

1. Use the requested Studio instance, port and demo identity. Verify the account ID and handle there. A different store can have the same account with an empty rack. If the operator asks for deployment parity, use the merged development build with its release catalog. On versions supporting `SLIDERS_LOCAL_PREVIEW_MODELS`, set it to the staged model ID on the test host only. Attach the native runtime through configuration. Check the served assets, worker capabilities and existing records before and after the update.
2. Submit a private, live Train job in Studio. Record its job ID, model ID and compute mode. Open the job’s `studio_url` as the intended demo account. Confirm the title and live progress after refresh, then share this training link while the job runs. An imported checkpoint has no training history.
3. If collection stops, inspect the failed stage and the saved work. For a recoverable text job, use **Continue from saved progress** once. Follow Studio’s redirect to the new job and verify its parent ID, model, owner and training idea. If the browser lost the submission response, check the account’s jobs before retrying. Check that earlier attempts, accepted pairs and their order survive. Open **View previous run** and verify the destination, including on a phone.
4. After completion, open `try_studio_url` from the successful job. Keep all the query parameters. Verify the exact slider ID, name and calibrated strength on the rack, then run a real comparison. Test the sign-in redirect in a clean session. Share the loaded slider link and the login path when needed. Never include a session token in either URL. Keep private links out of public repositories.
5. Also follow **Try your own prompt** under the sample replies on the training page. Use an export whose selected raw dose differs from 1. Check the link, the rendered weight and the submitted generation request. A calibrated slider already applies that dose at +1. Using the raw dose as its weight applies the scale twice, and a rack limit may hide the mistake. Verify an uncalibrated older slider separately at its original sample weight.

Check the range of teaching requests as well as their count. A whole round can qualify on variations of a single invitation. Inspect the actual admitted answers for copied directions and questions, even when scores are high. If the uncued effect is weak, try varied questions in the writer template and hold the judge and inference settings fixed. Keep the evaluation prompts out of the template.

For a missing voice, inspect the first few next-token choices with identical prefixes. Compare the base, the instructed base and the uncued slider. Count the choices changed by instructions and the fraction the slider recovered. Check whether the frozen observations actually include the histories before those decisions. A high top-token agreement can come from positions the unadapted base already gets right. See the [matched-history check](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/main/research/README.md#probe-the-character-opening).

When changing the observed positions, test the installed trainer on a complete pair with different continuations. Reconstruct the prefix of every saved neutral and cued input, and compare each continuation with the planned history for that prompt. Equal row counts can hide different tokens. Glimmer 1.5 supports `MUSE_GLIMMER_15_HISTORIES=consecutive` for newly frozen teaching examples. Its [position audit](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/main/research/word_positions.py) also checks how often training observed the exact prefix before a word. A refit with saved targets keeps the old positions.

For a temporary training template, save both the model's settings and whether the owner had any saved settings. Confirm the job captured the intended writer and restore the prior state promptly. An explicit empty setting can pin the built-in roles. If the model previously had no override, use the supported removal action. Check for concurrent edits before restoring, then verify the owner, model, saved values and saved-state flag.

For a failed prompt writer, replay the saved batches with provider calls stubbed out. Apply the same validator on initial and resumed collection. Only reuse confirmed, valid batches from the authorized source job when the request digest matches. Check that a rejected response triggers a fresh request and that the original receipts stay unchanged.

Test interruptions before the first teacher pair as well. With the same owner, model, effect, provider and template, prompt preparation should resume at the first missing batch. Verify the original reply budget. Changing the template should invalidate cached requests. A prompt-only recovery has no teacher journal or fitted weights to load.

Never score partial answers. Test a capped plain reply, style candidate, stronger training instruction and strength probe. Backends with replacement candidates can opt into Vibe’s `skip_capped_candidates` policy. A capped strength must lose eligibility. Keep its incomplete reading and the same control questions for the remaining strengths. Keep direct generation, scoring and replay strict.

Choose recovery by the work that survives. When Studio offers **Finish from saved weights**, the prior fit is complete. Verify the RAW checksum, original engine, retained controls and previous readings after the new job starts. **Retrain with saved examples** starts a new optimizer on the frozen collection. Check the fresh engine and seed. For a matched study, supply the selected hyperparameters and seed explicitly through the Studio jobs API, then compare the frozen input hashes. Keep new-run results separate from recovered calibrations.

On a Studio build with **Training settings**, open the run as its owner and compare the displayed trainer, schedule, rates, seed and observation count with the fit receipt. For a completed run, expand **Training examples and decisions** first. Check a recovered historical fit and an incomplete attempt. Never fill missing settings from the current model defaults.

On Studio versions supporting `retrain_text`, include `retrain_text: true` with `continue_job` when reusing frozen examples. This prevents a missing collection from silently starting new prompt writing. A partial RAW has no optimizer state. After a memory stop, check the longest generator batches with the original token histories and retain the worker’s reserve. The [Glimmer measurements](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/main/MEMORY.md#longer-training-inputs-on-a-shared-gpu) show the difference between allocated and reserved memory.

Transfer the selected training recipe. Let the demo calibrate its own strength. The raw dose from the screen and a calibrated export’s strength 1 can differ. Verify ownership and job completion, compare downloaded and reloaded artifacts, and check that zero restores baseline. A simulated run cannot qualify the native model. Check the withheld questions against all teacher attempts and ranking prompts, including rejected ones. The [Glimmer demo check](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/main/research/check_demo.py) accepts `--fit` to do this and bind the downloaded bytes to the original Studio job. Confirm a visible effect on unseen prompts and keep failures in the record.

For a character slider, review who is speaking, whether the advice answers the actual question and whether a repeated phrase accounts for the gain. Count references across complete pairs and read the replies before deciding. An answer can score highly while quoting the instructions, addressing the user as the character or telling the same unrelated story. Keep the numerical verdict and this review separate.

If the judge rewards the wrong speaker, [test paired answers](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/main/research/RESULTS.md#can-the-judge-recognize-the-speaker) that preserve the advice while changing the speaker. Include a denial, a conflicting identity and an answer addressed to the character. Record the expected ordering and minimum separation before scoring. In Studio, `judge_effect` changes just the effect question. Check the rendered questions against the training worker. Keep a new rubric local to the experiment and leave earlier grades intact.

Verify which question the provider received. A fit can record the base questions before Studio applies its template. For text decisions, [rebuild the request](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/main/research/studio_judge.py), check its hash against the private receipt and recompute the normalized score from the provider response. Include previous job receipts when training continues from saved examples. Publish only aggregate counts.

For a Glimmer demo, run [voice_checks.py](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/main/research/voice_checks.py) with `--demo` and the output directory from `check_demo.py`. Compare visible word counts separately from total generated tokens. For other characters, choose the relevant terms before evaluating and preserve the full panel verdict.

If Studio reports a warning, check the native slider and any optional regular LoRA separately. Verify the conversion used the exact native file, original prompts and controls. Recompute the conversion gain and compare it to the source under the saved tolerance. An intact conversion can lose enough effect to fail. Tell the user which artifact is available.

When both files ship, download the native slider, regular weights and configuration as the owner. For Muse, run [check_lora.py](https://github.com/HyperGAN/muse-glimmer-particle-sliders/blob/main/research/check_lora.py) with the Studio fit directory, downloaded native file and folder containing the two regular files. Check the published preview bytes against the saved replies. Distinguish agreement with Studio’s own loader from independent tests using a different inference library.

## Enable in Studio

Use the target app's current development branch and release workflow. Wire the catalog, native worker, runtime check, stages, sampler, merge path and documentation together. Keep unsupported runtimes unavailable and old model routes intact. Enable the model only after successful native qualification and demo verification. Test the picker, job creation, training, artifact download and replay. Report links to the code, evidence and demo, distinguishing branch, merge and deployment status.

For an authorized rollout, test the same clean build with both the release defaults and the host’s worker configuration. Recheck the branch tip and active jobs before restarting. Preserve the store and a rollback path. Once the model ships by default, remove its preview setting and verify the saved training and slider links again.
