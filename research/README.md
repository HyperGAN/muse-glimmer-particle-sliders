# Kvothe learning-rate screen

The original Kvothe screens and v20 checkpoint comparison used ParticleGAN 0.18.1. Reproduce them from the [pinned v20 checkout](https://github.com/HyperGAN/muse-glimmer-particle-sliders/tree/d47d45715990ea690b67713dc98109b0dbe2ded6) in a separate environment. Fresh fits on the current branch use 0.20.1 and `unified_v22`. Start each comparison in a new output directory and keep the original receipts.

For fresh comparisons, Export v2 runs at every update selected for scoring.
The study retains the unmodified `raw-*.safetensors` checkpoints and writes
`teacher-*.safetensors` for intermediate comparisons. The final comparison
uses Vibe's `trained.safetensors`. Each delivered teacher has an
`.export-v2.json` receipt. Training continues from the original optimizer state.

The [fixed plan](kvothe.json) tests a first-person musician and arcanist voice on original prompts. It uses no book passages. This is a small, single-seed experiment for this character. Keep the confirmation set separate from training, selection and any subsequent search.

See the [native results](RESULTS.md) for the complete table, including rejected settings.

## Protocol

1. Generate neutral answers and two cued answers on up to 24 fixed tasks. Keep the first 16 pairs admitted by the shared Vibe teacher checks. Freeze native responses at matched continuation positions once. Use the same examples, seed 7, stock Joint2 rank 16, batch 2, bank rate 0.03 and schedule horizon 128 for all four rate pairs.
2. Inspect RAW updates 16, 32 and 64 at doses 1, 0.5 and 1.5. The shared Jev 1.14 judge sees the user request and answer without arm, dose or cue. A reply hitting the 192-token cap or judged broken makes the setting ineligible. Stop evaluating that setting at its first failure.
3. Select the largest positive mean ON minus OFF character score on four uncued questions. Break exact ties by fewer updates, lower dose, then earlier arm. Hidden-state diagnostics do not select a winner.
4. Check all 208 output projections, reload and compare exact generated token digests including zero. In a fresh process, replay the selected adapter and test eight untouched questions. Require intact answers with positive average gain. Read the answers as well as the scores. The app's full-length demonstration trains separately and performs its own strength search.

During the first arm, two replies exposed a second assistant message after an internal draft. The decoder now checks the native message boundary and shows only the final user-facing text. All 67 saved teacher responses (4,937 tokens) decoded identically under this change. We retained the frozen histories and the first fit, discarded the preliminary answer comparisons and restarted scoring from the controls. Every setting uses the same decoder. Token budgets and replay checks count the whole generated sequence.

## Run

Install the product and verify the pinned checkpoint as in the [main guide](../README.md). Set `NANOGPT_API_KEY` for the shared judge. This experiment sends the synthetic prompts, requested effect and model replies to that provider. It writes local evidence and model files under the specified output directory. Use the same directory to resume after an interruption.

```bash
python research/compare.py --snapshot "$SNAPSHOT" --out runs/kvothe
python research/compare.py --snapshot "$SNAPSHOT" --out runs/kvothe --confirm
```

The selected file is a RAW checkpoint. Use the recorded raw `alpha` with a non-calibrated load. In Studio a calibrated export maps strength 1 to its own selected dose.

### Longer fit if the short screen misses the character

After the first rate pair, the best complete setting gained just 0.0125 on selection despite lower teacher KL. The [follow-up plan](kvothe-depth.json) was fixed before the remaining three arms finished and before opening any confirmation replies. Finish the original comparison first. Run the follow-up if there is no intact positive candidate or if the candidate fails to show a recognizable voice on the held-out questions. For this decision, look for a mean gain of 0.20 with at least four gains of 0.10 or more and inspect the actual replies for useful answers in character.

The follow-up reuses the exact 16 admitted teacher pairs and matched positions, including their original 192-token budget. It tests two gentler generator rates over a 1,024-update schedule. It allows 384 tokens for evaluation to accommodate longer responses. It retains the four selection questions and uses eight **new** confirmation questions. Report the studies separately. The new answer budget makes direct comparisons between their scores unreliable.

```bash
python research/prepare_refit.py --source runs/kvothe --out runs/depth
python research/compare.py --snapshot "$SNAPSHOT" --plan runs/depth/refit.json --out runs/depth
python research/compare.py --snapshot "$SNAPSHOT" --plan runs/depth/refit.json --out runs/depth --confirm
```

For a successful longer fit, use `runs/depth` as the export directory in place of `runs/kvothe`.

### If the 24 training contexts run out

The [supplementary panel](kvothe-reserve.json) adds 32 training tasks and two more specific Kvothe instructions. It was prepared after six original training contexts and before any fit. Use it only if fewer than 16 of the original 24 contexts qualify. Resume in the original directory with `--reserve research/kvothe-reserve.json`. The runner retains every admission and rejection, checks for overlapping prompts, locks the reserve on first use and stops at the first 16 admitted pairs. Unchanged admission thresholds, rates and selection and confirmation tasks apply. Report how many pairs came from each panel.

### Export after confirmation

The confirmation step records the result even for weak candidates. A small positive mean establishes the direction of the effect in this sample. For a usable Kvothe slider the exporter additionally requires a mean gain of at least 0.20 and gains of at least 0.10 on four of the eight untouched questions. Read the replies for character, accuracy and adherence to the request before exporting.

```bash
python research/export.py --snapshot "$SNAPSHOT" --out runs/kvothe
muse-glimmer-vibe --snapshot "$SNAPSHOT" --prompt 'Why practice scales?' --adapter runs/kvothe/kvothe.safetensors --strength 1
```

The offline export verifies every planned checkpoint against its SHA-256 digest and frozen cohort. It rebuilds the entire ranking from saved replies and per-answer scores, including rejected settings, and recomputes held-out gains. It records the fitted dose in a new copy of the adapter, then checks that strength 0 and strength 1 reproduce the original control and selected answer exactly. It also compares a signed two-slider rack with its reloaded native merge. The second RAW is a numerical test input. Only the confirmed, calibrated slider and verification receipt are kept.

## Kvothe in Studio

The first studies use the shared trainer directly. For the [Studio run](kvothe-studio.json), create a private **Kvothe** slider through the real text training form under the demo account. Supply the effect from that file and the winning rates, steps, horizon and seed. Studio collects a fresh set of teachers and searches for a strength. Use the training page to check the teaching examples, fit progress, selected strength and comparison replies. Confirm that the job used live compute. A checkpoint import does not create a training run.

Keep the eight new questions out of training and selection. The earlier [Lighthouse Keeper plan](keeper.json) was superseded before any training. The Studio demo uses the same character as the initial experiments so its native workflow can be compared with the pilot.

Download the resulting native adapter and compare its checksum with the job artifact. When you have the original Studio fit directory, set `FIT` to it. The check verifies the publication and the raw and frozen file digests. It also rejects any confirmation question seen in a teacher attempt, even a rejected one, or in strength selection. With the same configured judge as the pilot, run the following in a new directory.

```bash
python research/check_demo.py --snapshot "$SNAPSHOT" --adapter "$ADAPTER" --fit "$FIT" --out runs/kvothe-studio-check
```

For a downloaded adapter alone, omit `--fit`. This skips the checks against the original job. In either mode, the check compares the exported update count, schedule horizon, seed and learning rates with the plan’s `hyperparams` before loading the GPU. A different Studio calibration strength is expected.

The check requires an exact zero-strength replay on the first question, eight complete matched pairs at the 4,096-token budget, mean effect gain of at least 0.20 and at least four individual gains of 0.10 or higher. Inspect the answers for relevance, coherence and repetition before enabling the model. The numerical rule alone does not establish that the slider still follows the user's request.

The demo check records failures by question index and side. A failed control has no matched slider score. The remaining valid controls still get their comparisons for diagnosis. Any missing pair invalidates the mean and the program exits unsuccessfully. Keep the original failure in the record when investigating another idea.

### Check a delivered LoRA

For a successful Studio conversion from the four-question ranking panel, download the native slider, `adapter_model.safetensors` and `adapter_config.json` as the owner. Place the last two files together. On the training host, point the checker at the original attempt's fit directory and the downloads.

```sh
python research/check_lora.py "$FIT" "$NATIVE_DOWNLOAD" "$LORA_DIRECTORY"
```

The check compares both downloads with the conversion receipt, binds the teacher to the native file and checks the 416 FP32 matrices against Muse's attention layers. It recomputes paired gains against the shared control, checks the relative tolerance of 25% and compares the three saved previews per question byte for byte. It reads local evidence without generating text. The Studio worker itself checks tokens and text after reloading the regular weights. Running the file through a separate PEFT implementation is a different test.

### If the first Studio voice is weak

The first idea lets the writer choose from several settings and memories. The [Eolian follow-up](kvothe-eolian.json) gives the same character one consistent experience to draw on. It pairs a brief stage mishap with an answer to the user's request. The fitting settings and acceptance criteria stay fixed. The training examples are newly generated, so this comparison cannot isolate a single causal effect.

Use a fresh private Studio run and qualify its own export with `--plan research/kvothe-eolian.json` and a new output directory. The eight questions contain no character cues. Check that the mishaps vary and that the advice answers each question. A recurring name or repeated line alone would be a poor result.

## Opening-token experiment

A training pair can have the same first word on both sides and diverge on the second. The standard full-reply rows sample at zero, four and twelve tokens of the neutral answer, at both endings and halfway through the longer answer. That misses the decision immediately after the common word.

[trajectory.py](trajectory.py) compares the original Studio RAW to a private refit on the exact same admitted pairs. The refit observes the first 0, 1, 2, 4, 8, 12 and 20 tokens of the teacher answer, the first four neutral tokens and both endings. At each position, both conditions share an identical token history. Neither receives a stop token. The number and distribution of observations change together. The script keeps the update budget, rates, seed, horizon and formulation fixed.

```sh
python research/trajectory.py --snapshot "$SNAPSHOT" --fit "$FIT" --out runs/opening
```

Run in a new private directory with the judge configured. Use an original Studio fit with its complete receipts. The diagnostic reads it without updating the app or any of the source files. It scores raw strengths 0.875, 1, 1.25, 1.5 and 2 on the pilot's four short selection questions with a 384-token limit. A cap or broken answer disqualifies the setting. These are development questions. A promising result still needs fresh training in Studio and the separate full-length demo test.

## Vary the teaching questions

[The road plan](kvothe-road.json) keeps the same fit and grading thresholds with a fresh musician prompt. It changes the task mix and requested answer length for training. The preceding invitation run yielded sixteen requests of the same type in its first round. The new writer instructions request a mix of short advice, decisions and explanations. This is a new cohort, so differences in the two runs cannot be attributed to a single variable.

To reproduce the training setup in Studio, apply only the plan's `writer_system` template to this model for the submission. Preserve the literal `{{default}}` so the writer still receives the required response schema and treatment instructions. Restore the prior settings after the job captures them. Leave the teacher inputs, judge, inference and calibration prompts unchanged. Keep the eight confirmation questions out of the writer request. Use the demo check with `--plan research/kvothe-road.json` and a fresh output directory.

## Probe the character opening

Use the trusted Studio fit, its downloaded native slider and its original study plan. The [probe](decisions.py) compares greedy next tokens with the same continuation under all three conditions. It requires no remote scorer and reports aggregate counts only.

The probe uses Studio weight 1 and multiplies by the calibration stored in the export. For example, Encore uses raw strength 3.599609375 at weight 1. The rate comparison loads uncalibrated weights, so it uses raw strength 1. This full-prefix diagnostic supports constant schedules only. The original Eolian export already had a multiplier of 1.

```sh
python research/decisions.py --snapshot "$SNAPSHOT" --fit "$EOLIAN_FIT" \
    --adapter "$EOLIAN_SLIDER" --plan research/kvothe-eolian.json --out "$NEW_RESULT"
```

## Compare Unified v21 rates on the Road examples

Keep the original 16 Studio pairs, frozen target vectors, seed, horizon, batch, particle rate and projection geometry fixed. The [plan](kvothe-road-rates.json) changes one rate at a time relative to the first v21 fit. For the engine comparison, match the original v20 fit to the v21 control at update 336. No optimizer state crosses versions.

Use the current worker environment and a new private output directory. The scoring phase uses the same remote judge as the original screen. Set the provider credential privately. The `studio` comparison requires a completed original fit. The numbered fits can start as soon as the original frozen collection is committed. Use `--fit-only` on a numbered fit to train without a provider, then repeat the command without that flag to score the saved weights.

```sh
for arm in 0 1 2 studio; do
    python research/road_rates.py --snapshot "$SNAPSHOT" --fit "$ROAD_FIT" \
        --out "$STUDY" --arm "$arm"
done
```

Each setting uses the same four short development questions and a 384-token cap. Stop a setting at the first incomplete or broken answer. Require a positive mean and a gain of at least 0.10 on at least two answers before comparing mean gains. Break ties by the worst individual gain, then by lower dose and fewer updates. No setting can qualify for release here. Studio calibrates its own fit and the independent eight-question test remains separate.

The [Encore panel](kvothe-encore.json) reserves eight new questions for an independent Studio refit using the same effect and examples with Unified v21. Choose rates from the development screen before asking these questions. The original Road panel is reserved for the v20 Studio job. Both require eight completed, intact pairs, a mean gain of at least 0.20 and at least four gains of 0.10 or higher. Inspect the actual answers for character, usefulness and repetition as well.

After all four arms finish, recompute the scores from their saved control and slider readings on CPU. Use the original Studio fit directory containing the update log. A later recovery that only ran strength selection may omit that log.

```sh
python research/rate_report.py --fit "$ROAD_FIT" --study "$STUDY" > "$STUDY/report.json"
```

The report checks the active preset recorded on every update, the initial trainable tensors, both sets of training draws, the checkpoint and input hashes, and each saved score against the paired readings. The older Studio arm contributes a comparison through update 336. Only v21 settings are eligible for the next fit. The report contains aggregate metrics and digests. Keep generated replies, credentials and app records private.

### Verify the fresh Studio refit

Use the original Road training directory with its metrics, the completed rate study and the fresh Encore fit. The [refit report](refit_report.py) checks the saved teaching collection, the actual game and checkpoint, and the generator and critic example indices at every update. It compares all learned tensors on CPU, with no judge or new generation. It expects the exact study that produced the committed measurements.

```sh
CUDA_VISIBLE_DEVICES="" python research/refit_report.py --source "$ROAD_FIT" \
    --study "$STUDY" --refit "$ENCORE_FIT"
```

The relative L2 difference uses the norm of the selected study checkpoint as its denominator. It includes every tensor in that adapter.

## Check word coverage in the frozen examples

Use the exact local tokenizer and a completed fit. The script compares both saved input branches to the original question and teacher cue. It requires a single visible reply and counts only the exact history preceding the first occurrence.

```sh
python research/word_positions.py --snapshot "$SNAPSHOT" --fit "$ROAD_FIT" --word lute
```

Add `--draws` to inspect a completed optimizer run. For a slider recovered with **Finish from saved weights**, supply the original fit containing `metrics.jsonl`. The tool checks the weights, ordered inputs, loss arithmetic and both samplers, then counts how often each network used the exact prefix before the first occurrence of the word. It counts the first token and the first disagreement separately. Those positions can coincide.

The frozen count uses the saved histories. The standard rule follows neutral prefixes of lengths zero, four and twelve, both complete histories before the stop token and the midpoint of the longer reply. It counts the stop token when calculating that midpoint. The sparse rule comes from the Eolian comparison. The consecutive rule observes teacher prefixes of lengths zero through eight, the first four neutral tokens and both complete histories before the stop token. All three rules deduplicate identical histories within each pair and select positions independently of the word being counted.

### Compare consecutive teacher positions

After the first v21 rate pair finishes, run the [opening comparison](road_openings.py) in a separate directory.

```sh
python research/road_openings.py --snapshot "$SNAPSHOT" --fit "$ROAD_FIT" \
    --base "$STUDY" --out "$OPENINGS"
```

The comparison reuses the 16 admitted Road pairs and the four original control readings. It changes the histories from 96 observations to 192, keeping the engine, initialization, rates, update budget, horizon and strengths fixed. The draws can differ because the table of observations changes. Both branches at each position get the same continuation up to, but excluding, the next token.

Compare all nine settings using the same ranking rule. Check the second and third token choices on the training examples separately. Before changing the product, require an improvement over the original screen and inspect whether the replies combine a relevant incident from the musician’s life with a useful answer. Reserve the new eight-question panel for a real Studio refit.

To verify the finished comparison on CPU, reuse those directories in read-only mode.

```sh
python research/road_openings.py --fit "$ROAD_FIT" --base "$STUDY" \
    --out "$OPENINGS" --report > "$OPENINGS/report.json"
```

Both reports include the first three next-token decisions at update 336 and raw strength 1. They also count replies containing the words “lute”, “Kvothe”, “Edema Ruh” or “Eolian” and replies that repeat the whole question. The [counter](voice_checks.py) ignores punctuation and case. Each answer counts once per term. Only settings that completed all four questions intact contribute to the adapted counts. Many answers come from the same four prompts. Read the answers themselves to assess the voice and the advice. Literal references alone cannot establish either.

### Follow up on the narrow operating range

Only one of nine consecutive-history settings survived the first comparison. The original selection also reached the upper end of the tested strengths. The [dose follow-up](road_doses.py) uses the same four development questions, the same four controls and the same first rate pair. It tests 0.5, 0.625, 0.75 and 0.875 at all three consecutive-history checkpoints and 2.25, 2.5, 2.75 and 3 on the original 336-update checkpoint. The same ranking rule applies within each panel. These settings were chosen after the original screen. Keep their results separate from the original rate selection and both Studio tests.

```sh
python research/road_doses.py --snapshot "$SNAPSHOT" --fit "$ROAD_FIT" \
    --base "$STUDY" --openings "$OPENINGS" --out "$DOSES"
python research/road_doses.py --report --fit "$ROAD_FIT" \
    --base "$STUDY" --openings "$OPENINGS" --out "$DOSES" > "$DOSES/report.json"
```

## If the speaker or length still fails in Studio

The [Broken String plan](kvothe-strings.json) reserves eight more neutral questions for a fresh private Studio run. Use it if the Encore fit fails to give useful answers in the musician's own voice. The [longer development prompts](RESULTS.md#applying-the-opening-fits-to-studios-longer-prompts) favor 224 updates over 448 for this comparison. Keep the selected rates and the v21 game.

Set `MUSE_GLIMMER_15_HISTORIES=consecutive` on the worker before starting a new full-length teaching collection. Leave response length open on the neutral question. Ask for a short musical memory and advice only in the teaching instructions. Restore the writer settings after submission. No inference cue or judge template changes apply.

Use the original fit directory and local snapshot when checking this plan. The check reconstructs the histories on both branches and requires the exact [tested positions](trajectory.py) for each prompt. It rejects a worker that ignored the setting, even if it produced the expected total number of observations.

```sh
python research/word_positions.py --snapshot "$SNAPSHOT" --fit "$FIT" --word lute
python research/check_demo.py --snapshot "$SNAPSHOT" --fit "$FIT" --adapter "$ADAPTER" \
    --plan research/kvothe-strings.json --out "$NEW_TEST"
```

The data and observed positions both change, so a comparison with Encore measures the entire recipe. Record the two median training reply lengths, inspect whether the model copies instructions or speaks to Kvothe, and apply the existing eight-question threshold. Look for a specific incident that helps answer the question. A recurring opening line or a signature alone is insufficient.

### Verify the interrupted and completed Broken String fits

Use the two original training directories. The Studio job that finishes calibration from saved weights lacks the training trace. This [CPU check](retry_report.py) compares the frozen files, initialization, training game and sampler streams before measuring the distance between corresponding checkpoints. It also verifies every update of the completed fit with the skill’s trace checker.

```sh
CUDA_VISIBLE_DEVICES="" python research/retry_report.py \
    --source "$INTERRUPTED_FIT" --refit "$COMPLETE_FIT"
```

The [reference measurements](kvothe-strings-refit.json) contain aggregate results only. The step-zero probe and its later readings use the same eight positions. The four free replies at raw strength one each use a different training question.

### Check repetition on a completed demo

Run `python research/voice_checks.py --fit "$FIT"` on the final Studio directory to replay the constant-strength search. It checks the four controls, the stopping and grading decisions and the saved gains. It counts visible references separately in complete panels, intact replies at rejected settings and broken replies. A capped generation never contributes a reference. Repeated questions across strengths count once per sampled answer, including identical answers.

Run `python research/voice_checks.py --demo "$NEW_TEST"` on the directory written by `check_demo.py`. This rechecks the gains, failed cases and numerical verdict on CPU. The output contains aggregate counts only. A failed pair excludes both answers from the counts and still invalidates the panel mean.

The report counts “my lute” separately from any mention of the instrument. It also gives the largest number of replies starting with the same six words, ignoring case and punctuation. Shorter replies cannot form such a group. Median word counts use whitespace and token counts include the stop token. Review the actual speaker, story and usefulness of the advice in the private answers.

### Answer the question first

The [Silver Pipes plan](kvothe-pipes.json) follows the recurring failure to give advice after a memory. Use it if the Broken String fit fails to transfer the character into useful answers. It asks the speaker to work a detail from playing the lute at the Eolian into a direct answer. It returns to the standard positions and the 336-update recipe selected in the [matched rate comparison](kvothe-road-rate-measurements.json). Both conditions ask for short replies. Only the teacher gets a style instruction.

Keep the eight new questions out of training and calibration. Run the same publication, position, zero-strength and full-answer checks. Compare with Studio’s Generate action. Retain the original numerical rule. Separately, count useful answers and read who is speaking. A convincing example needs an answer to the question and a specific first-person musical detail that makes the advice clearer. Record repeated openings, addresses to Kvothe, inappropriate references and all failures. A score gain or a repeated place name alone cannot establish character fidelity.

### Does asking about the speaker help?

If the original panels fail to produce a convincing character, try the [conversation study](kvothe-conversation.json). Ask about personal experiences and concrete decisions. No prompt supplies a character, instrument or fictional place. Several invite personal anecdotes, so this is a narrower test than the original eight questions. Keep those results separate.

Use the saved Encore and Silver Pipes exports, each with its original judge instruction. Score four new questions with the slider off and at user weights 0.8, 1 and 1.2. Inspect every answer. A setting needs four intact pairs, mean gain of at least +0.20 and two gains of at least +0.10. On at least two questions the adapted answer must also address the request, speak as the musician and tie a specific personal musical detail to the answer. Exclude a detail already present in the control. Count an address to Kvothe, a generic travel story or the same opening anecdote repeated across answers as a miss.

Choose the setting with the most qualifying musical answers. Break ties by the weight closest to 1, then lower weight, then source order. The two style instructions differ, so their numerical gains are only used for eligibility. If nothing qualifies, leave the eight new confirmation questions unused. Otherwise record the choice before generating those answers, keeping the same weights and no extra cues. Confirmation needs all eight pairs intact, the same mean gain, four improvements and four qualifying musical answers. Verify a representative answer in Studio at the chosen weight.

Run [conversation.py](conversation.py) with the original Studio fit and downloaded slider for each source. Use the same private output directory and configured judge for both runs.

```sh
python research/conversation.py --source kvothe-encore --snapshot "$SNAPSHOT" \
    --fit "$ENCORE_FIT" --adapter "$ENCORE_SLIDER" --out "$STUDY"
python research/conversation.py --source kvothe-pipes --snapshot "$SNAPSHOT" \
    --fit "$PIPES_FIT" --adapter "$PIPES_SLIDER" --out "$STUDY"
```

Review the files under each source’s `selection` folder beside the matching `off` answers. In a private JSON file, give each source a map from weight (`"0.8"`, `"1.0"`, `"1.2"`) to a list of one-based question numbers that pass the musical review. Use empty lists for misses. Repeat the chosen source’s command with `--review "$REVIEW"`. The script recomputes both scorecards, checks identical control tokens, and saves the choice before opening the model. A numerical pass still needs a separate reading of the eight new answers.

### What if the base model runs out of tokens?

The selected [conversation panel](kvothe-conversation-measurements.json) lost the eighth control at 4,096 tokens. Keep its result incomplete. Run one [independent replication](kvothe-replication.json) with the same Silver Pipes download, weight 1.2, original judge, token budget and pass criteria. Append `--replicate` to the conversation command with the same `--review`, source and output directory. The checker verifies the previous failure and the chosen weight before using a separate directory. Report every result. Keep this test separate from the earlier panel and do not replace questions that fail.

Read both sides of each comparison. Count a specific musical action that helps answer the question, including tuning, singing or playing. Exclude an instrument as a prop, addressing the character, a conflicting speaker, a copied musical action from the control or a repeated anecdote within this panel. Separately record instructions missed and incidents repeated across panels. Four such answers, all eight intact pairs, mean gain of at least +0.20 and four gains of at least +0.10 are required to qualify the saved setting. If it fails, proceed to the registered Last Copper experiment. Keep the default Studio weight and training recipe unchanged.

### Can the judge tell who is speaking?

At raw strength 2 on the Silver Pipes calibration panel, a speaker denying he plays the lute received a style score of 0.7425. A second answer identified the speaker as a smith. We selected those two failures for diagnosis. The [speaker check](kvothe-speaker.json) also defines four authored contrasts. Each keeps the advice and incident similar while changing who played the music. These examples test the judge. They are separate from model outputs, training and confirmation.

Use the same JEV judge and the original style request. Compare the built-in question with Studio's `judge_effect` override. Only the effect instruction changes. Require all four authored pairs to favor the intended speaker, at least three to score 0.65 or higher with a gap of at least 0.35, and all six negative examples to score below 0.35. The authored answers must be usable. Keep the original Studio ranking and held-out criteria unchanged regardless of the outcome.

The [diagnostic](speaker.py) uses the original private Silver Pipes files to check both recorded answer digests before grading. With those files and the shared judge configured, run `python research/speaker.py --fit "$PIPES_FIT" --out "$DIAGNOSTIC"`. Subsequent runs replay cached readings. The [public scorecard](kvothe-speaker-measurements.json) contains all 20 readings without the private text.

### Require an experience of playing

Reserve [The Last Copper](kvothe-copper.json) for a fresh Studio fit if both Silver Pipes and the saved-slider conversation study fail the speaker review. Keep the Silver Pipes style request, engine, rates, training positions, schedule, judge model and writer model. Change two instructions together. Ask for a first-person action involving the musician’s own lute and apply the [tested speaker question](kvothe-speaker-measurements.json) to the job. The new judge instruction affects admission, calibration and evaluation of a regular LoRA. Its scores are on a different scale from the old Studio scores. This test measures the combination of the two changes.

Use Studio’s per-model training settings for this job only. Restore the earlier settings after submission. Count the admitted teaching replies that describe the speaker playing, check for repeated openings and verify the questions actually sent to the judge. At inference, provide only the eight reserved requests with the slider off, at zero for the first control and at weight 1. Run [check_demo.py](check_demo.py) with the new plan and the original, unmodified judge question. Keep the threshold of a mean gain of at least +0.20, at least four gains of +0.10 or more, and all pairs intact.

Read all eight pairs. For a character pass, at least four adapted replies must also answer the request and use a specific personal musical experience to explain the answer. Exclude an experience already present in the control, a repeated anecdote, a generic analogy, an address to the character or a contradictory identity. Check the practical advice, requested length and variety of openings separately. Compare one example with Studio Generate.

### Check the questions sent to the judge

The Vibe fit records the base questions. Studio applies an effect override when sending a request. To verify which wording was used, run [studio_judge.py](studio_judge.py) on CPU. Supply the original private fit and Studio’s `provider-readings` folder. Repeat `--receipts` for any earlier jobs that contributed saved grades to this fit.

```sh
python research/studio_judge.py --plan research/kvothe-pipes.json \
    --fit "$FIT" --receipts "$READINGS"
```

The script reconstructs the request from the question, answer and study instructions, checks the SHA-256 identifier against the receipt and normalizes the two raw judge readings again. It checks scored candidates and controls as well as the selected answers. Reused controls count toward the reading total each time, but only once toward unique requests. Empty replies receive the local failure score. A capped reply cannot receive any score.

This check supports the JEV chat questions and the Studio effect override in these studies. It makes no network requests. Its output contains aggregate counts. The original receipt files contain conversations and should stay private.
