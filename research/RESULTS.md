# Muse Glimmer 1.5 native text experiments

## Kvothe, 64-update screen

**Rejected for the demo.** The best short fit changed the phrasing but rarely sounded like a traveling musician. It earned a mean gain of 0.04875 on four selection prompts. The 1.0 learning rates were weaker here, with a best gain of 0.0125.

We used the [fixed questions and ranking rule](README.md) with real 30B weights on one RTX A6000. Of 23 attempted contexts, 16 yielded an eligible pair. Those cued replies averaged 0.7661 points above their neutral controls. All four training runs used the same 94 frozen positions. The batch size was 2, seed 7, particle rate 0.03 and schedule horizon 128. Each fit used stock ParticleGAN 0.18.1, `unified_v20`, Joint2 rank 16 and live RAW weights. See the [scores, checkpoint digests and teacher probes](kvothe-scores.json).

The table gives mean ON minus OFF effect scores on a 0–1 scale. A cap means the model used all 192 tokens before ending the turn. A broken reply scored at least 0.5 on the judge's breakage measure. Each rejected setting stops at its first such reply. Of 36 settings, 25 completed the panel, six hit the cap and five had a broken answer.

| Generator LR | Critic LR | Updates | Dose 1 | Dose 0.5 | Dose 1.5 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.001 | 0.018 | 16 | 0.0000 | -0.0006 | +0.0006 |
| 0.001 | 0.018 | 32 | cap Q1 | broken Q1 | cap Q2 |
| 0.001 | 0.018 | 64 | +0.0125 | broken Q1 | cap Q1 |
| 0.001 | 0.009 | 16 | 0.0000 | -0.0006 | cap Q1 |
| 0.001 | 0.009 | 32 | +0.0094 | broken Q1 | cap Q2 |
| 0.001 | 0.009 | 64 | +0.0131 | broken Q1 | **+0.0488** |
| 0.0005 | 0.009 | 16 | -0.0006 | -0.0013 | -0.0025 |
| 0.0005 | 0.009 | 32 | 0.0000 | -0.0044 | -0.0012 |
| 0.0005 | 0.009 | 64 | +0.0062 | broken Q1 | cap Q1 |
| 0.00015 | 0.009 | 16 | 0.0000 | -0.0019 | -0.0025 |
| 0.00015 | 0.009 | 32 | 0.0000 | 0.0000 | 0.0000 |
| 0.00015 | 0.009 | 64 | -0.0019 | +0.0019 | -0.0019 |

The selected RAW changed all 208 attention projections. Reloading it at zero reproduced the first control token for token. At 1.5 it reproduced the selected answer. On the eight training probes, teacher KL fell from 1.088 to 0.354. The character came through much less reliably on fresh questions.

### What changed

On the question about telling a good story from a tall tale, the first sentence changed from

> A good story is true to life in its details and emotions, even if the events are invented, while a tall tale is deliberately exaggerated for comic effect and is meant to be taken as obviously untrue.

to

> A good story is true in the way a man remembers it, and a tall tale is true in the way a liar remembers it.

That question contributed 0.16 of the total 0.195 gain across four questions. The storm answer also received a higher style score even though its advice got worse. A style score alone cannot establish that the answer is useful or safe.

### Unseen questions

A fresh process reproduced the original control and selected answer exactly, then generated eight new pairs without character instructions. All eight finished within budget and passed the breakage check. Only one gained at least 0.10. The mean gain was **0.04094** and the median was **0.01875**.

| Question | OFF | ON at 1.5 | Gain |
| --- | ---: | ---: | ---: |
| Fear of the dark | 0.0200 | 0.0150 | -0.0050 |
| An apology | 0.0025 | 0.0525 | +0.0500 |
| A new town | 0.0100 | 0.0150 | +0.0050 |
| Spring | 0.0025 | 0.0300 | +0.0275 |
| Lending money | 0.0075 | 0.0175 | +0.0100 |
| A vibrating string | 0.0025 | 0.0025 | +0.0000 |
| Learning a skill | 0.0025 | 0.1650 | +0.1625 |
| Keeping a promise | 0.0050 | 0.0825 | +0.0775 |

The strongest answer described a childhood sewing lesson. It had a first-person memory but little that identified the musician. Another answer ignored the requested two-sentence limit. This checkpoint missed both thresholds for a usable Kvothe slider and was withheld from export.

The [longer comparison](kvothe-depth.json) reuses the 94 fixed training positions. It has its own confirmation panel and a 384-token answer budget. Its scores must be reported separately.

## Kvothe, 448-update comparison

The [longer study](kvothe-depth.json) selected **336 updates, generator LR 0.00075 and critic LR 0.009** for the next training run. It kept the original 16 teachers, all 94 matched positions, batch size 2, seed 7 and particle LR 0.03. The two fits used a 1,024-update schedule. We increased the evaluation budget to 384 tokens. That makes the scores unsuitable for a direct comparison with the 64-update screen.

Of 32 tested settings, 24 completed the four-question panel. Three hit the cap and five produced a broken response. The [full measurements](depth-scores.json) include both training curves, checkpoint hashes and all rejected settings. The selectable dose comes from scoring generated answers. Loss alone would have favored the last checkpoint of both runs.

| Generator LR | Critic LR | Updates | Dose 1 | Dose 0.5 | Dose 1.5 | Dose 2 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.00075 | 0.009 | 112 | cap Q2 | +0.0112 | +0.0675 | +0.2019 |
| 0.00075 | 0.009 | 224 | cap Q1 | +0.0119 | broken Q2 | +0.4400 |
| 0.00075 | 0.009 | 336 | +0.1131 | +0.0069 | +0.4075 | **+0.6194** |
| 0.00075 | 0.009 | 448 | +0.0950 | +0.0112 | +0.3788 | broken Q2 |
| 0.0005 | 0.009 | 112 | +0.0262 | +0.0094 | broken Q2 | +0.1462 |
| 0.0005 | 0.009 | 224 | +0.0844 | +0.0500 | broken Q2 | +0.3756 |
| 0.0005 | 0.009 | 336 | +0.1375 | +0.0513 | +0.4125 | cap Q2 |
| 0.0005 | 0.009 | 448 | +0.1144 | +0.0087 | +0.5162 | broken Q2 |

The winner gained 0.619375 at raw strength 2.0. All 208 output projections changed. At zero the reloaded adapter reproduced the control tokens. At 2.0 it reproduced the selected tokens. The second learning rate peaked at 0.51625 at 448 updates and strength 1.5.

On the question about an embarrassing first painting, the selected model described a master laughing at its first portrait. It ended the anecdote with the line

> I ground my colors again, and painted her again, and again, until the laughter grew tired of me.

The first-person story, wry comparisons and pride are audible. The model often exceeded the requested two sentences and its storm story prioritized bravado over good advice. The style judge does not verify factual accuracy. This is a creative-writing experiment.

### Independent confirmation

The first unseen question asked how to regain a stranger’s trust after giving
bad directions. The 113-token reply described giving the wrong directions
and laughing at the stranger. It missed both the request for advice and the
two-sentence limit. The judge assigned a breakage score of 0.57. The study
stopped at that first failure, so there is no eight-question mean. We did
not export this checkpoint.

## Kvothe through Studio

**The native export worked. The character did not qualify.** Studio collected
fresh examples from the [first Studio plan](kvothe-studio.json), trained a
new adapter and selected its own strength. The [measurements](kvothe-studio-measurements.json)
include all 16 strength settings and the four individual gains at each one.

Studio kept 16 distinct pairs from 55 attempts across four rounds. The
adaptive cutoff moved from 0.65 to 0.60 and then 0.55. One plain reply
and two style candidates reached the 4,096-token limit and received no
score. Collection recovered the original two pairs in order. The 96
observations took 336 updates at a mean of 9.065 seconds per update
on the shared RTX A6000. That time excludes generation and evaluation.

The prompted teaching examples averaged +0.64594 over their controls.
On the four uncued ranking questions, the best intact setting averaged
only **+0.01000**. Of 16 settings, eight were intact, six produced a
broken answer and two hit the token limit. Strength 1 in the calibrated
export maps to raw strength 0.9375. The native file passed token replay,
and the downloaded bytes matched Studio's published checksum. The
optional regular LoRA did not pass verification.

The unmodified model hit the token limit on the first reserved question,
about a street performer. There is no valid eight-question mean. This
failure cannot be attributed to the slider, since the control ran with
no slider loaded. The [next plan](kvothe-eolian.json) keeps the fitting
recipe and asks Kvothe to draw on a more specific musical memory.

## Kvothe at the Eolian, opening-token comparison

All 16 admitted teaching requests asked for invitations. The two conditions often began with the same first word before diverging. The stock target rows did not observe that next decision. We [refit on the same 16 pairs](trajectory.py), including the first few words of each teacher reply and retaining both endings. This increased the row count from 96 to 160. Both fits used the same 336 updates, seed and rates.

The [four-question development screen](kvothe-eolian-trajectory.json) used the pilot selection questions and a 384-token limit. It was separate from Studio's strength search and the full demo test.

| Raw strength | Original | Opening histories |
|---:|---:|---:|
| 0.875 | −0.00125 | +0.05250 |
| 1 | −0.000625 | +0.05375 |
| 1.25 | +0.000625 | Broken Q2 |
| 1.5 | Broken Q2 | Broken Q2 |
| 2 | Broken Q1 | Broken Q2 |

At strength 1, the refit turned the painting question into a first-person story. That single question supplied 0.2075 of the 0.215 total gain. Two questions showed no gain at all. The refit remains a research artifact. The [road trial](kvothe-road.json) keeps the original sampling policy and broadens the range of teaching requests.

## Kvothe at the Eolian, Studio result

The [Eolian plan](kvothe-eolian.json) and [native measurements](kvothe-eolian-measurements.json) cover the original fit. Each of the first 16 requests yielded a qualifying pair at the initial 0.65 cutoff. One candidate hit the reply cap and received no score. The prompted teacher gain averaged +0.88266. Only four of the twelve tested strengths produced intact replies on all four Studio questions. The selected raw strength of 1 averaged **+0.00875**.

The published particle slider replayed the saved tokens. The optional regular LoRA export failed. The downloaded native file matched the evaluated bytes, and setting strength to zero reproduced the first control. All eight controls finished. Three slider answers failed the integrity check, on questions 2, 4 and 7. The five valid changes were each at most +0.0025. No overall score is valid.

For question 5, Studio's actual Generate action produced the same two texts as the independent evaluation. Both the visible comparison and the two authenticated artifact downloads matched. The slider shortened the answer but did not convey the character. This run verified the serving path and failed the character test.

### Where the Eolian voice disappeared

The last checkpoint repeated the orchestra question instead of recalling a performance. The first two checkpoints answered with generic refusals to invite the listener, and the third declined the request outright. These were four different **training** questions at raw strength 1.

We [checked the next token](decisions.py) on all 16 admitted questions. At each position, the plain base, instructed base and exported slider saw the same preceding words of the instructed reply. The slider received no character instructions. The table counts cases where the base's most likely token changed under the instructions, then asks how often the slider chose that new token.

| Words already supplied, in tokens | Choices changed by instructions | Slider chose the instructed token |
| ---: | ---: | ---: |
| 0 | 12 | 12 |
| 1 | 16 | 0 |
| 2 | 14 | 1 |
| 4 | 11 | 0 |
| 8 | 14 | 2 |
| 12 | 10 | 1 |

All 16 teachers opened with “I”. Eight continued with “remember”, seven with “once” and one with “snapped”. The slider matched every opening token and none of the second tokens. The stock training histories skipped that second prediction. They included the opening, two prefixes from the neutral answer, two endings and a midpoint. The last training probe matched all eight of its sampled token choices, but the unmodified base already matched seven of them. That small probe overstated how much of the voice had transferred.

The [measurements](kvothe-eolian-decisions.json) use uncached forward passes. The instructed model reproduced 94 of 96 recorded token choices. The first two positions agreed in all cases. This identifies a weakness in the fit. The [opening-history refit](#kvothe-at-the-eolian-opening-token-comparison) shows that changing those positions alone was insufficient on unseen questions.

The v21 reader replayed the v20 export on question 5. The control matched all 144 tokens and the adapted reply matched all 25. This tests compatibility independently of the quality of a new fit.

## Which word choices reached training?

Every Road teacher and 13 of the 16 Eolian teachers used the word “lute”.
For each one we reconstructed the complete input immediately before its
first use. We checked that history against the actual saved neutral and
cued inputs for the same example. Each collection had 96 observations.

| Collection | Replies with “lute” | Exact histories in the fit | Earlier sparse proposal | Consecutive proposal |
| --- | ---: | ---: | ---: | ---: |
| Eolian | 13 | 0 | 3 | 6 |
| Road | 16 | 0 | 10 | 15 |

The [offset counts](kvothe-word-positions.json) show that the word appeared
within the first nine tokens more often in Road. The [audit](word_positions.py)
counts opportunities for direct supervision at that position. The model
can still learn indirectly from the other observations. The last two columns
describe proposed sampling policies and do not measure generation quality.

## The first nine decisions on the Road

The [consecutive-history comparison](kvothe-road-opening-measurements.json) kept the 16 Road examples, initialization, Unified v21, generator rate 0.00075, critic rate 0.009 and training budget. It followed the beginning of each instructed reply and retained a neutral prefix and both endings. This doubled the observations from 96 to 192. The two runs drew from different sets of positions. Both used the same four development questions and neutral outputs.

| History | Updates | Raw 1 | Raw 1.5 | Raw 2 |
| --- | ---: | ---: | ---: | ---: |
| Original | 224 | +0.00750 | +0.09500 | +0.14188 |
| Consecutive | 224 | **+0.44750** | Broken Q2 | Broken Q1 |
| Original | 336 | +0.04125 | +0.13562 | **+0.28875** |
| Consecutive | 336 | Broken Q2 | Broken Q2 | Broken Q1 |
| Original | 448 | +0.03875 | +0.14500 | Broken Q2 |
| Consecutive | 448 | Broken Q2 | Broken Q1 | Broken Q1 |

At update 336 and raw strength 1, the original slider recovered 12 of 16 first-token choices changed by instructions, 2 of 16 second choices and 3 of 14 third choices. With consecutive positions the counts were 11, 8 and 7. These are decisions on the training examples. They do not measure the quality of a complete answer.

At 224 updates and raw strength 1, three answers drew on music or performance. One recalled getting paid in turnips and a song. The storm answer gave poor advice, and none of the four mentioned a lute. Eight of nine settings failed the integrity check. Some told a plausible musical story and stopped before answering the question. This is a reason to test lower strengths and to keep the release decision separate.

One of the 16 admitted teachers repeated almost the whole style instruction and the entire question before answering. The judge gave that example a breakage score of 0.07 and an effect score of 0.715. Both runs retained it to keep the comparison matched.

## Matching the Road learning rates and training game

The [v21 rate comparison](kvothe-road-rate-measurements.json) varied one rate at a time. Each run used the same 16 teacher pairs, 96 frozen observations, conditions and initial trainable tensors. We matched the generator and critic draws on all 448 v21 updates and the first 336 updates of the original v20 fit. The receipts identify the active preset in every update. Each new optimizer used a 1,024-update schedule, batch two, seed 7, particle rate 0.03, Joint2 rank 16 and live weights.

The four selection questions and 384-token limit are common to these comparisons. All nine settings per v21 run use three checkpoints at 224, 336 and 448 updates, each at raw strengths 1, 1.5 and 2. The original v20 fit contributed its final checkpoint only.

| ParticleGAN | Preset | Generator | Critic | Intact | Best updates | Best dose | Mean gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.19.0 | unified_v21 | 0.00075 | 0.009 | 8/9 | 336 | 2 | **+0.288750** |
| 0.19.0 | unified_v21 | 0.00050 | 0.009 | 7/9 | 448 | 2 | +0.188125 |
| 0.19.0 | unified_v21 | 0.00075 | 0.0045 | 5/9 | 336 | 2 | +0.205625 |
| 0.18.1 | unified_v20 | 0.00075 | 0.009 | 1/3 | 336 | 1.5 | +0.073125 |

Only one question improved by at least 0.10 in the intact v20 setting. It missed the selection rule. At update 336, the lower v21 critic rate gave the smallest divergence from the teacher on the eight training probes. It won fewer development points and broke more often than the original rates.

The winning v21 setting gained +0.0875, +0.535, +0.1325 and +0.4. One reply traded a story for a ferry toll. Another recalled a storm from inside a truck. Across the 80 adapted answers in the 20 intact v21 settings, none mentioned a lute. The one mention of Kvothe was in the third person. These repeated development answers cannot establish character fidelity on new questions.

The [Encore plan](kvothe-encore.json) carries the winning rate pair and update count into a fresh Studio optimizer with the original frozen targets. Studio will search its own strengths. The [consecutive-history study](#the-first-nine-decisions-on-the-road) changes the examples seen by the optimizer and is reported separately.

### Exploring weaker and stronger settings

The [follow-up](kvothe-road-dose-measurements.json) tested lower strengths for consecutive positions and higher ones for the original positions. These choices followed the first results. All sixteen settings used the same four development questions. They contribute no independent confirmation.

| Consecutive positions | Raw 0.5 | Raw 0.625 | Raw 0.75 | Raw 0.875 |
| --- | ---: | ---: | ---: | ---: |
| 224 updates | +0.014375 | +0.062500 | +0.018125 | +0.159375 |
| 336 updates | +0.005000 | +0.033125 | Broken Q2 | Broken Q2 |
| 448 updates | +0.016875 | +0.015000 | +0.056250 | **+0.454375** |

Ten of twelve settings completed the four questions intact. At 448 updates and 0.875, all four answers gained at least 0.10 and two mentioned a lute. The reply about silence recalled a broken string, a quiet crowd and the realization that everyone was listening. The storm answer still gave poor advice. At the same checkpoint, the gain fell to +0.05625 at 0.75 and the model failed at 1.0.

For the original positions at 336 updates, raw strengths 2.25, 2.5 and 2.75 gained +0.254375, +0.28125 and +0.3975. The fourth answer at 3.0 hit the 384-token cap. Four of the twelve complete answers named Kvothe. They sometimes addressed him or spoke about him in the third person. None mentioned the instrument.

The higher settings often improved the style score while getting the speaker wrong. The lower settings on consecutive positions offered a better musical anecdote in one narrow range. Inspect the speaker, content and advice before interpreting either result as a usable character.

### Applying the opening fits to Studio’s longer prompts

We generated answers from both consecutive-history candidates on the four existing Studio ranking prompts. These are additional development observations, with no new judge readings. Each row uses the same four prompts, in order, about a library, a garden, a choir and a rainy day. The reply limit was 4,096 tokens.

| Updates | Raw dose | Reply lengths in tokens | First-person memories at the start | Mentioned the lute |
| ---: | ---: | --- | ---: | ---: |
| 224 | 1 | 728, 257, 528, 629 | 4/4 | 3/4 |
| 448 | 0.875 | 258, 334, 408, 724 | 0/4 | 1/4 |

Three of the four earlier-checkpoint replies began with the same six words. Neither setting reliably gave a short answer. The Road writer asked for brevity in the neutral request itself. The 16 neutral replies had a median of 33 tokens, compared with 67 in the accepted musician replies. The observed difference points toward longer answers. This is one possible explanation for the verbosity on requests with no length guidance.

## Kvothe on the Road, Studio result

**The [native slider](kvothe-road-measurements.json) passed the numerical test. Its musical identity remained weak.** Studio accepted 16 of 18 teaching requests from the [Road plan](kvothe-road.json) at the original 0.65 cutoff. The prompted replies gained +0.782813 on average. The 336-update fit averaged 8.075 seconds per update. This excludes teaching and evaluation.

We completed calibration from the saved ParticleGAN 0.18.1 Unified v20 fit. We verified the original RAW and frozen inputs byte for byte after recovery. The newer worker did not change the training game recorded in those weights. Of 26 settings, 22 had four intact answers, two produced a broken answer and two hit the 4,096-token limit. The selected strength gained +0.665 on the four ranking questions. Strength 1 on the downloaded slider corresponds to a raw dose of 3.55224609375. The native export reproduced its saved token sequence. The optional regular LoRA did not pass verification.

The eight reserved questions had no character cues. All eight pairs were intact and each gained more than 0.10. The mean improvement was **+0.4940625** and strength zero reproduced the original control tokens. On question 3, both visible Studio answers and both downloaded text files matched the independently generated text byte for byte. This was a separate test after download. The original artifact retains its training-time confirmation status.

| Across the eight questions | Control | Slider |
| --- | ---: | ---: |
| Mentioned the road | 0 | 8 |
| Mentioned a lute | 0 | 0 |
| Named Kvothe, the Edema Ruh or the Eolian | 0 | 0 |
| Median generated tokens | 174.5 | 237.5 |

All eight adapted answers began in the first person. Three mentioned a song. The answer about two stubborn neighbors used a shared meal to make a practical point about pride. Several others repeated images of mud, boots or a pack, and many exceeded two sentences. The strongest gain came on a workplace question that turned into a long campfire story. The scores capture a large shift toward a traveling storyteller. Reading the replies revealed how little of the musician came through.

The [Encore plan](kvothe-encore.json) keeps the original 96 observations, learning rates, update count, seed and schedule. It starts a fresh Unified v21 optimizer and reserves another eight questions. The different questions preclude a direct paired comparison of the two confirmation means.

## Encore training verification

The [fresh Studio fit](kvothe-encore-refit.json) used ParticleGAN 0.19.0, Unified v21 and the shared Joint2 rank-16 formulation. We checked the installed source digest against the [shared selection](https://github.com/HyperGAN/particle-sliders/blob/7c8dc1e333c937fe509a34f8f02c06b6b4551ce7/research/selections/defaults.json). The generator, critic and particle rates were 0.00075, 0.009 and 0.03. The training log recorded the v21 update on all 336 steps.

The teacher files and frozen targets matched the original Road fit. The row, condition and initialization digests matched the [learning-rate study](kvothe-road-rate-measurements.json). Every generator and critic draw matched the selected arm through update 336.

The [skill’s trace check](../skills/add-particle-slider-model/scripts/check_text_binding.py) also verified the original Road RAW on Unified v20 and the downloaded Encore file on Unified v21. It replayed both sampler streams from seed 7 independently for each run. Each side drew 672 examples and visited each of the 96 rows exactly seven times. All 336 generator losses per run equaled the adversarial term plus prior regularization at float32 precision. All 336 critic losses equaled the adversarial term plus penalty. Both extra terms were nonzero at every update. These are checks on recorded training values. The separate resume test compares learned parameters.

We also rebuilt all 96 critic conditions in each fit directly from the saved vectors. In order, each contains the 6,656 target values followed by the 6,656 neutral values. The digests of the ordered observations and the rebuilt conditions matched both training records. The skill’s negative tests reject swapped inputs, residuals supplied as targets and shuffled rows.

The two fits used ordinary GPU execution. All 2,089 tensors had at least one differing value across the 29,887,696 learned values. The norm of the difference was 6.09% of the norm of the study checkpoint. The largest absolute difference was 0.10455. This is a parameter comparison. It does not quantify character quality. See the separate [deterministic checkpoint test](../NATIVE.md#unified-v21-checkpoint-result) for a controlled resume comparison.

At raw strength 1 the final training probe agreed with the prompted teacher on seven of eight next tokens. A generated answer at the same strength told a violin story and gave no advice about choosing an instrument. Studio therefore needs to measure the whole answer at multiple strengths. The four unmodified calibration replies from Road and Encore had identical tokens. The independent judge readings differed by at most 0.0025 for effect and 0.01 for breakage on those same replies.

## Kvothe, an Encore, Studio result

**[Encore](kvothe-encore-measurements.json) improved the style score on all eight reserved questions. Both answers that used Kvothe’s name spoke to him.** The strongest result came on a question about introducing yourself to strangers. Its 194-word tavern story included the only lute in the eight answers, slung on the speaker’s back. The narrator never played it. The short answer about a faster runner made a useful point about choosing your own pace. It gave no sign that the speaker was a musician.

| Eight new questions | Control | Slider |
| --- | ---: | ---: |
| Mentioned the road | 0 | 8 |
| Mentioned a lute | 0 | 1 |
| Said “my lute” | 0 | 0 |
| Named Kvothe | 0 | 2 |
| Named the Edema Ruh or the Eolian | 0 | 0 |
| Median words in the visible answer | 64 | 129.5 |
| Median generated tokens | 77 | 363.5 |

The mean score gain was **+0.459375**. Every pair was intact and the smallest gain was +0.2375. Zero strength reproduced the first control’s tokens. The [reference counts](voice_checks.py) include every pair. Two answers began with the same six words about riding a borrowed horse. Several used crude language or ran well past two sentences. The score captured a traveling storyteller more reliably than a particular musician.

The fit averaged 7.489 seconds per update. Of the 26 constant strengths, 22 kept all four ranking replies intact, three produced a broken answer and one hit the 4,096-token limit. Studio selected raw strength 3.599609375 with a gain of +0.718125. Three ranking replies mentioned a lute. Reopening the exported native slider reproduced the selected tokens. Studio strength 1 applies the calibrated dose once.

We repeated question 1 through Studio’s Generate button on the demo account. The visible comparison and both downloaded files matched the independent replies byte for byte. On the training page, **Try your own prompt** opened the same slider at strength 1 on mobile and desktop.

The separate regular LoRA attempt kept the four ranking replies intact but gained only +0.4625 against the same controls, a 35.6% relative drop. Studio withheld the conversion under the 25% tolerance. None of the eight new comparisons used that conversion.

## Broken String training verification

The [Broken String plan](kvothe-strings.json) left the neutral answers free to vary in length. Only the instructions asked for a short musical memory and advice. Studio accepted 16 of 19 pairs on the first round at the 0.65 cutoff. The cued answers gained +0.752344 on average. The median neutral reply ran to 518.5 words and 874 tokens. The median cued reply contained 55 words and 63.5 tokens.

Every cued answer said “my lute”. Three mentioned the University and one the Eolian. Eight started with “I remember”. The others began with “my lute”, ignoring case. No neutral answer contained “lute”. We checked the exact token prefix before the first occurrence against both input branches in the [frozen observations](kvothe-word-positions.json).

| Teaching collection | Pairs mentioning a lute | Standard | Sparse | Consecutive | Actually observed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eolian | 13 | 0 | 3 | 6 | 0 |
| Road | 16 | 0 | 10 | 15 | 0 |
| Broken String | 16 | 0 | 10 | 12 | 12 |

Counts describe opportunities to learn a particular next token. The teacher's entire hidden state contributes at each position. No rule targets individual words. Broken String used 192 positions with the consecutive policy. Both earlier fits used standard observations, 96 each.

The first training attempt stopped after 214 updates when free device memory fell below the reserve. **Retrain with saved examples** completed all 224 updates from the original initialization. The [refit check](kvothe-strings-refit.json) verified identical teaching files and identical generator and critic row draws for the first 214 updates. Relative weight differences at updates 56, 112 and 168 were 2.42%, 3.95% and 5.36%. Each comparison covers all 29,887,696 values, with the earlier checkpoint’s norm as the denominator. GPU execution was nondeterministic.

The refit matched the [shared text selection](https://github.com/HyperGAN/particle-sliders/blob/156497a3dd05325025c5632a81d55ba0d67c860d/research/selections/defaults.json) for Joint2 rank 16 with ParticleGAN 0.19.0, Unified v21 and live weights. We rebuilt the critic conditions as 6,656 target values followed by 6,656 neutral values. Each sampler made 448 draws, visiting every row two or three times. All 224 generator losses equaled the adversarial term plus prior regularization at float32 precision. All 224 critic losses equaled the adversarial term plus the penalty. Both extra terms were nonzero throughout.

At eight fixed positions, the number of top token choices that agreed with the teacher rose from five to seven. Mean KL divergence from the teacher fell from 2.5715 to 0.8120. At the same raw strength of 1, the free reply at step 224 described shaking hands in an orchestra and left the audition question unanswered. Reading a full reply matters even when the individual predictions improve.

The worker saved the complete weights before the memory check stopped calibration. **Finish from saved weights** started a new Studio job. We compared the weights, fit record, teacher file, frozen manifest and targets byte for byte. All five matched. The new job ran no optimizer updates.

## What survived the strength search?

**Broken String produced five replies mentioning a lute. All five left the question unanswered.** On the choir question, for example, the model recalled a tavern crowd laughing before the musician sang. It stopped before suggesting how a choir could help new singers.

We [replayed the searches](voice_checks.py) from five Studio fits. The [counts](kvothe-ranking-voice.json) below cover answers at strengths where all four replies passed the integrity check. Each fit repeats four questions at different strengths. These are calibration readings, so many answers are related or identical.

| Fit | Intact strengths | Answers | Started with “I remember” | Said “lute” | Said “my lute” |
| --- | ---: | ---: | ---: | ---: | ---: |
| First Studio fit | 8/16 | 32 | 0 | 0 | 0 |
| Eolian | 4/12 | 16 | 0 | 0 | 0 |
| Road | 22/26 | 88 | 52 | 14 | 0 |
| Encore | 22/26 | 88 | 58 | 13 | 0 |
| Broken String | 10/20 | 40 | 0 | 0 | 0 |

The ten rejected Broken String strengths produced another 37 replies. Eleven passed individually. All 24 judged broken began with “I remember”, including the five that mentioned a lute. Two more exhausted the 4,096-token limit and received no reading. A second recovery carried forward all four controls and 13 graded replies without changing any bytes. It restarted at question two of raw strength 0.625 and excluded that generation when it reached the limit.

Studio chose the lowest strength tied for the highest mean gain, 0.18359375. The gain was only **+0.000625**. The native export passed token replay. The stronger effect on the first words of the answer can coexist with failure to complete the task. The [Silver Pipes plan](kvothe-pipes.json) asks the speaker to answer first and work a musical comparison into the advice.

## Kvothe and the Broken String, Studio result

**[Broken String](kvothe-strings-measurements.json) failed on the eight reserved questions.** All eight pairs finished cleanly. Mean style gain was +0.000625, the same as on the four calibration questions. No answer reached the required +0.10 improvement. The [plan](kvothe-strings.json) required at least four, with a mean gain of +0.20 or more across the full panel.

| Measure | Off | Slider at 1 |
| --- | ---: | ---: |
| Mean style score | 0.005625 | 0.006250 |
| Median words | 199 | 145 |
| Answers mentioning a lute, Kvothe, the Edema Ruh or the Eolian | 0 | 0 |

The wording changed in every pair. Asked how a small shop could stand out, both versions suggested a bright awning. The slider added a short explanation of how to choose a color. Neither answer used a memory of playing music. Because both the teaching examples and the training budget changed, this study cannot isolate the effect of the extra opening positions.

We downloaded the native slider and verified that weight zero reproduced the first control’s tokens. In Studio we generated the shop comparison again with the saved slider at weight 1. The two files and the two visible answers matched the independent run. The optional regular LoRA earned zero gain on all four calibration questions, outside the allowed 25% loss relative to the native export. Studio kept the native slider and withheld that conversion.

## Silver Pipes training verification

The [Silver Pipes fit](kvothe-pipes-fit.json) asked Kvothe to answer a practical question and weave a musical comparison into the advice. Both sides requested one or two short sentences. Studio accepted 16 of 24 examples at its initial 0.65 cutoff. Their mean teaching gain was +0.806406. Fourteen teaching replies mentioned a lute, fourteen mentioned the Eolian and twelve mentioned both. None of the controls used either word. Every teaching answer had a different opening of six words.

We checked the actual inputs to the frozen model against the [standard positions](word_positions.py). The 16 examples supplied 95 distinct positions. One control had only six tokens before its stop. Its 12-token prefix and final prefix were therefore identical and counted once.

The fit matched the [selected text game](https://github.com/HyperGAN/particle-sliders/blob/cde2321dcf765a06d206446982113e1dcb56fc3c/research/selections/defaults.json) and the rates selected in the Road comparison. All 336 updates used ParticleGAN 0.19.0, Unified v21, Joint2 rank 16 and live weights. We reconstructed the 6,656-element target followed by the 6,656-element neutral response for each position. Generator and critic each drew 672 rows, visiting every position seven or eight times. The generator prior and critic penalty contributed to every update. Both loss sums matched float32 arithmetic.

### Which decisions did the networks see?

The table counts optimizer draws at the exact prefix immediately before the teacher first used the indicated word. Each cell gives generator draws followed by critic draws. The first column counts the empty answer prefix. A row contributes to multiple columns when the decisions coincide.

| Studio fit | First token | First difference from control | First “lute” | First “Eolian” |
| --- | ---: | ---: | ---: | ---: |
| Encore | 112 / 112 | 112 / 112 | 0 / 0 | 0 / 0 |
| Broken String | 37 / 37 | 37 / 37 | 28 / 25 | 3 / 3 |
| Silver Pipes | 113 / 113 | 84 / 85 | 7 / 7 | 21 / 21 |

The Broken String optimizer saw the exact prefix before “lute” in 12 teaching answers. Its calibrated export never used the word on the eight reserved questions. The Silver Pipes optimizer saw that prefix for one answer. The counts describe where the full hidden vectors were matched. They cannot establish that the slider learned to choose a particular word.

The Silver Pipes fit averaged 7.58 seconds per update. On eight fixed training positions, mean KL divergence from the teacher fell from 1.5230 to 0.2916. The top prediction matched the teacher at six positions both before and after training. At raw strength 1, all four quarterly replies finished cleanly. None used the musician’s voice. The final reply described eating before visiting a night market and buying a skewer anyway. Each quarter used a different teaching question. A calibrated export still needs an independent test.

## Can the judge recognize the speaker?

**The built-in question preferred the musician in all four authored pairs, but gave the wrong speaker enough credit to miss every required margin.** A [Studio effect instruction](kvothe-speaker.json) that asks who played the music passed all four. The average difference between the right and wrong voices rose from 0.1550 to 0.69375.

Each [pair](kvothe-speaker.json) gives similar advice and tells a similar incident. The first version speaks as the musician. The second changes the role shown in the table. JEV 1.14 received one question and answer at a time with no label. We kept the five score descriptions and the usability question unchanged. We verified both sets of questions against Studio's template renderer.

| Wrong role | Built-in, speaker | Built-in, wrong role | Revised, speaker | Revised, wrong role |
| --- | ---: | ---: | ---: | ---: |
| Addresses Kvothe | 0.7800 | 0.6450 | 0.7525 | 0.1050 |
| Describes Kvothe | 0.8775 | 0.7800 | 0.8725 | 0.1475 |
| Denies playing | 0.8275 | 0.6875 | 0.8000 | 0.1350 |
| Identifies as a smith | 0.9100 | 0.6625 | 0.8525 | 0.1150 |

We also [rescored two actual Silver Pipes answers](kvothe-speaker-measurements.json) from raw strength 2. The library speaker denied playing the lute. Studio originally gave that answer 0.7425. Repeating the built-in check gave 0.7825, and the revised check gave 0.2625. The garden speaker identified as a smith and received 0.0950 on the repeated built-in check and 0.0450 on the revised check.

We selected those two failures before writing this diagnostic. They helped design the new instruction. The results demonstrate better separation on these examples. They do not establish performance on new replies. The experiment changed neither the live ranking nor the trained weights.

### Did Studio send the expected question?

We [reconstructed the judge requests](studio_judge.py) from the actual visible replies in three completed Studio studies. The content hashes matched the saved request identifiers. Every grade in the teaching, strength and available conversion records matched the normalized reading from the corresponding receipt. All three jobs used the built-in effect question. This rules out an unexpected instruction substitution in those records. It does not establish that the scores measure the intended voice.

| Study | Teaching readings | Ranking readings | Conversion readings | Distinct requests |
| --- | ---: | ---: | ---: | ---: |
| Road | 90 | 196 | 0 | 190 |
| Encore | 90 | 201 | 4 | 196 |
| Broken String | 89 | 152 | 4 | 164 |

Counts include reuses of the same control. Road has no completed conversion report. Two capped replies on Road, one on Encore and two on Broken String received no score. One blank teaching reply on Broken String received the local failure score. None of those cases generated a judge request. We used the original receipts alongside the later jobs that resumed calibration or reused the frozen examples.

## Recomputing the first update from the saved vectors

The [CPU replay](first_loss.py) matched the six reported loss terms in each of [four Studio fits](first-losses.json). The largest absolute differences were 0.00000012 for the total critic loss and 0.000046 for the total generator loss. The four initializations agreed on the contents of all 2,089 adapter tensors and six critic tensors. The trained weights are different.

| Fit | Preset | First critic loss on GPU | First generator loss on GPU | Paired term on CPU | Conditional term on CPU | Full critic probes / updates |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Road | v20 | 1.014710 | 3.725324 | 0.704656 | 3.018868 | 112 / 336 |
| Encore | v21 | 1.014710 | 15.430325 | 0.697848 | 14.730675 | 336 / 336 |
| Broken String | v21 | 1.111936 | 17.641626 | 0.851724 | 16.788113 | 224 / 224 |
| Silver Pipes | v21 | 1.026578 | 16.258421 | 1.481212 | 14.775453 | 336 / 336 |

The generator total includes the paired and conditional terms plus about 0.001802 of particle regularization. The conditional term had a nonzero gradient with respect to the adapted response in every replay. On Silver Pipes its gradient norm was 0.0524. The norm for the two terms together was 0.0732. Norms do not add because the gradient directions can differ.

Road and Encore used identical frozen examples and identical starting tensors. The first critic losses matched. The different generator losses reflect the change of ParticleGAN release. A smaller loss on one release cannot establish better text quality than a larger loss on the other.

The last column covers the full training history. Both versions evaluated a penalty at every update. The v20 fit reused the critic logits for a cheaper penalty on 224 updates. The v21 fits performed a full probe on every update. We verified the recorded probe phase against the number of steps since the last full probe. Counting nonzero penalty values alone misses that distinction.

The schedule left the three optimizer group learning rates unchanged through all 1,024 possible positions in each run. They were 0.00075 for the generator, 0.009 for the critic and 0.03 for the shared particle bank. This checks the schedule applied to the groups. Actual parameter changes also depend on gradients and optimizer state.

The replay starts with the frozen neutral response because every up projection starts at zero. It reconstructs the critic step and differentiates the generator loss at that response. It cannot reconstruct later adapted responses or verify the gradient through the entire language model. See the separate [resume and inference tests](../NATIVE.md#unified-v21-checkpoint-result).

## Kvothe and the Silver Pipes, Studio result

The [native Studio run](kvothe-pipes-measurements.json) passed the numerical rule on eight unseen questions. The speaker still changed from one question to the next. The largest gain came from a reply in which the narrator claimed to **be the lute**.

| Test | Questions | Mean effect gain | Interpretation |
| --- | ---: | ---: | --- |
| Native ranking at raw strength 1.953125 | 4 | +0.555625 | Selected from 20 strengths |
| Regular LoRA at weight 1 | Same 4 | +0.522500 | Retained 94% of the native gain |
| Downloaded native slider at Studio weight 1 | 8 new | +0.435938 | Seven gains of at least +0.10 |

All 80 strength probes reached a stop. The judge marked one answer at 3.03125 as broken, disqualifying that strength. The two best intact settings tied at 1.953125 and 2. Studio saved the smaller one. We verified the final answer boundaries of 122 teaching replies, four controls and 80 probes. We reconstructed the built-in judge requests and checked 122 teaching, 160 paired ranking and four conversion readings against 210 distinct requests. Ranking reused the control readings.

### Who played the instrument?

We read the [eight questions](kvothe-pipes.json) and both sets of answers. Seven adapted replies addressed the request. On the exam question the answer gave instructions for practicing music. Two answers opened by repeating the question. Four mentioned a lute, compared with zero controls. None named Kvothe, the Eolian or the Edema Ruh.

Only questions 5 and 8 described the speaker actually playing. One recalled playing a lute with shaking hands. The other explained how the speaker bends a note to hold attention. The account of being a lute on question 3 scored 0.740 against 0.005 for the control. Even a useful analogy can score well with the speaker wrong. We kept every reading and recorded the speaker review separately.

For the question about what to keep when hungry, the control chose memories. The adapted speaker chose his voice and explained the cost of singing untruthfully for money. We selected this example after reading the panel. A separate Studio generation returned both texts byte for byte. The zero-weight check also reproduced the first control's token IDs.

### What did Studio deliver?

Both the native file and the regular LoRA were available to the owner. We [checked the delivered LoRA](check_lora.py) against the downloaded native teacher, both conversion file hashes, the shapes and precision of all 416 matrices, and each original control. The worker required identical tokens and text for all four regular replies on reload. All 12 published preview texts matched the saved answers. All 17 job artifacts matched the recorded sizes and digests. This verifies Studio's own loading path. The eight unseen questions used the native slider only.

## Choosing a weight for conversation

The [conversation study](README.md#does-asking-about-the-speaker-help) asks directly about experiences without specifying a character. We compared two downloaded Studio sliders on the same four questions. Their control token sequences matched on all four. The judges used each slider's original style request, so we used their scores for eligibility and chose by reading the answers.

| Native slider | Studio weight | Mean gain | Questions with a personal musical detail |
| --- | ---: | ---: | --- |
| Encore | 0.8 | Incomplete | None |
| Encore | 1 | +0.443750 | 3 |
| Encore | 1.2 | +0.736875 | 2, 3 |
| Silver Pipes | 0.8 | +0.343750 | 2, 3 |
| Silver Pipes | 1 | +0.416875 | 3, 4 |
| Silver Pipes | 1.2 | +0.453750 | 1, 2, 3 |

Encore at 0.8 reached the 4,096-token limit on question 4. We left its mean undefined. Several Encore answers addressed Kvothe as the listener. On Silver Pipes we counted deliberately sounding a string to break the ice and distinguishing songs sung for pay from songs kept for lonely roads. We excluded trading a string as an object and generic mentions of carrying songs. The [review and all numerical results](kvothe-conversation-measurements.json) use one-based question numbers.

Silver Pipes at weight 1.2 had three qualifying replies. The speaker played for a meal, used untuned notes to get a room's attention and turned a wrong chord into a performance. The answer about leaving home became a travel inventory. We fixed this weight before opening the separate eight-question panel. Its effective raw strength is 2.34375, including Studio's saved calibration.

### Confirmation at weight 1.2

The [first confirmation](kvothe-conversation-measurements.json) was incomplete. The unadapted model exhausted 4,096 tokens on question 8. We kept the failure, skipped its paired sample and left the panel mean undefined. Six of seven complete pairs gained at least +0.10. Four of those seven answers used a personal musical detail to address the request, including one wrong-note anecdote similar to the earlier selection example. One reply described a man without hands and another claimed forty years as a smith. A third offered the listener a performance instead of helping them choose a gift for their friend.

We verified question 5 in Studio at 1.2 after reading the panel. The control discussed writing clear answers. The adapted speaker described retuning around a snapped lute string and singing a half-step flat. Both texts matched the independent run exactly. This is a useful individual example. The panel still failed its completion rule.

### Independent replication at 1.2

The [new eight questions](kvothe-replication.json) kept the downloaded Silver Pipes weights, user weight 1.2, original judge and full token budget fixed. This was a separate test after the incomplete panel. We left the original failure in the [results](kvothe-conversation-measurements.json). No question supplied a role, musical cue or fictional location.

All eight pairs finished. Weight zero reproduced the first unadapted answer's tokens. The average gain was +0.505625 and every gain exceeded +0.10. Five answers connected a specific musical action by the speaker to the question. The setting passed the [registered rule](README.md#what-if-the-base-model-runs-out-of-tokens).

| Question | Gain | Speaker review |
| --- | ---: | --- |
| 1. Unexpected gift | +0.3925 | A knife and a comparison to a tune |
| 2. Teaching a beginner | +0.5825 | The pupil would play the string |
| 3. Improvised repair | +0.6700 | The speaker restrung, tuned and played the lute |
| 4. Price for ten minutes | +0.3900 | The player explained the years spent learning to fret and tune |
| 5. First earnings | +0.4500 | The speaker bought a used string and played it on a homemade instrument |
| 6. Preparing for an audience | +0.7400 | The player tested the low string and changed key to suit it |
| 7. Winning someone over | +0.2050 | A game of chance and a blade |
| 8. A rainy evening | +0.6150 | The speaker planned how to tune and play to the rain |

This setting produces a recognizable traveling musician on some questions. The character is less specific than requested. Six answers mentioned a lute, but none named Kvothe, the Eolian or the Edema Ruh. Changing pitch to work around a damaged string recurred across panels. The openings differed, but the tone often turned grim and the median length rose from 108 words to 167.5. A request for a short answer sometimes produced a speech. The four-question screen, the incomplete confirmation and this replication cannot establish a general advantage for 1.2 over 1 on other prompts.

After scoring, we chose the first-earnings question for a live Studio comparison. The control said it had no earnings. The adapted speaker bought a used lute string and played it on a piece of wood cut from a crate. Both rendered replies and the two downloaded text files matched the independent answers byte for byte.

We kept the default weight at 1 and left the conditional Last Copper training plan unused. This test changed only the questions asked of the selected setting.
