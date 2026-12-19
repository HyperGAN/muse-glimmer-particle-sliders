# Muse Glimmer 1.5 native text experiments

## Kvothe, 64-update screen

**Decision so far.** The best short fit changed the phrasing but rarely sounded like a traveling musician. It earned a mean gain of 0.04875 on four selection prompts. The 1.0 learning rates were weaker here, with a best gain of 0.0125.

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
