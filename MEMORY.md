# Memory and runtime

The [initial Kvothe screen](research/RESULTS.md) ran on one NVIDIA RTX A6000 with 48 GiB. The model used bitsandbytes NF4 with double quantization, BF16 compute and SDPA. The shared trainer checkpointed all 52 layers. The screen used batch size 2 and at most 192 new tokens per reply.

| Observation | Measurement |
| --- | ---: |
| Original snapshot files on disk | 59,581,798,762 bytes |
| One 64-update RAW checkpoint | 120,760,152 bytes |
| 94 frozen training positions on disk | 5,504,503 bytes |
| CUDA memory allocated after loading | 18.06 GiB |
| Peak CUDA memory allocated during the resumed screen | 19.52 GiB |
| Process peak resident memory observed during selection | 25.61 GiB |
| Model load with local files and cached hashes | 94 seconds |
| Median update time by rate pair | 8.5–9.1 seconds |

PyTorch reports allocated CUDA tensors. The driver, allocator cache and other users of the device need additional space. The recorded process peak covers the resumed screen, which reused the teachers and the initial fit, then trained three further fits and ran selection for all four. Longer inputs and generation budgets can raise both peaks.

## Longer comparison

The two 448-update runs reused the same 94 frozen positions and allowed 384 tokens per evaluation reply. The process allocated up to 19.52 GiB of CUDA memory. Median update times were 8.76 and 11.09 seconds. At those rates the selected 336-update fit alone takes about 49 to 62 minutes. Model loading, generating and judging teachers, selecting a strength, replay and optional distillation take additional time.

## Worker admission

Select one BF16-capable NVIDIA GPU. The worker requires 31 GiB free at admission, keeps 5 GiB free for other work and caps the process allocator at the lesser of 35 GiB and the free space above that reserve. Allow 20 GiB of free host memory at startup with the default 2 GiB host reserve. The runtime also checks for a 78 GiB RSS limit. Plan for the measured load peak and room for the host OS. A 48 GiB GPU, 64 GiB system RAM and 80 GB usable storage are reasonable starting points for local work. Additional saved studies need their own disk space.

## Longer training inputs on a shared GPU

The [Broken String plan](research/kvothe-strings.json) yielded 16 pairs and 192 positions. One neutral answer had 1,956 tokens including its stop. The longest generator input, including the formatted question, was 2,141 tokens. On the first attempt the worker stopped after 214 of 224 updates when free device memory fell below the 5 GiB reserve. The saved teaching collection remained usable. The partial RAW files contain no optimizer state.

We checked memory separately on an RTX A6000 with the same checkpoint, precision, seed and Unified v21 rates. For this allocation check only, we supplied a short warmup and the two longest generator batches by combined input length from the planned draws. This test changes the row order and discards its weights. It measures memory only.

| Generator input lengths | Peak allocated MiB so far | Peak reserved MiB so far |
| --- | ---: | ---: |
| 186 and 179 | 19,474 | 19,908 |
| 2,141 and 244 | 22,585 | 23,008 |
| 191 and 2,141 | 22,622 | 23,262 |

The shipped `bounded` profile caps the allocator at 23 GiB, or 23,552 MiB. A trial with a 22 GiB cap and expandable memory segments failed on the second batch. The 23 GiB result leaves little room for longer examples, and the worker’s free-memory check still covers other processes. Prefer an idle GPU when retraining long examples. Check the teaching files and use **Retrain with saved examples** for an interrupted fit. This starts a fresh optimizer. A complete fit that stopped later during calibration can use **Finish from saved weights**.

The [fresh fit](research/kvothe-strings-refit.json) averaged 10.400 seconds per update across 224 steps. It saved its final weights, then hit the free-memory guard as calibration began. We used the second recovery action in Studio and verified the original weights and all four supporting files byte for byte before measuring strengths. This preserved the training result without relaxing the memory guard.
