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
