# Pilot GPU job 1: the two 30B MoEs alone, bf16 vs our 4-bit

## Why this

Before fusing anything I needed three things from the real models ([pilot plan](pilot-plan.md), P4):

- Does our own 4-bit (round to nearest, fp16 scale + min per group of 64, 4.5 bits per weight, experts only) cost little enough to train on?
- Where is each model stronger on its own? The toys showed a partner only helps where it knows something the reader doesn't.
- Do the Nemotron Mamba kernels we built for torch 2.14 / CUDA 13 actually run on a CMP?

Setup: `scripts/pilot_solo_bpc.py`, one CMP (43:00), inference only, 4 runs back to back (Qwen bf16, Qwen 4-bit, Nemotron bf16, Nemotron 4-bit). 64 windows of 2000 chars per domain from `scripts/pilot_evalsets.py`. The first 64 chars of each window are context, and the bits are divided by the scored chars, so the two tokenizers are compared on the same text. Max temps 45 °C core and 57 °C HBM.

## Result 1 - our 4-bit is close to bf16, apart from Qwen on maths

Bits/char (lower is better), and the 4-bit gap as % of bf16:

| Domain | Qwen bf16 | Qwen 4-bit | gap | Nemotron bf16 | Nemotron 4-bit | gap |
|---|---|---|---|---|---|---|
| prose_2026 (fineweb-edu 2026 crawl) | 0.8829 | 0.8880 | 0.6% | 0.8704 | 0.8732 | 0.3% |
| code_repo | 0.7147 | 0.7191 | 0.6% | 0.7247 | 0.7267 | 0.3% |
| code_tf2026 | 0.3920 | 0.3934 | 0.4% | 0.3907 | 0.3919 | 0.3% |
| maths (finemath-4plus) | 0.3088 | 0.3265 | **5.8%** | 0.4515 | 0.4557 | 0.9% |
| de (Wikipedia) | 0.7003 | 0.7092 | 1.3% | 0.6869 | 0.6898 | 0.4% |
| zh (Wikipedia) | 1.9244 | 1.9595 | 1.8% | 2.4609 | 2.4714 | 0.4% |

- Nemotron loses 0.3-0.9% everywhere. Qwen loses 0.4-1.8%, except maths at 5.8%.
- My guess for Qwen maths: 0.31 bits/char on web maths pages is very low (they are full of GMAT Club / forum boilerplate), so it looks partly memorised, and memorised detail is what rounding loses first. I haven't checked this.
- The fusion is trained and measured at 4-bit on both sides (fused vs solo, both 4-bit), so the gap doesn't touch the comparison. It is still worth a group-32 or GPTQ-style try on Qwen later if maths turns out to matter.

## Result 2 - the two models really are different, which is what the pilot needs

4-bit vs 4-bit, Nemotron minus Qwen (negative = Nemotron better), and how many of the 64 windows Nemotron wins:

| Domain | N - Q | Nemotron wins |
|---|---|---|
| zh | +0.512 | 0 / 64 |
| maths | +0.129 | 6 / 64 |
| code_repo | +0.008 | 24 / 64 |
| code_tf2026 | -0.002 | 27 / 64 |
| prose_2026 | -0.015 | 37 / 64 |
| de | -0.019 | 47 / 64 |

- Qwen is far stronger on Chinese and clearly stronger on maths. Nemotron is a little better on English prose and German.
- Code is a tie, so code won't show transfer either way.
- That gives a clear direction for each side, like the toy's A (prose) and A' (code):
  - Nemotron reading Qwen should gain on **zh** and **maths**.
  - Qwen reading Nemotron should gain a little on **de** and **prose**. Those gaps are small (0.02 bits/char), so I expect much less in that direction.
- Eval domains for the pilot: zh, maths, de and prose_2026, with code_repo as a "no expected gain" check.

## Result 3 - memory, speed and the kernels

| Run | Peak GPU memory | Time for 6 × 64 windows |
|---|---|---|
| Qwen bf16 | 66.1 GB | 12 min |
| Qwen 4-bit | 20.6 GB | 23 min |
| Nemotron bf16 | 66.1 GB | 12 min |
| Nemotron 4-bit | 24.0 GB | 17 min |

- bf16 only just fits a 64 GB card. Both bf16 runs hit allocator OOM retries but finished. The rescoring fix (ede40bc) landed after Qwen bf16 started, and Nemotron bf16 still hit them, so bf16 30B on one CMP is a reference run only, never training.
- The pair at 4-bit is about 45 GB before activations and the translator, so it fits one card as planned.
- 4-bit is about twice as slow as bf16. That's the per-expert unpack in Python inside the recording loop, not the card. It needs fixing before training: unpack each active expert once per batch, or keep the unpacked weights for the experts a batch actually hits.
- The Mamba kernels ran (both Nemotron runs are CUDA bf16, which the router sends to the compiled ops) with no errors and sane bits/char.

## Next

- Speed up the 4-bit expert path (above) and add a test that it still matches HF on unpacked weights.
- P5: training data (general prose + code, excluding transformers and this repo, closed ends precomputed), the training loop on `HFFusedPair`, and the eval (fused vs solo per domain, wrong partner, link ablation, attraction).
- GPU job 2 (ask first): Q+Q plumbing, then a Q+N smoke run, with memory headroom checked.

Raw per-window results: `results/pilot_solo/*.json` (local, not committed).
