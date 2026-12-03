# Small-level pilot: plan (agreed 2026-11-04; completed Dec 2026)

> **Status:** This pilot has been executed and extended well beyond its original scope (all-23-layer routed MoE sharing, 5-domain `sealed_v2`, 30B compositional super-additivity, 3-hop simultaneous ping-pong, cascaded expert decoupling, closed-loop coupled `Q ⇄ LaM ⇄ N`, and live dual-GPU chat). See [docs/results-30b.md](results-30b.md) and [docs/HANDOFF.md](HANDOFF.md) for final numbers.

## Why this

The toys have told me what they can. Over three runs the translator always used the latest link it was offered, and link dropout didn't push A's prose into earlier links ([gate4](toy-char-gate4-results.md)). My reading was that a 4-layer toy's middle layers don't hold much the other model can use. The only way to test that is with models whose middle layers actually specialise.

It also has to be two models from **separate labs**. The claim this project is after is that information can move between the experts of independently trained models. My first draft paired Qwen3-Instruct with Qwen3-Coder. Those are almost certainly one base model trained two ways, and fine-tunes of one base keep nearly the same internals (that's why weight merging works between them), so transfer would be close to guaranteed and prove very little. That would even be a step back from the toys, where A and A' came from different random inits.

The questions: **can a translator move information between experts of two MoEs from different labs, beyond a same-model control? Does any of it come through the middle links when the last layers aren't offered?** Different counts, not only better: a worse but different fused model still counts.

## The pair

Both are mainstream base models, both ~30B total and ~3B active:

- Q - `Qwen/Qwen3-30B-A3B-Base` (Alibaba)
- N - `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16` (NVIDIA)

Checked against the real files on 2026-11-04 (config.json, tokenizer.json, model code in transformers 5.20.1; no weights downloaded yet):

| | Q | N |
|---|---|---|
| Layers | 48, every one attention + MoE | 52: 23 Mamba, 23 MoE, 6 attention (hybrid) |
| Width | d 2048 | d 2688 |
| Routed experts | 128, top-8, softmax router | 128, top-6, sigmoid router (x2.5 scaling) |
| Expert FFN | gated (gate + up, 768) | ungated (up -> act -> down, 1856) |
| Shared expert | none | 1 (3712), added on top. It stays **off** the bus: the bus carries routed experts only (CLAUDE.md rule 8) |
| Tokenizer | byte-level BPE, 151,936 vocab | byte-level BPE, 131,072 vocab |
| Weights | 61.1 GB bf16, Apache-2.0 | 63.2 GB bf16, NVIDIA Open Model License |

The toy A-B gap was character tokens against BPE, where most of A's boundaries had no match on B's side. Mainstream tokenizers are much closer than that. I counted how often each one puts a token boundary in the same place as Qwen3 (Jaccard over boundary positions, 400k chars of our docs as prose and 400k of the Python stdlib as code):

| vs Qwen3 | prose | code |
|---|---|---|
| Nemotron-3 Nano | 0.955 | 0.932 |
| Qwen3.5 (for reference) | 0.975 | 0.925 |
| Gemma-4 (for reference) | 0.877 | 0.674 |

So most tokens are readable by the other side straight away, but the leak-proof mask (CLAUDE.md rule 7) still applies, since the tokenizers do differ.

Controls (the toy f/h units): each model paired with a copy of itself (Q + Q, N + N). A copy has exactly the same knowledge, so any gain there is "a partner of any kind helps". The copy shares one set of weights in memory, and Q + Q doubles as the first real-weights plumbing test.

Seeds: one real pair, so the 3 seeds become 3 translator seeds.

What I don't know yet: whether either model has much the other lacks. Nothing splits them by domain the way p_prose did in the toys. So the first measurement, before any translator, is each model's solo bits/char on several domains (prose, code, maths, non-English). That tells me where each is stronger. I'll pick the eval domains where they differ most.

Fallbacks: Qwen3 + Qwen3.5-35B-A3B (same lab, so likely overlapping data, but a new architecture and vocab, so not a fine-tune). Qwen3 + Gemma-4-26B-A4B (separate labs, but the biggest tokenizer gap, about 0.67 on code). Ruled out: Qwen3-Instruct + Qwen3-Coder (same base, see above). Mistral has no small MoE (Mixtral 8x7B is 47B).

## Will it fit

Experts go to **true 4-bit**: our own group-wise round-to-nearest, group 64 or 128 with bf16 scales, about 4.5 bits per weight, no 3-bit layers. Everything else (attention, Mamba, routers, shared expert, embeddings, head) stays bf16. The stock bitsandbytes / GPTQ paths in transformers only quantise `nn.Linear`, and both models store their experts as fused 3-D tensors, so a stock loader would leave 95% of the weights in bf16.

- Q: experts 29.0B params -> ~16.3 GB, plus ~3 GB bf16 = ~19-20 GB
- N: experts 29.4B params -> ~16.5 GB, plus ~4-5 GB bf16 = ~21 GB
- **Pair ~41 GB on one CMP**, ~23 GB left for activations and the translator. No traffic between cards. The other CMP can run a control or another translator seed at the same time.

Before any translator training: each model's solo bits/char at 4-bit against bf16 (the bf16 reference can run on CPU, since 61-63 GB fits in RAM). Every result is fused minus solo with the same 4-bit weights, and the controls are 4-bit too.

**Mamba kernels:** N's Mamba layers want `mamba_ssm` / `causal_conv1d`. Neither is installed. transformers falls back to a pure-torch scan that works but is slow. P1 has to decide: build the kernels for torch 2.14 + cu130 on sm80, try the `kernels` hub package, or live with the fallback. GPU job 1 measures the cost. The float64 audit needs the torch path anyway (the CUDA kernels don't do float64).

## What to build (CPU first, every piece tested on tiny random configs)

The old `expert_module_template` hook path in the registry doesn't apply to fused experts. I'll flag it in the registry rather than delete it.

- **P1 - loader + registry + 4-bit quant.** `blammoe/models/loader.py`: load frozen, dtype/device from config. `blammoe/models/quant.py`: group-wise 4-bit pack and unpack for fused expert tensors (test: round-trip error bound and exact unpack). A one-off script writes the 4-bit experts to the Data drive, so a run loads ~20 GB, not 61. Registry entries for Q and N with the verified numbers. An integration test that skips without weights.
- **P2 - recording MoE blocks** for qwen3_moe and nemotron_h. Each gives exactly the HF block's output (float64, tiny config) plus `last_idx` [B, T, k] and `last_slots` [B, T, k, d]: each routed expert's own output, before the router weight and without N's shared expert.
- **P3 - lockstep pair for HF models with a layer map.** Generalise `FusedPair` over a small model interface (embed / block i / MoE capture / final norm + head) so toy and HF models share `Link`, the read masks, `BusAblation`, gate start and link dropout. Links pair Q's MoE layers with N's by relative depth. Each model runs its blocks up to its side of a link, the two exchange, then both carry on. Different k (8 vs 6) and d (2048 vs 2688) already work in `Link`. Test: with every gate at 0, the logits equal each model's own HF forward (tiny configs, float64).
- **P4 - data.** Translator training text (general web + code), separate from the per-domain eval sets. Metric: bits/char, as in the toys, since the tokenizers differ. Both models will have seen common text like Wikipedia and the CPython stdlib. That's fine for paired comparisons, but for the eval sets I'd rather use text newer than both (the 2026 papers in `papers/`, recent code). Downloads go to the Data drive.
- **P5 - train + eval.** `configs/pilot_qn.yaml`. Variants: links at ~25 / 50 / 75% depth, both readers open at 0.3 (the "links 0-2" analogue), and the same plus ~95% (the "all links" analogue). Measures as in the toys: per-domain fused minus solo, wrong partner, attraction (`toy_partner_shift`), eval-time link ablation, final gates, and the same against the Q + Q / N + N controls.
- **P6 - leak audit.** (a) The exact float64 prefix-honest audit on tiny random configs through the same code path, as a test. (b) On the real weights, float64 on CPU over a few short docs: keep both 4-bit models in RAM (~41 GB) and unpack one block at a time to float64, the same weights the GPU runs used. *(2026-11-04: (a) is built, `tests/test_pilot.py` with the real tokenizers. Writing it exposed a leak in the first closed-end rule; the causal pre-token rule replaced it, see HANDOFF. (b) is `scripts/pilot_audit.py`.)*

- **P7 - latent translator** (after the link baseline works end to end). The small links may not hold up between 30B models from different labs. So the translator becomes pluggable, and a second kind runs on the same pair, controls and audit: one transformer that sees both models' expert outputs at every link at once (vectors, never text) and writes back into each model through the same gated, leak-masked readers. It has a decision part (which partner experts to read, and whether to transfer at all) and a content part (mapping what they say). Hundreds of millions of params; the pair leaves ~23 GB on the card. Two inits: random, and blocks taken from a small pretrained LLM (e.g. Qwen3-0.6B) fed vectors through input and output maps. That tests whether language pretraining helps translation at all. It has to beat the small links to justify its size. Later: pretrain it on activations harvested from many models (the "large latent model") before pairing it with any. Note on Sparks of Weight-Space Programming: it showed an LLM reading and editing one model's weights, and lists grafting between different models as future work. So whether a big translator moves skills between models is still open, and this tests it.

## Order, and which steps need the GPU

1. P1-P3 code and tests on CPU. No download needed.
2. Download Q and N to `HF_HOME=/media/boz/Data/blammoe/hf_cache` (~124 GB; 486 GB free). Hash with O_DIRECT (stuck-bit RAM).
3. CPU: quantise the experts to 4-bit and save them. bf16 solo reference on short windows of each candidate domain.
4. GPU job 1, one card: Q and N at 4-bit, solo bits/char per domain against bf16, memory headroom with both loaded, and the cost of the Mamba fallback.
5. GPU job 2, one card: Q + Q plumbing, then a short Q + N translator smoke run, for speed and memory. Then cost out the full runs (two cards = two units in parallel).
6. Full runs plus controls, then the write-up.

Every GPU job gets asked first, one at a time.
