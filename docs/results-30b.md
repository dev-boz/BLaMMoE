# BLaMMoE — 30B↔30B Cross-Lab Results & Spec Alignment Scorecard

**Models (both frozen in true 4-bit `group=64` quantization):**
- **Qwen3-30B-A3B-Base** (Alibaba): 48 Transformer+MoE layers × 128 routed experts (top-8, softmax), `d=2048`, 151,936 BPE vocab, no shared expert.
- **Nemotron-3-Nano-30B-A3B-Base** (NVIDIA): 52 hybrid blocks (23 Mamba2, 6 full attention at `L5,12,19,26,33,42`, 23 MoE layers × 128 routed experts, top-6, sigmoid) + 1 shared expert **explicitly excluded from every cross-model bus** (CLAUDE.md Rule 8), `d=2688`, 131,072 BPE vocab.

All language-modeling evaluations enforce **strict prefix honesty** (CLAUDE.md Rule 7: donor reads only complete UTF-8 bytes `text[:p]` strictly before the predicted token) and **document/source-clustered 95% bootstrap CIs** against constant-donor, domain-mean-donor, wrong-document-donor, and matched-capacity controls.

---

## 1. Spec-vs-Reality Scorecard

| Original Vision / Spec Item (`blammoe-spec-and-bibliography-v4.md`) | Status | Verified Result & Honest Boundary |
|---|---|---|
| Frozen off-the-shelf cross-lab MoEs (`Q`, `N`) stay untouched | **Achieved** | Both 30B models remain frozen; each works identically alone. |
| Routed-only expert hook point (Rule 8; no shared expert, no text relay) | **Achieved (proven via true expert-resident knockouts on 2 pairs)** | `RecordingMoE` captures routed-only slots; Nemotron & Qwen1.5 gated shared experts explicitly subtracted (float64-tested `< 1e-10`). On both **`Qwen3 L47 4/128 → Nemotron`** (`11.46%` full → `1.56%` `Knockout_Target4` vs `12.50%` `Knockout_Top4Other`; `other124`/`attn`/`pre_l47` at `3.9–4.4%` chance) and **`Qwen1.5 L23 2/60 → OLMoE`** (`8.85%` / `LatentTF_L 8.42%` → `3.91%–4.69%` `Knockout_Target2` vs `8.42%–9.11%` `Knockout_Top2Other`; **`shared_L23_1L = 4.17%` chance**), knowledge resides strictly inside named routed experts with zero dense residual adapters. |
| Strict prefix honesty across mismatched tokenizers (Rule 7) | **Achieved** | Exact UTF-8 byte boundary alignment (`strict_utf8_prefix` / `prefix_ids`); float64 causality tests + live chat prefix tests pass (`416` CPU tests passing, `7` skipped when CUDA or optional local `papers/*.md` absent). |
| Bidirectional latent expert sharing on natural 5-domain text (`sealed_v2`, virgin `sealed_v3`, + 2nd pair) | **Achieved (one-shot confirmed + Test B mixing proof)** | **Virgin one-shot `sealed_v3` (750 brand-new docs, 0 shingle overlap):** `Q → N` `XXS = -0.01960*`, `L_geom = -0.01944*` (`wr` safe), beating 241p `GeomScalar` (`-0.00452` null, `wr +0.01603*`) by **`-0.01509*` (`4.3×`)** and `SelfDonor N→N` (`+0.00481`) by **`-0.02441*`**; `N → Q` `M_geom = -0.00406*`, `XXS = -0.00481*`, `L_geom = -0.00525*`; `AlwaysOn_Bi` joint `-0.01296*`. **Spec Test B (partner-wrong tokens):** `L_geom` pulls Nemotron `+0.310*` (`real − dm = +0.160*`, `real − wr = +0.271*`, `6.90%` vs `1.87%` adopt); reverse `M_geom` `real − dm = +0.0235*`. **Second pair (`Qwen1.5-MoE → OLMoE`):** `XXS = -0.00851*` (`5.1×` over 116p `GeomScalar -0.00167`), passes partner-wrong Test B (`real − dm = +0.0339*`). Output-level `SoloPoE_gate` remains better on ordinary perplexity (consistent with mixing thesis). |
| Internal transfer without text where output heads cannot generalize | **Achieved (5/5 worlds + 2 expert-resident pairs; ~21% of text-relay ceiling)** | 5-world 30B↔30B split composition: `LatentTF_L_RoutedOnly` **`21.30% ± 3.34%`** (`cal_CE = 3.970`) beats val-tuned linear `ResWP4` (`16.82%` val-MSE / `17.92%` val-CE) on **`5/5` worlds** (`t = +6.94..+7.51`); capacity-matched `MatchedMLP` (`20.50%`, zero attention) recovers `96.3%` of `LatentTF_L` (`+0.80 pp, t=+1.95`). Pure rotation `ResProcrustes_L47` hits `9.43%` (`2.45×` chance). Output heads stay near chance (`SoloPoE_gate 5.02%`, `LateFusion 3.08%`, `WrongDonor 3.42%`). Replicated cleanly under true zero-adapter expert-resident injection on BOTH `Qwen3 → Nemotron` and `Qwen1.5 → OLMoE`. |
| Calling foreign MoE experts directly without donor backbone ("expert decoupling") | **Toy: reservoir trap (3s); 30B: inconclusive optimization failure (1s)** | Toy 3-seed decoupling exposed a **frozen random-feature reservoir trap** (`Random_Experts` beat real `Prose_Experts` by `0.014–0.021 bpc*`; `Prose` tied `Code`). 30B 6-layer cascaded `Q36..41` inside `N29..40` (`n_seeds=1`, `rank=8`, 120 steps) degraded solo across ALL three trainable arms including expert-free `Bypass (+0.00918*)`, with `Live (+0.01211*)` tying `Random_MoE (-0.00228)` and `Bypass (+0.00293)` — an optimization failure at the tested budget rather than a definitive impossibility proof. |
| True simultaneous multi-stage co-evolution (`Q ⇄ LaM ⇄ N` at once) | **Built & tested — 3-stage partner-specific; 47L exploratory (`n_seeds=1`)** | **3-stage (`CoupledStageLaM30B`, 69.7k, `n_seeds=1`):** BOTH sides beat wrong-partner controls under 77-contrast Holm (`N -0.01069*`, `p_holm=1.4e-3`; `Q -0.01021*`, `p_holm=0.018`), tying `Uncoupled`. **47-layer 23-stage (`Coupled23FreeformLaM30B`, 20.1k, `n_seeds=1`, exploratory/under-trained):** `Staggered_Q` (`-0.00321*`), `Carryover_B` (`-0.00302*`), `Lockstep` (`-0.00288*`) fail 77-contrast Holm; `gate_bias` stuck near `-3.0` (`best_phase1_step=160/160`), `Lockstep_vs_WrongPartner` null (`-0.00074`), and `Freeform_Conductor`'s `Q^9 N^9` is a step-0 init tie-break artifact (`15/20` untrained seeds already monotone). **47-layer Meta-Arbiter (`ArbiterBiLaM30B`, 72.4k, `n_seeds=1`):** `Arbiter_PerLayer` (`best_val_step=40/160`) learned a nearly constant `67.6/25.8/6.7` split (`N = -0.02008*`, `Q = -0.00013`), showing mutual exclusion starves `N→Q` (`AlwaysOn_Bi` wins `-0.01417*`, `p_holm=5.1e-5`). **3-hop ping-pong (`v5`, single world `w42`):** unlocks live 2-hop private bijection (`17.71%` routed / `18.75%` resid / `SharedLaM` `17.01 ± 3.8%` 3s mean, `19.79%` max), with 3-hop attenuation (`7.81% [4.2%, 12.2%]` resid; `5.99%–6.25%` routed-only; Hop-3 oracle `51.04%`). |
| Multi-token persistent state & verifiable translator RL | **Persist: works; GRPO: inconclusive (`best_step=0`, 1s)** | Persistent-state `L=24` training works from scratch (`-0.00813*` vs const `+0.00008`) and matches single-position FT (`-0.01494*` vs `-0.01459*`). Exact-on-policy GRPO RL (`n_seeds=1`, 64 steps) never beat step-0 on val (`best_step=0`), so `GRPO_Real = 57.3%` was literally step-0 `Init_XXS` (inconclusive / zero training signal at tested budget). |
| Test D — Free-generation robustness | **Partial (live gen + live chat)** | 32-prompt `virgin_test` Chinese free-running rollouts (`pilot_live_gen.py`: fluent, 81.2% divergence vs solo, 78.1% vs mean, Qwen bpc pulled `-0.0506`) + live dual-GPU chat UI verified. |

---

## 2. Natural 5-Domain Bidirectional Routed-MoE Sharing (`sealed_v2`, 750 untouched docs, 4,500 tokens)

| Direction & Family | Arm (Trainable Params) | Pooled Δ bits/tok [95% CI] | Wrong-Donor Δ [95% CI] | `DEF_SHIFT` | Notes |
|---|---|---:|---:|:---:|---|
| `Q → N` (`moe_cum`, 3s) | `XXS` (28.8k, `geom_only`) | **`-0.02082 [-0.02919, -0.01300]`*** | `-0.00054` (safe) | `3/3` | `3/5` domains CI < 0 (`zh -0.0435*`, `maths -0.0228*`, `code -0.0213*`) |
| `Q → N` (`moe_cum`, 3s) | `L_geom` (1.20M, `geom_only`) | **`-0.02102 [-0.03085, -0.01145]`*** | `-0.00189` (safe) | `3/3` | Partner-wrong adoption `+4.40%` |
| `Q → N` (`moe_cum`, 3s) | `Dual50` (`XXS` + `L_geom`, same path) | **`-0.01983 [-0.02865, -0.01097]`*** | `+0.00035` (safe) | — | Beats `XXS (-0.01886*)` & `L_geom (-0.01877*)` on `3/3` seeds (paired CI crosses 0); `DualAdd` hurts (`+0.03127*` vs `XXS`) |
| `Q → N` (`moe_cum`, 3s) | `vgru_vertical` (37k router) | **`-0.0231 [-0.0325, -0.0142]`*** | `+0.012` (less safe) | `3/3` | `12/12` wins; `XXS`/`L_geom` strictly safer under wrong donor (`-0.0117*..-0.0131*`) |
| `Q → N` (`moe_band`, 3s) | `XXS` / `L_geom` (disjoint bands) | **`-0.01664*`** / **`-0.01641*`** | safe | `3/3` | `92.3%–92.4%` attention on `Q36–41`; paired `band − cum = +0.00418*` (~80% of `moe_cum`) |
| `N → Q` (`moe_cum`, 3s) | `indep_conf_fixed` / `vgru_vertical` | **`-0.00938*`** / **`-0.00862*`** | — | — | Real reverse transfer into 24 odd Qwen3 MoE layers |
| `N → Q` (`moe_cum`, 1s) | `M_geom` / `XXS` (`geom_only`) | **`-0.00446*`** / `-0.00326` | safe | `False` / `True` | `5/5` domains negative for `M_geom` |
| `N → Q` (`moe_band`, 3s) | `XXS` / `L_geom` (disjoint bands) | `-0.00157` / `-0.00184` (null) | safe | — | `93.3%` attention on `N28–34` (`38.0%`) + `N35–40` (`55.3%`) |

### 2B. Fresh One-Shot `sealed_v3` Confirmation, `GeomScalarGate`, `SelfDonor` & Spec Test B (`scripts/pilot_sealed_v3_confirm.py`)
Evaluated **ONCE** on **750 completely virgin docs** (`4,500` Nemotron / `4,226` exact byte-aligned Qwen tokens; `11,388` prior sources excluded; 0 source & 0 200-char shingle overlap; paired `(target, donor)` clusters on all wrong-donor CIs; `results/sealed_v3_confirm/sealed_v3_confirm_summary.json`):

| Direction & Arm (Params) | Real vs Solo [95% CI] | Real vs DomainMean | Real vs WrongDonor (Paired) | WrongDonor vs Solo | Notes |
|---|---:|---:|---:|---:|---|
| `Q → N` `XXS` (28.8k, 3s) | **`-0.01960 [-0.02761, -0.01180]`*** | **`-0.02109*`** | **`-0.02114*`** | `+0.00154` (safe) | `4/5` domains CI < 0 (`zh`, `maths`, `code`, `de`) |
| `Q → N` `L_geom` (1.20M, 3s) | **`-0.01944 [-0.02862, -0.01029]`*** | **`-0.02458*`** | **`-0.02142*`** | `+0.00198` (safe) | Zero overfitting vs `sealed_v2` |
| `Q → N` `vgru_vertical` (37k, 3s) | **`-0.01954 [-0.03144, -0.00560]`*** | **`-0.03728*`** | **`-0.03039*`** | `+0.01085*` (unsafe) | Replicates `vgru` wrong-donor vulnerability |
| `Q → N` `GeomScalar` (241p, 3s) | `-0.00452 [-0.01095, +0.00215]` (null) | `-0.01452*` | `-0.02055*` | **`+0.01603*`** (unsafe) | **`XXS − GeomScalar = -0.01509 [-0.02011, -0.01034]`*** (`4.3×`) |
| `N → N` `SelfDonor` (241p, 3s) | `+0.00481 [-0.00083, +0.01076]` (null) | — | — | — | **`XXS − SelfDonor = -0.02441 [-0.03084, -0.01809]`*** |
| `N → Q` `M_geom` / `XXS` / `L_geom` (1s) | **`-0.00406*`** / **`-0.00481*`** / **`-0.00525*`** | `-0.00327` (`M_geom`) | `-0.00297` (`M_geom`) | `—` (implied `-0.00109`) | `GeomScalar_QN` (251p, 3s) = `-0.00069` (null) |
| Joint `AlwaysOn_Bi` (`L_geom` + `M_geom`) | **`-0.01296 [-0.01843, -0.00745]`*** | — | — | — | `4/5` domains CI < 0 |

- **Bidirectional Spec Test B — Partner-WRONG Divergence-Transport (`sealed_v3`):**
  - **`Q → N` (`1,015` positions where Qwen disagrees with Nemotron AND Qwen is WRONG):** `L_geom` raises Nemotron's `log2 P(y_Q_wrong)` by **`+0.31030 [+0.26355, +0.35861]`** bits (`6.90%` top-1 adoption vs `1.87%` wrong-donor; `real − dm = +0.15981 [+0.11976, +0.20198]*`, `real − wr = +0.27133 [+0.22759, +0.32192]*`), and `XXS` raises it **`+0.26565*`** (`6.01%` vs `2.17%`; `real − dm = +0.11616*`, `real − wr = +0.22485*`), while 241-param `GeomScalar` fails `real − dm` (`+0.01960 [-0.00801, +0.04814]`, null).
  - **`N → Q` (`949` positions where Nemotron disagrees with Qwen AND Nemotron is WRONG):** `M_geom` raises Qwen's `log2 P(y_N_wrong)` by **`+0.11570 [+0.09098, +0.14266]`** bits (`real − dm = +0.02346 [+0.00472, +0.04400]*`; `+0.02806*` across all `1,132` disagreements), while `GeomScalar_QN` is null (`real − dm = +0.02615 [-0.00343, +0.05878]`, `real − wr = -0.00142`).

---

## 3. 5-World 30B↔30B Split Compositional Super-Additivity (`UNSEEN_B`, 120 unseen bridges, 1,920 queries, chance `3.85%`)

| Arm | Mean Acc ± SD | Calibrated CE (bits) | Notes |
|---|---:|---:|---|
| `SoloPoE_gate` / `LateFusion_OracleBridge` | `5.02%` (`3.3–8.0%`) / `3.08%` | ~4.70 | Output heads cannot generalize on 108 i.i.d. random rows (`w101` PoE = `7.99%`) |
| `WrongDonor` / `PreLoRA_L39` / `TaskOnly_E2E` | `3.42%` / `4.58%` / `2.90%` | ~4.70 | Zero leakage verified |
| `WP4_AdapterDeltaOnly` (linear, 5 worlds) | `8.28% ± 1.45%` | — | Dense adapter delta alone (`w42` `WP4_Linear_AttnOnly` = `17.19%` vs `RoutedMoE` `22.92%`) |
| `WP4_RoutedExpertsOnly` (linear, 5 worlds) | **`17.86% ± 3.65%`** | `4.128` | **94.4%** of `WP4_Combined` (`19.01% ± 4.18%`); `+9.58 pp (t=+7.00, 5/5)` vs adapter delta (*caveat:* frozen `L42..47` experts read an adapter-modified residual stream; fixed ridge `λ`) |
| `LatentTF_M_RoutedOnly` (1.76M, 4L) | **`21.11% ± 3.74%`** | `3.980` | `+17.59 pp (t=+9.57, 4/4)` vs capacity-matched task-only E2E |
| `LatentTF_L_RoutedOnly` (5.58M, 6L) | **`21.30% ± 3.34%`** | **`3.970`** | Beats val-tuned linear `ResWP4` on **`5/5` worlds** (`+4.48 pp, t=+7.51` vs val-MSE `16.82%`; `+3.39 pp, t=+6.94` vs val-CE `17.92%`; `21.11%` using `w42`'s 4L `23.44%`; ~21% of text-relay ceiling) |
| `MatchedMLP_RoutedOnly` (5.62M, no attn) | **`20.50%`** | `3.999` | Recovers **`96.3%`** of `LatentTF_L` (`+0.80 pp, t=+1.95, 3/5`); beats val-MSE `ResWP4` on `5/5` (`+3.68 pp, t=+5.14`) |
| `ResProcrustes_L47` (pure rotation + 1 scalar) | **`9.43%`** | `4.550` | `2.45×` chance with zero unconstrained linear degrees of freedom (`results/expert_resident_30b/residual_wp4_lambda_summary.json`) |

### 3B. True Expert-Resident Split Composition (`Qwen3 L47 4/128 Routed Experts → Nemotron L43..51`, `w=42`, ZERO Dense Adapters)
To close the residual-stream adapter caveat permanently (`scripts/pilot_expert_resident_30b.py`, `scripts/pilot_wp4_residual_lambda_5w.py`), private codenames `G_Q` are placed **strictly inside 4/128 routed experts** (`e ∈ {0, 1, 2, 3}`) at Qwen3's final layer `L47` (zero dense residual adapters anywhere, zero downstream layers, fixed scalar router bias `2.6334` for `50.0%` target router share, `max_abs_other124_invariance = 0.0`):

| Arm / Causal Ablation (`UNSEEN_B`, chance `3.85%`) | Donor Probe | Receiver Acc [95% CI] | Calibrated CE (bits) | Notes |
|---|---:|---:|---:|---|
| **`ResWP4 full_L47_1L`** (all 128 routed experts, blind) | `95.83%` | **`11.46% [8.07%, 15.10%]`** | **`4.368`** | `3.0×` chance (`λ* = 3000`; val-CE `λ* = 100`: `13.54%`) |
| ↳ **`Knockout_Target4`** (zero ONLY `e ∈ {0, 1, 2, 3}`) | `0.00%` | **`1.56% [0.00%, 4.17%]`** | `5.034` | **Total collapse!** Proves knowledge is causally inside `e ∈ {0..3}` |
| ↳ **`Knockout_Top4Other`** (zero top-4 untouched experts) | `94.79%` | **`12.50% [8.85%, 16.67%]`** | `4.402` | **100% intact!** |
| ↳ **`WrongDonor`** | — | `4.43% [1.82%, 7.82%]` | `4.989` | Exact chance |
| `ResWP4 target4_L47_1L` / `ResProcrustes full_L47_1L` | `96.88%` / — | **`11.98%`** / **`7.55%`** | `4.354` / `4.563` | Rotation-only Procrustes reaches `2.0×` chance |
| Negative channels (`other124` / `attn_5L` / `pre_l47_4L`) | `0.0% / 0.0% / 1.0%` | `4.17% / 4.43% / 3.91%` | `4.748 / 4.748 / 4.747` | Exact chance across every non-target channel |
| **`LatentTF_L` (3s on 5L `full_5L`, blind to 4/640)** | — | **`10.76%`** | `4.477` | `Knockout_Target4 = 2.08%` vs `Knockout_Top4Other = 7.47%` (`wr = 5.38%`) |
| `MatchedMLP` (3s, 5.62M, no attn, on `full_5L`) | — | **`8.59%`** | `4.508` | `Knockout_Target4 = 3.30%` vs `Knockout_Top4Other = 6.68%` (`wr = 3.39%`) |

### 3C. Second Independent Cross-Lab MoE Pair (`Qwen1.5-MoE-A2.7B ↔ OLMoE-1B-7B`, `scripts/pilot_second_pair.py`)
Native bf16 replication across a completely different lab/architecture/tokenizer pair (**Alibaba `Qwen1.5-MoE-A2.7B`** 24L × 60 routed top-4 + gated `shared_expert` explicitly subtracted for Rule 8, 151k Qwen2 BPE ↔ **AllenAI `OLMoE-1B-7B-0924`** 16L × 64 routed top-8, 50k GPT-NeoX; `results/second_pair_olmoe_qwen15/second_pair_summary.json`):

- **Natural 5-domain routed-MoE mixing (`500` sealed docs, `3,000` Rule-7 tokens, 3 seeds):**
  - **`Qwen1.5-MoE → OLMoE`:** `XXS` (27.8k) hits **`-0.00851 [-0.01352, -0.00334]`*** b/t (`5/5` domains negative, `vs_dm = -0.00880*`, paired-cluster `vs_wr = -0.00807*`, `wr = -0.00044` safe), beating 116-param `GeomScalar` (`-0.00167` null, `wr = +0.00782*` unsafe) by **`-0.00684 [-0.01159, -0.00203]`*** (`5.1×`). Passes Spec Test B: on `all_disagree` (`1,017` tokens), `XXS` hits `real − dm = +0.03391*` and `real − wr = +0.02385*` (`GeomScalar` null `+0.00957` / `-0.00484`); on `partner_wrong` (`885` Qwen1.5-wrong tokens), `XXS` hits `real − dm = +0.03388 [+0.01683, +0.05072]*` (`real − wr = +0.02076 [-0.00036, +0.04223]`; `GeomScalar` null `+0.00558` / `-0.01136`).
  - **`OLMoE → Qwen1.5-MoE` (smaller 1.3B-active English-centric donor → 2.7B-active multilingual receiver):** Honest asymmetric null (`XXS = +0.00015 [-0.00285, +0.00314]`, `wr = +0.00131` safe; beats `GeomScalar +0.00482` by `-0.00467*` by keeping its gate closed when OLMoE is wrong on `94.4%` of disagreements).
- **Expert-resident split composition + `SharedExpertOnly` Rule-8 control (`Qwen1.5 L23 2/60 routed experts → OLMoE L13..15`, `w=777`, chance `3.85%`):**
  - Qwen1.5 `L23` `2/60` target experts (`e ∈ {0, 1}`, fixed scalar bias `6.136`, `50.0%` share, `max_abs_other58_invariance = 0.0`): donor `UNSEEN_B` probes = **`98.96%`** (`full`/`target`/`ko_other`) vs **`0.00%`** (`other58`, `ko_target`, `pre_l23`, and **`shared_L23_1L = 0.00%`**!; flattened `attn_5L = 2.08%`).
  - Cross-model transfer (using `65%` strictly internal additive interaction dropout on OLMoE's natural prompts to prevent pairwise `h_int(c, a)` shortcutting): **`ResWP4 full_L23_1L = 8.85% [5.99%, 11.98%]`** (`cal_CE = 4.512`, `2.3×` chance) → **`4.69%`** under `Knockout_Target2` vs **`9.11%`** under `Knockout_Top2Other` (`WrongDonor = 3.39%`; **`shared_L23_1L = 4.17%`**, `other58 = 4.17%`, `attn_5L = 3.91%`, `pre_l23 = 4.17%`, all `cal_CE = 4.803–4.805`). **`LatentTF_L` (3s on `full_5L`):** **`8.42%`** (`[7.55%, 7.81%, 9.90%]`, beating 5L `ResWP4` `5.99%` and `MatchedMLP` `5.99%` on `3/3` seeds) → **`3.91%`** under `Knockout_Target2` vs **`8.42%`** under `Knockout_Top2Other` (`WrongDonor = 4.08%`).

---

## 4. End-to-End Cross-Model Expert Decoupling (Attack 2: ZERO Donor Backbone at Inference)

### Stage 1 — Toy MoE Size Ladder (`scripts/toy_decouple.py`, 3 seeds each, `results/toy_decouple/toy_decouple_dmid32_summary.json`)
Calling Donor B's frozen SwiGLU experts directly inside Receiver A via a nonlinear `DecoupledExpertLaM` (virtual foreign residual stream `z_l` + learned residual meta-router; zero Donor B backbone):

| Suite / Protocol | `Live_Prose` vs `Solo` | `Prose` vs `CodeExp` | `Prose` vs `RandExp` | `Prose` vs `Permuted` | `Prose` vs `Bypass` |
|---|---:|---:|---:|---:|---:|
| `same_tok_char_pair / mixed_e2e` | `-0.06348*` | `+0.00043` (tie) | **`+0.02126` (worse\*)** | `-0.07761*` | `-0.00709*` |
| `same_tok_char_pair / zeroshot_align` | `+0.36769 (worse*)` | `-0.00405` (tie) | **`+0.01276` (worse\*)** | `-0.43441*` | `-0.01314*` |
| `cross_tok_char_to_bpe / mixed_e2e` | `-0.06005*` | `-0.00023` (tie) | **`+0.01353` (worse\*)** | `-0.07817*` | `-0.00604*` |

**Key methodological finding:** Without a `Random_Experts` + same-domain `Code_Experts` control, end-to-end backprop through frozen foreign experts creates a compelling **false positive** (beating `Solo`, `Permuted`, and the routerless `Bypass` MLP control — note Toy `Bypass` uses `learned_router=False` so it has fewer trainable params than `Live`/`Random`, whereas 30B `Bypass` below has exact 987,569-param parity; `zeroshot_align` uses donor-backbone teacher targets during code-only alignment training on `same_tok_char_pair` and is backbone-free at inference). In reality, random-init isotropic SwiGLU banks outperform trained prose experts by `0.014–0.021 bpc*` by acting as a frozen random-feature reservoir (Extreme Learning Machine).

### Stage 2 — 30B 6-Layer Cascaded Virtual-Stream Decoupling (`scripts/pilot_decouple_30b.py`, `Q36..41` inside `N29..40`, ZERO Qwen Backbone)
- Extracted ONLY Qwen3-30B's 6 consecutive peak-band 4-bit MoE blocks (`Q36..41`) + 6 matched-std 4-bit `Random_MoE` blocks (`17.77 GB`), **deleted Qwen's 48-layer backbone**, and loaded frozen Nemotron-30B (`38.79 GB` total).
- Step-0 WP4 coordinate alignment (`N29..40 → Q36..41`): **`56.0%–60.3%` top-8 routing overlap** (`~10×` chance; `32.6%–42.6%` exact top-1 out of 128), `u R² = 0.175–0.245`, `y_cos = 0.162–0.265`.
- **Clean null on both `rank=32` (3,543,761 params, 450 steps, val trajectory `+0.013 → +0.053` nats) AND lean `rank=8` (`results/decouple_30b_lean/decouple_30b_summary.json`, exact 987,569-param parity, 120 steps, full untouched 5-domain `sealed_v2`, 4,500 tokens, 750 docs):**

| Contrast (`sealed_v2`, Δ bits/tok) | Pooled [95% Doc-Cluster CI] | `zh` | `maths` | `code` | `de` | `en` |
|---|---:|---:|---:|---:|---:|---:|
| `Live_vs_Solo` | **`+0.01211 [+0.00385, +0.02025]` (worse\*)** | `+0.01874` | `+0.02367` | `+0.00534` | `+0.01298` | `-0.00020` |
| `Live_vs_Permuted` | `-0.00481 [-0.01248, +0.00316]` (null) | `+0.00374` | `+0.00285` | `-0.00461` | `-0.01059` | `-0.01544` |
| `Live_vs_RandomMoE` | `-0.00228 [-0.00737, +0.00295]` (null) | `-0.00979` | `+0.00658` | `-0.00312` | `-0.00786` | `+0.00279` |
| `Live_vs_Bypass` | `+0.00293 [-0.00440, +0.01039]` (null) | `+0.01467` | `+0.01383` | `-0.00208` | `-0.00170` | `-0.01009` |
| `RandomMoE_vs_Solo` | `+0.01439 [+0.00577, +0.02326]` (worse\*) | `+0.02852` | `+0.01709` | `+0.00847` | `+0.02084` | `-0.00298` |
| `Bypass_vs_Solo` | `+0.00918 [+0.00178, +0.01676]` (worse\*) | `+0.00406` | `+0.00984` | `+0.00742` | `+0.01468` | `+0.00990` |

- **Takeaway (Honest Caveat):** On Toy (3 seeds), the **frozen random-feature reservoir trap** is cleanly established. On 30B (`n_seeds=1`, `rank=8`, 120 steps), because even the expert-free `Bypass` degraded solo (`+0.00918*`) and gates remained small (`gate_bias ≈ -2.24`), the 30B result is classified as an **inconclusive optimization failure at this budget** rather than a definitive impossibility proof.

---

## 5. True Simultaneous Multi-Stage Co-Evolution (`Q ⇄ LaM ⇄ N`, Attack 1)

### Stage 1 — 30B 3-Hop Simultaneous Ping-Pong (`scripts/pilot_pingpong_30b.py`, `Q → LaM → N → LaM → Q`)
Private non-factorized random bijection `T_N: {0..143} → {0..143}` held strictly by Nemotron Hop 2 separates true simultaneous `Q → LaM → N → LaM → Q` from every solo, output-ensemble, 1-hop, and `Q1 → Q3` direct-shortcut baseline (`UNSEEN_B`, 24 unseen bridges, 384 queries, chance `3.85%`, uniform CE `4.700` bits).

- **Split-composition scope boundary (explicit, same protocol as 5-world `pilot_split_compose_30b.py`):** Each frozen specialist holds its own complete, strictly isolated private table (Hop 1 Qwen `L16..24`: all 576 codenames → `b1`, zero `T_N`/`G_Q`; Hop 2 Nemotron `L34..38`: all 144 natural `b1 → T_N(b1)`, zero codenames/`G_Q`; Hop 3 Qwen `L40..47`: all 576 natural `(b2, op) → G_Q`, zero codenames/`T_N`; historical `v4–v6` specialist loops checked table-recall convergence on `b_test` while memorizing all table rows, cleaned up post-audit to check `all` rows). **`UNSEEN_B` (`b_test`, 24 bridges) is strictly held out from the cross-model translators** (`Exchange 1`, `Exchange 2`, `SharedBidirectionalLaM30B`), which train ONLY on `b_train` (`108` bridges), tune on `b_val` (`12` bridges), and NEVER see `b_test` or `G_Q`.
- **Discovery — The Compositional Interaction-Shortcut Bottleneck (`v4` vs `v5`):**
  - In `v4` (`results/pingpong_30b_s42_v4/pingpong_30b_summary.json`), a zero-shot Nemotron `L33` `(c1, a1)` linear probe evaluated on Exchange-1 predictions from Qwen Hop 1 (`L29..39`) already recovered **`34.38%` routed-only / `46.88%` resid** (`66.7%` color, `51.0%` animal), yet `Live Hop 2 top-2` was **`0.00%`** (vs `100.0%` Oracle swap) because Nemotron's Hop 2 adapter cheated on pairwise `(c1, a1)` token-interaction features (`h_int`) unavailable on unseen `(c1, a1)` bridges!
  - Adding strictly model-internal compositional interaction dropout (defaults in script matching **`v5`**: `--hop2-add-prob 0.70 --hop3-add-prob 0.70`, no Nemotron `L40` aux loss) plus a Qwen-only `L39` auxiliary logit-lens loss in **`v5`** (`results/pingpong_30b_s42_v5/pingpong_30b_summary.json`, reading 12 unmodified post-LoRA Qwen routed layers `L28..39`, Qwen Hop-1 routed probe **`83.33%`**, resid **`92.71%`**) immediately unlocked live cross-model execution of Nemotron's private random bijection `T_N`:
    - **Live 2-Hop Private Bijection (`Qwen codename → LaM → Nemotron T_N` top-2 over full 131k vocab, chance `1/144 = 0.69%`, single world `w42`):** **`17.71%`** (`Linear_PostLoRA_RoutedOnly`), **`18.75%`** (`Resid_Ref`), and `SharedBidirectionalLaM30B` **`17.01% ± 3.8%`** 3-seed mean (`[12.50%, 18.75%, 19.79%]` max) — **`~25–28×` chance**!
- **Full 3-Hop Simultaneous Chaining (`Q → LaM → N → LaM → Q`, `v5`, 24-bridge cluster-bootstrap 95% CIs; Hop-3 oracle `51.04%`):**
  - **All 11 baseline/negative controls have point estimates near chance (`3.12%–4.95%`) with 95% CIs including `3.85%`:** `Solo_Q 3.38%`, `Solo_N 4.17%`, `SoloPoE_50 3.65%`, `SoloPoE_gate_3s 4.43%`, `LateFusion_MLP_3s 3.91%`, `Uncoupled_1Hop_QN 3.38%`, `Direct_Shortcut_Q1_to_Q3 3.91%`, `Uncoupled_1Hop_NQ_SoloN 4.95%`, `PreLoRA_L15 4.17%`, `WrongDonor_Hop1 3.91%`, `WrongDonor_Hop2 3.12%` (plus `SharedLaM_WrongDonor_3s 3.91%`).
  - **3-Hop simultaneous arms (honest two-bridge attenuation limit):** `PingPong_Linear_Resid_Ref` reaches **`7.81% [4.2%, 12.2%]`** (`2.0×` chance, 95% CI strictly above `3.85%`; `cal_CE = 4.714`), while routed-only `PingPong_Linear_PostLoRA_RoutedOnly` (`5.99% [3.4%, 9.1%]`, `cal_CE = 4.694`) and `PingPong_Linear_Chained_RoutedOnly` (`6.25% [3.4%, 9.6%]`, `cal_CE = 4.733`) show modest positive point estimates whose 95% CIs still cross `3.85%` chance (`SharedLaM_RoutedOnly_3s` `3.38%` on `UNSEEN_B`, `10.65%` on `seen_b`; **`v6`** via `--hop2-mid-aux --hop2-add-prob 0.60 --hop3-add-prob 0.50 --hop3-steps 1000` added Nemotron `L40` aux loss, lifting `Hop3_Oracle` back to `78.91%` and `nemo_hop2_resid` to `70.83%`, but dropped `Live Hop 2` to `5.21%–10.42%` and full 3-hop stayed at `5.21%–6.25%`).
  - **Takeaway (Multi-Hop Attenuation Law):** Because each zero-shot cross-model latent bridge on 108 training bridges retains `~20%` of the text-relay ceiling (`21.3%` in 1-hop 5-world split composition; `17.7%–19.8%` after Hop 2 `T_N`), chaining two independent random-table hops compounds attenuation (`~20% × ~20%`) down to `~6%–8%`, defining the exact empirical ceiling of frozen-backbone zero-shot multi-hop translation at 108 bridges.

### Stage 2 — 30B Natural-Text Closed-Loop 3-Stage `CoupledStageLaM30B` (`scripts/pilot_coupled_lam_30b.py`, `results/coupled_lam_30b/coupled_lam_30b_summary.json`)
ONE shared 2-layer Latent Attention Core (**69,702 trainable params**, `d_proj=0` `geom_only`) mediating BOTH frozen 30B models simultaneously across 3 synchronized stages (`Q17 ⇄ N20`, `Q35 ⇄ N36`, `Q41 ⇄ N43`) in ONE pass on full untouched 5-domain `sealed_v2` (750 docs; 4,500 Nemotron tokens, 4,203 exact byte-aligned Qwen tokens; identical init & param count for `Coupled` vs `Uncoupled`):

| Contrast (`sealed_v2`, Δ bits/tok) | Pooled [95% Doc-Cluster CI] | `zh` | `maths` | `code` | `de` | `en` |
|---|---:|---:|---:|---:|---:|---:|
| `N_Coupled_vs_Solo` | `-0.00548 [-0.01081, +0.00003]` | `-0.01135` | `-0.00669` | `-0.00477` | `-0.00926` | `+0.00465` |
| `N_Uncoupled_vs_Solo` | **`-0.00606 [-0.01142, -0.00062]`*** | `-0.01245*` | `-0.00922` | `-0.00415` | `-0.00829` | `+0.00382` |
| `N_Coupled_vs_Uncoupled` | `+0.00057 [-0.00130, +0.00245]` (tie) | `+0.00110` | `+0.00253` | `-0.00061` | `-0.00097` | `+0.00082` |
| `N_Coupled_vs_WrongPartner` | **`-0.01069 [-0.01552, -0.00562]`*** | **`-0.01585*`** | **`-0.01496*`** | `-0.00659` | `-0.01126` | `-0.00477` |
| `Q_Coupled_vs_Solo` | `+0.00229 [-0.00472, +0.00870]` (null) | `+0.00499` | `+0.00349` | `+0.00860` | `-0.00694` | `+0.00185` |
| `Q_Coupled_vs_Uncoupled` | `+0.00148 [-0.00106, +0.00402]` (tie) | `+0.00020` | `+0.00523 (worse*)` | `+0.00299` | `+0.00341` | `-0.00453` |
| `Q_Coupled_vs_WrongPartner` | **`-0.01021 [-0.01594, -0.00483]`*** | `-0.00351` | `-0.00357` | `-0.00642` | **`-0.02243*`** | **`-0.01416*`** |

- **Takeaway:** Both models actively exchange real partner-specific signal simultaneously in one forward pass (`Q → N` gates `0.118, 0.068, 0.076`; `N → Q` gates `0.018, 0.144, 0.102`; BOTH sides have statistically significant pooled contrasts vs wrong-partner controls at `~ -0.010*` b/t, with `5/5` domain point estimates negative and `2/5` domain CIs strictly < 0 each — `zh`/`maths` for `N`, `de`/`en` for `Q`!). On ordinary 1-token LM perplexity, `Coupled` cleanly ties `Uncoupled` without destabilizing either 30B backbone (caveat: validation checkpoint selection over 300 steps picked step 75 (`val_every=75`), where gates stay flat under wrong-partner perturbation so wrong-partner hurts `+0.005–0.013` b/t vs solo).
- **Live 1-Pass Coupled Chat Visualizer Verified on GPU 0 (`--allow-same-gpu`):** `scripts/nemoqwen_chat.py --direction coupled --coupled-ckpt results/coupled_lam_30b/coupled_lam_30b_ckpt.pt` loaded both 30B models + `CoupledStageLaM30B` on one 65 GB CMP 170HX and streamed fluent live tokens at `0.78 tok/s` with all 6 coupled bidirectional stage gates active (`bridge_nq: 0.1165, 0.0689, 0.0758`; `bridge_qn: 0.0185, 0.1454, 0.1009`).

### Stage 3 — 47-Layer Meta-Arbiter Direction Switchboard (`ArbiterBiLaM30B`, `scripts/pilot_arbiter_lam_30b.py`, `results/arbiter_lam_30b/arbiter_lam_30b_summary.json`)
A learned 2-layer Transformer Meta-Arbiter (**72,362 trainable params**, ZERO domain/language labels) wrapping frozen 47-layer `L_geom` (`Q → N`, 23L) + `M_geom` (`N → Q`, 24L) bridges and outputting a strictly mutually exclusive simplex `(p_qn, p_nq, p_off) = softmax(...)` at every depth layer (`PerLayer`, `best_val_step=40`) or once per token (`PerToken`, `best_val_step=80`), evaluated across 7 arms on full untouched 5-domain `sealed_v2` (`750` docs, `4,500` N / `4,203` Q tokens):

| Contrast (`sealed_v2`, Δ bits/tok) | Pooled [95% Doc-Cluster CI] | `zh` | `maths` | `code` | `de` | `en` |
|---|---:|---:|---:|---:|---:|---:|
| `Joint_AlwaysOnBi_vs_Solo` (`1.0 / 1.0`) | **`-0.01417 [-0.01967, -0.00844]`*** | `-0.02906` | `-0.01623` | `-0.01526` | `-0.01536` | `+0.00284` |
| `Joint_PerLayer_vs_Solo` (`p_qn+p_nq+p_off=1`) | **`-0.01085 [-0.01491, -0.00681]`*** | `-0.02085` | `-0.01149` | `-0.01139` | `-0.01041` | `-0.00155` |
| `Joint_PerToken_vs_Solo` | **`-0.01001 [-0.01374, -0.00617]`*** | `-0.01827` | `-0.01053` | `-0.01010` | `-0.01129` | `-0.00109` |
| `Joint_PerLayer_vs_AlwaysOnBi` | **`+0.00332 [+0.00056, +0.00594]` (worse\*)** | `+0.00820` | `+0.00474` | `+0.00386` | `+0.00495` | `-0.00439` |
| `Joint_PerLayer_vs_Uniform50` | `+0.00178 [-0.00040, +0.00407]` (tie) | `-0.00491` | `+0.00056` | `+0.00193` | `+0.00706` | `+0.00338` |
| `Joint_PerLayer_vs_Flipped` (`p_qn ↔ p_nq`) | `-0.00270 [-0.00587, +0.00044]` | `-0.01192` | `-0.00085` | `-0.00538` | `+0.00057` | `+0.00269` |
| `Joint_PerLayer_vs_PerToken` | `-0.00084 [-0.00276, +0.00104]` (tie) | `-0.00259` | `-0.00097` | `-0.00130` | `+0.00088` | `-0.00046` |
| `Joint_PerLayer_vs_WrongPartner` | **`-0.01050 [-0.01432, -0.00698]`*** | `-0.02603` | `-0.01159` | `-0.00998` | `-0.00720` | `+0.00015` |
| `Joint_WrongPartner_vs_Solo` | `-0.00035 [-0.00273, +0.00195]` (safe) | `+0.00518` | `+0.00010` | `-0.00141` | `-0.00321` | `-0.00170` |
| `N_PerLayer_vs_Solo` / `N_AlwaysOnBi_vs_Solo` | **`-0.02008*`** / **`-0.01878*`** | `-0.03582` | `-0.02177` | `-0.02047` | `-0.01874` | `-0.00360` |
| `N_PerLayer_vs_Flipped` | **`-0.00898 [-0.01423, -0.00404]`*** | `-0.02252` | `-0.00939` | `-0.01083` | `-0.00646` | `+0.00429` |
| `Q_PerLayer_vs_Solo` / `Q_AlwaysOnBi_vs_Solo` | `-0.00013` (null) / **`-0.00612*`** | `+0.00234` | `-0.00102` | `-0.00030` | `-0.00113` | `-0.00022` |

- **Takeaway (Mutual Exclusion vs Simultaneous Flow):** With zero domain labels, `Arbiter_PerLayer` learned a nearly depth-uniform split (`Q→N 67.4%–67.7% / N→Q 25.7%–25.9% / OFF 6.6%–6.7%`, modest organic spread `maths 0.701 / code 0.696` vs `zh 0.659 / en 0.660`), slightly improved Nemotron (`-0.02008*` vs `-0.01878*`, turning `en` from `+0.00879` to `-0.00360`), and achieved airtight wrong-partner safety (`-0.00035`; *statistical note:* `WrongPartner` in both `pilot_arbiter_lam_30b.py` and `pilot_coupled23_lam_30b.py` uses within-batch half-roll permutations across 8-doc batches clustered by target source ID rather than paired `(target, donor)` source clusters). However, enforcing a zero-sum simplex (`p_qn + p_nq + p_off = 1`) starved the smaller `N → Q` channel (`Q = -0.00013` vs `AlwaysOn_Bi Q = -0.00612*`), proving that `Q → N` and `N → Q` are **complementary rather than mutually exclusive** (`AlwaysOn_Bi` beats `Arbiter_PerLayer` by `-0.00332*` joint). The learned speaker head hit `61.4%` accuracy (`2.43750` b/t vs raw-entropy `2.43477` b/t).

### Stage 4 — Full 23-Stage (47-Layer) Coupled + Hybrids A/B/C/D + Freeform Conductor LaM (`Coupled23FreeformLaM30B`, `scripts/pilot_coupled23_lam_30b.py`, `results/coupled23_lam_30b/coupled23_lam_30b_summary.json`)
ONE unified pure-geometric LaM (**20,071 trainable params**, ZERO domain labels) mediating ALL 23 Nemotron MoE layers and ALL 24 odd Qwen MoE layers (**47 active injection layers**) via precomputed 9-band disjoint ridges (`ridges_moe_band.pt`), trained for 160 Phase-1 steps across mixed schedules (`lockstep`, `staggered_q`, `staggered_n`, `random`, plus 50% `t-1` carryover and 15% wrong-partner dropout) + 40 Phase-2 REINFORCE Conductor steps (`K=4`), evaluated across 10 arms on untouched 5-domain `sealed_v2`:

| Arm (`sealed_v2`, Δ bits/tok vs `Solo`) | Joint [95% Doc-Cluster CI] | Nemotron `N` [95% CI] | Qwen `Q` [95% CI] | Notes |
|---|---:|---:|---:|---|
| `Coupled23_Staggered_Q` (Hybrid A, Q leads) | **`-0.00321 [-0.00544, -0.00091]`*** | **`-0.00427 [-0.00734, -0.00113]`*** | `-0.00171 [-0.00466, +0.00120]` | Best 1-pass arm (`5/5` joint domains negative); gives `N` live `Q36–41` |
| `Coupled23_Carryover_B` (Hybrid B, `t-1` carry) | **`-0.00302 [-0.00542, -0.00038]`*** | **`-0.00401 [-0.00698, -0.00107]`*** | `-0.00202 [-0.00546, +0.00154]` | Recovers 94% of `Staggered_Q` `N` gain inside pure lockstep |
| `Coupled23_Lockstep` (pure 47L lockstep) | **`-0.00288 [-0.00544, -0.00013]`*** | `-0.00233 [-0.00542, +0.00093]` | `-0.00348 [-0.00742, +0.00046]` | `5/5` joint domains negative; gates `0.0055 / 0.0063` |
| `Coupled23_Staggered_N` (Hybrid A, N leads) | `-0.00189 [-0.00417, +0.00058]` | `-0.00062 [-0.00299, +0.00181]` | `-0.00322 [-0.00697, +0.00066]` | Mirror of `Staggered_Q` (`maths Q -0.01002`) |
| `Coupled23_Loopback_C` / `Adaptive_D` (1.5-pass) | `-0.00228` / `-0.00227` (null) | `-0.00224` / `-0.00258` | `-0.00247` / `-0.00211` | `Adaptive_D` triggered `71.3%`; no gain over 1-pass |
| `Coupled23_Freeform_Conductor` (REINFORCE) | `-0.00151 [-0.00394, +0.00114]` | **`-0.00390 [-0.00672, -0.00101]`*** | `+0.00115 [-0.00237, +0.00489]` | Outputs `QQQQQQQQQNNNNNNNNN` (*caveat:* step-0 init artifact — 15/20 untrained seeds already monotone; got `prev_bands` while `RandomSchedule` did not) |
| `Coupled23_RandomSchedule` | `-0.00116 [-0.00365, +0.00152]` | `+0.00086 [-0.00229, +0.00412]` | `-0.00329 [-0.00693, +0.00037]` | Ties `Freeform` on joint (`-0.00035`), trails on `N` (no `prev_bands`) |
| `Coupled23_WrongPartner` (`Lockstep` perm) | `-0.00214 [-0.00477, +0.00042]` | — | — | `Joint_Lockstep_vs_WrongPartner = -0.00074 [-0.00315, +0.00183]` (null) |

- **Takeaway & Honest Caveat (`n_seeds=1`, exploratory):** Moving from 3 stages to all 47 MoE layers showed modest unadjusted gains for `Staggered_Q` (`-0.00321*`) and `Carryover_B` (`-0.00302*`), though none survive 77-contrast Holm correction (`p_bh = 0.015–0.039`). **Critical post-gauntlet caveats (`docs/audit-2026-12-04.md`):** (1) Phase 1 was under-trained (`best_phase1_step = 160/160`, all `47/47` `gate_bias` stuck near `-3.0` with `mean_gate = 0.0055 / 0.0063`, leaving `Joint_Lockstep_vs_WrongPartner` null at `-0.00074 [-0.00315, +0.00183]`); (2) `Freeform_Conductor`'s `QQQQQQQQQNNNNNNNNN` trace is an untrained-init greedy tie-break artifact (`15/20` fresh random seeds already output monotone `Q^9 N^9` / `N^9 Q^9`, and `Freeform` received `prev_bands` while `RandomSchedule` did not); (3) 2-pass `AlwaysOn_Bi` (`-0.01417*`) remains `4.4×` stronger on ordinary LM perplexity.
- **Live 7-Mode Dual-GPU Chat Visualizer Verified (`GPU 0 + GPU 1`):** Loading ALL 7 modes (`nq`, `qn`, `bi`, `arbiter`, `coupled`, `coupled23`, `freeform`) together in ONE live session (`66.0s` startup on two 65 GB CMP 170HX GPUs) passed HTTP/SSE smoke tests cleanly: `arbiter` (`0.37 tok/s`, live `p = 0.76/0.20/0.04`), `coupled23` (`0.86 tok/s`, 47 active layers, `QNQN...`), and `freeform` (`0.89 tok/s`, 47 active layers, `QQQQQQQQQNNNNNNNNN`), with clean GPU release to `14 MiB`.

---

## 6. Multi-Token Persistent-State Training & Verifiable GRPO RL
- **Persistent-state `L=24` (`scripts/pilot_multitoken_persist.py`, 3 seeds, 3,600 tokens):** `SinglePos_XXS = -0.01459*`, `Persist_XXS_FT = -0.01494*` (tied `-0.00035`, beats wrong donor `-0.01764*`), `Persist_XXS_Scratch = -0.00813*` (beats matched scratch constant control `+0.00008` by `-0.00822*`).
- **Exact-on-policy GRPO RL (`scripts/pilot_translator_rl.py`, Chinese 2-step math, `n_seeds=1`, `temp=0.80, top_p=1.0`, `n_seal=96`):** Inconclusive (zero training signal at 64-step budget: `best_step = 0`, so `GRPO_Real = 57.3%` was literally step-0 `Init_XXS`, vs `Solo = 57.3%`, `GRPO_Const = 56.2%`, `GRPO_Real_wr = 58.3%`; Qwen solo `78.1%`).

---

## 7. Key Reproduction Commands

```bash
# Full CPU test suite (no GPU)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:scripts .venv/bin/python -m pytest -q

# Post-gauntlet CPU checks (Holm/BH multiple testing, step-0 conductor check, 5-world provenance)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:scripts .venv/bin/python -u scripts/analyze_gauntlet_cpu.py

# Exp 1: True expert-resident L47 split composition + 5-world val-tuned λ / Procrustes / MatchedMLP (single x4 GPU 0)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/pilot_expert_resident_30b.py configs/pilot_qn.yaml --out-dir results/expert_resident_30b
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/pilot_wp4_residual_lambda_5w.py

# Exp 2: Fresh untouched sealed_v3 one-shot confirmation + GeomScalarGate + SelfDonor + Spec Test B (single x4 GPU 0)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/pilot_sealed_v3_confirm.py configs/pilot_qn.yaml --out-dir results/sealed_v3_confirm

# Exp 3: Second cross-lab MoE pair (Qwen1.5-MoE-A2.7B <-> OLMoE-1B-7B, single x4 GPU 0)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/pilot_second_pair.py --out-dir results/second_pair_olmoe_qwen15

# Toy 3-seed cross-model expert decoupling
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/toy_decouple.py --steps 1200 --d-mid 32

# 30B 6-layer cascaded expert decoupling (ZERO Qwen backbone at train/eval)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/pilot_decouple_30b.py configs/pilot_qn.yaml --steps 120 --val-every 40 --rank 8 --out-dir results/decouple_30b_lean

# 30B 3-hop simultaneous ping-pong (Q -> LaM -> N -> LaM -> Q)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/pilot_pingpong_30b.py configs/pilot_qn.yaml --gpu-q 0 --gpu-n 0 --world-seed 42 --out-dir results/pingpong_30b_s42_v5

# 30B simultaneous closed-loop Q ⇄ LaM ⇄ N on 5-domain sealed_v2
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/pilot_coupled_lam_30b.py configs/pilot_qn.yaml --gpu-q 0 --gpu-n 0 --steps 300 --batch-windows 4 --val-every 75 --d-proj 0 --out-dir results/coupled_lam_30b

# 30B Meta-Arbiter 47-layer direction switchboard (ArbiterBiLaM30B, dual GPU)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/pilot_arbiter_lam_30b.py configs/pilot_qn.yaml --gpu-q 0 --gpu-n 1 --steps 160 --batch-windows 6 --val-every 40 --out-dir results/arbiter_lam_30b

# 30B full 23-stage (47-layer) coupled + Hybrids A/B/C/D + Freeform Conductor LaM (dual GPU)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/pilot_coupled23_lam_30b.py configs/pilot_qn.yaml --gpu-q 0 --gpu-n 1 --steps 160 --conductor-steps 40 --conductor-group 4 --batch-windows 6 --val-every 40 --out-dir results/coupled23_lam_30b

# Live 7-mode chat visualizer (loads nq, qn, bi, arbiter, coupled, coupled23, freeform in ONE dropdown!)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/nemoqwen_chat.py --config configs/pilot_qn.yaml --direction bi \
  --arm L_geom --ckpt-file latent_dt_scale_geom3s_ckpt.pt \
  --arm-qn M_geom --ckpt-file-qn latent_dt_scale_geom_qn_ckpt.pt \
  --arbiter-ckpt results/arbiter_lam_30b/arbiter_lam_30b_ckpt.pt \
  --coupled-ckpt results/coupled_lam_30b/coupled_lam_30b_ckpt.pt \
  --coupled23-ckpt results/coupled23_lam_30b/coupled23_lam_30b_ckpt.pt \
  --gpu-q 0 --gpu-n 1 --port 8765
```
