# BLaMMoE

*Bridged by Latent Attention Model Mixture of Experts*

**Make MoE experts from different models talk to each other.**

Take two mixture-of-experts language models that were trained separately by different labs, with different architectures and different tokenizers, and work fine on their own. Freeze them both. Then train a small latent translator that reads one model's routed expert activations as it runs and feeds what it reads into the other model, both ways, a token at a time. If it works, each model can draw on the other's experts where its own are weak, and two existing models become a different one without retraining either.

What I'm after:

- Off-the-shelf models stay frozen as they are, and each still works fine alone.
- Transfer goes through the **routed** MoE experts inside the models (never a shared expert or output-level text relay), strictly prefix-honest (core toy and pilot cross-model buses are float64-audited so neither model can peek at text it hasn't reached yet, and newer live/persistent/RL paths are covered by CPU causality unit tests).
- The aim is proving rigorously that **frozen cross-lab MoEs can genuinely mix and share knowledge via routed experts and a latent model** — even when the mixed model is simply *different* rather than "better" on standard perplexity — while being completely candid about where it works, where it plateaus, and where experiments are inconclusive.

## Where it stands (2026-12-07 — post-13-agent gauntlet hardening)

After finishing the toy MoE programme (summary links below), the project moved up to a real 30B↔30B pair from separate labs, both frozen in true 4-bit quantization: **`Qwen3-30B-A3B-Base`** (48 MoE layers × 128 experts, top-8) and **`Nemotron-3-Nano-30B-A3B-Base`** (52-block Mamba2 + attention + 23 MoE layers × 128 experts, top-6; shared expert explicitly subtracted so only routed experts cross the bridge). A 13-agent adversarial whole-project audit (`docs/audit-2026-12-04.md`) found zero causality leaks (Rule 7), zero shared-expert leaks (Rule 8), and exact numerical fidelity, while surfacing methodological caveats and engineering bugs addressed below.

Language-modeling evaluations below use held-out sealed sets with document/source-cluster 95% bootstrap CIs and matched controls (constant donor, domain-mean donor, wrong-document donor); the verifiable math RL run uses paired problem-level bootstrap CIs.

### 1. Bidirectional 5-domain routed-MoE sharing on natural text (`sealed_v2`, 4,500 tokens)
- **Qwen3 → Nemotron (`Q → N`, 23 receiver MoE layers, 3 seeds):**
  - Pure-geometric `LatentDecisionTransformer` (`geom_only=True`, no learned raw 2048/2688 projections) eliminates wrong-donor memorization across a 42× size range:
    - `XXS` (28.8k params): **`-0.02082 [-0.02919, -0.01300]` bits/token** (`3/5` domains CI < 0: `zh -0.0435*`, `maths -0.0228*`, `code -0.0213*`), wrong-donor **`-0.00054`** (no harm), `DEF_SHIFT = 3/3`, partner-wrong adoption **`+3.97%`**.
    - `L_geom` (1.20M params): **`-0.02102 [-0.03085, -0.01145]` b/t**, wrong-donor **`-0.00189`**, `DEF_SHIFT = 3/3`, partner-wrong adoption **`+4.40%`**.
    - 50/50 in-backbone convex residual blend (`Dual50`: `XXS` + `L_geom` in one forward pass, evaluated on the exact same `lt.eval_translators` path as `XXS` `-0.01886*` and `L_geom` `-0.01877*`, `base=2.48083`): **`-0.01983 [-0.02865, -0.01097]` b/t** (`3/5` domains CI < 0: `code -0.0217*`, `maths -0.0235*`, `zh -0.0375*`; `wr = +0.00035 [-0.00330, +0.00372]`), edging out both on `3/3` seeds while paired 95% CIs still cross zero (`-0.00097 [-0.00320, +0.00123]` vs `XXS`, `-0.00106 [-0.00299, +0.00085]` vs `L_geom`). Naive additive summing (`DualAdd`) hurts significantly relative to `XXS` (`+0.03127 [+0.01599, +0.05019]`; vs base `+0.01241 [-0.00765, +0.03514]`, crosses zero).
    - Direct-confidence vertical GRU router (`vgru_vertical`, 37k): **`-0.0231 [-0.0325, -0.0142]` b/t** (`12/12` wins; clean CE tie with `XXS`/`L_geom`, while `XXS`/`L_geom` are strictly safer under wrong-donor perturbation by `-0.0117*` to `-0.0131*`).
- **Nemotron → Qwen3 (`N → Q`, 24 odd Qwen MoE layers, routed-only):** smaller but real — `indep_conf_fixed` **`-0.00938*`**, `vgru_vertical` **`-0.00862*`**; pure-geometric 1-seed `M_geom` **`-0.00446 [-0.00780, -0.00077]`** (`5/5` domains negative, `DEF=False`; `XXS` `-0.00326` is `DEF=True`).
- **Fresh one-shot `sealed_v3` confirmation, `GeomScalarGate`, `SelfDonor` & Spec Test B (`scripts/pilot_sealed_v3_confirm.py`, 750 completely virgin docs, 11,388 prior sources excluded, 0 shingle overlap):**
  - Zero `sealed_v2` overfitting: `Q → N` (3s) `XXS = -0.01960 [-0.02761, -0.01180]*` (`4/5` domains CI < 0; `vs_dm = -0.02109*`, paired-cluster `vs_wr = -0.02114*`, `wr = +0.00154` safe), `L_geom = -0.01944*`, `vgru = -0.01954*` (`wr = +0.01085*` unsafe); `N → Q` (1s) `M_geom = -0.00406*`, `XXS = -0.00481*`, `L_geom = -0.00525*`; `AlwaysOn_Bi` joint **`-0.01296 [-0.01843, -0.00745]*`**.
  - **Claim B (`GeomScalarGate`) & `SelfDonor N→N` decisively settled:** A 241-param per-layer geometric logistic gate (zero latent Transformer) is null vs solo (`-0.00452 [-0.01095, +0.00215]`, unsafe `wr = +0.01603*`) — `XXS` beats it by **`-0.01509 [-0.02011, -0.01034]*`** (`4.3×` stronger; `GeomScalar_QN` 251p is also null `-0.00069`). `SelfDonor N → N` is null (`+0.00481`), with `XXS − SelfDonor = -0.02441*`.
  - **Spec Test B (Divergence-Transport on partner-WRONG tokens — direct proof of mixing independent of perplexity):** On `1,015` virgin tokens where Qwen disagrees with Nemotron *and is wrong*, `L_geom` pulls Nemotron's `log2 P(y_Q_wrong)` up by **`+0.31030 [+0.26355, +0.35861]`** bits (`6.90%` top-1 adoption vs `1.87%` wrong-donor; `real − dm = +0.15981*`, `real − wr = +0.27133*`), and `XXS` pulls `+0.26565*` (`real − dm = +0.11616*`), while `GeomScalar` fails `real − dm` (`+0.01960` null). Reverse `N → Q` (`949` Nemotron-wrong tokens): `M_geom` pulls Qwen `+0.11570*` (`real − dm = +0.02346 [+0.00472, +0.04400]*`).
- **Second independent cross-lab MoE pair (`Qwen1.5-MoE-A2.7B ↔ OLMoE-1B-7B`, `scripts/pilot_second_pair.py`, 500 sealed docs, 3,000 tokens, gated `shared_expert` subtracted):** `Qwen1.5 → OLMoE` (3s) replicates every pattern: `XXS = -0.00851 [-0.01352, -0.00334]*` (`5/5` domains negative, `vs_dm = -0.00880*`, paired-cluster `vs_wr = -0.00807*`, `wr = -0.00044` safe), beating 116-param `GeomScalar` (`-0.00167` null, `wr = +0.00782*`) by **`-0.00684 [-0.01159, -0.00203]*`** (`5.1×`), and passing Spec Test B (`all_disagree`: `real − dm = +0.03391*`, `real − wr = +0.02385*`; `partner_wrong`: `real − dm = +0.03388 [+0.01683, +0.05072]*`, while `GeomScalar` is null on both `+0.00558` / `-0.01136`). Reverse `OLMoE → Qwen1.5` (smaller 1.3B-active English-centric donor → 2.7B-active multilingual receiver) is an honest asymmetric null (`+0.00015`, safe `wr = +0.00131`, beating `GeomScalar +0.00482` by `-0.00467*`).
- **Honest limit on ordinary LM perplexity & multiple-testing status:** On naturalistic text, an output-level gated mixture of the two solo models (`SoloPoE_gate`) still beats internal latent fusion (`add_poe_real − add_poe_const = -0.00026 [-0.00372, +0.00287]`, clean null) — consistent with our thesis of proving cross-MoE mixing rather than chasing LM perplexity SOTA. Because `sealed_v2` was reused across 13 result files (`74` arms, `77` contrasts), we audited Holm-Bonferroni & BH FDR (`results/gauntlet_20261204_cpu_checks.json`): all `Q → N` `XXS`/`M_geom`/`L_geom` (`moe_cum` & `moe_band`) vs solo/domain-mean/wrong-donor contrasts survive strict 77-contrast Holm (`p_holm ≤ 3.5e-3`), as do `Arbiter:AlwaysOn_Bi` (`p_holm = 5.1e-5`), `Coupled3` wrong-partner contrasts on both sides (`p_holm ≤ 0.018`), and `N → Q` `M_geom` vs domain-mean (`p_holm = 0.029`), and the core `Q → N`, `N → Q`, and `AlwaysOn_Bi` results now replicate one-shot on virgin `sealed_v3` above.

### 2. Internal knowledge transfer where output heads cannot generalize: 5-world 30B↔30B split composition
To test a task where internal latent translation succeeds without text while learned output heads cannot generalize (108 training rows of an i.i.d. random 26-way table leave `SoloPoE_gate` and `LateFusion_OracleBridge` at chance by construction), Donor A (`Qwen3-30B`) memorizes private codenames (zero access to table `G_B`) and Receiver B (`Nemotron-30B`) memorizes a private random 26-way table `G_B` strictly in its upper layers `L43..51` (zero access to codenames). Translators align Donor A to Receiver B strictly on `108` bridge pairs (zero `G_B`, zero held-out bridges, zero text at inference), tested across **5 independent worlds (`w=42, 101, 202, 303, 404` — 120 unseen bridges, 1,920 unseen queries; chance `3.85%`, uniform CE `4.700` bits)**:
- **Output-head baselines & negative controls stay near chance:** `SoloPoE_gate` mean `5.02%` (range `3.30%–7.99%`, highest on `w101`), `LateFusion_OracleBridge` `3.08%`, `WrongDonor` `3.42%–3.49%`, `PreLoRA_L39` `4.58%`, capacity-matched task-only E2E (`w101..404`) `2.90%`.
- **Self-contained routed-only nonlinear latent translation beats val-tuned linear ridge on `5/5` worlds (`scripts/pilot_wp4_residual_lambda_5w.py`):**
  - `LatentTF_L_RoutedOnly` (5.58M, 6L): **`21.30% ± 3.34%`** (using `w42` `24.39%` from `split30b_param_scale_summary.json`; using `w42`'s 4L `23.44%` gives `21.11% ± 3.15%`), calibrated CE **`3.970`**, beating val-tuned linear `ResWP4` on **`5/5` worlds** (`+4.48 pp, t=+7.51` vs val-MSE `16.82%`; `+3.39 pp, t=+6.94` vs val-CE `17.92%`; pure rotation `ResProcrustes_L47` hits `9.43%`, `2.45×` chance).
  - Capacity-matched pure MLP `MatchedMLP_RoutedOnly` (5.62M, zero attention): **`20.50%`** (`+3.68 pp, t=+5.14, 5/5` vs val-MSE `ResWP4`), recovering **`96.3%`** of `LatentTF_L` (`+0.80 pp, t=+1.95, 3/5`) — showing the primary split-composition gain over linear WP4 comes from **nonlinear latent translation** rather than specifically cross-layer self-attention.
- **True Expert-Resident Split Composition + Surgical Knockouts on TWO Cross-Lab Pairs (closes Rule-8 residual-stream caveat permanently):**
  - **Pair 1 (`Qwen3 L47 4/128 routed experts → Nemotron L43..51`, `w=42`, ZERO dense residual adapters anywhere, fixed scalar bias `2.633`, `50%` share, `max_abs_other124 = 0.0`):** `ResWP4 full_L47_1L` (blind to which 4/128 experts hold `G_Q`) hits **`11.46% [8.07%, 15.10%]`** (`cal_CE = 4.368`, `3.0×` chance; val-CE `13.54%`), **collapsing to `1.56% [0.00%, 4.17%]`** under `Knockout_Target4` while holding **`12.50% [8.85%, 16.67%]`** under `Knockout_Top4Other` (`WrongDonor 4.43%`; `other124 4.17%`, `attn_5L 4.43%`, `pre_l47 3.91%`, all `cal_CE = 4.747–4.748`). 3-seed `LatentTF_L` on 5L `full_5L` hits **`10.76%`** → `2.08%` (`Knockout_Target4`) vs `7.47%` (`Knockout_Top4Other`).
  - **Pair 2 (`Qwen1.5-MoE L23 2/60 routed experts → OLMoE L13..15`, `w=777`, ZERO dense adapters, gated `shared_expert` frozen):** Donor `UNSEEN_B` probes hit `98.96%` (`full`/`target`/`ko_other`) vs `0.00%` (`other58`, `ko_target`, `pre_l23`, **`shared_L23_1L = 0.00%`**). Cross-model `ResWP4 full_L23_1L` hits **`8.85% [5.99%, 11.98%]`** (`cal_CE = 4.512`) → **`4.69%`** (`Knockout_Target2`) vs **`9.11%`** (`Knockout_Top2Other`; **`shared_L23_1L = 4.17%`**, `other58 = 4.17%`, `attn = 3.91%`, `WrongDonor = 3.39%`). 3-seed `LatentTF_L` on `full_5L` hits **`8.42%`** → **`3.91%`** (`Knockout_Target2`) vs **`8.42%`** (`Knockout_Top2Other`).
- **Original 5-world channel decomposition:** Reading ONLY Qwen3's frozen unmodified routed experts at `L40, 42, 44, 46, 47` (`WP4_RoutedExpertsOnly`: **`17.86% ± 3.65%`**, `cal_CE = 4.128`) recovers **`94.4%`** of `WP4_Combined` (`19.01% ± 4.18%`) and beats reading dense adapter deltas alone (`8.28% ± 1.45%`) by `+9.58 pp (t=+7.00, 5/5)` (~21% of text-relay ceiling; earlier adapter-stream readout caveat is now closed by the zero-adapter expert-resident proof above).

### 3. Why the translator focuses on deep pre-vocab layers (`moe_band` vs `moe_cum`)
When offered 9 cumulative prefix sums (`moe_cum`), `L_geom` puts `99.1%` of its attention on `Q41` (right before Qwen's final 6 vocab-specialization layers). Replacing `moe_cum` with 9 **strictly disjoint, non-overlapping depth bands (`moe_band`)** shows why (3 seeds each way, `sealed_v2`; paired and $R^2$ tables persisted by `scripts/analyze_overnight_r7.py`):
- Linear representation alignment ($R^2$, `band_ridge_r2_table.json`) *is* depth-matched (`N1–3 → Q0–1`, `N6–27 → Q2–7`, `N29–47 → Q36–41`).
- Yet under end-to-end next-token CE, both `XXS` (`92.3%`) and `L_geom` (`92.4%`) **still** route almost all 23 Nemotron layers to the single disjoint deep pre-vocab band **`Q36–41`**, recovering **`~80%`** of full-depth `moe_cum` transfer (`XXS -0.01664 [-0.02410, -0.00918]`, exact paired vs `moe_cum` in `paired_band_vs_cum_3s.json` (`base_max_abs_diff = 0.0`): `+0.00418 [+0.00035, +0.00790]`; `L_geom -0.01641 [-0.02397, -0.00857]`, `DEF=3/3`). On `N → Q`, all 24 Qwen layers similarly focus on Nemotron's two adjacent deep pre-vocab bands (`N28–34` `38.0%` + `N35–40` `55.3%` = `93.3%` combined for `L_geom`; `N35–40` `51.9%` for `XXS`), while splitting `moe_cum` drops `N → Q` pure-geometric gain to a null (`L_geom -0.00184 [-0.00494, +0.00130]`, `XXS -0.00157 [-0.00489, +0.00202]`).
- **Takeaway:** Early receiver layers already know early lexical features; next-token CE rewards novel pre-vocab semantic information, and `moe_cum` adds the remaining ~20% by carrying `Q0..Q35` inside that winning slot.

### 4. Multi-token persistent-state training & verifiable translator GRPO RL
- **Multi-token persistent training (`scripts/pilot_multitoken_persist.py`, 3 seeds, `150` sealed windows × `24` consecutive tokens = `3,600` tokens):**
  - *Alignment caveat:* To batch cleanly across 24 consecutive tokens, spans use closed-end full-window donor alignment (which can lag live chat's prefix re-tokenization), so `SinglePos_*` is evaluated out-of-distribution on both persistence and donor alignment.
  - Pooled across all 3,600 persistent tokens, `SinglePos_XXS` stays positive (**`-0.01459 [-0.02478, -0.00507]`** b/t, `wr = +0.00213 [-0.00364, +0.00803]`), `Persist_XXS_FT` achieves **`-0.01494 [-0.02412, -0.00638]`** (pooled tie with `SinglePos_XXS`: `-0.00035 [-0.00329, +0.00209]`; beats wrong donor by **`-0.01764*`**, while `vs_dm = -0.00664 [-0.01415, +0.00112]` crosses zero), and training persistently from scratch (`Persist_XXS_Scratch`, 350 steps) reaches **`-0.00813 [-0.01443, -0.00208]`**, strictly beating the matched scratch constant-donor control (`Persist_Const +0.00008 [-0.00412, +0.00403]`) by **`-0.00822 [-0.01266, -0.00361]`** (`wr = +0.00098 [-0.00405, +0.00551]`).
  - Descriptively by token offset (point estimates; 4-token bucket cluster CIs in `multitoken_persist_offset_ci.json` cross zero and there is no single-position-at-`t` control): `SinglePos_XXS` moves from `t0–3 = -0.0140` to `t20–23 = -0.0043`, `Persist_XXS_FT` from `-0.0156` to `-0.0081` (late difference `-0.00379 [-0.01633, +0.00440]`), and `Persist_XXS_Scratch` shows no net endpoint decay (`t0–3 = -0.0055`, non-monotonic midpoint `t8–15 = -0.0027`, `t20–23 = -0.0062`).
- **Verifiable multi-token translator GRPO RL (`scripts/pilot_translator_rl.py`, Chinese-worded 2-step arithmetic, 1 seed, `n_train=128 / n_val=48 / n_seal=96`, `steps=64, group_size=6`, exact on-policy `temperature=0.80, top_p=1.0`, paired problem-level bootstrap CIs):**
  - Despite a `+20.8 pp` solo donor advantage (`Qwen3_solo 78.1%` vs `Nemotron_solo 57.3%`), exact-on-policy GRPO (`31` non-skipped updates for `GRPO_Real`, `35` for `GRPO_Const`) never surpassed step-0 `Init_XXS` on `val` (`best_step=0`, `62.5%` vs `58.3%`), so the evaluated checkpoint was literally step-0 `Init_XXS` — an **inconclusive run (zero net training signal at this 64-step budget)** rather than a definitive impossibility result: `GRPO_Real = 57.3%` (`+0.00% [-5.21%, +5.21%]` vs solo; `+0.00%` vs `Init_XXS 57.3%`; `+1.04% [-4.17%, +6.25%]` vs `GRPO_Const 56.2%`; `-1.04% [-5.21%, +3.12%]` vs `GRPO_Real_wr 58.3%`). Flipping exact discrete arithmetic answers likely requires larger RL budgets or unfreezing/replacing the frozen general-purpose WP4 ridge projections (here `XXS` injects `g · (p_mix − x)` at `g ≈ 0.025`).

### 5. True Simultaneous Coupled Co-Evolution (`Q ⇄ LaM ⇄ N`), 47-Layer Meta-Arbiter, Freeform Conductor & 3-Hop Ping-Pong
- **3-stage closed-loop natural text (`scripts/pilot_coupled_lam_30b.py`, `CoupledStageLaM30B`, 69,702 shared params, `n_seeds=1`, `Q17⇄N20`, `Q35⇄N36`, `Q41⇄N43`, `sealed_v2` 750 docs):** ONE shared 2-layer Latent Attention Core mediates BOTH frozen 30B models simultaneously in one forward pass. Both sides have statistically significant pooled contrasts against their wrong-partner controls that survive 77-contrast Holm correction (`N_Coupled_vs_WrongPartner = -0.01069 [-0.01552, -0.00562]*` b/t, `p_holm = 1.4e-3`; `Q_Coupled_vs_WrongPartner = -0.01021 [-0.01594, -0.00483]*` b/t, `p_holm = 0.018`). Vs solo, `N` improves (`-0.00548 [-0.01081, +0.00003]`, `Uncoupled -0.00606*`), `Q` is a null (`+0.00229`), and **`Coupled` ties `Uncoupled`** (`N +0.00057`, `Q +0.00148`), demonstrating stable 1-pass co-evolution (caveat: `n_seeds=1`; validation checkpoint selection picked step 75/300, where flat gates mean wrong-partner hurts `+0.005–0.013` b/t vs solo).
- **47-layer Meta-Arbiter direction switchboard (`scripts/pilot_arbiter_lam_30b.py`, `ArbiterBiLaM30B`, 72,362 params, `n_seeds=1`, ZERO domain labels, `sealed_v2` 750 docs):** Wraps frozen 47-layer `L_geom` (`Q → N`) + `M_geom` (`N → Q`) bridges with a mutually exclusive simplex switch `(p_qn, p_nq, p_off)` at every depth layer (`PerLayer`, `best_val_step=40/160`) or token (`PerToken`). `Arbiter_PerLayer` reaches **`N = -0.02008 [-0.02726, -0.01304]*`** and wrong-partner safety (`Joint_WrongPartner_vs_Solo = -0.00035`, `Joint_PerLayer_vs_WrongPartner = -0.01050*`, `p_holm = 1.6e-6`; note wrong-partner uses the same within-batch `torch.roll(M//2)` corruption seen during training). Crucially, forcing strict mutual exclusion (`p_qn + p_nq + p_off = 1`) converged to a nearly constant `~67.6% Q→N / 25.8% N→Q / 6.7% OFF` dilution across depths/domains and starved `N → Q` (`Q = -0.00013` vs `AlwaysOn_Bi Q = -0.00612*`), showing that `Q → N` and `N → Q` are **complementary rather than mutually exclusive** (`AlwaysOn_Bi` wins joint `-0.01417*` vs `Arbiter_PerLayer -0.01085*`, paired `+0.00332*`, `p_bh = 0.034`).
- **Full 23-stage (47-layer) coupled + Hybrids A/B/C/D + Freeform Conductor (`scripts/pilot_coupled23_lam_30b.py`, `Coupled23FreeformLaM30B`, 20,071 params, `n_seeds=1`, exploratory, `sealed_v2` 750 docs):** Across 10 arms, `Staggered_Q` (`-0.00321*` joint, `N = -0.00427*`), `Carryover_B` (`-0.00302*` joint, `N = -0.00401*`), and `Lockstep` (`-0.00288*` joint) show small unadjusted gains over solo (none survive 77-contrast Holm; `Staggered_Q`/`Carryover_B` pass BH FDR at 5%). *Important post-audit caveats:* Phase 1 was under-trained (`best_phase1_step = 160/160`, all `47/47` `gate_bias` stuck near `-3.0` with `mean_gate = 0.0055/0.0063`, leaving `Joint_Lockstep_vs_WrongPartner` null at `-0.00074 [-0.00315, +0.00183]`); `Freeform_Conductor`'s `QQQQQQQQQNNNNNNNNN` trace is **not** a proven learned policy (a post-gauntlet CPU check confirmed `15/20` untrained random-init `conductor_head` seeds already output monotone `Q^9 N^9` / `N^9 Q^9` under greedy decoding, and `Freeform` received `prev_bands` while `RandomSchedule` did not). 2-pass `AlwaysOn_Bi` (`-0.01417*`) remains `4.4×` stronger.
- **3-hop simultaneous ping-pong (`scripts/pilot_pingpong_30b.py`, single world `w42`, `Q → LaM → N → LaM → Q`, private non-factorized bijection `T_N` in Nemotron Hop 2, `UNSEEN_B` chance `3.85%`):** Using the same split-composition scope boundary (`UNSEEN_B` / `b_test` strictly held out from cross-model translators), this exposed a **compositional interaction-shortcut bottleneck** (receivers trained on exact natural states cheat on pairwise token interactions `h_int`, yielding `0.00%` live Hop 2 transfer despite `34.4%–46.9%` zero-shot `L33` linear probe). Adding strictly model-internal additive interaction dropout (`v5`, `70%` additive + Qwen `L39` aux loss) unlocked live 2-hop cross-model execution of Nemotron's private random bijection `T_N`: **`17.71%`** routed-only, **`18.75%`** resid, and `SharedBidirectionalLaM30B` **`17.01% ± 3.8%`** 3-seed mean (`[12.50%, 18.75%, 19.79%]` max; `~25–28×` over `1/144` chance). Full 3-hop chaining quantified two-bridge attenuation (`PingPong_Linear_Resid_Ref 7.81% [4.2%, 12.2%]`, routed-only `5.99%–6.25%` CIs crossing `3.85%` chance, with Hop-3 oracle `51.04%`; all 11 baseline/negative controls near chance `3.1%–4.9%`).

### 6. End-to-End Backbone-Free Expert Decoupling — Toy Reservoir Catch & 30B Optimization Failure
Testing whether frozen foreign MoE experts can be called directly inside a receiver with **zero donor backbone at inference**:
- **Toy 3-seed size ladder (`scripts/toy_decouple.py`, same-tok & cross-tok char→BPE):** End-to-end backprop through frozen foreign SwiGLU experts (`mixed_e2e`; `zeroshot_align` uses donor-backbone targets during code-only training on `same_tok_char_pair` and is backbone-free at inference) beats `Solo`, `Permuted`, and the routerless `Bypass` MLP (`-0.063*` / `-0.060*` bpc; note Toy `Bypass` uses `learned_router=False` so it has fewer params than `Live`) — **yet ties same-domain `CodeExperts` (`+0.00043 / -0.00023`) and LOSES to isotropic `Random_Experts` by `0.014–0.021 bpc*`**, exposing a **frozen random-feature reservoir trap** (Extreme Learning Machine effect).
- **30B 6-layer cascaded `Q36..41` inside `N29..40` (`scripts/pilot_decouple_30b.py`, `n_seeds=1`, zero Qwen backbone):** WP4 warm-starts hit `56.0%–60.3%` top-8 routing overlap (`~10×` chance), yet `u R² ≈ 0.2`; on `sealed_v2` (`rank=8`, 120 steps, exact 987,569-param parity across `Live`, `Random_MoE`, and `Bypass`), ALL three trainable arms degraded vs solo (`Live_vs_Solo = +0.01211*`, `RandomMoE_vs_Solo = +0.01439*`, `Bypass_vs_Solo = +0.00918*`) with `Live` tying `Random_MoE (-0.00228)`, `Bypass (+0.00293)`, and `Permuted (-0.00481)`. Because even the expert-free `Bypass` degraded solo and `gate_bias` remained around `-2.24`, the 30B run is honestly classified as an **inconclusive optimization failure at `rank=8, 120 steps`** (distinct from the clean 3-seed Toy reservoir finding).

### 7. Live 7-Mode Bidirectional, Meta-Arbiter & Coupled Chat + Real-Time Expert Visualizer
`scripts/nemoqwen_chat.py` and `blammoe/chat/` serve a live browser UI running both frozen 30B models simultaneously across two 65 GB GPUs (or one 65 GB GPU with `--allow-same-gpu`), loading up to **all 7 modes together in ONE dropdown**: **`nq` (NemoQwen)**, **`qn` (Qwenotron)**, **`bi` (47L Q ⇄ N)**, **`arbiter` (47L Meta-Arbiter switchboard via `--arbiter-ckpt`)**, **`coupled` (3-stage 1-pass via `--coupled-ckpt`)**, **`coupled23` (47L 1-pass lockstep + carryover)**, and **`freeform` (47L REINFORCE Conductor via `--coupled23-ckpt`)** — with live per-speaker token coloring, 48×128 + 23×128 routed expert heatmaps, dynamic `moe_cum`/`moe_band` flow arcs, live Arbiter directional ratios, and live Conductor schedule traces.

Full standalone 30B results & Spec-vs-Reality scorecard are in [`docs/results-30b.md`](docs/results-30b.md); the 13-agent whole-project audit is in [`docs/audit-2026-12-04.md`](docs/audit-2026-12-04.md); complete technical logs and independent dual-model audits are in [`docs/HANDOFF.md`](docs/HANDOFF.md).

## Where it started

The first idea was the one at the top: let the native experts inside off-the-shelf MoEs talk to each other through a shared latent bus, so two models' experts become one big addressable pool (say 128 from one and 64 from another, 192 in all), with a learned Latent Attention Model doing the bridging. The original idea doc, with the prior art and the risks as I saw them then, is [`docs/idea-and-prior-art.md`](docs/idea-and-prior-art.md).

After review I narrowed it. The Phase 1 spec asked a sharper question, the Micro-Alignment Problem: can fine-grained MoE experts from independently trained checkpoints be aligned into a shared cross-model latent space without catastrophic interference? The toy programme showed that much can be done (an expert's output carried across without breaking either model), and then scaled to the frozen 30B↔30B pair above.

- Full experimental spec: [`blammoe-spec-and-bibliography-v4.md`](blammoe-spec-and-bibliography-v4.md)
- Bibliography verification: [`verification_report.md`](verification_report.md)
- Work breakdown: [`docs/workplan.md`](docs/workplan.md)
- Design & data flow: [`docs/architecture.md`](docs/architecture.md)
- Spec-jargon → code map: [`docs/glossary.md`](docs/glossary.md)
- Concrete model choices: [`docs/model-selection.md`](docs/model-selection.md)
- Which paper backs which task: [`docs/papers-index.md`](docs/papers-index.md)

## Related work

The closest recent work is [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (Takehi, Teoh, Zhang and Khattab, MIT CSAIL, 2 November 2026). In it a frontier LLM reads a network's raw weights as text and writes new ones. It names what a network was trained on, repairs a broken policy, and edits 0.016% of Qwen3.5-0.8B to lift MATH-500 from 8% to 48%. One of their future directions is the problem BLaMMoE goes after:

> True architectural and model merging: Today, merging models relies on averaging weights, which only works for models with identical architectures. An LLM that understands the weight space could instead graft a circuit, such as a reasoning module, from one model into a completely different one, without retraining.

BLaMMoE comes at that from the other side:

| | Weight-space programming | BLaMMoE |
|---|---|---|
| What gets read | Weights, as text | Routed expert activations, live, a token at a time |
| Who reads | A frontier LLM, prompted | A small latent translator, trained |
| The models | One, edited | Two, frozen, run together |
| How a skill moves | Graft it in (future work) | Each model draws on the other's experts as they run |

They also found that "editing weights could remove an obstacle that hid an ability, but it could not add an ability the model lacked". That's the gap BLaMMoE aims at — demonstrated directly in our 5-world 30B↔30B split-composition experiment where neither frozen model can solve the two-hop query alone or via any output ensemble, yet a routed-only latent translator transfers private knowledge across different architectures and tokenizers. Earlier prior art (Mixture of Thoughts, Symphony-MoE, GraphMoE, vec2vec and others) is in [`docs/idea-and-prior-art.md`](docs/idea-and-prior-art.md).

## Repo layout

```
blammoe/            importable package (only tested modules exist)
  config.py         experiment config + YAML loader
  models/           HF 4-bit loader, grouped Triton unpack, HFStack / HFFusedPair, MoE recorder
  align/            Procrustes / lstsq / ridge fitters (WP4)
  metrics/          CKA + mutual k-NN + residual battery (WP5)
  data/pooling.py   char-span pooling for tokenizer mismatch
  adapters/         Tx/Rx tanh-gated cross-attention (WP6)
  pilot/            30B pilot: Rule-7 causal views, WP4 midprobe, routers, LatentDecisionTransformer,
                    live persistent generation, exact cross-tokenizer PoE, 30B split composition,
                    30B 3-hop ping-pong, 30B simultaneous coupled LaM, and 30B expert decoupling
  chat/             live bidirectional & 1-pass coupled NemoQwen / Qwenotron engine, stdlib HTTP+SSE server, web UI
  toy/              toy MoE pair, leak audits, split-composition two-hop benchmark, and expert decoupling
configs/            experiment YAMLs (incl. configs/pilot_qn.yaml)
docs/               handoff log, design docs, and toy write-ups
papers/             source papers as markdown, local only (see below)
scripts/            30B training, evaluation, split-composition, persistent/RL, and live chat scripts
tests/              CPU pytest suite (no GPU needed)
data/  results/     git-ignored; activations, checkpoints, & experiment outputs
```

## Quickstart

All unit tests, leak audits, and the mock/tiny live-chat UI run on CPU. The 30B runs use two 65 GB GPUs (or one 65 GB GPU with `--allow-same-gpu` for 4-bit inference).

```bash
# CPU-only tests (mock/tiny chat UI, Rule-7 causality, toy & pilot unit tests)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:scripts .venv/bin/python -m pytest -q

# Live chat UI on CPU (no models needed — synthetic full-size 48x128 + 23x128 telemetry)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:scripts .venv/bin/python scripts/nemoqwen_chat.py --mock --direction bi

# Live 30B bidirectional chat (Qwen3-30B on GPU 0 + Nemotron-30B on GPU 1, moe_cum bridges)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/nemoqwen_chat.py --config configs/pilot_qn.yaml --direction bi --arm L_geom --arm-qn M_geom \
  --gpu-q 0 --gpu-n 1 --port 8765

# Live 30B bidirectional chat with disjoint depth-band (moe_band) bridges
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/nemoqwen_chat.py --config configs/pilot_qn.yaml --direction bi \
  --arm L_geom --ckpt-file latent_dt_scale_band3s_ckpt.pt \
  --arm-qn L_geom --ckpt-file-qn latent_dt_scale_band3s_qn_ckpt.pt \
  --gpu-q 0 --gpu-n 1 --port 8765

# Live 30B single-pass simultaneous coupled Q ⇄ LaM ⇄ N chat (fits on ONE 65 GB GPU!)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/nemoqwen_chat.py --config configs/pilot_qn.yaml --direction coupled \
  --coupled-ckpt results/coupled_lam_30b/coupled_lam_30b_ckpt.pt \
  --gpu-q 0 --gpu-n 0 --allow-same-gpu --port 8765
```

## Status & History

**Start with [`docs/results-30b.md`](docs/results-30b.md)** (standalone 30B results + Spec-vs-Reality scorecard) and **[`docs/HANDOFF.md`](docs/HANDOFF.md)** (full verified logs, independent Codex/Opus audit history, and reproduction commands).

Earlier toy-programme write-ups (each with its own Reproduce section):
- One-way expert transmission between two different toy MoEs: [`docs/toy-poc-results.md`](docs/toy-poc-results.md).
- Two-way lockstep fusion & leak-proof results: [`docs/toy-fusion-results.md`](docs/toy-fusion-results.md).
- Seed sweep & causal expert attribution: [`docs/toy-sweep-results.md`](docs/toy-sweep-results.md).
- Complementary models (code-heavy A, prose-heavy B): [`docs/toy-complement-results.md`](docs/toy-complement-results.md).
- Allow/force dial & partner-win reward: [`docs/toy-dial-results.md`](docs/toy-dial-results.md), [`docs/toy-dial2-results.md`](docs/toy-dial2-results.md).
- "Different, not better", char-pair controls, outside review, and open-gate series: [`docs/toy-different-results.md`](docs/toy-different-results.md), [`docs/toy-char-pair-results.md`](docs/toy-char-pair-results.md), [`docs/review-2026-10-31.md`](docs/review-2026-10-31.md), [`docs/toy-char-ctrl-results.md`](docs/toy-char-ctrl-results.md), [`docs/toy-char-channel-results.md`](docs/toy-char-channel-results.md), [`docs/toy-char-gate-results.md`](docs/toy-char-gate-results.md) – [`docs/toy-char-gate4-results.md`](docs/toy-char-gate4-results.md).

## Source papers

`papers/` holds markdown copies of the 30 arXiv papers and 3 GitHub repos behind the spec (list in [`docs/papers-index.md`](docs/papers-index.md)). It isn't in the repo, because most of them don't allow redistribution. `scripts/download_papers.py` fetches them again. The toy models use those papers as their prose corpus, so a re-fetch that converts a PDF slightly differently gives a slightly different corpus, and toy numbers won't match the write-ups exactly.

## Licence

MIT, see [`LICENSE`](LICENSE). This covers the code and docs in this repo, not the third-party papers.
