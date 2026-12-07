# Handoff — BLaMMoE, state as of 2026-12-07

For whoever picks this up next, human or agent. Read `CLAUDE.md` first (working agreement).
The repo is **public** (github.com/dev-boz/BLaMMoE, MIT) since 2026-11-03. Work on a branch (`audit-fixes`) and keep `main` the public face.
Nothing private goes in commits (`results/`, `data/`, weights and `papers/` are gitignored). `416` CPU tests pass (`7` skipped when CUDA or optional local `papers/*.md` absent; `423` collected):
`CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:scripts .venv/bin/python -m pytest -q` (the venv is `.venv`).

## Project goal (from the owner)

**End goal (owner, 2026-10-21):** two MoE models that work just fine on their own (ideally
off-the-shelf), plus a translator that allows, and encourages, free transfer of information
between their experts. The translator need not be an LLM: it sees only activations (a
"large latent model"). Keep the small links until they stop being enough, then test an
LLM-style translator against alternatives (e.g. a non-generative decision model like Jev).

Step one is proving that experts can be translated between models **at all**. Improvements
are a bonus. Mixing e.g. a Qwen with a Mistral and getting a *worse* result still counts as
success. So prioritise work that makes "information transfers, and it travels via experts"
airtight over ordinary-text quality.

## Working method: the size ladder (owner, 2026-10-31)

Bounce between three sizes instead of climbing once. Test what's quick and easy on the toys, move
up a level when a question needs more data or more capacity, come back down to test a theory, and
go to medium only when really sure.

| level | what | use it for |
|---|---|---|
| toy | our 2-3.5M toy MoEs (minutes per translator) | mechanisms, controls, bug hunts, anything needing many seeds |
| small | a real off-the-shelf small MoE pair (to pick; must fit the CMPs) | does a toy result survive real models and real text |
| medium | the registry's OLMoE-1B-7B / Qwen1.5-MoE pair or similar | the claim itself, once it holds at small |

- Up a level only when the result holds under independent translator seeds, swapped slots and
  matched controls, and the question really can't be answered lower down.
- Down a level whenever something higher up surprises us: build the cheapest toy version first.
- Same measures and leak audit at every level, so numbers compare, and a held-out eval set per
  level that isn't used for choosing experiments.

## Working method: the AI gauntlet (owner)

Whenever we get stuck, or a result needs a thorough review before it gets built on, I write one
prompt and feed it to at least 5 and up to 15 different agents across models and harnesses
(Claude Code, Codex CLI, Gemini via agy, opencode, ...). Different models catch different things,
and several agreeing counts for more than one strong reviewer.

- One self-contained brief: the goal, what to read, the claims under test, and hard rules (CPU
  only with `CUDA_VISIBLE_DEVICES=""`, no edits to the repo and no git, a scratch dir, time caps).
  Ask for findings with file:line, marked as run-and-checked or opinion.
- Each agent gets a private copy of the repo or read-only rules. No agent runs GPU jobs.
- Check every finding against the code before acting on it, then merge into one doc with who found
  what and how many agreed.
- Past runs: `docs/audit-2026-10-19/` (brief `AUDIT-BRIEF.md`, merged in `docs/audit-2026-10-19.md`)
  and `docs/review-2026-10-31/` (Codex gpt-6-astra xhigh only, a one-agent start).
- Codex: `codex exec -m gpt-6-astra -c model_reasoning_effort='"xhigh"'
  --dangerously-bypass-approvals-and-sandbox -C <dir> -o <report> - < prompt.md`. agy can't take
  prompts headless, so run it in tmux.

## START HERE (next session, from 2026-12-07 — Post-13-Agent Gauntlet Bulletproof Hardening)

**Prompt for the next session (2026-12-07 — All 10 Engineering Bugs Fixed, Cached CPU Audits, & All 3 Closing GPU Experiments Completed Strictly on x4 GPU 0):**
> Resume BLaMMoE on branch `audit-fixes`: read [`docs/audit-2026-12-04.md`](audit-2026-12-04.md) and [`docs/results-30b.md`](results-30b.md). Verified 2026-12-07 post-gauntlet milestones added on top of `407abbe`:
> 1. **13-Agent Whole-Project Adversarial Gauntlet Merged & Verified (`docs/audit-2026-12-04.md`, `scripts/analyze_gauntlet_cpu.py` → `results/gauntlet_20261204_cpu_checks.json`):**
>    - All 13 reviewers confirmed 0 Rule-7 causality leaks, 0 Rule-8 shared-expert leaks, exact numerical fidelity, and clean chat UI XSS/locking.
>    - Fixed all 10 verified engineering/test/UI bugs: clean-clone `papers/*.md` `skipif` guards (`tests/test_corpus.py`, `test_sweep.py`), `arbiter` visualizer `slot_geom` parity hook (`blammoe/pilot/arbiter_lam_30b.py`), `--tiny` CLI usage error (`scripts/nemoqwen_chat.py`), `mode="mean"` rejection (`blammoe/chat/engine.py`, `index.html`), `_lane_oneway` prompt byte assertion, `score_continuation_bpc` boundary-merge char denominator (`blammoe/pilot/live_gen.py`), localhost CSRF Origin/Content-Type guards + `_hist_lock` (`blammoe/chat/server.py`), `_paired_t` `sd==0` fix (`scripts/pilot_split_compose_30b.py`), docstring drift, and float64 future-token invariance tests (`416 passed, 7 skipped`, 0 failures).
>    - CPU decisive checks confirmed Holm-Bonferroni & BH FDR across all 13 `sealed_v2` JSONs (`77` contrasts), confirmed `Coupled23` `conductor_head` `QQQQQQQQQNNNNNNNNN` is a step-0 init artifact (`15/20` untrained seeds already monotone; `47/47` `gate_bias` near `-3.0`), and tightened docs around the owner's genuine-mixing thesis and honest caveats (`GRPO` `best_step=0` inconclusive, `decouple_30b` optimization failure at tested budget).
> 2. **Exp 1 — True Expert-Resident Split Composition (`Qwen3 L47 4/128 routed experts → Nemotron L43..51`, ZERO dense adapters) + 5-World Val-Tuned `λ`, Procrustes & `MatchedMLP` (`blammoe/pilot/expert_resident_30b.py`, `scripts/pilot_expert_resident_30b.py`, `scripts/pilot_wp4_residual_lambda_5w.py`):**
>    - `w42` `L47` `4/128` target experts (`bias=2.6334`, `50%` share, `max_abs_other124=0.0`): `ResWP4 full_L47_1L` (blind to which 4/128 experts hold `G_Q`) hits **`11.46% [8.07%, 15.10%]`** (`cal_CE = 4.368`, `3.0×` chance; val-CE `13.54%`), collapsing to **`1.56%`** under `Knockout_Target4` while holding **`12.50%`** under `Knockout_Top4Other` (`WrongDonor 4.43%`; `other124 4.17%`, `attn_5L 4.43%`, `pre_l47 3.91%`, all `cal_CE=4.747–4.748`). 3-seed `LatentTF_L` on 5L `full_5L` hits **`10.76%`** → `2.08%` (`Knockout_Target4`) vs `7.47%` (`Knockout_Top4Other`).
>    - 5-world `cum_routed_only` (`w42..404`): `LatentTF_L` **`21.30%`** beats val-tuned `ResWP4` (`16.82%` val-MSE / `17.92%` val-CE) on **`5/5` worlds** (`t=+6.94..+7.51`); capacity-matched pure MLP `MatchedMLP` (`5.62M`, zero attention) hits **`20.50%`** (`96.3%` of `LatentTF_L`, `+0.80 pp, t=+1.95`); pure rotation `ResProcrustes_L47` hits **`9.43%`** (`2.45×` chance).
> 3. **Exp 2 — Fresh Untouched `sealed_v3` One-Shot Confirmation + `GeomScalarGate` + `SelfDonor` + Bidirectional Spec Test B (`scripts/pilot_sealed_v3_confirm.py`, `results/sealed_v3_confirm/sealed_v3_confirm_summary.json`):**
>    - **750 completely virgin docs** (`11,388` prior sources excluded, 0 source & 0 200-char shingle overlap): `Q → N` (3s) `XXS = -0.01960 [-0.02761, -0.01180]*` (`4/5` domains CI < 0; `vs_dm = -0.02109*`, paired-cluster `vs_wr = -0.02114*`, `wr = +0.00154` safe), `L_geom = -0.01944*`, `vgru = -0.01954*` (`wr = +0.01085*` unsafe); `N → Q` (1s) `M_geom = -0.00406*`, `XXS = -0.00481*`, `L_geom = -0.00525*`; `AlwaysOn_Bi` joint **`-0.01296*`**.
>    - 241-param `GeomScalarGate` is null vs solo (`-0.00452`, `wr = +0.01603*` unsafe) — `XXS` beats it by **`-0.01509*` (`4.3×`)** (`GeomScalar_QN` 251p = `-0.00069` null). `SelfDonor N→N` is null (`+0.00481`; `XXS − SelfDonor = -0.02441*`).
>    - **Spec Test B (partner-WRONG disagreement tokens):** On `1,015` Qwen-wrong tokens, `L_geom` pulls Nemotron **`+0.31030*`** bits (`6.90%` vs `1.87%` adopt; `real − dm = +0.15981*`, `real − wr = +0.27133*`) and `XXS` pulls `+0.26565*` (`real − dm = +0.11616*`), while `GeomScalar` fails `real − dm` (`+0.01960` null). Reverse `N → Q` (`949` Nemotron-wrong tokens): `M_geom` `real − dm = +0.02346*`.
> 4. **Exp 3 — Second Independent Cross-Lab MoE Pair (`Qwen1.5-MoE-A2.7B ↔ OLMoE-1B-7B`, `scripts/pilot_second_pair.py`, `results/second_pair_olmoe_qwen15/second_pair_summary.json`):**
>    - Added native `olmoe` & `qwen2_moe` (with Rule-8 gated `shared_expert` subtraction, `< 1e-10` float64 HF parity tested) to `blammoe/models/{moe_record,hf_pair}.py` and `blammoe/pilot/midprobe.py`.
>    - Natural 5-domain mixing (`500` sealed docs, 3s): `Qwen1.5 → OLMoE` `XXS = -0.00851 [-0.01352, -0.00334]*` (`5/5` domains negative, `vs_dm = -0.00880*`, paired-cluster `vs_wr = -0.00807*`, `wr = -0.00044` safe), beating 116p `GeomScalar` (`-0.00167` null, `wr = +0.00782*`) by **`-0.00684*` (`5.1×`)** and passing partner-wrong Test B (`real − dm = +0.03388*`; `GeomScalar` null `+0.00558`). Reverse `OLMoE → Qwen1.5` (smaller 1.3B-active English-centric donor) is an honest asymmetric null (`+0.00015`, safe `wr`).
>    - Expert-resident `Qwen1.5 L23 2/60 → OLMoE L13..15` (`w=777`): donor probes `98.96%` (`full`/`target`/`ko_other`) vs `0.00%` (`other58`, `ko_target`, `pre_l23`, **`shared_L23_1L = 0.00%`**). Cross-model `ResWP4 full_L23_1L = 8.85% [5.99%, 11.98%]` → `4.69%` (`Knockout_Target2`) vs `9.11%` (`Knockout_Top2Other`, `shared_L23_1L = 4.17%`, `WrongDonor = 3.39%`); 3s `LatentTF_L` on `full_5L` = **`8.42%`** → **`3.91%`** (`Knockout_Target2`) vs **`8.42%`** (`Knockout_Top2Other`).
> - **Hardware note (hot-day single-GPU discipline):** **GPU 0 (`08:00.0`, 65 GB CMP 170HX, PCIe x4)** handled all Phase-2 GPU runs cleanly (`41–60°C`); keep GPU 1 (`09:00.0`, x16, missing fan) idle on hot days unless explicitly cleared by user, and NEVER touch GPU 2 (`42:00.0`, desktop RTX 3060 Ti). Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=""` for CPU/pytest.

**Older prompt (2026-12-03 night — 47-Layer Meta-Arbiter Switchboard `ArbiterBiLaM30B`, Full 23-Stage 47-Layer Coupled + Hybrids A/B/C/D + Freeform Conductor `Coupled23FreeformLaM30B`, 7-Mode Live Chat Dropdown & Round-9 Dual-Model Audits):**
> Resume BLaMMoE: read [`docs/results-30b.md`](results-30b.md) and `docs/HANDOFF.md` entries below. Verified 2026-12-03 night milestones added on top of `d3d808c`:
> 1. **47-Layer Meta-Arbiter Direction Switchboard (`blammoe/pilot/arbiter_lam_30b.py`, `scripts/pilot_arbiter_lam_30b.py`, `results/arbiter_lam_30b/arbiter_lam_30b_{summary.json,ckpt.pt}`):**
>    - Learned 2-layer Transformer Meta-Arbiter (`72,362` trainable params, ZERO domain/language labels) modulating frozen 47-layer `L_geom` (`Q → N`, 23L) + `M_geom` (`N → Q`, 24L) bridges via a mutually exclusive simplex `(p_qn, p_nq, p_off)` at every depth layer (`PerLayer`, `best_val_step=40`) or once per token (`PerToken`, `best_val_step=80`), evaluated across 7 arms on full untouched 5-domain `sealed_v2` (`750` docs, `4,500` N / `4,203` Q tokens):
>      - `AlwaysOn_Bi` (`1.0 / 1.0`): Joint **`-0.01417 [-0.01967, -0.00844]*`** (`N = -0.01878*`, `Q = -0.00612*`).
>      - `Arbiter_PerLayer`: Joint **`-0.01085 [-0.01491, -0.00681]*`**, **`N = -0.02008 [-0.02726, -0.01304]*`** (`5/5` domains negative; flips `en` from `+0.00879` under `AlwaysOn_Bi` to `-0.00360`), `Q = -0.00013` (null), `Joint_PerLayer_vs_WrongPartner = -0.01050*`, `Joint_WrongPartner_vs_Solo = -0.00035` (airtight safe!), `N_PerLayer_vs_Flipped = -0.00898*`, `Joint_PerLayer_vs_PerToken = -0.00084` (tie).
>      - **Key scientific takeaway:** With zero domain labels, the simplex switchboard learned a nearly depth-uniform `~67.6% Q→N / 25.8% N→Q / 6.7% OFF` split (modest organic spread `maths 0.701 / code 0.696` vs `zh 0.659 / en 0.660`), starving the smaller `N → Q` channel so `AlwaysOn_Bi` strictly beat `Arbiter_PerLayer` on joint loss (`+0.00332 [+0.00056, +0.00594]`). `Q → N` and `N → Q` are complementary, not mutually exclusive. Speaker head: `61.4%` acc (`2.43750` vs raw-entropy `2.43477` b/t).
> 2. **Full 23-Stage (47-Layer) Coupled + Hybrids A/B/C/D + Freeform Conductor (`blammoe/pilot/coupled23_lam_30b.py`, `scripts/pilot_coupled23_lam_30b.py`, `results/coupled23_lam_30b/coupled23_lam_30b_{summary.json,ckpt.pt}`):**
>    - ONE unified pure-geometric LaM (`20,071` trainable params, ZERO domain labels) mediating all 47 active MoE layers (`23` N + `24` odd Q) via precomputed 9-band disjoint ridges (`ridges_moe_band.pt`), trained 160 Phase-1 steps (`best_phase1_step=160`) + 40 Phase-2 REINFORCE Conductor steps (`K=4`), evaluated across 10 arms on untouched `sealed_v2`:
>      - `Coupled23_Staggered_Q` (Hybrid A, Q leads): Joint **`-0.00321 [-0.00544, -0.00091]*`**, **`N = -0.00427 [-0.00734, -0.00113]*`**, `Q = -0.00171`.
>      - `Coupled23_Carryover_B` (Hybrid B, 1-pass lockstep + `t-1` deep bands): Joint **`-0.00302 [-0.00542, -0.00038]*`**, **`N = -0.00401 [-0.00698, -0.00107]*`** (`94%` of `Staggered_Q` inside pure lockstep!).
>      - `Coupled23_Lockstep`: Joint **`-0.00288 [-0.00544, -0.00013]*`** (`N = -0.00233`, `Q = -0.00348`); `Staggered_N`: Joint `-0.00189` (`Q = -0.00322`); `Loopback_C` / `Adaptive_D` (`71.3%` trigger): `-0.00228` / `-0.00227` (no gain for `1.5×` compute).
>      - `Coupled23_Freeform_Conductor`: REINFORCE organically converged to **`QQQQQQQQQNNNNNNNNN`** on all 5 domains (`N = -0.00390 [-0.00672, -0.00101]*` vs `RandomSchedule +0.00086`; `Q = +0.00115`, joint `-0.00151`).
>      - **Honest caveat:** Conservative gates (`0.0055 / 0.0063`) leave `Joint_Lockstep_vs_WrongPartner = -0.00074 [-0.00315, +0.00183]` (null; `Joint_WrongPartner_vs_Solo = -0.00214`), and 2-pass `AlwaysOn_Bi` (`-0.01417*`) stays `4.4×` stronger.
> 3. **7-Mode Live Chat Dropdown & Dual-GPU HTTP/SSE Smoke Test PASSED (`blammoe/chat/*`, `scripts/nemoqwen_chat.py`, `tests/test_chat_ui.py`):**
>    - Added `--arbiter-ckpt`, `--arbiter-mode`, and `--coupled23-ckpt` so ONE live session loads ALL 7 dropdown modes (`nq`, `qn`, `bi`, `arbiter`, `coupled`, `coupled23`, `freeform`), with dynamic per-event active layers/slots/band-vs-cum spine drawing, live Arbiter directional ratios, and live Conductor schedule traces.
>    - Live dual-GPU smoke test (`GPU 0` + `GPU 1`): `66.0s` startup, verified all 7 directions in `/api/info`, streamed cleanly on `arbiter` (`0.37 tok/s`, `p=0.76/0.20/0.04`), `coupled23` (`0.86 tok/s`, 47 active layers), and `freeform` (`0.89 tok/s`, `QQQQQQQQQNNNNNNNNN`), cleanly released both GPUs to `14 MiB`.
>    - **Round-9 Independent Dual-Model Read-Only CPU Audits (`review_20261203_r9_{codex,claude}.md`):** Claude Opus returned a CLEAN PASS (verified every JSON number, Rule 8, `prev_bands` zeroing, XSS); Codex caught a live-chat Rule-7 edge case during pending partial UTF-8 bytes in `_lane_arbiter`/`_lane_coupled`/`_lane_coupled23`, fixed via `step_inject = inject and (not pending)` + skipping `prev_bands` updates while `pending`, plus `--ridges-band` / `--ridges-band-qn` CLI flags and documenting within-batch roll wrong-partner clustering.
> - **Hardware (2× CMP 170HX):** **GPU 0 (`08:00.0`) = CMP 170HX (65 GB)**, **GPU 1 (`09:00.0`) = CMP 170HX (65 GB — both cards cleared by user on 2026-12-03 evening; ran cool at 48–56°C)**, **GPU 2 (`42:00.0`) = desktop RTX 3060 Ti (8 GB — NEVER TOUCH GPU 2!)**. Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=""` for CPU/pytest.

**Older prompt (2026-12-03 evening — Attack 1 Simultaneous Coupled `Q ⇄ LaM ⇄ N` + 3-Hop Ping-Pong, Attack 2 Backbone-Free Expert Decoupling Toy + 30B, Live 1-Pass Coupled Chat Mode, Standalone `docs/results-30b.md` & Spec Alignment Wrap-Up):**
> Resume BLaMMoE: read [`docs/results-30b.md`](results-30b.md) (standalone 30B results & Spec-vs-Reality scorecard) and `docs/HANDOFF.md` entries below. Verified 2026-12-03 afternoon/evening milestones added on top of the 2026-12-03 morning state (`5688263`):
> 1. **Attack 2 — End-to-End Backbone-Free Cross-Model Expert Decoupling (ZERO Donor Backbone at Inference) — Clean Null + Reservoir Discovery:**
>    - **Toy 3-Seed Size Ladder (`blammoe/toy/decouple.py`, `scripts/toy_decouple.py`, `results/toy_decouple/toy_decouple_dmid32_summary.json`):** Backprop through frozen foreign SwiGLU experts via a nonlinear `DecoupledExpertLaM` beats `Solo`, `Permuted`, and the routerless `Bypass` MLP (`same_tok mixed_e2e`: `-0.06348*` vs Solo, `-0.07761*` vs Permuted, `-0.00709*` vs Bypass; `cross_tok char→BPE mixed_e2e`: `-0.06005*` vs Solo, `-0.07817*` vs Permuted, `-0.00604*` vs Bypass; note Toy `Bypass` uses `learned_router=False` so it has fewer trainable params than `Live`/`Random`) — **yet ties same-domain `CodeExperts` (`+0.00043` / `-0.00023`) and LOSES to isotropic `Random_Experts` by `+0.02126*` / `+0.01353*` bpc!** Exposes the **frozen random-feature reservoir trap** (Extreme Learning Machine effect); `zeroshot_align` (donor-backbone-assisted code alignment during training, backbone-free at inference, `same_tok_char_pair` only) hurts prose severely across all arms (`+0.36769*`).
>    - **30B 6-Layer Cascaded `Q36..41` inside `N29..40` (`blammoe/pilot/decouple_30b.py`, `scripts/pilot_decouple_30b.py`, `results/decouple_30b_lean/decouple_30b_summary.json`, ZERO Qwen 48L backbone):** Extracted ONLY Qwen3-30B's 6 peak-band 4-bit MoE blocks (`Q36..41`) + 6 matched-std 4-bit `Random_MoE` blocks (`17.77 GB`), deleted Qwen's backbone, and loaded Nemotron-30B (`38.79 GB`). Step-0 WP4 alignment hit `56.0%–60.3%` top-8 routing overlap (`~10×` chance; `u R² = 0.175–0.245`), yet both `rank=32` (3.54M params, val `+0.013 → +0.053` nats) and lean `rank=8` (exact 987,569-param parity across `Live`, `Random_MoE`, and `Bypass`, full untouched 5-domain `sealed_v2`, 4,500 tokens, 750 docs) are clean nulls: **`Live_vs_Solo = +0.01211 [+0.00385, +0.02025]` (worse\*)**, tying `RandomMoE (-0.00228 [-0.00737, +0.00295])`, `Bypass (+0.00293 [-0.00440, +0.01039])`, and `Permuted (-0.00481 [-0.01248, +0.00316])`. Confirms both models need their own backbones running side by side.
> 2. **Attack 1 Stage 2 — True Simultaneous Closed-Loop 3-Stage `CoupledStageLaM30B` + Live 1-Pass Chat Visualizer (`blammoe/pilot/coupled_lam_30b.py`, `scripts/pilot_coupled_lam_30b.py`, `results/coupled_lam_30b/coupled_lam_30b_summary.json` & `coupled_lam_30b_ckpt.pt`):**
>    - ONE shared 2-layer Latent Attention Core (**69,702 params**, `d_proj=0` `geom_only`) mediating BOTH frozen 30B models simultaneously across `Q17 ⇄ N20`, `Q35 ⇄ N36`, `Q41 ⇄ N43` in ONE pass on full untouched 5-domain `sealed_v2` (750 docs, 4,500 `N` tokens, 4,203 exact byte-aligned `Q` tokens):
>      - BOTH directions have statistically significant pooled contrasts vs wrong-partner controls (`5/5` domain point estimates negative, `2/5` domain CIs strictly < 0 each): **`N_Coupled_vs_WrongPartner = -0.01069 [-0.01552, -0.00562]*`** (`zh -0.01585*`, `maths -0.01496*`) and **`Q_Coupled_vs_WrongPartner = -0.01021 [-0.01594, -0.00483]*`** (`de -0.02243*`, `en -0.01416*`).
>      - Vs solo: `N_Coupled_vs_Solo = -0.00548 [-0.01081, +0.00003]` (`N_Uncoupled = -0.00606*`), `Q_Coupled_vs_Solo = +0.00229 [-0.00472, +0.00870]` (null; `de -0.00694`), and **`Coupled` cleanly ties `Uncoupled`** on both sides (`N +0.00057`, `Q +0.00148`). *(Caveat: validation checkpoint selection over 300 steps picked step 75 (`val_every=75`), where flat gates mean wrong-partner hurts `+0.005–0.013` b/t vs solo.)*
>    - **Live 1-Pass Coupled Chat Visualizer Verified on GPU 0 (`--allow-same-gpu`):** `scripts/nemoqwen_chat.py --config configs/pilot_qn.yaml --direction coupled --coupled-ckpt results/coupled_lam_30b/coupled_lam_30b_ckpt.pt --gpu-q 0 --gpu-n 0 --allow-same-gpu` loaded both 30B models + `CoupledStageLaM30B` on one 65 GB GPU and streamed fluent 10-token SSE output at **`0.78 tok/s`** with all 6 coupled gates active (`bridge_nq {20: 0.1165, 36: 0.0689, 43: 0.0758}`, `bridge_qn {17: 0.0185, 35: 0.1454, 41: 0.1009}`).
> 3. **Attack 1 Stage 1 — 30B 3-Hop Simultaneous Ping-Pong (`Q → LaM → N → LaM → Q`, `blammoe/pilot/pingpong_30b.py`, `scripts/pilot_pingpong_30b.py`, `results/pingpong_30b_s42_v{4,5,6}/pingpong_30b_summary.json`):**
>    - Split-composition scope boundary (same protocol as `pilot_split_compose_30b.py`): each frozen specialist memorizes its own complete isolated private table (Hop 1 all 576 codenames → `b1`; Hop 2 all 144 natural `T_N(b1)`; Hop 3 all 576 natural `G_Q(b2, op)`; historical `v4–v6` specialist convergence checks evaluated `b_test` while memorizing all rows, cleaned up post-audit to check `all` rows), while **`UNSEEN_B` (`b_test`, 24 bridges) is strictly held out from the cross-model translators** trained only on `b_train` (108 bridges, zero `b_test`/`G_Q`). All 11 baseline/negative controls have point estimates near chance (`3.1%–4.9%`, 95% CIs include `3.85%`).
>    - **Discovery — Compositional Interaction-Shortcut Bottleneck:** In `v4`, a zero-shot Nemotron `L33` `(c1, a1)` linear probe evaluated on Exchange-1 predictions from Qwen Hop 1 hit `34.38%` routed / `46.88%` resid yet `0.00%` live Hop 2 top-2 because Nemotron Hop 2 cheated on pairwise token interactions (`h_int`). Adding strictly model-internal additive interaction dropout (`v5`, script defaults `--hop2-add-prob 0.70 --hop3-add-prob 0.70`, no Nemotron `L40` aux loss) + Qwen-only `L39` aux logit-lens loss unlocked live 2-hop cross-model execution of Nemotron's private random bijection `T_N`: **`17.71%`** (`routed_only`), **`18.75%`** (`resid`), and **`19.79%`** (`SharedBidirectionalLaM30B` seed 2; `~25–28×` over `1/144` chance!).
>    - **Multi-Hop Attenuation Law (`v5`):** Full 3-hop chaining compounds two-bridge attenuation (`PingPong_Linear_Resid_Ref = 7.81% [4.2%, 12.2%]` strictly above `3.85%`; routed-only `5.99% [3.4%, 9.1%]`, `Chained 6.25% [3.4%, 9.6%]`; `SharedLaM 3.38%` on `UNSEEN_B`, `10.65%` on `seen_b`; **`v6`** via `--hop2-mid-aux --hop2-add-prob 0.60 --hop3-add-prob 0.50 --hop3-steps 1000` added Nemotron `L40` aux loss, lifting `Hop3_Oracle` to `78.91%` and `nemo_hop2_resid` to `70.83%`, but dropped `Live Hop 2` to `5.21%–10.42%` and 3-hop stayed `5.21%–6.25%`).
> 4. **Docs & Repo Alignment:** Added standalone [`docs/results-30b.md`](results-30b.md) (with Spec-vs-Reality scorecard), refreshed [`README.md`](../README.md) & [`docs/glossary.md`](glossary.md), added historical context banners to stale Oct/Nov docs (`workplan.md`, `architecture.md`, `model-selection.md`, `pilot-plan.md`), passed full CPU pytest (`410` unique tests, `0` failed), and addressed every finding from Round-8 independent read-only Codex (`review_20261203_r8_codex.md`) + fresh-context internal audits.
> - **Hardware note (thermal caution on GPU 1):** **GPU 0 (`08:00.0`) = CMP 170HX (65 GB)**, **GPU 1 (`09:00.0`, lower slot, SN `1322421001033`) = CMP 170HX (65 GB — one fewer fan; keep idle on hot days unless user approves!)**, **GPU 2 (`42:00.0`) = desktop RTX 3060 Ti (8 GB — NEVER TOUCH GPU 2!)**. Both 4-bit 30B models fit simultaneously on GPU 0 (`~40.3 GB` inference / `--allow-same-gpu`). Always use `CUDA_VISIBLE_DEVICES=""` for CPU/pytest.

**Older prompt (2026-12-03 morning — Bidirectional Live Chat, Disjoint `moe_band` 3-Seed Proof, 3-Seed Dual Translator, 3-Seed Multi-Token Persistent-State Training, Verifiable Multi-Token GRPO RL, Refreshed Public `README.md`, Round-7 Audit):**
> Resume BLaMMoE: read `docs/HANDOFF.md` entries for 2026-12-02 / 2026-12-03 (incl. Round-7 independent CPU audits `review_20261203_r7_{codex,claude}.md`). Verified overnight milestones added on top of the 2026-12-02 evening 5-world split-composition + `geom3s` state:
> 1. **Disjoint Depth-Band (`moe_band`) vs Cumulative (`moe_cum`) 3-Seed Investigation (`pilot_latent_dt_scale.py --family moe_band`, `latent_dt_scale_{band3s,band3s_qn}_summary.json`, `scripts/analyze_overnight_r7.py` → `{paired_band_vs_cum_3s,band_ridge_r2_table}.json`, `sealed_v2` 4,500 tokens, 750 source clusters):**
>    - **Disjoint $R^2$ geometry (`band_ridge_r2_table.json`) IS depth-matched** (`N1–3 → Q0–1` `0.208–0.242`, `N6–27 → Q2–7` `0.249–0.307`, `N29–47 → Q36–41` `0.267–0.296`, `N49/51` norm outliers), yet end-to-end CE transfer STILL routes overwhelmingly onto deep pre-vocab bands across all receiver layers:
>      - **`Q → N` (`band3s`, 3 seeds):** `XXS` (`28.8k`) **`-0.01664 [-0.02410, -0.00918]`** (`3/5` domains CI < 0: `code -0.0194*`, `maths -0.0203*`, `zh -0.0344*`; `real-dm = -0.01605*`, `real-wr = -0.01728*`, `wr-base = +0.00064 [-0.00406, +0.00576]`, `DEF = 2/3`, `pw = +2.26%`, `eff_slots = 1.45`, **`92.3%`** on `Q36–41`, `23/23` layers in `3/3` seeds); `L_geom` (`1.20M`) **`-0.01641 [-0.02397, -0.00857]`** (`3/5` domains CI < 0; `wr-base = +0.00653 [-0.00285, +0.01794]`, `DEF = 3/3`, `pw = +2.18%`, `eff_slots = 1.37`, **`92.4%`** on `Q36–41`).
>      - **Exact paired `moe_band − moe_cum` (`paired_band_vs_cum_3s.json`, `base_max_abs_diff = 0.0`, raw = own-base):** `XXS` **`+0.00418 [+0.00035, +0.00790]`** (`3/3` seeds favor `moe_cum`; `moe_band` recovers `79.9%` of `moe_cum`); `L_geom` `+0.00461 [-0.00041, +0.00947]` (`78.1%`). Early Nemotron layers already have their own lexical features, so CE rewards novel deep pre-vocab semantics (`Q36–41`), while `moe_cum` captures the extra `~20%` by bundling `Q0..Q35` into that winning slot.
>      - **`N → Q` (`band3s_qn`, 3 seeds):** All 24 Qwen receiver layers focus on Nemotron's deep pre-vocab bands (`XXS`: `N35–40` `51.9%` `24/24`; `L_geom`: combined two-band share `N28–34` `38.0%` + `N35–40` `55.3%` = `93.3%`, with `N35–40` winning seeds 0 & 2 and `N28–34` winning seed 1; final tail bands `N41–45` `1.3%`, `N46–51` `1.6%`), while splitting `moe_cum` drops `N → Q` pure-geometric gain to a null (`XXS -0.00157 [-0.00489, +0.00202]`, `L_geom -0.00184 [-0.00494, +0.00130]`, `0/5` domains, `DEF = 0/3`).
> 2. **3-Seed Dual/Combined Translator (`XXS` 28.8k + `L_geom` 1.20M, `scripts/pilot_dual_translator.py`, `dual_translator_3s_summary.json`, same-path `lt.eval_translators`, `Q → N` `sealed_v2`, `base = 2.48083`):**
>    - All arms evaluated in the exact same single-position clean-past batches (fixing Opus I5): `XXS` **`-0.01886 [-0.02689, -0.01077]`** (`3/5` domains), `L_geom` **`-0.01877 [-0.02852, -0.00927]`** (`2/5` domains), **`Dual50`** (50/50 in-backbone convex residual blend, ONE Nemotron pass): **`-0.01983 [-0.02865, -0.01097]`** (`3/5` domains: `code -0.0217*`, `maths -0.0235*`, `zh -0.0375*`; `wr = +0.00035 [-0.00330, +0.00372]`), beating both `XXS` and `L_geom` on `3/3` seeds while paired 95% CIs still cross zero (`Dual50 − XXS = -0.00097 [-0.00320, +0.00123]`, `Dual50 − L_geom = -0.00106 [-0.00299, +0.00085]`). Naive additive summing (`DualAdd`) hurts significantly relative to `XXS` (`+0.03127 [+0.01599, +0.05019]`) and `L_geom` (`+0.03118*`; vs base `+0.01241 [-0.00765, +0.03514]` crosses zero).
> 3. **3-Seed Multi-Token Persistent-State Training (`scripts/pilot_multitoken_persist.py`, `multitoken_persist_summary.json` + `multitoken_persist_offset_ci.json`, `L = 24` consecutive Rule-7 tokens across `fit=250 / val=75 / seal=150` windows = `3,600` sealed tokens, paired-source wrong-donor clusters):**
>    - *Alignment caveat (Opus I1):* Spans use closed-end full-window donor alignment (which can lag live chat's prefix re-tokenization), so `SinglePos_*` is evaluated OOD on *both* persistence and donor alignment; live-chat-matched prefix re-tokenization remains a follow-up.
>    - Pooled across all 3,600 persistent tokens: `SinglePos_XXS` stays positive (**`-0.01459 [-0.02478, -0.00507]`**, `wr = +0.00213 [-0.00364, +0.00803]`), `SinglePos_L_geom` is `-0.01059 [-0.02177, +0.00069]`, **`Persist_XXS_FT`** reaches **`-0.01494 [-0.02412, -0.00638]`** (pooled tie vs `SinglePos_XXS`: `-0.00035 [-0.00329, +0.00209]`; beats wrong donor by **`-0.01764 [-0.02623, -0.00891]`**, `wr = +0.00270 [-0.00232, +0.00785]`, while `vs_dm = -0.00664 [-0.01415, +0.00112]` crosses zero; `code -0.0200*` and `maths -0.0278*` CI < 0), and **`Persist_XXS_Scratch`** (350 steps from scratch) reaches **`-0.00813 [-0.01443, -0.00208]`**, strictly beating its matched scratch constant-donor control **`Persist_Const`** (`+0.00008 [-0.00412, +0.00403]`, note `Persist_Const` is matched to `Scratch`, not pretrained `FT`) by **`-0.00822 [-0.01266, -0.00361]`** (`wr = +0.00098 [-0.00405, +0.00551]`).
>    - *Descriptive offset curves (`multitoken_persist_offset_ci.json`, 4-token bucket CIs all cross zero; no `SinglePos_at_t` control):* `SinglePos_XXS` point estimates move from `t0–3 = -0.0140 [-0.0390, +0.0078]` to `t20–23 = -0.0043 [-0.0287, +0.0216]` (`drift = +0.0098 [-0.0203, +0.0408]`), `Persist_XXS_FT` from `-0.0156` to `-0.0081` (late `FT − SinglePos = -0.00379 [-0.01633, +0.00440]`), and `Persist_XXS_Scratch` shows no net endpoint decay (`t0–3 = -0.0055`, non-monotonic midpoint `t8–15 = -0.0027`, `t20–23 = -0.0062`, `drift = -0.0007 [-0.0210, +0.0203]`).
> 4. **Verifiable Multi-Token Translator GRPO RL (`scripts/pilot_translator_rl.py`, `translator_rl_grpo_summary.json`, Chinese-worded 2-step arithmetic `a * b ± c`, 1 seed, `n_train=128 / n_val=48 / n_seal=96`, `steps=64, group_size=6`, exact on-policy `temperature=0.80, top_p=1.0`, paired problem-level bootstrap CIs, `Qwen3_solo = 78.1%` vs `Nemotron_solo = 57.3%`, `+20.8 pp` gap):**
>    - **Clean NULL on discrete exact arithmetic accuracy (after fixing Codex R7 sampling/scoring mismatch & excluding few-shot exemplars):** Across `31` non-skipped `GRPO_Real` updates (`35` for `GRPO_Const`), neither arm improved over step-0 `Init_XXS` on `val (n=48)` (`best_step=0`: `GRPO_Real` `60.4%–62.5%`, `GRPO_Const` `54.2%–58.3%`). On untouched `sealed_test (n=96)`: `GRPO_Real = 57.3%` (`+0.00% [-5.21%, +5.21%]` vs `Nemotron_solo 57.3%`, `+0.00%` vs `Init_XXS 57.3%`, `+1.04% [-4.17%, +6.25%]` vs `GRPO_Const 56.2%`, `-1.04% [-5.21%, +3.12%]` vs `GRPO_Real_wr 58.3%`; note the wrong-donor safety anchor uses the same prompt-end construction as eval). Hypothesis for follow-up: flipping discrete exact answers may require larger RL budgets and/or unfreezing/replacing the frozen general-purpose WP4 ridge projections (here `XXS` injects `g · (p_mix − x)` at `g ≈ 0.025`).
> 5. **Live Dual-GPU Bidirectional Chat (`Q ⇄ N`) + Disjoint `moe_band` Support (`blammoe/chat/*`, `scripts/nemoqwen_chat.py`, `tests/test_chat_ui.py`):**
>    - Supports `nq`, `qn`, and parallel dual-GPU `bi` (`confidence` / `alternate` speaker policies, per-speaker token coloring, `moe_cum` and disjoint `moe_band` bracket arcs, `DualModelChatEngine.from_bridges` `family` propagation fix + regression test).
>    - **Live Dual-GPU Bidirectional `moe_band` HTTP/SSE Smoke Test PASSED** (`49s` load, `/api/info` confirms `family="moe_band"` on both `nq` and `qn`, clean 10-token streams on `nq`, `qn`, and `bi` with `speakers={'n', 'q'}`, GPUs cleanly freed to `14 MiB`).
> - **Hardware (2× CMP 170HX):** Always verify via `nvidia-smi` and set `CUDA_DEVICE_ORDER=PCI_BUS_ID`:
>   **GPU 0 (`08:00.0`) = CMP 170HX (65 GB)**, **GPU 1 (`09:00.0`) = CMP 170HX (65 GB)**,
>   **GPU 2 (`42:00.0`) = desktop RTX 3060 Ti (8 GB — NEVER TOUCH GPU 2!)**. `CUDA_VISIBLE_DEVICES=""` for CPU/pytest.

**Older prompt (2026-12-02 evening — 5-World 30B↔30B Split-Composition + Rule-8 Proof, 3-Seed Pure-Geometric `LatentDecisionTransformer`, Live 30B Dual-GPU NemoQwen Chat + Expert Visualizer, Round-6 Audit):**
> Resume BLaMMoE: read `docs/HANDOFF.md` entries for 2026-12-01 / 2026-12-02 (incl. Round-5 `review_20261202_r5_{claude,codex}.md` and Round-6 `review_20261202_r6_{codex,claude}.md`). Short version of the verified state on `audit-fixes`:
> 1. **5-Independent-World 30B↔30B Split Compositional Super-Additivity + Rule-8 Channel Decomposition (`w=42, 101, 202, 303, 404` — 120 independent held-out unseen bridges, 1,920 unseen queries; chance `3.85%`, uniform CE `4.700` bits; `results/split_compose_30b*/confirm_w*_summary.json` + `w42` `rule8_decomposition_and_cluster_ci.json` / `split30b_param_scale_summary.json`):**
>    - **Scope boundary (explicit):** Donor A (`Qwen3-30B-A3B-Base`) memorizes 576 orthogonal 2-word codenames via dense SwiGLU adapters on `L40..47` (zero `G_B`); Receiver B (`Nemotron-3-Nano-30B-A3B-Base`) memorizes its private random 26-way table `G_B` across all 144 natural `(color, animal)` pairs strictly in `L43..51` after full-attention block `L42` (zero codenames; Mamba2 layers `44,46,48,50` still carry prompt SSM state). Translators align Donor A codename activations to Receiver B natural `L42` states strictly on the `108` `b_train` bridges (zero `G_B`, zero `b_test`, zero text at inference; temp `T` fitted on disjoint `b_val`; trivial text relay scores ~100%, so latent transfer recovers ~21% of text-relay ceiling).
>    - **Rule-8 Channel Decomposition (5/5 independent worlds):** Frozen unmodified Qwen3-30B routed-MoE readout alone (`WP4_RoutedExpertsOnly`: **`17.86% ± 3.65%`**, `cal_CE = 4.128`) recovers **`94.4%`** of `WP4_Combined` accuracy (`19.01% ± 4.18%`, mean of 5 world ratios `86.5%–100.0%`; ratio of pooled means `94.0%`; console-verified same-pass `w101` `ro+ad` vs `cb` `median_abs = 0.00195, rel_l2 = 2.33e-3`) and beats dense adapter-delta readout alone (`WP4_AdapterDeltaOnly`: `8.28% ± 1.45%`, `cal_CE = 4.610`) by **`+9.58 pp` (`t = +7.00`, `5/5`), `-0.482 cal bits` (`t = -5.88`, `5/5`)**. *(Caveat: routed-only and adapter-only are separate ridge fits summing to `26.1% > 19.0%`, and at `L41..47` frozen routed experts read a residual stream written by earlier `L40..46` adapters — this establishes the routed-MoE output channel carries the transferable signal, not where the facts were originally injected.)*
>    - **Latent Transformer beats deterministic linear ridge on 5/5 independent worlds:** **`LatentTF_L_RoutedOnly` (`5.58M`, 6L):** **`21.30% ± 3.34%`**, **`cal_CE = 3.970`** (`+3.44 pp, t = +7.11; -0.158 cal bits, t = -9.64, 5/5` vs `WP4_RoutedExpertsOnly`); **`LatentTF_M_RoutedOnly` (`1.76M`, 4L):** **`21.11% ± 3.74%`**, **`cal_CE = 3.980`** (`+3.25 pp, t = +4.22, 5/5`). Both crush all output ensembles, pre-LoRA/wrong-donor controls, and task-only E2E: `SoloPoE_gate` (`5.02%`, `5/5`), `LateFusion_OracleBridge` (`3.08%`, `t = +13.38, 5/5`), `WP4_PreLoRA_L39` (`4.58%`), `WP4_WrongDonor` (`3.49%`; `w42` used `cum_moe` basis), `LatentTF_WrongDonor` (`3.42%`; 4L on `w42`, 6L on `w101..404`), and capacity-matched `Bus_E2E_TaskOnly_MatchedBudget` (`2.90% ± 0.39%` on `w101..404`, 2 seeds/world vs 3 seeds/world for `LatentTF_M`: `+17.59 pp, t = +9.57, -0.686 cal bits, t = -12.77, 4/4`).
> 2. **3-Seed `Q → N` & 1-Seed `N → Q` Pure-Geometric `LatentDecisionTransformer` (`geom_only=True`, `pilot_latent_dt_scale.py`, `latent_dt_scale_{geom3s,geom_qn}_summary.json`):**
>    - Removing learned raw `2048`/`2688` donor/receiver linear projections (keeping donor `log rms`/`mean abs`, donor confidence, and frozen WP4 ridge geometric cues `[cos, log_nr, rel_d, log_x]`) reduces wrong-donor memorization across a 42× parameter range (`28.8k` → `1.20M`) on `Q → N` (`sealed_v2`, 3 seeds; val early-stopping still selects `best_step = 400..1200`):
>      - **`XXS` (`28,776` params):** **`-0.02082 [-0.02919, -0.01300]`** (`3/5` domains CI < 0: `zh -0.0435*, maths -0.0228*, code -0.0213*`), `wr = -0.00054`, `DEF = 3/3`, `pw_adopt = +3.97%` (`3/3` CI > 0). Vs raw 430k `latent_dt_4L` (`-0.01466`; `0.00179` b/t bf16 base drift): clean CE `-0.00616 [-0.01177, -0.00057]` delta-vs-own-base but `-0.00436 [-0.00966, +0.00115]` raw (crosses 0), while wrong-donor safety holds either way (`-0.02003*` own-base / `-0.01824*` raw, driven mostly by seed 2). Vs 37k `vgru_vertical` (`-0.0231`): clean CE tie (`+0.00233` own-base / `+0.00200` raw) and strictly safer on wrong-donor either way (**`-0.01174*` own-base / `-0.01207*` raw**).
>      - **`L_geom` (`1.20M`):** **`-0.02102 [-0.03085, -0.01145]`**, `wr = -0.00189` (`-0.01308*` vs `vgru_vertical`), `DEF = 3/3`, **`pw_adopt = +4.40%`** (`3/3` CI > 0) — flat CE plateau vs `XXS` (`-0.00020 [-0.00355, +0.00277]`). Vertical self-attention (`XXS` vs `XXS_reset`): clean CE null (`+0.00104`), `wr` crosses zero (`-0.00324 [-0.01052, +0.00151]`), `dm` strictly safer (`-0.00510*`), `pw_adopt` higher `3/3` (`+3.97%` vs `+3.08%`).
>    - Reverse `N → Q` (Qwenotron, 1 seed descriptive): `M_geom` (`-0.00446 [-0.00780, -0.00077]*`, `5/5` domains negative, `DEF=False`) and `L_geom` (`-0.00378*`, `DEF=False, pw=-0.44%`) lower CE with flat `mean_gate = 0.0071–0.0073` across `real/dm/wr`; `XXS` (`-0.00326`) is the only `DEF=True` tier (`pw +0.88% [-0.12%, +1.92%]`). Simpler direct-`conf` `vgru_vertical` (`-0.00862*`) and `indep_conf_fixed` (`-0.00938*`) still beat `M_geom` (`+0.00539*` / `+0.00580*` seed-0 own-base paired; `0.0042–0.0049` subtracting 3-seed means).
> 3. **Two-Regime Parameter-Scaling Contrast:** Full vector translation (`2048 → 2688`, `w=42`, 3 seeds) shows a descriptive inverted-U (`218k 14.7%` clearly lower; `XS..XL` bridge-cluster CIs overlap, peaking at `L 5.58M 24.4%` vs `XL 13.3M 22.0%`), whereas WP4-aligned gating on `21k` fit tokens (`latent_dt_scale_{low,high,geom3s}`) plateaus once raw projections are removed (`28.8k`–`1.20M` all `~ -0.021` b/t).
> 4. **Live NemoQwen Chat Interface + Real-Time Dual-Model Expert Visualizer (`blammoe/chat/*`, `scripts/nemoqwen_chat.py`, `tests/test_chat_ui.py` — `37 passed`, Round-6 Codex + Opus audit fixes applied):**
>    - **Live 30B Dual-GPU Smoke Test PASSED** (`Qwen3-30B-A3B` on GPU 0 `19.40 GB` + `Nemotron-3-Nano-30B-A3B` on GPU 1 `23.22 GB` + `L_geom` `1.20M`, loaded in `47s`, `~1.0 tok/s`): verified `/api/info`, `/api/chat/stream` (`compare`: `solo` vs `merged` + multi-turn `persistent`), live 48×128 top-8 Qwen3 + 23×128 top-6 Nemotron routed expert telemetry, 23-layer translator gates & 9-slot attention weights, `/api/usage`, `/api/history`, `/api/clear`, and clean GPU release (`14 MiB`). *(Note: default `--arm XXS` loads 1-seed `low` `XXS`; pass `--arm L_geom` / `--arm M_geom` or `--arm XXS --ckpt-file latent_dt_scale_geom3s_ckpt.pt` for 3-seed `geom3s` weights.)* Run with:
>      `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u scripts/nemoqwen_chat.py --config configs/pilot_qn.yaml --arm L_geom --gpu-q 0 --gpu-n 1`
> - **Hardware (2× CMP 170HX):** Always verify via `nvidia-smi` and set `CUDA_DEVICE_ORDER=PCI_BUS_ID`:
>   **GPU 0 (`08:00.0`) = CMP 170HX (65 GB)**, **GPU 1 (`09:00.0`) = CMP 170HX (65 GB)**,
>   **GPU 2 (`42:00.0`) = desktop RTX 3060 Ti (8 GB — NEVER TOUCH GPU 2!)**. `CUDA_VISIBLE_DEVICES=""` for CPU/pytest.
> - **Recommended Next Steps:** (1) Persistent multi-token fused-state fine-tuning of `XXS`/`L_geom` (closing the single-position train vs multi-token live-chat OOD gap) + optional `--direction qn` (Qwenotron) / `vgru_vertical` loader in `nemoqwen_chat.py`; (2) Scale `fit` tokens beyond `21k` if pursuing `>1M` natural-LM latent translators, or write up the full BLaMMoE paper/blog post!

**Older prompt (2026-12-02 morning, post-Round-5 Audit + 30B↔30B Split-Composition Super-Additivity + Rule-8 Decomposition + 30B 4L Latent Decision Transformer + Live Persistent-State Demo):**
> Resume BLaMMoE: read `docs/HANDOFF.md` entries for 2026-12-01 / 2026-12-02 (incl. Round-5 independent CPU audits
> `review_20261202_r5_{claude,codex}.md`). Short version of the 4 overnight milestones (all audited by both Claude Opus
> and Codex `gpt-6-luna`, with every blocker fixed and Rule-8 decomposition verified on GPU):
> 1. **30B↔30B Split Compositional Super-Additivity (`Qwen3-30B-A3B` ↔ `Nemotron-3-Nano-30B-A3B`, `results/split_compose_30b/{split_compose_30b_summary,rule8_decomposition_and_cluster_ci}.json`, 5 seeds, `UNSEEN_B = 384` queries across 24 held-out `(color, animal)` bridges, chance `3.85%`, uniform CE `4.700` bits):**
>    - **Scope boundary (explicit):** Donor A memorizes 576 orthogonal 2-word codenames via frozen `L40..47` SwiGLU adapters (zero `G_B`); Receiver B memorizes its private random 26-way table `G_B` on all 144 natural `(color, animal)` pairs strictly in `L43..51` after Nemotron's final full-attention block `L42` (zero codenames; note Mamba2 layers 44/46/48/50 still carry prompt SSM state, and Receiver B's `direct_op_b_test = 1.0` is an in-distribution table-recall sanity check, not a held-out test). Translators align Donor A codename activations to Receiver B natural `L42` states strictly on the `108` `b_train` bridges (zero `G_B`, zero `b_test`, zero text at inference; val temp `T` fitted on disjoint `b_val`).
>    - **Rule-8 Attribution Decomposition (`rule8_decomposition_and_cluster_ci.json`, exact 24-bridge cluster-bootstrap 95% CIs):**
>      - **`WP4 cum_routed_only` (100% frozen unmodified Qwen3-30B routed experts ONLY, ZERO dense adapter delta!):** **`22.66%` `[17.19%, 28.12%]`** (`5.9×` chance), **`cal_CE = 3.801` `[3.612, 4.000]`** (`raw_CE = 7.864`), Donor A linear probe **`92.71%`** (`routed_only_layer`: `22.66% [18.23%, 27.34%]`, `cal_CE = 3.790 [3.597, 4.006]`).
>      - **`WP4 cum_adapter_delta` (100% dense SwiGLU adapter delta ONLY):** **`8.33%` `[5.20%, 11.72%]`** (`cal_CE = 4.531 [4.412, 4.647]`, `raw_CE = 12.069`, probe `37.50%`; `adapter_delta_layer`: `10.42% [7.29%, 13.80%]`). Non-overlapping 95% bridge-cluster CIs prove Qwen3's frozen routed MoE experts carry ~93% of the combined `24.48%` `[19.27%, 29.43%]` transfer!
>    - **5-seed self-contained 4-Layer Activation-Space Latent Transformer (`LatentTF_4L_ZeroGB_RoutedMoE`, raw `h42_codename` + `cum_moe`):** **`23.44% ± 1.68%`**, **`cal_CE = 3.722 ± 0.049`** (`raw_CE = 7.82`), `seen_b = 50.93%`, zero-shot Nemotron `L42` probe `73.0%` — far above ALL output ensembles (`SoloPoE_gate` `4.01%/4.700`, `LateFusion_MLP` `4.43%/4.726`, `LateFusion_OracleBridge` `3.75%/4.721`), `WrongDonor` (`2.60%`), `PreLoRA_L39` (`3.96%`), and `AttnOnly` (`13.07%`, downstream echo), while matching deterministic `WP4_Linear_RoutedMoE` (`22.92%/3.781`, acc diff `+0.52%` ns, `cal_CE -0.058`, `seen_b +21.1` pts). *(Caveat: fixed `world_seed=42` across 5 translator seeds — use 24-bridge cluster CIs above; a trivial text relay scores ~100%, so latent transfer recovers ~23% of text-relay ceiling; fresh-world replication is a clean next step.)*
> 2. **30B 4-Layer Vertically-Causal `LatentDecisionTransformer` (`latent_dt_summary.json`, 430,280 params across all 23 Nemotron MoE layers, `sealed_v2`, 3 seeds):**
>    - Modest pooled CE gain: **`dt_real_vs_base = -0.01466 b/t [-0.02279, -0.00663]`** (`dt_const = +0.00032`, `dt_real_vs_const = -0.01498*`, `dt_real_vs_dm = -0.02135*`, `dt_real_vs_wr = -0.03414*`), pooled `DEF_SHIFT = 3/3` (`en` only per-domain) and `pw_adopt = +2.14% (3/3)`. Only pooled and `zh` (`-0.0345*`) CIs exclude zero; vertical self-attention ties `reset_vertical` (`+0.00027 [-0.00646, +0.00509]`), and historically trails 37k-param 2,500-step `vgru_vertical` (`-0.0231` b/t; approx paired diff `+0.0064 [+0.0012, +0.0115]` b/t).
> 3. **Toy Split-Composition v3 Calibrated-CE + 4L Latent Transformer (`toy_v3_calibrated_and_latent_tf.json`, 5 seeds, `UNSEEN_B` chance `3.125%`, uniform `5.000` bits) & v4 diagnostic:**
>    - `Bus_L2_CumMoE_Linear`: **`8.12% ± 1.39%`**, **`cal_CE = 4.922 ± 0.017`** (`raw_CE = 7.4–8.2`; `5/5` seed wins over `SoloPoE_gate` `4.96%/4.999`, `LateFusion_MLP` `3.36%/5.031`, `WrongDonor`, `CumAttn`; ~2σ at 128-label cluster level). `LatentTransformer_4L_Hybrid`: **`6.48% / 4.935`** (`seen_b = 44.12%`, probe `7.8%`); `LatentTransformer_4L_Pure` fails vs `SoloPoE_gate` (`5.04%/4.987`). Toy v4 (`split_compose_v4_summary.json`) is a confounded negative joint scale-up diagnostic (`d_model 128->96` + `8×8->12×12`).
> 4. **30B Dual-GPU Live Persistent-State Generation (`live_gen.py`, `pilot_live_latent.py`, `live_persistent_latent_dt_4L_s0.json`) — Exploratory Smoke Test:**
>    - Rule-7 float64 future-perturbation invariance (`<1e-6`) and persistent Mamba2/attention state propagation verified by unit tests for both `VerticallyCausalLatentTranslator` and `LatentDecisionTransformer`. Fixed `</s>` (id=2) EOS bug in `scripts/pilot_live_latent.py` after Opus B2; saved 10-prompt + 10-carwash run is strictly an exploratory smoke test (constant fit-mean matches non-zh `bpc_Q`, `bpc_N` favors `solo`, carwash shows no mode difference once truncated at `</s>`, and `persistent` is OOD vs single-position training).
> - **Hardware (2× CMP 170HX):** Always verify via `nvidia-smi` and set `CUDA_DEVICE_ORDER=PCI_BUS_ID`:
>   **GPU 0 (`08:00.0`) = CMP 170HX (65 GB)**, **GPU 1 (`09:00.0`) = CMP 170HX (65 GB)**,
>   **GPU 2 (`42:00.0`) = desktop RTX 3060 Ti (8 GB — NEVER TOUCH GPU 2!)**. `CUDA_VISIBLE_DEVICES=""` for CPU/pytest.
> - **Recommended Next Steps:** (1) Fresh-world (`world_seed=101`) confirmation of 30B↔30B split composition + matched-budget task-only E2E check; (2) Interactive conversational **NemoQwen / Qwenotron** prototype (dual-card live chat harness using the fixed `</s>` EOS stop + `vgru_vertical` / `latent_dt_4L` + persistent fused-state fine-tuning!).

**Older prompt (2026-12-01 night, post-Round-4 Audit + Stage 1b/2/2b + Leap B + Toy Split-Composition Super-Additivity):**
> Resume BLaMMoE: read docs/HANDOFF.md entries for 2026-11-30 / 2026-12-01 (incl. Round-2/3/4 independent CPU
> audits `review_20261201_{r3,r4}_{claude,codex}.md`). Short version: **We now have (1) airtight 24-seed
> bidirectional 5-domain routed-only MoE transfer between frozen `Qwen3-30B-A3B` and `Nemotron-3-Nano-30B-A3B` on
> shared `sealed_v2`, (2) decisive 30B Stage 1b/2/2b & Leap B control verdicts mapping the exact limits of LM
> perplexity ensembles and within-top-8 reweighting, AND (3) our first 5/5-seed proof of genuine super-additivity
> beyond ALL output ensembles (`SoloPoE`, `LateFusion_MLP`) on a zero-loophole Toy Split Compositional Two-Hop
> benchmark via 100% routed-only MoE translation:**
> - **Confirmatory 30B `sealed_v2` Bidirectional 5-Domain Routed-Only MoE Sharing (`multidomain_v2_{nq,qn}`):**
>   - `Q → N` (23 Nemotron MoE layers): `vgru_vertical` **`-0.0231 [-0.0325,-0.0142]`** b/t (`12/12` strict wins,
>     **`12/12` pass 3-seed pooled `DEF_SHIFT` & `adopt_on_partner_wrong` CI > 0** `+2.44%..+3.29%`).
>   - `N → Q` (24 Qwen MoE layers, routed-only excluding shared expert): `indep_conf_fixed` **`-0.0094 [-0.0141,-0.0047]`**
>     (`15/15` cells negative, `12/12` strict wins, `5/12` pooled `DEF_SHIFT`, `2/12` `adopt_on_partner_wrong` CI > 0).
>   - 3-seed residual decomposition (`zh2` & `maths2`): `cum_moe − cum_attn = -0.0302*..-0.0369*` b/t (`embed` null 3/3).
>   - Vertical GRU latent controller (`vgru_vertical` vs `vgru_reset`): clean CE null (`-0.0008` / `+0.0002`);
>     beats `indep_noconf` on `Q→N` wrong-donor safety (`-0.0107*`) while `vgru_vertical − vgru_reset` crosses 0.
> - **30B Leap A (Stage 1b/2/2b Exact First-Byte PoE on `sealed_v2`, `n=4,413`, 3 seeds) — Clean LM-Ensemble Ceiling:**
>   - Dynamic 8k-param `SoloPoE_gate` (`0.57786` bpb) crushes fixed 50/50 `SoloPoE` (`0.59319`) by `-0.01534*` bpb;
>     5-fold cross-fitted `LateFusion_cv` (`0.57902`) does not beat `SoloPoE_gate`. Beam-error bound (`max_beams=4`
>     vs `16` on 10 `sealed_v2` docs): `signed = -0.000044`, `max_abs = 0.000240` bpb.
>   - Solo-CE fusion shrinks `JS(N, Q)` (`0.05617 -> 0.05269`, `-6.2%`), hurts fixed 50/50 PoE (`+0.00252*`), and is
>     null vs `SoloPoE_gate` (`-0.00095 [-0.00418,+0.00247]`).
>   - Stage 2 (frozen MSE ridge PoE training) = null (`poe_real − poe_const = +0.00028 [-0.00185,+0.00245]`).
>   - **Stage 2b (end-to-end additive low-rank `x + g·U(GELU(V(h_Q)))`, ZERO MSE ridge, full `val=4,420`)**:
>     `add_poe_real` (`0.57573`) and conservative domain-labeled `add_poe_const` (`0.57599`) de-correlated `N` from `Q`
>     equally (`JS = 0.05732` vs `0.05728`), giving a clean null **`add_poe_real − add_poe_const = -0.00026 [-0.00372,+0.00287]`**
>     — settling "channel vs information" on naturalistic 30B LM perplexity.
> - **30B Leap B (Multi-Domain Per-Expert Selection, `multi_expert_summary.json`, 48 active Qwen slots -> 5 Nemotron hubs):**
>   - Clean null on within-top-8 per-expert ID reweighting (`C3_id_aware − C0_native = -0.0010 [-0.0064,+0.0042]`,
>     `C0 − C1_uniform = +0.0013`, `eid_top` Jaccard `0.1617`, all hiding CIs cross zero). Unsupervised `k-means(5)`
>     on Qwen expert IDs alone reached `65.7%` 5-domain purity (`zh 772/774`, `code 718/743`); routing-pattern-gated
>     `C4_cluster_ctrl` was strongest (`-0.0073*`, lowest `wr-base +0.0052`).
> - **BREAKTHROUGH — Toy Split Compositional Two-Hop Super-Additivity (`blammoe/toy/compose.py`, `results/toy_compose_v3`, 5 seeds, chance `3.125%`):**
>   - Two independently seeded grokked 6L MoEs (`Donor A` `97.1%` 2-hop, `fact_acc 100% -> 17.2%` under MoE ablation,
>     `cum_moe` bridge probe `36.3%` vs `cum_attn 0.39%`; `Receiver B` `92.4%` 2-hop, `L2` B-only bridge probe `96.7%`).
>   - On **16 held-out unseen `(b1, b2)` bridge pairs `test_unseen_b`** (where `G_B(b_test, op)` is an i.i.d. random
>     table frozen ONLY inside Receiver B's upper layers): **`Bus_L2_CumMoE_Linear` (100% routed-only MoE, zero `(b1, b2)`
>     supervision) hits `8.36% ± 1.29%`, winning `5/5` seeds against EVERY control** (`LateFusion_MLP` `3.36%` `t=+5.69`,
>     `SoloPoE_gate` `4.61%` `t=+6.14`, `WrongDonor` `3.48%` `t=+11.52`, `CumAttn` `3.55%` `t=+12.02`, `Resid` `5.31%`
>     `t=+8.78`, `Bus_MSE_Ridge` `4.26%` `t=+6.04`, all 4 `LeapC` arms `3.87%–4.53%`), with zero-shot B-only bridge
>     probe **`5.94%`** (up to `8.53%`, `b1=33%/b2=40%` with dropout; vs `0.00%` `MSE_Ridge` and `0.63%` `CumAttn`).
>     *(Caveat: uncalibrated CE is `7.62` bits vs uniform `SoloPoE_gate` `5.00` bits.)* On `test_seen_b` (unseen entities),
>     `Bus_EndToEnd_Nonlinear` hits `53.69%` vs `LateFusion` `29.38%` and `MSE_Ridge` `5.38%`. Direct backbone-free
>     `LeapC_LiveExpertInvoke` was cleanly falsified at toy scale (`4.06%`/`5.19%`, tied with random experts).
> - **Hardware (2× CMP 170HX):** Always verify via `nvidia-smi` and set `CUDA_DEVICE_ORDER=PCI_BUS_ID`:
>   **GPU 0 (`08:00.0`) = CMP 170HX (65 GB)**, **GPU 1 (`09:00.0`) = CMP 170HX (65 GB)**,
>   **GPU 2 (`42:00.0`) = desktop RTX 3060 Ti (8 GB — NEVER TOUCH GPU 2!)**. `CUDA_VISIBLE_DEVICES=""` for CPU/pytest.
> - **Next Rung (Climbing the Size Ladder per Round-4 Claude/Codex):**
>   Scale the verified split-compositional super-additivity recipe to 30B: inject synthetic private entity facts into
>   a frozen Qwen3-30B LoRA copy (Donor A) and test end-to-end low-rank routed-MoE transfer into frozen Nemotron-30B
>   (Receiver B) on compositional queries requiring Nemotron-only skills/transforms where `SoloPoE_gate` & `LateFusion`
>   are provably at chance — OR first push toy `test_unseen_b` from `8.4%` toward `>50%` via larger factorized bridge
>   coverage (`12×12`) + calibrated CE!

**Older prompt (2026-11-29):**
> Resume BLaMMoE: read docs/HANDOFF.md "START HERE", especially the 2026-11-29 code/ML review & repair
> entry (plus Opus 5.5's 2nd opinion in `results/pilot_qn/opus55_review.md`). Short version: on the
> existing cached 30B `probe_nq_zh2` features, (1) WP4 closed-form Ridge + CE refinement on post-norm
> Qwen final residuals (no hand-built spelling dictionary, no donor head) gives **-0.0235 [-0.0346, -0.0128]**
> (ridge) / **-0.0284** (CE refine; paired -0.0049 [-0.0090, -0.0011] over ridge) bits/token, passing
> temperature/mean-blend calibration (+0.0000) and mean-donor (-0.0701) controls, with fair fresh-vs-stale
> gap -0.024 (stale-fit ridge +0.0008); SVD truncation confirms the useful signal is high-rank (`rank 32`
> gives +0.0017, `rank 256` -0.0069, `full` -0.0235); (2) direct 1-scalar hidden-state injection
> (`x + 8.0 * evidence_carrier`, output-level additive logit bias) gives **-0.0843 [-0.1226, -0.0461]**
> (8x larger than `ProbeAdapter(d=32)`'s -0.0105, 70% of the logit bridge). Next: fresh mid-layer
> injection probe with downstream propagation (`x_ℓ += a·W·h` into Nemotron mid-layers using Qwen's
> routed-only slots, continuing through Nemotron's upper layers, on fresh held-out zh sources + larger
> maths). CPU first; verify current GPU PCI layout via `nvidia-smi` before any GPU job (as of 2026-11-29:
> index 0 = CMP 170HX at 08:00.0, index 1 = desktop RTX 3060 Ti at 42:00.0 — note this differs from the
> older 11-01 desktop-3090 note at line 567); don't push without asking.

**Older prompt (2026-11-11):**
> Resume BLaMMoE: read docs/HANDOFF.md "START HERE", the entries from "2026-11-10 night" to the end of
> the 2026-11-11 ones. Short version: the bus hands readers partner states that lag by a pre-token, and
> that staleness matters. Pilot: a fresh Qwen state through a built spelling dictionary gives Nemotron
> -0.12 bits/token on zh and -0.17 on maths (stale ~0; learned adapters got nothing). Toy: fresh partner
> states more than double A's prose gain from the BPE partner through the learned expert bus. Next
> (owner to decide): a bus that offers partner states which have read the reader's prefix
> (re-tokenise the open pre-token) in `HFFusedPair`. CPU first; ask before any GPU job; pin
> CUDA_VISIBLE_DEVICES; mount the Data drive by LABEL; don't push without asking.

**Older prompt (2026-11-04):** resume from docs/toy-char-gate4-results.md (toy both-open runs done).

**Where it is now, in one paragraph.** Two frozen toy MoEs, a translator on the per-expert bus,
both sides' readers starting part-open (`gate_start_a/b` 0.3): each model takes its weak domain from
the other at once (A prose from A', A' code from A), beyond same-domain controls, in every seed, at
two translator seeds and with other-init partners, all leak-audited. With the last link offered it's
a mutual last-layer swap (wrong partner +0.7..+1.3 bits/char); on links 0-2 it's half the gain with
little dependence (the setting to build on). The translator always uses the latest link it's given,
the gain shrinks with that link's depth (A: link 3 ~0.17, link 2 ~0.08, link 1 0), and link dropout
doesn't spread A's prose to earlier links. A reads a partner layer as a set, not prose specialists.
Across tokenizers (char A, BPE B) only ~0.017 bits/char of prose gets across. Reading: at toy size
the middle layers don't hold much the other model can use, and crossing tokenizers is the main gap.

**2026-11-04 decision:** option (1), the small real-MoE pilot, with two mainstream MoEs from separate labs:
Qwen3-30B-A3B-Base + Nemotron-3-Nano-30B-A3B-Base, true 4-bit experts, both on one CMP. Plan, verified facts and
build order in `docs/pilot-plan.md` (P1-P6, CPU first). Qwen3-Instruct + Qwen3-Coder was considered and dropped:
same base model, so transfer would prove little.

**2026-11-04 GPU job 1 done** ([pilot-solo-results.md](pilot-solo-results.md)): our 4-bit costs 0.3-1.8% bits/char
(Qwen maths 5.8%). Qwen is much stronger on zh (+0.51 bits/char) and maths (+0.13), Nemotron a little stronger on de
and prose (~0.02), and code is a tie. Eval domains: zh, maths, de, prose_2026 (+ code_repo as a "no gain" check). The pair
fits one CMP at 4-bit (20.6 + 24.0 GB peak alone). The 4-bit expert path is 2x slower than bf16 (Python unpack) and needs
fixing before training. The Mamba kernels run on the CMP. Next: speed up 4-bit, then P5 (data, train loop, eval), then
GPU job 2 (ask first).

**2026-11-04 evening, P5 + P6a built (CPU):** `blammoe/pilot/` (data, train, evaluate, audit, config),
`configs/pilot_qn.yaml`, scripts `pilot_traindata / pilot_filter_added / pilot_tokenize / pilot_train / pilot_audit`.
- **Correction:** b778a2f's "measured closed ends" leaked. It called a token final at the first prefix
  after which it never changed, which uses the future ("th" readable at char 2 means the next char isn't
  "e"). The new HF-pair prefix-honest audit caught it on the first run. Now (e9d2d73) a token is final once
  its pre-token can't change under any probe character, which reads only the text so far. Cost: zh
  waits for the whole clause (a run of Chinese chars is one pre-token). On the zh eval for Qwen, mean
  delay is 6 chars, max 74, and only 6% of tokens are final the moment they're read. The old "7% of tokens,
  0.2 chars" figure is withdrawn.
- 4-bit experts: chunked unpack, and backward keeps only the packed view (bc73d03). Training uses block
  checkpointing after the first link plus a chunked head+CE, so full-vocab logits never exist.
- Data: 24k train windows of 1024 chars (fineweb-edu 30%, codeparrot minus transformers/BLaMMoE 20%,
  finemath 20%, wiki de 15%, zh 15%; eval rows skipped) at /media/boz/Data/blammoe/pilot_data/train,
  tokenized for q and n with causal closed ends.
- Next: GPU job 2 (ask first): qq_mid plumbing, then a short qn_mid smoke run for speed and memory.
  Then the float64 CPU audit on the smoke translator (`scripts/pilot_audit.py`).

**2026-11-04 night, GPU job 2 done (43:00, smoke only):** qq_mid 20 steps, qn_mid 60 steps, 8-window eval
each. Results in `results/pilot_qn/{qq_mid,qn_mid}_smoke/` (Data drive).
- The first try ran out of memory in the reader's rel-bias ([B*h, T, S], ~1.4 GB per link). Readers now attend
  in checkpointed chunks of 256 queries (5ec4035). Peak allocated: qq_mid 54.9 GB, qn_mid 59.4 GB of 64.
  That's allocated, not reserved, and from random batches, so it's not a worst case yet.
- Speed is the problem: ~21 s/step for qn_mid, ~27 s for qq_mid (more MoE blocks), and 20 min to eval
  8 windows x 5 domains. 2000 steps would be ~12 h a unit. Probable cause (not profiled yet): the 4-bit
  expert path loops over every hit expert in Python with host syncs, and rebuilds the whole slot tensor
  per expert at link layers (`moe_record.py`, `slots.index_put`).
- Logged loss rose 1.44 -> 2.06 nats/token. It's one batch per log line, and the rise follows the share
  of zh windows in those batches (0/8 at step 0, 4/8 at step 59). Eval fused-minus-solo stayed within
  +/-0.015 bits/char and the wrong partner scored the same as the right one. Nothing learned yet after 60 steps,
  which is expected.
- Second opinion (GPT-6-Astra in Codex, read-only) found three things, all checked and fixed:
  the CPU audit couldn't load a GPU-saved checkpoint (no `map_location`); `.double()` didn't make the audit
  float64, because the HF code casts norms, routers, softmax and the Mamba scan to float32 on purpose (both
  Qwen and Nemotron), so `causality_gate` now runs under `float64_mode`; and the wrong-partner control was
  weak, since prose_2026 has only 8 source docs and all 8 smoke windows came from one, so "wrong" was the same
  document. Eval windows are now taken round-robin over source docs, a same-doc wrong partner is refused,
  and the CIs resample whole docs.
- Next (ask first): the CPU audit on qn_mid_smoke, a ~10 min profile on the GPU, then a grouped expert path
  checked against the old one (outputs and gradients). After that, screening runs of 300-500 steps
  (qn_mid, qq_mid, nn_mid) with a 16-32 window eval before any 2000-step runs.

**2026-11-05, GPU job 3 (profile) and the speed fix (0abe53b):** the profile put ~95% of a 23 s step in
the 4-bit expert loop: ~570k kernel launches and ~15k host syncs a step, GPU busy a third of the time.
Attention, Mamba, readers and CE together were ~0.75 s. Fixes, each checked on the GPU:
- Grouped experts: sort token-slots by expert once, padded batched matmuls per chunk of experts,
  checkpointed chunks. Equal to the old loop to 1e-12 in float64 (outputs, slots, grads); the loop stays
  as the reference. 23 -> ~16 s.
- Cheaper backward (permutation gathers with an index_copy backward instead of sort/atomic scatters),
  and pads skip the routed experts (random batches are ~2.15x padding, zh windows are 3-4x longer in
  tokens). ~16 -> ~12 s.
- Fused Triton unpack, bit-identical to the torch ops on the real packs. Unpack was ~4 s a step. ~12 -> ~8.5 s.
- bf16 check (CPU, 3 eval windows, each model alone): loop and grouped give the same loss to 6 places, both
  ~0.004-0.006 nats/token off float64. On the GPU they differ by about as much as either differs from
  float64 (different GEMM kernels), so that gap is bf16 noise, not a bug.
- Now ~8.5 s a step (with the CPU busy with the audit; the GPU is busy ~60% of the time), so 500 steps is
  ~70 min and 2000 steps ~4.7 h. Peak allocated 57.3 GB. Left on the table: length-bucketed batches
  (pads still cost attention/Mamba/readers and set the memory peak) and CPU launch overhead.

**2026-11-05, CPU audit of the qn_mid smoke translator: PASS.** Float64 (with float64_mode), 5 windows x 160
chars, one per eval domain, run on the new grouped expert path with pad skip. Max full-text vs prefix-honest
log-prob gap 3.2e-13 (q side, 307 positions) and 1.9e-13 (n side, 328 positions), 0 bad at tol 1e-4.
Took 4.9 h on 10 threads, ~67 GB RAM. Every screening translator needs its own audit, so budget ~5 h of
CPU each (they can run alongside the next GPU job).

**2026-11-09, screening runs (500 steps each, both CMPs, ~7.2 s/step, eval 24 windows/domain over
source docs, eval ~70 min/unit): no partner use yet.** Audits still running, so provisional.
- qn_mid, qq_mid, nn_mid: fused minus wrong partner is within +-0.002 bits/char in every domain on both
  sides, CIs across 0. The real partner does no better than another document's partner.
- The fused-minus-solo gains (zh -0.011 q / -0.024 n, de -0.007 / -0.016 for qn_mid) are the same in
  the qq and nn controls and with a wrong partner: the translator is acting as a small domain adapter
  (it helps zh/de, hurts prose_2026 a little).
- Gates close from 0.3 to ~0.10-0.23 by step ~400 and stay there: the readers learn to mostly shut
  the partner out.
- nn_mid peaks at 62.8 GB (allocator retries, ~15% slower); qq_mid 55.5, qn_mid 59.2.

**2026-11-09, output-level headroom (scripts/pilot_headroom.py, no translator, 64 windows/domain):**
each window is cut where both tokenizations have a clean boundary, and the two models' segment
probabilities are mixed. The partner's predictions carry a lot the receiver lacks:
- n gains -0.53 bits/char on zh (2.47 -> ~1.94) and -0.13 on maths from a mix weighted 0.9 to q.
- A plain 50/50 mix gains both sides -0.02 to -0.05 on de, prose_2026 and code_repo; q gains
  -0.019 on zh from a 0.9/0.1 mix too.
- So the information is there and the translator isn't picking it up. The mixture is a reference
  point, not a competitor (the claim is about information entering a model's own computation).
- qn_all (adds a 95% depth link, 500 steps, ~12 s/step, peak 63.5 GB): the same null. Fused minus wrong
  partner within +-0.0014 bits/char everywhere; dropping the 95% link moves nothing (<= 0.002); its gates
  close to 0.17-0.19 like the rest. A late link alone isn't what's missing.
- Eval scoring now runs on the GPU (4841e50): 7.5 s -> 0.02 s per doc_bits call, so evals should drop
  from ~70 min to mostly forward time.

**2026-11-09/10, Astra review 2 (results/pilot_qn/astra_review2.md) and the staleness finding.** No
shifted-target, dead-gradient or broken-roll bug. But closed ends are per pre-token, so the freshest
partner state a model may read usually lags its prefix: median 5 chars on zh (p90 14, max 78), 2-4
elsewhere, and it is exactly current at only 5-20% of positions (zh 5%). The full-text headroom
above mixes in the partner's prediction everywhere, so it overstates what this bus can reach. Also
the char-distance feature measured to closed ends, so every token of a newly closed pre-token looked
0 chars old (fixed as `rel_ends: token`, 29a46ac; older units keep `closed`).
- Exploratory legal headroom (partner's prediction mixed in only where its state at the cut is closed
  and it spells the segment as one token; Astra: not a bound, the switch looks at the scored segment
  and w is picked on the same data): fresh chars are 3-7% of the text, and the gain is small. n reading
  q: zh -0.010, maths -0.013, de -0.0005, prose -0.0023, code -0.0015; q reading n: zh -0.0005,
  maths -0.0002, de -0.0044, prose -0.0029, code -0.0006 (vs -0.53 on n/zh for the full-text mix).
- qn_mid_fz (frozen gates at 0.3 + token distance, 500 steps, peak 59.2 GB): the same null. Fused minus
  wrong partner within +-0.0011 bits/char everywhere, no CI excludes 0. The age-0 positions (partner state
  exactly current, 3-9% of chars) contribute within +-0.0002 (one of 10 CIs just excludes 0, code/n
  -0.0002). Holding the gates open only makes the generic adapter a little worse where qn_mid had learned
  to close (q: maths +0.005, prose +0.007, code +0.003 vs solo). Reading: staleness, not the gate or the
  distance feature, is what limits this bus. ~9.6 s/step because a CPU audit shared CPUs 0,12 with the
  trainer (don't schedule audit slot B on the training CPUs).
- The machine was switched off 11-09 16:09 mid-audit; nn_mid and qn_all audits restarted 23:38.

**2026-11-10, Astra review 4 (results/pilot_qn/astra_review4.md): a byte-piece leak, and a narrower
reading.**
- Leak: a reader's chars-read came from its token's offset end, which already counts a char the token
  has only some bytes of. Qwen spells Arabic-Indic digits, Roman numerals and many CJK chars as two byte
  pieces; after the first piece it could read a Nemotron token that needs the rest of the char. The old
  audit gave the partner `text[:offset end]` too, so it agreed with the leak. Extent: of the reader
  positions in the data, 0.3-0.4% of zh eval positions (316 q, 421 n) and ~0.1-0.2% of training
  positions could see such a token; none in code_repo. A leak could only make fused beat wrong
  partner, and nothing did, so the nulls stand, but every pilot run so far trained and evaluated with
  it, and the qn_mid / qq_mid audit PASSes (and nn_mid / qn_all, still on the old code) are under the
  old rule.
- Fix: `data.reader_ends` (whole chars read; a token stopping inside a char is capped at the next
  token's start) feeds `make_batch`, the audit and `state_ages`. The audit's prefix now comes from
  decoding the reader's token bytes (`audit.consumed_chars`), not from offsets, so it is an independent
  check: with offset ends patched back in, it fails (test). The two agree at all 41.7k positions of a
  sample of real eval windows, both tokenizers (Astra: 201k positions, no counterexample).
- Astra review 5 (results/pilot_qn/astra_review5.md) caught a false PASS in my first version of that
  check: decoding with U+FFFD replacement lets an unfinished char match a literal U+FFFD in the text
  ("A\ufffd然 x": old decode PASS, a strict reference fails 2 Nemotron positions by 0.96). Now
  `consumed_chars` rebuilds the token bytes (`audit.token_bytes`, byte-level alphabet) and decodes them
  strictly and incrementally, and raises if they are not a prefix of the text; negative control added.
  A PASS certifies the checkpoint under the corrected runtime on the audit texts, not the old-ends
  training or eval; the pilot metrics should be re-evaluated under the corrected ends.
- Audits: qn_all PASS (3.6e-13 / 1.8e-13, old audit code, 10.1 h). qn_mid_fz started 11-10 09:46 on the
  corrected audit; nn_mid still running (old code).

**2026-11-10, freshness probe built (CPU only so far; Astra reviews 6 and 7).** `blammoe/pilot/probe.py`,
`scripts/pilot_probe.py`, config `probes: probe_nq_zh` (Nemotron reads Qwen, zh). Asks whether a Qwen state
that has read exactly Nemotron's prefix (fresh: Qwen run on `text[:p]`, last token) helps where the freshest
closed state (stale: what the bus reads today) does not, on cached features with small adapters (no
backward through either model). Carriers: routed slots of the MoE block nearest depth 0.5, and the final
residual. Controls: receiver-only (donor zeroed), wrong donor from disjoint source pairs (bootstrap over
pairs). Fit: best epoch on 10% held-out train sources, plus a 256-sample overfit check.
- Stages: `plan` (CPU; done: 4800 train / 1536 eval samples, 600 / 64 sources, stale already fresh for
  7% / 6%, median age 4 / 5), `collect donor` and `collect reader` (GPU, one model each, so one per card;
  `--check` first = padded batch vs alone at bf16 on unequal lengths), `fit` (CPU or GPU).
- Caches carry a stamp (plan hash incl. data files' size + mtime_ns, model dir metadata + files, tokenizer
  content hash, donor depth); fit refuses any mismatch, head.pt included.
- Read the result as: fresh helps only if fresh-correct beats stale-correct, receiver-only AND fresh-wrong,
  mainly on the stale split (age > 0). `base` (cached float32 head) and `native_solo` (bf16 head) are both
  reported; adapters are compared through `base`.
- My framing was wrong in one place: the legal-headroom gains (n reading q: zh -0.010, maths -0.013)
  are already per ALL scored chars. Within the ~5% of chars that are eligible that is about -0.19
  bits/char, so fresh partner predictions are worth a lot where they exist. Astra: the eval cannot see a
  0.001 effect (80% detectable effect ~0.0013-0.0033 per domain/side), wrong-partner rows should be
  clustered by swap pair, and the result supports only "no correct-partner advantage at 500 steps with
  this bus", not "staleness is the ceiling". It recommends deferring the distance-only run and instead
  a cached-feature probe (Q -> N on zh): stale vs prefix-recomputed fresh donor states, small adapters
  on frozen cached features, controls receiver-only and fresh-wrong.

**2026-11-10 afternoon, probe collected (GPU) and fitted (CPU): uninformative, every adapter overfits
from epoch 1.** Results in `results/pilot_qn/probe_nq_zh/` (probe.json, fit.log, collect_*.log, diag_donor*.log).
- Collection: Qwen donor on 43:00 (25 min, peak 25.5 GB allocated, one allocator OOM-retry that recovered),
  Nemotron reader on 42:00 (7 min). All cached features finite.
- Batch check (padded batch vs each row alone, bf16): this is batch-shape noise, not a padding bug. Alone
  twice is bit-identical; a batch of equal-length rows (no padding) differs as much as a padded one. Qwen
  final resid: median 2-4%, max 10-16% rel; routed set at block 23 differs at 12% of positions on a long
  row; slots matched by expert id max 17% (68794f2: the first check compared slots in top-k order, so an
  order swap read as 100%). Nemotron resid median 2%, max 16%. KL at the head between batched and alone
  <= 1.3e-3 nats. At age-0 eval samples (stale and fresh read the same tokens) fresh vs stale differ by
  max 6.7% resid and 2.3% routed sets: the same noise. Stale and fresh are both batched, so it shouldn't
  bias the comparison.
- Fit (98 min on CPUs 2-11): all five adapters (receiver, stale/fresh x slots/resid) have val nats rising
  from epoch 1 (1.814 -> 1.82-1.89 after one epoch, 2.3-2.9 after 12) while train falls to ~0.01; best
  epoch 0 everywhere, so every adapter was restored to its zero init and every comparison is exactly
  +0.0000. The overfit check passes trivially (256 samples -> ~1e-4 nats). With donor slots the adapter
  memorises faster (train 0.07 at epoch 3 vs 1.18 for receiver-only) and its val worsens less (2.30 vs
  2.86 at epoch 12); that is a memorisation difference, not evidence of transfer. **This is not a
  null on freshness: the probe never got to ask the question.** 4320 train samples is far too few for an
  adapter with a d=256 MLP on Nemotron's 2688-d state, a 2048-d slot input, and a ~131k-vocab head at
  lr 1e-3.
- Fix options for the next round (pick with Astra first, CPU work, then one more collect):
  - far more samples: stale features are one run per window (cheap); fresh need one prefix run each
    (~6.3k took ~25 min). ~30-50k train samples is a few hours on one card, or sample more positions per
    window (train_per_window 8 -> 32-64);
  - much smaller adapters: a low-rank residual delta (rank 8-32), no MLP for the receiver, dropout,
    stronger weight decay, lr ~1e-4, val every few hundred steps (not per epoch) with early stop;
  - an easier target first: can a linear/low-rank map from the fresh donor resid predict the reader's
    residual correction toward the target token (or the donor's own next-token distribution, which the
    legal-headroom analysis already says is worth ~-0.19 bits/char where eligible)?
  - keep the same controls (receiver-only, wrong donor by swap pair, stale split).
- Audits: nn_mid PASS (1.9e-13 / 1.8e-13, old reader-end rule, 42,007 s, 11-10 11:18). qn_mid_fz on the
  corrected audit is still running (started 09:46 on CPUs 0,1,12-23, ~10-12 h): read
  `results/pilot_qn/audit_qn_mid_fz.log` (AUDIT-PASS / FAIL line) and its `qn_mid_fz/audit.json`.
- Update, 11-10 19:36: **qn_mid_fz AUDIT-PASS on the corrected audit** (3.2e-13 / 2.0e-13, 307 / 328
  positions, 0 bad, 35,392 s). It is the first pilot translator certified under the corrected reader ends.
- Toy question from Reddit (answered 11-10): routers are frozen; a link sits after a block, so that
  block's routing is already done and the partner signal is added to the residual by gated
  cross-attention; only later blocks' routers see the changed residual (indirect change, not measured
  yet). The partner's experts are chosen by the sender's router; in "experts" mode the receiver's
  cross-attention weighs them per expert.

**2026-11-10 evening, probe fit redesigned (CPU) and reviewed (Astra review 8,
results/pilot_qn/astra_review8.md): works mechanically, the old cache is still too small.**
- Step-level look at the old cache first (val nats every 10 steps, start 1.8138): the d=256 adapters
  reach their best within 10-40 steps at lr 1e-4 and then climb; a rank-16 one reaches 1.8095 at step 60
  and climbs after ~1.5 passes. So the per-epoch selection hid a small window, and low rank only delays
  the overfit. Samples are the limit.
- Changes: `ProbeAdapter` has a reader path of width `d_mlp` (16) and a donor path of width `d` (32),
  dropout 0.1; `fit_adapter` is step-based (lr 1e-4, weight decay 0.1, 50 warmup steps, validation every
  `val_every` steps, stop after `patience` scorings without a new best, best step restored; scoring
  refuses train mode); the script trains each adapter once per `fit_seeds` ([0, 1, 2]), scores the mean
  nats over seeds and prints the key differences per seed (`seed_diffs`). `epochs` / `overfit_epochs`
  are gone from `ProbeSpec` (`steps` / `overfit_steps`). 217 tests pass.
- Refit on the old cache (3.3 h on CPUs 2-11; the first fit's outputs are kept as `v1_*`): best steps
  50-100, val -0.001 to -0.007 nats, but on eval every adapter is a little worse than the base
  (receiver - base +0.0066 bits [-0.0014, +0.0144]). Fresh - stale: slots +0.0015 [-0.0005, +0.0035],
  resid +0.0010 [-0.0012, +0.0033]; fresh - wrong within +-0.001. Per fit seed, fresh - stale runs from
  -0.006 to +0.0095, so the trainer noise is larger than anything measured (Astra: seed-only standard
  errors 0.0028 slots / 0.0045 resid). The age-0 "resid fresh worse than stale" CI comes from one seed
  (+0.027). Still not a null on freshness.
- Astra review 8, checked: one bug (patience counted without validation and cut a no-val fit short; not
  hit by any run; fixed with a test). Its advice taken: round 2 uses all 3600 zh train sources x 10
  positions instead of 2400 x 16, and patience covers a full pass (val_every 50 x patience 8 = 400 steps,
  a pass is ~255).
- **Round 2 = `probe_nq_zh2`:** plan.json built (36,000 train / 3072 eval samples, stale age 0 for 7% /
  5%). Collection is a GPU job (ask first): Qwen donor ~2.5 h on one CMP (v1 ran ~0.2 s per prefix),
  Nemotron reader ~15 min on the other; run `--check` first. The fit on CPU would take many hours
  (~2.3 s/step with the 131k-token head, 15 fits); on a GPU it is minutes, so ask for that too.
- CPU to-dos before reading a round-2 result (from Astra review 8; the first three were built the same
  evening as `scripts/pilot_probe_report.py`, see the next entry):
  - uncertainty over fit seeds as well as documents (resample seeds and document clusters together),
    and more than 3 seeds before claiming a small effect;
  - report the eval split by prefix length: eval windows are ~2x as long as train windows (mean prefix
    1030 vs 539 chars); p <= 1024 is the matched analysis (on the old cache it changes nothing);
  - a transfer claim needs fresh to beat the `base` too, not just a slightly harmful receiver control;
  - stale (full windows) and fresh (length-sorted prefixes) are batched differently: measure the
    same-state difference through one fixed adapter before trusting millibit gains;
  - the eval set is still the same 64 sources that have already been looked at.

**2026-11-10 night, probe round 2 collected and fitted on the GPUs (owner OK): a clean null, and the
adapters learn almost nothing.** `results/pilot_qn/probe_nq_zh2/` (probe.json, probe_report.json, logs).
- Collection: Qwen donor on 43:00, 36,000 train + 3072 eval prefixes in 1 h 51 min (peak 25.8 GB, one
  allocator retry); Nemotron reader on 42:00 in 12 min. Batch checks as in round 1 (bf16 batch-shape
  noise). Fit on 42:00: 25 fits + overfit checks in 7 min (CPU would have been most of a day).
- Fit (32,400 train / 3600 val / 3072 eval samples, 5 fit seeds): the best step is ~250 (one pass),
  val improves only 0.001-0.002 nats (1.8549 -> ~1.853) for every adapter and then rises while train
  keeps falling. Seed noise is now small (per-seed differences mostly within +-0.0005 bits).
- Eval, bits per reader token, intervals over seeds and documents (`scripts/pilot_probe_report.py`,
  new: `probe.seed_doc_bootstrap`, each adapter vs base, prefix-length splits): receiver - base
  -0.0004 [-0.0026, +0.0019]; fresh - base: slots -0.0001 [-0.0031, +0.0031], resid -0.0006
  [-0.0032, +0.0021]; fresh - stale: slots +0.0002 [-0.0016, +0.0025], resid +0.0001 [-0.0007, +0.0008];
  fresh - wrong: slots -0.0004, resid -0.0003, both across 0. The same on the stale split, at age 0,
  and on prefixes no longer than the train ones ("matched", 1483 samples). The one interval that just
  excludes 0 is fresh_resid - wrong on matched (-0.0009 [-0.0022, -0.0000], all 5 seeds negative): about
  a thousandth of a bit, one of ~70 comparisons, not a finding.
- Reading: this is a null on "a small adapter at the reader's last hidden state can use a Qwen state,
  fresh or stale, given 32k zh samples". It is still not a null on freshness, because nothing was
  learned from the donor at all: the fresh final residual holds Qwen's own next-token prediction (worth
  ~-0.19 bits/char where legal, -0.53 as a full-text mix), and the adapter can't turn it into Nemotron's
  tokens. Doing that needs a dictionary between two vocabularies (Qwen's unembedding to Nemotron's
  131k-token head), which 32k samples and rank 32 can't supply. The same may be what limits the bus
  translators (500 steps x 8 windows). Opinion, not shown yet.
- Options for the next step (owner to pick; all start on CPU with these caches):
  1. Known-answer check of the probe: feed the adapter a carrier that certainly helps (e.g. Qwen's
     probability of the true next char(s), or Nemotron's own target embedding with noise) and see how
     much signal it needs before the fit finds it. Tells us whether the probe can detect anything.
  2. Vocabulary-space bridge: don't learn the dictionary, build it. Push the fresh Qwen residual through
     Qwen's own head, map token probabilities to Nemotron tokens by shared spelling (first char/bytes),
     and give the adapter that as a few extra logit-space features (a learned scale and gate only).
     This is the legal-headroom mixture moved inside the reader's head, so fresh vs stale can finally
     be compared on something learnable. Needs donor logits cached: a new, cheap collect (ask).
  3. Many more samples (all domains, 300k+) for the same probe: ~15+ GPU hours, and no reason yet to
     think it would cross the dictionary problem.
  4. Back down the size ladder: the toy A-B (char vs BPE) pair showed the same tokenizer-crossing gap
     (~0.017 bits/char); test the vocabulary-space bridge there first, where runs take minutes.
- Not done: the same-state check through one fixed adapter (stale vs fresh batching) and a fresh eval
  set (the 64 zh eval sources have now been looked at twice). Neither matters while everything is 0.

**2026-11-10/11 overnight (owner: "use the GPUs, toy tests welcome"): the probe is not blind, and a built
dictionary gets a fresh Qwen state into Nemotron; a stale state's next-token prediction is worth ~0.**
All under `results/pilot_qn/probe_*/` (known.log/json, bridge.log/json, bridge_nats.pt); reviews
`astra_review9.md`. Commits 8717a81, 7a06f56, f13bfb6 (local).
- **Known-answer check** (`scripts/pilot_probe_known.py`, `probe.planted_carrier`; probe_nq_zh2's reader
  cache, 5 fit seeds): the donor state is replaced by noise plus the true next token's head row through
  a fixed random projection. Eval bits/token minus base (wrong carrier in brackets), rank 32 / rank 256:
  signal 0x noise +0.0001 / -0.0009; 0.1x -0.16 (+0.59) / -0.27 (+1.07); 0.3x -1.10 / -1.86;
  1x -2.22 / -2.51; 3x -2.40 / -2.56. So the fit finds a linearly readable signal a tenth the size of the
  noise. My "it can't learn a dictionary from 32k samples" reading of round 2 was too strong. Astra: this
  shows detection of a signal aligned with the reader's head, not sensitivity to any Qwen representation.
- **Vocabulary-space bridge** (`blammoe/pilot/vocab_bridge.py`, `scripts/pilot_probe_bridge.py`): the
  cached donor final residual goes through the donor's own head; its top-128 next tokens are conditioned
  on the bytes the reader has read beyond the donor state and matched to reader tokens by byte-prefix
  compatibility; reader logits += g * log(m + eps), two fitted numbers. Bits per reader token, eval,
  CIs over documents (wrong donor = another source's donor prediction, conditioned on this sample's
  known bytes, CIs over source pairs):

  | probe (reader <- donor, domain) | base | fresh - base | stale - base | fresh - wrong donor |
  |---|---|---|---|---|
  | probe_nq_zh2 (n <- q, zh) | 2.656 | -0.1205 [-0.151, -0.090] | -0.0025 [-0.0075, +0.0031] | -0.1298 [-0.162, -0.096] |
  | probe_nq_maths (n <- q, maths) | 1.647 | -0.1694 [-0.218, -0.120] | -0.0132 [-0.022, -0.004] | -0.3286 [-0.403, -0.254] |
  | probe_qn_de (q <- n, de) | 2.255 | -0.0127 [-0.020, -0.006] | -0.0042 [-0.011, +0.002] | -0.0163 [-0.024, -0.009] |
  | probe_qn_zh (q <- n, zh) | 2.755 | -0.0023 [-0.0032, -0.0013] | -0.0014 [-0.0038, +0.0013] | -0.0024 [-0.0033, -0.0016] |

  The first honest, partner-specific transfer at pilot size, and it follows the solo strengths (Qwen
  helps Nemotron a lot on zh and maths; Nemotron helps Qwen a little on de, hardly on zh). Stale through
  the fresh gate is the same as stale (-0.003 zh, -0.013 maths). On zh the fresh gain is there at every
  age bucket (point estimates; age 0 and age 7 CIs cross 0), and stale is ~0 from age 2 on.
- **What "stale ~ 0" means (Astra review 9, agreed):** the bridge uses only the donor's NEXT token. Once
  the reader is 2+ chars ahead, that token is already inside the known bytes, so the evidence is flat by
  construction. It says a stale state's next-token prediction is worth ~0, not that the stale state
  holds nothing. A fair stale test needs evidence reaching the reader's next token (multi-token
  continuation through the known bytes, which is just the fresh run, or a decoder trained on stale state
  + known bytes).
- **Injection into the hidden state** (same script, second part): the evidence as a point in the
  reader's head space (head rows averaged with weights m above its floor), read by the probe's
  `ProbeAdapter` (learned, low rank) which adds to the final hidden state. zh, 32.4k train samples, 5
  seeds: fresh - base -0.0105 [-0.020, -0.001], fresh - wrong -0.0317 [-0.042, -0.021], stale - base
  -0.0005. Real and partner-specific, but a tenth of the logit bridge, and a wrong donor now hurts
  (+0.021). (A first version left the floor in the average and was an exact null.) The three small
  probes have 2.9k train samples: their inject rows are uninformative (best step 0).
- Astra review 9: no leak found (bytes, `known`, targets and stamps checked on all 3072 eval samples;
  whole-char positions alone give -0.1297); numbers reproduced. One bug (range sentinel with no empty
  spellings; not hit; fixed + test). Wrong-donor control now reconditioned; fixed-gate stale added.
  Also fixed: Qwen's head has 151,936 rows for 151,669 tokens (`vocab_bytes(tok, size)`).
- **Reading.** (1) The information is in the fresh final state and is cheap to use once the two
  vocabularies are tied by spelling. (2) The learned adapters could not get it out of the same residual
  (round 2), although they find a planted linear signal: going from Qwen's residual to Nemotron's token
  space runs through Qwen's head, a softmax and a spelling table, which is not a low-rank map. (3) The
  bus as built hands readers states that lag by a pre-token; whatever a stale state holds, its
  next-token prediction is spent. This supports trying a bus whose partner has read the reader's prefix
  (re-tokenise the open pre-token: only the provisional tail is re-run), but does not show it would
  work through routed experts at middle layers, or what it costs. The bridge acts on logits, so it is
  a reference like the mixture, not the project's claim (information entering the model's own
  computation); the injection row is the first step toward that and it is small.

**2026-11-11 night, down the size ladder: on the toys, fresh partner states more than double what A
gets from the BPE partner through the learned expert bus.** `blammoe/toy/fresh.py`, `scripts/toy_fresh.py`
(tests: equal to `FusedPair` one-way with stale states; prefix-honest in float64 for both modes);
results in `results/toy_ab_gate/<unit>/fresh_{stale,fresh}_*.{json,log,pt}`.
- Setup: the toy_ab_gate units (A char, code-heavy; B BPE, prose-heavy; k = control with a code-heavy B),
  same recipe (expert bus, links 0-3, A's gates start 0.3, 3000 steps, ordinary text), but one-way: only A
  reads, B runs alone. `stale` = B's tokens readable from their closed ends (today's bus); `fresh` = for
  every char count p, B run on the tokens of text[:p], last-token state readable from p.
- A on held-out prose, bits/char, fused minus alone (seeds 0 / 1 / 2):

  | | real pair b | control k | b beyond k | wrong partner minus alone (b) | link-3 gate (b) |
  |---|---|---|---|---|---|
  | stale | -0.048 / -0.053 / -0.057 | -0.029 / -0.026 / -0.032 | -0.019 / -0.028 / -0.025 | -0.006 / +0.016 / -0.005 | 0.12 / 0.16 / 0.17 |
  | fresh | -0.105 / -0.091 / -0.085 | -0.034 / -0.031 / -0.037 | -0.071 / -0.060 / -0.048 | +0.101 / +0.133 / +0.077 | 0.29 / 0.26 / 0.34 |

  Fresh minus stale on the real pair: -0.056 [-0.073, -0.040], -0.037 [-0.053, -0.021], -0.027
  [-0.040, -0.014] (paired bootstrap over 48 prose documents); on the controls -0.005 each. Stale
  reproduces the two-way toy_ab_gate numbers (-0.050 / -0.042 / -0.043, control ~-0.03), so the one-way
  harness is comparable. Code is unchanged (+-0.01).
- So in the toy, with the real learned translator and routed experts, staleness was costing A more
  than half of what B could give it (beyond-control gain 0.024 -> 0.060, all three seeds). With fresh
  states A leans on B (wrong partner +0.08 to +0.13) and the gain comes mainly through link 3, as in
  the char pair. It is still a third of what A gets from the char partner A' (-0.19): the rest of the
  tokenizer gap is not staleness.
- Follow-up, links 0-2 only (no last-layer link; `config_fresh012.yaml` in each unit, variant
  ab_experts_012_rel_safe_text_ga3, outputs `fresh_{stale,fresh}_ab_experts_012_*`, `fresh012_*_run.log`).
  A on held-out prose, bits/char, fused minus alone (seeds 0 / 1 / 2):

  | | real pair b | control k | wrong partner minus alone (b) | fused minus wrong (b) | link-2 gate (b) |
  |---|---|---|---|---|---|
  | stale | -0.047 / -0.037 / -0.041 | -0.030 / -0.026 / -0.031 | -0.009 / +0.002 / -0.010 | -0.038 / -0.039 / -0.031 | 0.10 / 0.15 / 0.17 |
  | fresh | -0.069 / -0.051 / -0.061 | not run | +0.027 / -0.002 / +0.010 | -0.096 / -0.049 / -0.070 | 0.18 / 0.15 / 0.18 |

  Fresh minus stale on the real pair: -0.022 [-0.036, -0.006], -0.014 [-0.025, -0.005], -0.020
  [-0.027, -0.012] (paired bootstrap over 48 prose documents). Code unchanged (+-0.01).
  So fresh helps without the last-layer link too, in all three seeds, but less (about -0.02 against
  -0.03 to -0.06 with link 3), and with far less leaning on the partner (wrong partner +0.03 at most
  against +0.08 to +0.13). Links 0-2 fresh (-0.05 to -0.07) beats links 0-3 stale (-0.05 to -0.06)
  only narrowly. The fresh control k on links 0-2 was not run (on links 0-3 fresh moved it by -0.005),
  so "beyond control" here is fresh b against stale k: about -0.03 against -0.01 for stale.
- What this suggests for the pilot (not built, owner to decide): let the bus offer partner states that
  have read the reader's prefix. At training time that is one partner run per reader position
  (toy: 16 x 256 prefixes per step, 0.7 s); for the pilot only the open pre-token's provisional tokens
  need re-running on top of a cache of the closed ones, which is new plumbing in `HFFusedPair`.

**2026-11-29, code/ML review & repairs: Stage-5 learned-translation nulls overturned on the existing 30B caches; 9 code bugs & ML init/probe defects repaired.**
- **Pure-latent cross-model transfer works on `probe_nq_zh2` with ZERO spelling dictionary and ZERO donor head:**
  The Round-2 `ProbeAdapter` null (-0.0006) was caused by five stacked flaws: (1) pre-`final_norm` Qwen
  residuals (top outlier channel RMS 97.4 vs median 1.95 = 50x skew) fed into unit-init `LayerNorm`,
  (2) `self.tag` left at `N(0,1)` directly above `self.null * 0.02`, (3) rank-32 bottleneck (`d=32`) +
  blanket `wd=0.1` + competing `self.mlp` triggering early stop at ~1 epoch, and (4) pure-CE training on
  32.4k samples (~12 bits/sample) instead of WP4 vector supervision (`2,688` continuous targets/sample,
  `blammoe/align/linear.py`, arXiv 2603.18908 §3.2). Running closed-form standardized WP4 Ridge + anchored
  CE refinement on the **exact same cached 30B features** (post-`final_norm`) gives:

  | probe (reader <- donor, domain) | n_train | val R² | fresh - base (bits/tok) | fresh - wrong | fresh - stale |
  |---|---|---|---|---|---|
  | `probe_nq_zh2` (n <- q, zh) WP4 Ridge | 32,400 | 0.404 | **-0.0235** [-0.0346, -0.0128] | **-0.0872** [-0.0995, -0.0733] | **-0.0675** [-0.0783, -0.0577] |
  | `probe_nq_zh2` + anchored CE refine (100 steps) | 32,400 | — | **-0.0272** [-0.0382, -0.0167] | **-0.0835** [-0.0959, -0.0705] | **-0.0625** [-0.0731, -0.0527] |
  | `probe_nq_zh2` WP4 Ridge trained on `stale_resid` | 32,400 | 0.233 | +0.0007 [-0.0009, +0.0024] | -0.0010 [-0.0023, +0.0004] | — |
  | `probe_nq_maths` (n <- q, maths) WP4 Ridge | 2,880 | 0.359 | -0.0050 [-0.0205, +0.0104] | **-0.0486** [-0.0585, -0.0386] | **-0.0304** [-0.0372, -0.0230] |
  | `probe_qn_de` (q <- n, de) WP4 Ridge | 2,880 | 0.614 | -0.0011 [-0.0044, +0.0022] | **-0.0054** [-0.0085, -0.0030] | **-0.0050** [-0.0069, -0.0032] |
  | `probe_qn_zh` (q <- n, zh, negative control) | 2,880 | 0.452 | +0.0000 (a* = 0.00) | +0.0000 | +0.0000 |

  Note (Opus 5.5 2nd-opinion review, `results/pilot_qn/opus55_review.md`):
  - Reproduced `probe_nq_zh2` ridge (-0.0235) and CE refine (-0.0284 at step 250; paired -0.0049
    [-0.0090, -0.0011] over ridge) independently on CPU; verified zero source overlap and passed extra
    controls (temperature scaling +0.0000, mean-vector blend +0.0000, `fresh - mean_donor = -0.0701`).
  - SVD rank truncation of the fitted ridge map confirms the useful signal is high-rank / low-variance:
    `rank 8 = 0`, `rank 32 = +0.0017` (78% of fitted variance, 0% of gain), `rank 256 = -0.0069`,
    `full = -0.0235`.
  - Contrast caveats: `fresh - wrong` (-0.087) and `fresh - stale` (-0.068) through a fixed fresh-fit
    aligner include mismatch penalties (`wrong - base = +0.064`, `stale_through_fresh = +0.048`). The
    fair fresh-vs-stale gap is `-0.024` (-0.0235 vs stale-fit +0.0008). Only `zh` is statistically
    established so far (`maths`/`de` `fresh - base` CIs cross 0; `probe_qn_zh` selects `a=0` so is
    uninformative as a negative control); confirm on fresh held-out `zh` sources (current 64 sources
    have been inspected across multiple rounds). Both final-residual Ridge and `x + g·c` act at the
    output layer (not mid-layer computation), and `R²` alone does not predict transfer (`stale` reaches
    `R² = 0.233` with zero gain; mid-layer slots' `R² = 0.175` with `a* = 0` is a null at the final head).
  - Historical GPU note caveat: line 567 below reflects the 11-01 layout (desktop 3090 at 08:00); as of
    2026-11-29 `nvidia-smi` shows CMP 170HX at `08:00.0` (index 0) and RTX 3060 Ti at `42:00.0` (index 1).
    Always confirm PCI bus IDs with `nvidia-smi` before running GPU jobs.
- **Hidden-state injection (`evidence_carrier`) recovers 70% of the logit bridge once the rank-32 bottleneck
  is removed:** `scripts/pilot_probe_bridge.py` previously routed `evidence_carrier` (already a 2,688-d vector
  in Nemotron's `lm_head` space) through rank-32 `ProbeAdapter`, collapsing it to -0.0105. Direct 1-scalar
  injection (`x + 8.0 * c`) on the exact same `probe_nq_zh2` carrier gives **-0.0843 [-0.1226, -0.0461]**
  (`fresh - wrong = -0.1076`, `fresh - stale = -0.0919`) — **8x larger** (70% of the -0.1205 logit bridge).
- **Code bugs & ML defaults repaired (all covered by new regression tests):**
  1. **Pilot 2-hop wrong-partner self-echo (`blammoe/models/hf_pair.py`, `blammoe/pilot/evaluate.py`):**
     Added `read_sides` to `HFFusedPair.forward` and switched `evaluate_domain`'s `"wrong"` condition to
     one-way passes `(True, False)` / `(False, True)` so `eval_batch=2` never echoes `A[0] -> B[1] -> A[0]`.
  2. **Procrustes similarity scale (`blammoe/align/procrustes.py`):** Fixed `scale=True` denominator from
     `||A0||_F^2` to `||A0 @ R||_F^2` (eliminating systematic underestimate when `d_a > d_b`).
  3. **Bus/adapter initialization & architecture (`blammoe/adapters/gated_xattn.py`, `blammoe/toy/fused.py`,
     `blammoe/models/hf_pair.py`, `blammoe/pilot/config.py`, `scripts/pilot_{train,audit}.py`):**
     Scaled `Link.eid_*` init from `N(0,1)` (75% initial noise variance) to `std=0.02`; zeroed `RxAdapter.out.bias`;
     guarded all-True `block_mask` rows against NaN; added `RxAdapter.init_recency_prior()` and optional
     Flamingo `GATED XATTN-DENSE` FFN (`ffn_mult`); added `"token"` `rel_ends` option while preserving `"closed"`
     defaults for legacy toy/pilot reproducibility; added repaired `qn_mid_v2` and `probe_nq_zh2_v2` entries to
     `configs/pilot_qn.yaml`.
  4. **Freshness probe & bridge (`blammoe/pilot/probe.py`, `scripts/pilot_probe.py`, `scripts/pilot_probe_bridge.py`):**
     Fixed `ProbeAdapter.tag` init (`std=0.02`, zero non-expert slot), added `d_mlp=0` support & per-channel
     `set_input_stats`, decoupled AdamW `weight_decay` (2D+ weights only), stored & applied donor `final_norm`,
     wired `RidgeAligner`/`fit_ridge_probe`/`refine_ridge_ce` into `pilot_probe.py`, and wired `fit_scalar_inject`
     (`inject_scalar`) into `pilot_probe_bridge.py`.
  5. **Toy & utility fixes:** Renormalized `char_predictions` (`blammoe/toy/fused.py`); fixed `token_valid` on
     `RecordingMoE` `grouped=False` (`blammoe/models/moe_record.py`); synced `bpc.encode` to NFC +
     `split_special_tokens=True` (`blammoe/models/bpc.py`); fixed `link_drop` + `reward_lam`/`disabled`
     (`blammoe/toy/fused_train.py`); fixed split-view `y` & `answer_in_mean` in `scripts/toy_fresh.py` and
     `scripts/toy_fused_hide.py`; corrected `-0.036 -> -0.029` typo in `docs/toy-dial2-results.md`.

**2026-11-29 (later), fresh mid-layer downstream-propagation probe (`blammoe/pilot/midprobe.py`, `scripts/pilot_midprobe.py`, `results/pilot_qn/probe_nq_zh2/midprobe/`):**
- Implemented Opus 5.5 review §4's causal mid-layer injection probe using exact detached-past single-token
  propagation through Nemotron-3-Nano's frozen upper layers (Mamba2 + full attention + 4-bit quantized MoE;
  verified `< 1e-6` against uncached full-prefix runs and `0.0` leakage on CPU float64 in `tests/test_midprobe.py`,
  and verified against naive uncached full-prefix PyTorch hooks on 96 real 30B `std_eval` positions at `L38`:
  naive hook `-0.0575` vs engine `-0.0501`, `fresh - mean` `-0.0702` vs `-0.0710`, median abs diff `0.014` nats).
- Partitioned `probe_nq_zh2`'s 3,600 `zh` train sources strictly by source into **2,880 fit** (28,800 pos) /
  **360 val** (3,600 pos, used for `lambda` and scale `s*`) / **360 untouched `virgin_test` sources** (3,600 pos,
  never inspected in any prior round), and also scored the **64 `std_eval` sources** (3,072 pos) across Nemotron
  depths `0.25 (L13)`, `0.50 (L24)`, and `0.75 (L38)` (vs matched final-layer `L52` on the exact same splits):

  | Injection point (Nemotron) | Upper layers | Donor carrier (`x_ℓ` WP4 ridge, val-selected `s*`) | `virgin_test` (360 NEW src) `-base` | `virgin_test` `-mean` | `std_eval` (64 src) `-base` | `std_eval` `-mean` |
  |---|---|---|---|---|---|---|
  | `L13` (25%) | 38 (16M/4A/18MoE) | Qwen fresh final resid (`s*=0.18`) | `-0.0023 [-0.0065,+0.0022]` | `-0.0066 [-0.0108,-0.0023]` | `-0.0074 [-0.0125,-0.0023]` | `-0.0100 [-0.0151,-0.0049]` |
  | `L24` (50%) | 27 (11M/3A/13MoE) | Qwen fresh final resid (`s*=0.25`) | **`-0.0104 [-0.0175,-0.0029]`** | **`-0.0211 [-0.0280,-0.0145]`** | **`-0.0142 [-0.0223,-0.0053]`** | **`-0.0255 [-0.0338,-0.0182]`** |
  | **`L38` (75%)** | **13 (5M/1A/7MoE)** | **Qwen fresh final resid (`s*=0.25`)** | **`-0.0366 [-0.0482,-0.0253]`** | **`-0.0530 [-0.0637,-0.0420]`** | **`-0.0409 [-0.0557,-0.0265]`** | **`-0.0714 [-0.0866,-0.0572]`** |
  | `L52` (final, post-norm) | 0 (head only) | Qwen fresh final resid (`a*=0.12`) | `-0.0189 [-0.0290,-0.0092]` | `-0.0609 [-0.0698,-0.0522]` | `-0.0228 [-0.0339,-0.0121]` | `-0.0694 [-0.0808,-0.0588]` |
  | `L13 / L24 / L38` | 38 / 27 / 13 | Qwen **stale** resid (own fit) | `+0.0000 / +0.0025 / +0.0000` | — | `+0.0000 / +0.0016 / +0.0000` | — |
  | `L13 / L24 / L38` | 38 / 27 / 13 | Qwen **fresh L23 routed slots** (`x_ℓ`, `grad`, `+IDs`, `top4cat`) | null (`-0.0061` to `+0.0018`, CIs cross 0) | — | null (`-0.0006` to `+0.0055`) | — |
  | `L13 / L24 / L38` | 38 / 27 / 13 | Nemotron `reader_only_grad` | `-0.0017 / -0.0015 / -0.0009` | — | `-0.0046 / -0.0006 / -0.0024` | — |

- **Key scientific findings:**
  1. **Information genuinely enters Nemotron's mid-layer computation and is amplified ~2x by its frozen upper
     layers:** Paired `L38 gain - L52 gain` is **`-0.0178 [-0.0278, -0.0073]`** on 360 untouched virgin `zh`
     sources and **`-0.0181 [-0.0284, -0.0071]`** on `std_eval` (pure closed-form linear ridge, zero donor head,
     zero spelling dictionary, zero CE fine-tuning). `L38 fresh_resid_x` beats `base`, `mean_donor`, `wrong_donor`
     (`-0.0917 / -0.1155`), `stale_resid_x` (own fit, `+0.0000`), and `reader_only_grad` (`-0.0357 / -0.0384`).
     Extended val sweep confirms `s*=0.25` is an interior optimum (`0.18: -0.0171`, `0.25: -0.0189`, `0.30: -0.0090`,
     `0.35: +0.0116`).
  2. **High-rank bus requirement holds at mid-layer `L38`:** SVD rank truncation of `L38 fresh_resid_x` (`s*=0.25`)
     on `virgin_test / std_eval`: `r32: -0.0007 / +0.0142` (31.5% var), `r128: -0.0156 / -0.0057`, `r256: -0.0225 /
     -0.0171`, `r512: -0.0311 / -0.0286`, `r1024: -0.0365 / -0.0355` (96.3% var, ~92% of full `-0.0387 / -0.0393`).
  3. **Deterministic state target (`x_ℓ`) vastly outperforms single-token one-hot `-dCE/dx_ℓ` regression**
     (`-0.0409` vs `-0.0045` at `L38`), because one-hot per-token gradients have `R² ≈ -0.003` (`lam=100k` maxed out)
     whereas `x_ℓ` gives `R² = +0.351, cos = 0.722` (even though oracle `-dCE/dx_ℓ` drops CE by `-0.44 / -0.65 / -0.94`
     bits/tok at L13/L24/L38, verifying the propagation path).
  4. **Staleness kills 100% of transfer at every depth**, and **Qwen L23 routed-only MoE slots (`CLAUDE.md` rule 8)**
     yield null transfer at all 3 depths across every pooling/target tested (`mean`, `+128-d IDs`, `id_shuf` null,
     `slot0`, `exp-weighted`, `top4cat`, `x_ℓ`, `-dCE/dx_ℓ`, `orth`, `joint`).
  5. **Sharpest remaining diagnostic before modifying `HFFusedPair`:** Disentangle the remaining donor-side 2x2
     confound — collect fresh Qwen states at **L35 (75% depth) routed-only slots vs L35 residual vs L23 residual**
     (and L47 routed-only slots) to determine whether Qwen's `-0.04` mid-layer transfer requires the accumulated
     **residual stream** (challenging rule 8 at 30B cross-tokenizer scale) or simply a deeper MoE layer (L35/L47
     routed-only slots).

**2026-11-29 (night), multi-depth Qwen donor 2x2 matrix + simultaneous multi-layer stacking (`mid_donor.pt`, `midprobe_multi.json`):**
- Implemented exact windowed multi-depth donor collection (`collect_donor_multi_windowed`) and simultaneous
  multi-layer injection (`eval_mid_multi_injections`) in `blammoe/pilot/midprobe.py` / `scripts/pilot_midprobe.py`
  (verified `< 1e-10` and `< 1e-6` on CPU float64 in `tests/test_midprobe.py`, 6 passed).
- **Exact-prefix sharing speedup:** On `probe_nq_zh2`, **85.1%** of fresh `zh` train prefixes (`83.5%` eval) are
  exact prefixes of Qwen's full window (`tail == 0`), and only ~15% diverge by 1–2 tokens at the open pre-token.
  This let us collect ALL 36,000 train + 3,072 eval fresh Qwen states at `L11 (25%)`, `L23 (50%)`, `L35 (75%)`,
  and `L47 (100%)` in 30 min, capturing **100% routed-only MoE outputs** (single-layer router-weighted `moe_sum`,
  unweighted `slots_mean`, and cumulative routed-only `cum_moe_sum = sum_{j<=l} moe_out[j]` — zero attention, zero
  embeddings, zero shared expert, rule 8) alongside full post-block residuals (`resid`) and `resid_norm`.
- **Headline 2x2 donor + multi-layer stacking results** (same 2,880 fit / 360 val / **360 untouched `virgin_test`** /
  **64 `std_eval`** split; closed-form `x_l` WP4 ridge, `s*` selected strictly on `val`, zero donor head / vocab
  dictionary / CE fine-tuning):

  | Nemotron target | Qwen donor carrier | Carrier type | `virgin_test` (360 NEW src) `-base` | `virgin_test` `-mean` | `std_eval` (64 src) `-base` | `std_eval` `-mean` |
  |---|---|---|---|---|---|---|
  | `L13` (25%) | `qL35_cum_moe` (0..35) | **100% routed MoE** | **`-0.0089 [-0.0146,-0.0029]`** | `-0.0143` | **`-0.0146 [-0.0219,-0.0078]`** | `-0.0172` |
  | `L13` (25%) | `qL35_resid` | Full residual | `-0.0088 [-0.0144,-0.0032]` | `-0.0142` | `-0.0163 [-0.0235,-0.0095]` | `-0.0189` |
  | `L24` (50%) | `qL23_cum_moe` (50% matched) | **100% routed MoE** | **`-0.0091 [-0.0152,-0.0024]`** | `-0.0182` | **`-0.0091 [-0.0164,-0.0019]`** | `-0.0182` |
  | `L24` (50%) | `qL23_resid` (50% matched) | Full residual | `-0.0092 [-0.0157,-0.0022]` | `-0.0183` | `-0.0092 [-0.0165,-0.0017]` | `-0.0183` |
  | `L24` (50%) | `qL35_cum_moe` (0..35) | **100% routed MoE** | **`-0.0131 [-0.0199,-0.0063]`** | `-0.0220` | **`-0.0207 [-0.0278,-0.0135]`** | `-0.0295` |
  | `L24` (50%) | `qL35_resid` | Full residual | **`-0.0201 [-0.0267,-0.0132]`** | `-0.0290` | **`-0.0254 [-0.0328,-0.0178]`** | `-0.0341` |
  | `L38` (75%) | `qL35_slots_mean` (1 layer) | **Single-layer MoE** | **`-0.0056 [-0.0084,-0.0027]`** | `-0.0030` | **`-0.0030 [-0.0058,-0.0002]`** | `-0.0046` |
  | `L38` (75%) | `qL47_moe_sum` (1 layer) | **Single-layer MoE** | **`-0.0100 [-0.0143,-0.0057]`** | `-0.0066` | **`-0.0070 [-0.0112,-0.0031]`** | `-0.0089` |
  | `L38` (75%) | `qL47_slots_mean` (1 layer) | **Single-layer MoE** | **`-0.0110 [-0.0150,-0.0068]`** | `-0.0076` | **`-0.0064 [-0.0107,-0.0020]`** | `-0.0084` |
  | `L38` (75%) | `qL35_cum_moe` (75% matched) | **100% routed MoE** | **`-0.0177 [-0.0232,-0.0123]`** | `-0.0145` | **`-0.0122 [-0.0179,-0.0068]`** | `-0.0185` |
  | `L38` (75%) | `qL47_cum_moe` (0..47) | **100% routed MoE** | **`-0.0258 [-0.0335,-0.0180]`** | `-0.0282` | **`-0.0209 [-0.0300,-0.0121]`** | `-0.0363` |
  | `L38` (75%) | `qFinal_resid_norm` | Full residual | `-0.0345 [-0.0426,-0.0265]` | `-0.0370` | `-0.0339 [-0.0449,-0.0238]` | `-0.0494` |
  | **`L24+L38` stack** | **`qL35_cum_moe` + `qL47_cum_moe`** | **100% routed MoE** | **`-0.0304 [-0.0402,-0.0204]`** | **`-0.0464`** | **`-0.0332 [-0.0451,-0.0218]`** | **`-0.0572`** |
  | **`L24+L38` stack** | **`qL35_resid` + `qFinal_resid`** | **Full residual** | **`-0.0404 [-0.0509,-0.0298]`** | **`-0.0567`** | **`-0.0476 [-0.0605,-0.0350]`** | **`-0.0709`** |

- **What this settles:**
  1. **Routed-only MoE experts DO transfer at 30B scale (`CLAUDE.md` rule 8 validated):** Even a *single* deeper
     Qwen MoE layer (`L35` or `L47`, 8 routed experts only) transfers significantly on both untouched virgin and
     eval sources (`-0.0056 / -0.0030` at L35; `-0.0110 / -0.0070` at L47; all `-base` and `-mean` CIs strictly
     `< 0`). Our earlier slot null was purely because `donor.pt` sampled a single mid-stack layer (`L23`), where
     any single layer's routed delta is tiny.
  2. **70–100% of Qwen's transferable `zh` knowledge lives in its routed MoE experts, spread across layers:**
     Accumulating Qwen's routed-only MoE outputs across layers (`cum_moe`, zero attention, zero embeddings) matches
     `99–100%` of the full residual stream at `L13` and `L24` (`-0.0091` vs `-0.0092` at matched 50%→50%) and
     `62–75%` at `L38` (`-0.0258` vs `-0.0345`).
  3. **Diagonal-shifted depth alignment + multi-layer stacking beats every single layer alone:** Nemotron `L13/L24`
     receive best from Qwen `L35` (mid-stack semantic space), while `L38` receives best from Qwen `L47`. Stacking
     `L24(0.15) + L38(0.18)` strictly outperforms every single layer on BOTH pure routed-only MoE (**`-0.0304`**
     virgin / **`-0.0332`** eval — `1.5–1.6x` final-layer full-residual transfer using *routed MoE experts alone*)
     and full residuals (**`-0.0404`** virgin / **`-0.0476`** eval — `2.1x` final-layer transfer, ~40% of the
     `-0.1205` vocab-dictionary logit bridge with zero donor head and zero CE training).
  4. **Clear blueprint for live `HFFusedPair`:** (a) Fresh prefix-honest states via causal `lcp` tail-replay (~85%
     exact-prefix cache hit rate on `zh`, only 1–2 provisional tokens on the remaining ~15%), (b) accumulate or
     connect routed-only MoE outputs across multiple layers rather than reading a single mid-layer's 8 slots in
     isolation, (c) wide bus (`d_bus >= 512..1024`) with WP4 ridge warm-start, and (d) multi-depth uneven links
     (heavier at `50%` and `75%`, lighter early).

**2026-11-29 (late night), Rung 1 — learned per-token multi-layer routing translator (`blammoe/pilot/midrouter.py`, `scripts/pilot_midrouter.py`, `midrouter.json`):**
- Built and verified factorized per-token routers (`LayerSlotRouter` / `MultiLayerMidRouter`: `slot_probs = softmax(s_slots)`
  over Qwen layers `{L11, L23, L35, L47}` × `g = sigmoid(s_gate(x, p_routed))` with direct geometric skip inspecting
  `[cos, log_norm_ratio, rel_dist, log_x_norm]` + optional low-rank `d_proj=32` content bilinear scorer; verified on CPU
  float64 in `tests/test_midrouter.py`, 3 passed including `< 1e-6` uncached hook parity, signal-vs-noise slot selection,
  and `p_wrong` self-protection).
- Trained 5 independent 3-layer routers (`L13, L24, L38` simultaneously, 240 steps, early-stopped on `val`) end-to-end
  through frozen 30B Nemotron's upper layers on `probe_nq_zh2` (`fit=2,880 src`, `val=360 src`, `virgin_test=360 NEW src`,
  `std_eval=64 src`):

  | Variant (`L13+L24+L38` learned router) | Carrier type | `p_wrong` | `virgin_test` `-base` | `virgin_test` `-mean` | `virgin` `wr-base` | `std_eval` `-base` | `std_eval` `wr-base` | `vs fixed stack` (virgin/eval) |
  |---|---|---|---|---|---|---|---|---|
  | `moe_cum_geom` (909 params) | **100% routed MoE** | 0.00 | `-0.0258 [-0.0350,-0.0166]` | `-0.0397` | `+0.0318` | `-0.0223 [-0.0360,-0.0081]` | `+0.0439` | `+0.0058 / +0.0106` |
  | **`moe_cum_content`** | **100% routed MoE** | 0.00 | **`-0.0381 [-0.0495,-0.0263]`** | **`-0.0656`** | `+0.0783` | **`-0.0379 [-0.0514,-0.0248]`** | `+0.0850` | **`-0.0064 [-0.0126,-0.0004]`** / `-0.0049` |
  | **`moe_cum_safe`** | **100% routed MoE** | 0.15 | **`-0.0364 [-0.0481,-0.0248]`** | **`-0.0439`** | **`+0.0140`** | **`-0.0345 [-0.0485,-0.0205]`** | **`+0.0163`** | `-0.0048 / -0.0016` |
  | **`resid_content`** | Full residual | 0.00 | **`-0.0502 [-0.0638,-0.0363]`** | **`-0.1001`** | `+0.1543` | **`-0.0535 [-0.0717,-0.0360]`** | `+0.1910` | `-0.0071 / -0.0072` |
  | **`resid_safe`** | Full residual | 0.15 | **`-0.0460 [-0.0575,-0.0342]`** | **`-0.0516`** | **`+0.0065`** | **`-0.0489 [-0.0643,-0.0345]`** | **`+0.0103`** | `-0.0030 / -0.0026` |

- **Emergent routing behaviors learned purely from CE (zero hand-coded layer pairings or difficulty labels):**
  1. **Automatic diagonal depth discovery:** Both pure routed MoE and residual routers independently sharpened onto
     `L13 -> 59-71% Q_L35`, `L24 -> 77-85% Q_L35`, `L38 -> 70-76% Q_L47/Final` (rejecting noisy `Q_L11/L23` to 3-8%).
  2. **Per-token difficulty selectivity:** Without any difficulty supervision, gates correlate strongly with Nemotron's
     solo surprisal (`corr = +0.35 to +0.38` at `L13`, `+0.26` at `L24`, `+0.32 to +0.34` at `L38`), opening ~2x wider on
     hard tokens (`> 4 bits`) than easy tokens (`< 1 bit`; e.g., `resid_content` L13 p10=0.033 vs p90=0.332).
  3. **Wrong-donor self-protection (`*_safe`):** Adding 15% self-supervised cross-window donor roll during training makes
     `resid_safe` slash gates `0.12/0.28/0.17 -> 0.05/0.10/0.07` on disjoint wrong partners — cutting wrong-donor harm
     **24x** (`+0.154 -> +0.0065` virgin, `+0.191 -> +0.0103` eval) while still beating the fixed-scale stack on correct
     donors; `moe_cum_safe` cuts wrong-donor harm **5.6x** (`+0.078 -> +0.0140`) while delivering `-0.0364 / -0.0345` from
     pure routed MoE experts alone.
  4. **Beats forced fixed-scale stacks:** Learned per-token routing statistically beats the forced `L24+L38` fixed stack
     on pure routed MoE (`-0.0381` vs `-0.0316`, paired `-0.0064 [-0.0126, -0.0004]`) and reaches `-0.0502` (virgin) /
     `-0.0535` (eval) on full residuals (**2.35x** final-layer transfer, **44%** of the `-0.1205` logit bridge with zero
     vocab dictionary and zero donor head).

**2026-11-30, definitive cross-tokenizer partner-shift evaluation (`blammoe/pilot/shift.py`, `scripts/pilot_midrouter_shift.py`, `midrouter_shift.json`):**
- Built a reusable streaming evaluation proving whether expert merging genuinely changes the reader's output
  specifically *toward the partner* (independently of whether CE improves), across 3 complementary spaces:
  (1) native 131k token-space JS/TV/top-1 flip + specificity vs `mean_donor` + dependence vs `wrong_donor`,
  (2) exact 256-way common next-byte space (`byte_attraction`, `net_attraction_vs_mean`, `toward_vs_wrong` on exact
  byte-aligned boundaries — 30B analogue of `toy_partner_shift.py`), and (3) multi-byte continuation compatibility
  (`top1_compat_gain_vs_solo`, `top1_adopt_on_disagree` vs `mean`/`wrong`, plus concrete flip examples).
  Unit-tested (`tests/test_shift.py`, 2 passed) to reject identity, random noise, and constant domain bias.
- **Results on `probe_nq_zh2` (`virgin_test` = 360 untouched sources / `std_eval` = 64 sources):**
  ALL 4 content/safe routers — including **100% pure routed-only MoE (`moe_cum_content`, `moe_cum_safe`)** — pass
  `DEFINITIVE_PARTNER_SHIFT = True` on BOTH splits (all 95% CIs strictly > 0):

  | Variant | Split | `DEFINITIVE` | `JS(m,solo)` | `top1_flip` | `byte_attr` (`net vs mean`) | `top1_compat` gain vs solo | `adopt_disagree` (merged vs `mean` / `wrong`) |
  |---|---|---|---|---|---|---|---|
  | **`moe_cum_safe`** (100% MoE) | `virgin` | **True** | `0.0081` | **`6.5%`** | **`+0.0060` (`+0.0054 [+0.0046,+0.0063]`)** | **`+0.90%`** | **`5.8%`** vs `3.5%` / `3.6%` (`+2.29%` vs mean) |
  | **`moe_cum_safe`** (100% MoE) | `eval` | **True** | `0.0080` | **`6.8%`** | **`+0.0061` (`+0.0061 [+0.0052,+0.0070]`)** | **`+1.06%`** | **`7.1%`** vs `3.6%` / `3.7%` (`+3.52%` vs mean) |
  | **`moe_cum_content`** (100% MoE) | `virgin` | **True** | `0.0080` | **`7.1%`** | **`+0.0059` (`+0.0062 [+0.0052,+0.0071]`)** | **`+0.93%`** | **`6.3%`** vs `4.8%` / `5.8%` |
  | **`resid_safe`** | `virgin` | **True** | `0.0078` | **`6.6%`** | **`+0.0068` (`+0.0064 [+0.0056,+0.0073]`)** | **`+1.11%`** | **`6.4%`** vs `3.2%` / `3.2%` (`+3.15%` vs mean) |
  | **`resid_safe`** | `eval` | **True** | `0.0075` | **`6.4%`** | **`+0.0069` (`+0.0066 [+0.0056,+0.0078]`)** | **`+1.43%`** | **`7.3%`** vs `3.3%` / `3.2%` (`+3.97%` vs mean) |

- Concrete `virgin_test` flips under `moe_cum_safe` (100% routed MoE) include Nemotron flipping greedy top-1 directly
  to Qwen's lexical choice even when differing from ground truth (e.g., `阿帕拉契`: solo `'造'` → merged `'亚'` = Qwen `'亚'`;
  `經過 \n順`: solo `'利'` → merged `'治'` = Qwen `'治'`; `軟式`: solo broken byte → merged `'網'` = Qwen `'網'`;
  `|bgcolor=...||`: solo `'比'` → merged `'bg'` = prefix of Qwen `'bgcolor'`).

**2026-11-30, second-domain (`maths`) replication (`probe_nq_maths2`, 2,000 train sources = 20,000 pos → 1,600 fit / 200 val / 200 untouched `virgin_test` + 64 `std_eval` = 3,072 pos):**
- Exact-prefix cache hit rate on `maths` is **97.5%** train (`tail = 2.5%`) and **97.9%** eval (`tail = 2.1%`) — confirming
  fresh causal partner states require almost zero extra prefill compute on structured technical text.
- **CE results (`virgin_test` base `1.7512` / `std_eval` base `1.6629`, fixed stacks `-0.0290 / -0.0209` MoE, `-0.0354 / -0.0343` resid):**

  | Variant | `virgin_test` `-base` | `-mean` | `wr-base` | `vs_fixed` | `std_eval` `-base` | `-mean` | `wr-base` |
  |---|---|---|---|---|---|---|---|
  | **`moe_cum_content`** (100% MoE) | **`-0.0426 [-0.0596,-0.0262]`** | `-0.0538` | `+0.0543` | **`-0.0136 [-0.0249,-0.0030]`** | **`-0.0228 [-0.0333,-0.0121]`** | `-0.0353` | `+0.0607` |
  | **`moe_cum_safe`** (100% MoE) | **`-0.0336 [-0.0482,-0.0202]`** | `-0.0347` | **`+0.0040`** | `-0.0046 [-0.0155,+0.0048]` | **`-0.0201 [-0.0288,-0.0113]`** | `-0.0194` | **`+0.0043`** |
  | **`resid_content`** | **`-0.0520 [-0.0697,-0.0348]`** | `-0.0577` | `+0.0467` | **`-0.0166 [-0.0281,-0.0060]`** | **`-0.0370 [-0.0520,-0.0235]`** | `-0.0498` | `+0.0633` |
  | **`resid_safe`** | **`-0.0523 [-0.0713,-0.0345]`** | `-0.0597` | `+0.0229` | **`-0.0170 [-0.0281,-0.0065]`** | **`-0.0384 [-0.0534,-0.0243]`** | `-0.0447` | `+0.0240` |

- **Definitive partner-shift results on `probe_nq_maths2`:**
  - On `virgin_test` (200 untouched `maths` sources): BOTH **`moe_cum_safe` (100% routed MoE)** and **`resid_safe`** pass
    **`DEFINITIVE_PARTNER_SHIFT = True`** across all 3 spaces:
    - `moe_cum_safe`: `JS=0.0038`, `top1_flip=3.15%`, `byte_attr=+0.0023 [+0.0013,+0.0034]` (`net_vs_mean=+0.0022 [+0.0014,+0.0031]`),
      `top1_compat_gain=+0.65% [+0.05,+1.25]`, `adopt_disagree=5.93%` vs `3.09%` mean / `4.12%` wrong (`+2.84% [+1.06,+4.85]` vs mean).
    - `resid_safe`: `JS=0.0074`, `top1_flip=4.95%`, `byte_attr=+0.0038 [+0.0023,+0.0053]` (`net_vs_mean=+0.0040 [+0.0029,+0.0052]`),
      `top1_compat_gain=+1.00% [+0.25,+1.75]`, **`adopt_disagree=10.05%`** vs `6.19%` mean / `7.47%` wrong (`+3.87% [+1.48,+6.40]` vs mean).
  - On `std_eval` (64 `maths` sources): ALL 4 content/safe routers pass `output_changed=True`, `partner_specific=True`,
    AND strictly positive `byte_attr` / `net_vs_mean` (`+0.0013..+0.0037`, +4–7σ) and higher `adopt_disagree` than `mean`
    (`5.19% vs 3.98%` `moe_cum_safe`, `9.00% vs 7.61%` `resid_safe`); the binary `top1_compat_gain` CI grazes 0 on 64 docs
    because math `base=1.66` has far fewer solo-disagree tokens (`578 / 3072 = 18.8%`).
  - Concrete `virgin_test` flips under `moe_cum_safe` include pure partner-following flips even when wrong vs ground truth
    (e.g. `bc = dde`: solo/true/mean `'.ic'` → merged `'.D'` matching Qwen `'.Dir'`; `1. x^5< X^3\n2. X^4`: solo/mean `'<'` →
    merged `'+'` = Qwen `'+'`; `Euler path.`: solo/mean `' An'` → merged `' The'` = Qwen `' The'`; `dt$\n•`: solo/mean `'\n\n'` →
    merged `' I'` = Qwen `' I'`, `JS=0.571`, gates `0.36/0.41/0.90`).
  - Same diagonal depth routing (`L24 -> Q35`, `L38 -> Q47`), difficulty gating (`corr = +0.17..+0.27`), and wrong-donor
    self-protection (`moe_cum_safe` cuts wrong-donor harm 13.5x from `+0.0543 -> +0.0040`) emerged spontaneously on `maths`.

**2026-11-30, All-23-MoE-Layer Sharing (`L1 .. L51` — EVERY MoE block of Nemotron-30B; `scripts/pilot_all_layers.py`, `all_layers.json`, `all_layers_ablate.json`, `all_layers_shift.json`):**
- Built scalable all-layer infrastructure (`midprobe.collect_mid_states_only`, eigendecomposition-accelerated
  `midprobe.fit_mid_ridge_multi` fitting all 621 WP4 ridge maps in ~2 min, on-the-fly `midrouter.SlotProjector`,
  zero-copy `midrouter.MaskedRouterView` for causal depth-band ablation; full CPU suite `257 passed, 3 skipped`).
- Attached learned per-token `LayerSlotRouter` modules to **ALL 23 MoE layers of frozen 30B Nemotron**
  (`[1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]`, spanning 2%–100% depth),
  reading 9 evenly spaced Qwen3-30B MoE depths (`Q_L1, 7, 11, 17, 23, 29, 35, 41, 47`) with **symmetric initialization**
  (`null_bias_init=4.0`, `g_0 ≈ 1.8%` at every layer) so the full depth sharing profile is 100% learned by gradient descent.
- **CE & Definitive Partner-Shift results on `probe_nq_zh2` (`virgin_test` = 360 untouched sources / `std_eval` = 64 sources):**

  | Variant | `virgin_test` `-base` | `-mean` | `wr-base` | `std_eval` `-base` | `DEF_SHIFT` (`vir`/`ev`) | `top1_flip` (`vir`/`ev`) | `adopt_disagree` vs `mean` (`vir`/`ev`) |
  |---|---|---|---|---|---|---|---|
  | **`moe_cum_all23_safe`** (100% MoE, 23L) | **`-0.0523 [-0.0667,-0.0384]`** | `-0.0621` | **`+0.0127`** | **`-0.0552 [-0.0712,-0.0391]`** | **True / True** | **`7.92% / 8.01%`** | **`7.72%` vs `3.62%`** / **`9.07%` vs `3.08%`** |
  | **`moe_cum_all23_content`** (100% MoE, 23L) | **`-0.0595 [-0.0761,-0.0430]`** | `-0.1469` | `+0.2261` | **`-0.0634 [-0.0821,-0.0444]`** | **True / True** | **`9.28% / 8.95%`** | **`9.54%` vs `6.23%`** / **`10.06%` vs `6.98%`** |
  | **`moe_cum_all22_nofinal_safe`** (100% MoE, L1..49) | **`-0.0546 [-0.0685,-0.0403]`** | `-0.0927` | `+0.0254` | **`-0.0536 [-0.0690,-0.0377]`** | **True / True** | **`7.75% / 7.36%`** | **`7.72%` vs `4.26%`** / **`8.16%` vs `4.44%`** |
  | **`moe_single_all23_safe`** (single-layer MoE only) | **`-0.0176 [-0.0254,-0.0099]`** | `-0.0151` | **`+0.0042`** | **`-0.0111 [-0.0177,-0.0051]`** | False / False* | `3.97% / 3.81%` | `3.94%` vs `2.99%` / `2.90%` vs `1.99%` |
  | **`resid_all23_safe`** (full resid, 23L) | **`-0.0724 [-0.0884,-0.0552]`** | `-0.1139` | `+0.0307` | **`-0.0705 [-0.0899,-0.0511]`** | **True / True** | **`9.28% / 9.44%`** | **`9.93%` vs `4.10%`** / **`11.79%` vs `4.26%`** |

  (*`moe_single_all23_safe` uses ZERO cumulative sum across Qwen layers — Nemotron's own residual stream accumulates
  single-layer Qwen MoE outputs across 23 layers to reach 1.76x single-layer `-0.0100`, with strictly positive
  `byte_attr` `+0.0025/+0.0019` and `net_vs_mean` `+0.0016/+0.0016` on both splits.)
- **Emergent 23-layer sharing depth curve (`moe_cum_all23_safe`, starting symmetrically at `1.8%` everywhere):**
  - Slams **Layer 1 (`L01`, 2% depth) down 120x to `0.015%`** (`L03=0.056%`, `L06=0.031%`, `L08=0.121%`), rises smoothly
    through early-mid (`L10=1.28%`, `L13=1.97%`, `L15=3.76%`, `L17=2.35%`, `L20=4.67%`, **`L22=8.85%`**), peaks around
    Nemotron's full-attention layer #5 `L33` (**`L34=12.05%`**, **`L36=13.16%`**; `resid`: `L31=19.74%`, `L36=22.36%`),
    adds a clean late band (`L38=3.38%`, **`L47=4.50%`** switching from `Q41 -> Q47`), and **completely shuts off the final
    layer `L51` (`0.002%`)** — the exact opposite of toy last-layer handover!
  - Strong wrong-donor self-protection across depth (`open sum = 0.66 -> 0.24`, e.g., `L36: 13.2% -> 2.8%`, 4.7x slam).
- **Causal depth-band ablation on `moe_cum_all23_safe` (`virgin_test` / `std_eval`, `full = -0.0538 / -0.0545`):**
  - **`only_early` (`L1..L17`, 8L):** **`-0.0057 [-0.0091,-0.0022]`** / **`-0.0058 [-0.0093,-0.0024]`** (statistically significant causal contribution even from the first third of the network alone!).
  - **`only_mid` (`L20..L36`, 8L):** **`-0.0469 [-0.0587,-0.0345]`** / **`-0.0487 [-0.0623,-0.0361]`** (core hub, ~87% of gain; `vs_full = +0.0068 [+0.0027,+0.0112]` proves early+late add statistically significant extra gain).
  - **`only_late` (`L38..L49`, 6L):** **`-0.0188 [-0.0232,-0.0145]`** / **`-0.0173 [-0.0222,-0.0124]`** (`drop_late vs_full = +0.0072 [+0.0034,+0.0108]` / `+0.0043 [+0.0004,+0.0080]` — strictly necessary).
  - **`only_final` (`L51`, 1L):** `-0.0004` / `+0.0015` (`drop_final vs_full = 0.0000` on BOTH splits — zero last-layer handover!).
- Note: Pure routed MoE across all 23 layers (`-0.0595 / -0.0634`) beats our earlier 3-layer full-residual router (`-0.0502 / -0.0535`),
  and `resid_all23_safe` reaches **`-0.0724`** (**60%** of the `-0.1205` spelling-dictionary logit bridge with zero dictionary and zero donor head).

**2026-11-30, Rung 2 Direct Cross-Model Expert Calling (`blammoe/pilot/xcall.py`, `scripts/pilot_xcall.py`, `xcall/xcall.json`):**
- Tested whether frozen Nemotron's mid-layer state (`L22, L36`) can directly invoke Qwen's actual frozen 4-bit 128-expert
  blocks (`Q_L35, Q_L47`, extracted in just `0.68 GB VRAM`, **zero Qwen backbone**) via `W_in -> Qwen_MoE -> W_out`.
- **Finding 1 (Geometric alignment is real):** A closed-form linear projection `W_in(x_L36) -> u_hat` (`val cos = 0.746`,
  `R² = 0.370`) achieves **`86.8%` top-8 expert routing overlap** with Qwen's true backbone routing (**14x above 6.2% chance**,
  `45.2%` exact top-1 match out of 128 experts) and **`0.904` cosine similarity** with Qwen's true `L47` MoE output
  (`L22 -> Q35`: `72.7%` top-8 overlap, `44.1%` exact top-1, `y_hat cos = 0.354`).
- **Finding 2 (Clean scientific NULL on isolated 2-layer FFN calling without Qwen's backbone):**
  - On `virgin_test` / `std_eval`, `xcall_native` (`-0.0068 / -0.0009`) and `xcall_learned` (`-0.0052 / +0.0016`) do NOT
    beat the matched-capacity `reader_only_lin` control (`-0.0070 / -0.0007`, contrast `+0.0001 / -0.0002`) or the
    128-expert derangement control (`xcall_native_shuf = -0.0053 / -0.0012`), and fail `DEFINITIVE_PARTNER_SHIFT` (`DEF=False`).
  - Even `xcall_native_oracle` (feeding Nemotron's `u_hat` into Qwen's **100% exact true backbone expert IDs**) only gets
    `-0.0072 / -0.0028` — proving the bottleneck is NOT routing (`86.8%` overlap already!) but that Qwen's Chinese
    knowledge is accumulated across 48 layers of its own Chinese-native processing, not stored in 2 isolated FFN lookups.
  - Together with the All-23-Layer result (`-0.0523..-0.0634`, `DEF=True` +14σ), this validates the core BLaMMoE
    dual-model architecture: both MoEs need to run side-by-side sharing routed experts across depth.

**2026-11-30, Live 30B + 30B Multi-Token Autoregressive Fused Generation (`blammoe/pilot/live_gen.py`, `scripts/pilot_live_gen.py`, `all_layers/live_gen_moe_cum_all23_safe.json`):**
- Loaded BOTH frozen 4-bit 30B MoE models (`Nemotron-3-Nano-30B` + `Qwen3-30B-A3B`) live together on GPU 0 alongside
  our trained 23-layer routed-MoE router (`moe_cum_all23_safe`) + folded WP4 ridge maps in **42.62 GB VRAM** (out of 65 GB).
- Generated free-running 28-token greedy continuations across **32 untouched `virgin_test` Chinese Wikipedia prompts**
  under `solo_nemotron`, `merged_moe_all23` (100% pure routed MoE across all 23 layers), `mean_donor_control`, and `solo_qwen`:
  - **Multi-token divergence:** **`81.2%` (`26/32`)** diverged from `solo_nemotron` (mean first diff tok = `10.7`,
    mean char edit distance = **`0.344`**) and **`78.1%` (`25/32`)** diverged specifically from `mean_donor_control`
    (mean edit = **`0.325`** vs `mean-vs-solo = 0.208` — 1.65x larger shift from live partner experts than constant mean).
  - **Fluency & partner pull:** Completely fluent, coherent Chinese (`nem_bpc` diff `+0.027`, zero garbling/collapse)
    while pulling mean Qwen `bits/char` of generated text downward (`solo 1.6564 -> mean 1.6231 -> merged 1.6058`,
    `-0.0506 [-0.1775,+0.0595]` vs solo; `-0.0173 [-0.1097,+0.0719]` vs mean; `edit_to_qwen -0.0193 [-0.0460,+0.0049]`).
  - Concrete live rollouts include `wiki-zh#15485` (Yoko Ono: solo `'啟了她的第一堂繪畫課'` → merged `'學，在一所美國學校就讀。1937年，小野一家回到日本'` matching Qwen's `'學'` at token 0 and ground truth `'1937年，小野一家'`),
    `wiki-zh#10019` (metallurgy: solo `'，而非独立的热处理工艺'` → merged `'，而正火（德文：Normalisieren）是一种热处理工艺'` matching Qwen's `'，而...'` structure), and
    `wiki-zh#12233` (solo hallucinated `'公略师范学校'` → merged `'组建公略步兵学校，汪东兴任公略步兵学校政治部主任'`, Qwen `bpc 1.917 -> 0.772`).
- Also added exact `qwen3_moe` reader support to `midprobe.py` (8/8 CPU tests passing, `< 1e-6` hook parity + strict
  prefix-honesty) and configured `probe_qn_de2` (`Nemotron -> Qwen` on `de`, 2,000 train sources) for bidirectional proof.

**2026-11-30, Reverse-Direction Bidirectional Proof (`Nemotron -> Qwen` on German `de`, `probe_qn_de2`, `all_layers.json`, `all_layers_ablate.json`, `all_layers_shift.json`):**
- Proved **true bidirectional** cross-architecture, cross-tokenizer routed-only MoE sharing: **24 evenly spaced frozen
  30B Qwen MoE layers (`Q1, Q3, ..., Q47`)** reading **9 evenly spaced frozen 30B Nemotron MoE layers
  (`N1, 6, 13, 20, 27, 34, 40, 45, 51`, 100% routed-only MoE strictly excluding Nemotron's shared expert per rule 8)**
  on 2,000 German sources (`1,600 fit / 200 val / 200 untouched virgin_test` + `64 std_eval`; exact-prefix cache hit
  `80.5%` train / `81.4%` eval). Note Nemotron's solo advantage on `de` is only `~0.02 bpc` (25x smaller than Qwen's
  `+0.51 bpc` advantage on `zh`), making this a stringent stress test!
- **CE & Definitive Partner-Shift results on `probe_qn_de2` (`virgin_test` base `2.4869` / `std_eval` base `2.2213`):**

  | Variant | `virgin_test` `-base` | `-mean` | `wr-base` | `std_eval` `-base` | `DEF_SHIFT` (`vir`/`ev`) | `byte_net_m` (`vir`/`ev`) | `adopt_disagree` vs `mean` (`vir`/`ev`) |
  |---|---|---|---|---|---|---|---|
  | **`moe_cum_all22_nofinal_safe`** (100% MoE, Q1..45) | **`-0.0176 [-0.0280,-0.0069]`** | `-0.0197` | **`+0.0015`** | **`-0.0089 [-0.0149,-0.0031]`** | **True / False*** | **`+0.0014 / +0.0014`** | **`5.85%` vs `3.09%`** / `4.03%` vs `3.58%` |
  | **`moe_cum_all23_safe`** (100% MoE, Q1..47) | **`-0.0150 [-0.0276,-0.0020]`** | `-0.0161` | **`+0.0031`** | **`-0.0075 [-0.0147,-0.0004]`** | False* / False* | **`+0.0012 / +0.0011`** | `5.53%` vs `3.58%` / `5.37%` vs `4.03%` |
  | **`moe_cum_all23_content`** (100% MoE, Q1..47) | **`-0.0157 [-0.0295,-0.0021]`** | `-0.0178` | `+0.0131` | **`-0.0082 [-0.0157,-0.0007]`** | False* / False* | **`+0.0015 / +0.0016`** | `6.18%` vs `5.04%` / `6.15%` vs `5.59%` |
  | **`resid_all23_safe`** (full resid, Q1..47) | **`-0.0323 [-0.0466,-0.0177]`** | `-0.0305` | **`-0.0028`** | **`-0.0167 [-0.0251,-0.0085]`** | **True / True** | **`+0.0026 / +0.0025`** | **`7.80%` vs `3.25%`** / **`7.38%` vs `3.80%`** |

  (*Every routed-MoE variant passes `output_changed`, `partner_specific`, and strictly positive `byte_attr` /
  `byte_net_m` at +4–8σ on BOTH splits; on the smaller 64-doc `std_eval` the noisy binary `top1_compat_gain` CI grazes 0.)
- **Same emergent uneven depth curve in reverse (`Nemotron -> Qwen`):** early Qwen layers `Q1..Q17` slam near zero
  (`0.01%–0.9%`), rising through mid-layers (`Q19=1.75%`, `Q23=4.25%`, `Q27=5.95%`) and late layers (`Q39=10.2%` resid,
  `Q41=4.47%` MoE, `Q45=3.52%` switching cleanly from `N40 -> N51`), slamming 4.4x on wrong donors (`Q39: 10.2% -> 2.3%`).
- Concrete German `virgin_test` flips under `moe_cum_all22_nofinal_safe` (100% routed-only Nemotron MoE, no final layer):
  `...Schwimmfuß.\n\nSe`: Qwen solo/mean `'it'` → merged **`'h'`** matching Nemotron `'hens'` and ground truth `'h'`;
  `...Brundtland-Berichts).`: Qwen solo/mean/truth `' Nach'` → merged **`' Die'`** matching Nemotron `' Die'`;
  `...auf dem Kloster`: Qwen solo `'hof'` → merged **`'berg'`** matching Nemotron `'berg'`;
  `...Hauptmann der Reserve.\n\n`: Qwen solo hallucinated `'Assistant'` → merged **`'Nach'`** matching Nemotron `'Nach'`.

**2026-11-30 (late), Dual-Model Independent Adversarial Review (Claude Opus 5.5 + Codex GPT), `adopt_on_partner_wrong`, All-23-Layer `maths`, Zero-Shot 5-Domain Safety, and Per-Expert Selection Engine:**
- **Independent CPU read-only reviews (`results/pilot_qn/review_20261130_opus55.md` and `review_20261130_codex.md`):**
  - Both independently verified zero future-token leak in the detached-past engine, exact source-disjoint splitting
    (`fit`/`val`/`virgin_test`/`std_eval`), strict rule-8 routed-only collection (subtracting Nemotron's shared expert),
    correct document/pair bootstrap clustering, and JSON parity.
  - **Key caveats & framing tightenings adopted immediately:**
    1. *Rule-7 scope note:* All 30B detached-past probes (`midprobe.py`, `midrouter.py`, `all_layers`, `live_gen.py`)
       enforce prefix-honesty by construction (exact token prefix equality asserted at `midprobe.py:742`; single-token
       detached forward reads strictly clean causal past). They do NOT run `toy_fused_audit.py` because there is no
       fused-history bus yet; whenever full-sequence persistent-state `HFFusedPair` BPTT is enabled, a full float64
       prefix-honest audit remains mandatory.
    2. *`xcall` framing:* The null is specifically for isolated 2-layer `x_l -> u_hat -> y_hat -> x_l` FFN autoencoding
       without Qwen context (and the `86.8%` routing overlap lacks a frequency baseline); it does not prove a general
       impossibility theorem.
    3. *`live_gen` framing:* Frame accurately as *"live greedy rollout with current-position injection"* over clean native
       history; the `81.2%` divergence (`78.1%` vs mean) demonstrates genuine multi-token output change, while partner-
       direction CIs (`qwen_bpc`, `edit_to_qwen`) cross 0 on N=32.
    4. *`cum_moe` framing:* Describe as *"the sum of the donor's routed-expert writes to its residual stream (excluding
       embeddings, attention writes, and shared expert)"* rather than claiming individual expert selection or ruling out
       attention context before the `cum_attn` vs `cum_moe` control runs.
    5. *`probe_qn_de2` cherry-picking caveat:* Only 1 of 8 MoE-only variant×split cells (`moe_cum_all22_nofinal_safe` on
       `virgin_test`) passes the full conjunctive `DEFINITIVE_PARTNER_SHIFT` (all pass `byte_attr`/`net_vs_mean` +4–8σ,
       but `std_eval` binary `top1_compat` CI grazes 0), and all exploratory runs so far are 1 training seed. Confirmatory
       multi-domain work will pre-register one primary variant, 3 seeds, and a sealed never-evaluated test split.
- **Claude's killer metric `adopt_on_partner_wrong` added to `blammoe/pilot/shift.py` (`tests/test_shift.py`, 2 passed):**
  - Restricts partner adoption strictly to positions where **partner top-1 ≠ ground truth AND solo ≠ partner**, removing
    any confound from simply moving toward truth.
  - **`probe_nq_zh2` results (`all_layers_shift.json`, >5σ on BOTH splits):**
    - `moe_cum_all23_safe` (100% MoE): **`7.27%`** vs `3.43%` mean / `3.43%` wrong (`+3.84% [+2.15,+5.53]` virgin);
      **`7.55%`** vs `2.76%` mean / `2.76%` wrong (`+4.80% [+3.11,+6.54]` eval — **2.74× rate, +5.5σ!**).
    - `resid_all23_safe`: **`9.35%`** vs `3.63%` mean (`+5.71% [+3.99,+7.45]`); **`9.83%`** vs `3.36%` mean / `2.16%` wrong
      (`+6.47% [+4.76,+8.33]` vs mean, `+7.67% [+5.31,+10.24]` vs wrong!).
- **All-23-MoE-Layer Sharing on `probe_nq_maths2` (`all_layers.json`, `all_layers_ablate.json`, 97.5% train / 97.9% eval cache hit):**
  - `virgin_test` (200 NEW `maths` sources, base `1.7508` b/t) / `std_eval` (64 sources, base `1.6640` b/t):
    - **`moe_cum_all23_safe`** (100% MoE): **`-0.0662 [-0.0881,-0.0482]`** (`-mean = -0.0696`, `wr-base = +0.0136`) / **`-0.0383 [-0.0525,-0.0257]`** — **2.0× stronger** than 3-layer `-0.0336`!
    - **`moe_cum_all22_nofinal_safe`**: **`-0.0724 [-0.0967,-0.0511]`** / **`-0.0400 [-0.0542,-0.0271]`**.
    - **`moe_cum_all23_content`**: **`-0.0777 [-0.1041,-0.0544]`** / **`-0.0475 [-0.0644,-0.0328]`**.
    - **`moe_single_all23_safe`** (single-layer MoE only, zero cum sum): **`-0.0332 [-0.0499,-0.0192]`** (`wr-base = -0.0011`) / **`-0.0145 [-0.0237,-0.0053]`**.
    - **`resid_all23_safe`**: **`-0.0861 [-0.1156,-0.0595]`** / **`-0.0680 [-0.0898,-0.0472]`**.
  - **Domain-specific causal depth double-dissociation (`maths` vs `zh`, `moe_cum_all23_safe`):**
    - On `zh`, `only_mid (L20..L36)` carries **87%** (`L34=12.05%`, `L36=13.16%`) and `only_late` carries 35%.
    - On `maths`, **`only_late (L38..L49)` carries 74% virgin / 90% eval** (`-0.0485` of `-0.0655` virgin; `-0.0348` of `-0.0387` eval; `drop_late = +0.0415 / +0.0272`!), peaking sharply at **`L47 = 16.37%`** (vs `L34 = 3.58%`, `L36 = 0.46%`), while `only_mid` carries 29% virgin / 25% eval (`-0.0193 / -0.0096`).
    - BOTH domains slam `L01` (`0.015%` zh, `0.008%` maths) and `L51` (`0.002%` zh, `0.001%` maths, `drop_final = 0.0000`).
- **Zero-Shot 5-Domain Cross-Domain Safety Check (`scripts/pilot_cross_domain.py`, `probe_nq_zh2/all_layers/cross_domain_safety.json`):**
  - Left our **`zh`-ONLY trained 23-layer routers** (`moe_cum_all23_safe`, `moe_cum_all22_nofinal_safe`, `resid_all23_safe`)
    turned ON zero-shot across ALL 5 eval domains (~2,048 pos/domain, never having seen a single non-Chinese token!):
    - **`zh`** (base `2.7031`): `moe_cum_all23_safe = -0.0433 [-0.0586,-0.0267]`, `resid = -0.0693`, `open = 0.636 (wr=0.238)`.
    - **`maths`** (base `1.7248`, **ZERO-SHOT!**): **`moe_cum_all23_safe = -0.0189 [-0.0296,-0.0072]`** (`-dommean = -0.0204`, `wr-base = +0.0005`!), **`resid = -0.0304 [-0.0472,-0.0138]`** (`open = 0.373`, cache hit `97.6%`).
    - **`de`** (base `2.5758`, **ZERO-SHOT!**): `moe_cum_all23_safe = -0.0099 [-0.0232,+0.0029]` (`-dommean = -0.0146`), **`resid = -0.0175 [-0.0332,-0.0019]`** (`-dommean = -0.0268`).
    - **`code_repo`** (base `2.3592`, **ZERO-SHOT!**): `moe_cum_all23_safe = -0.0052 [-0.0135,+0.0031]` (`wr-base = -0.0002`!), **`resid = -0.0155 [-0.0281,-0.0030]`** (`-dommean = -0.0211`).
    - **`prose_2026`** (base `2.9796`, 8 English sources where Nemotron beats Qwen, **ZERO-SHOT!**): `moe_cum_all23_safe = +0.0069 [-0.0023,+0.0158]` (tiny +0.23% cost, CI crosses 0, `-dommean = -0.0022`), `resid = +0.0132 [-0.0004,+0.0243]`.
- **New Engines Built & Completed (2026-12-01, CPU `24 passed` across all pilot tests; Round-2 audit corrections applied):**
  - **Bidirectional `adopt_on_partner_wrong` across all 3 domains:** passes with strictly positive 95% CIs on `virgin_test`
    in ALL THREE domains and BOTH directions (`zh`: `7.27%/7.55%` vs `3.43%/2.76%` mean; `maths`: `9.86%` vs `6.10%` mean
    `[+0.94,+6.91]`; reverse `de` `N→Q`: `5.04%` vs `3.02%` mean `[+0.62,+3.49]` and `3.02%` wrong `[+0.40,+3.73]`;
    `de` resid `6.65%/5.60%` vs `2.62%/3.39%` on BOTH splits). Note `maths`/`de` `std_eval` MoE cells are null.
  - **Complete 3×5 Bidirectional Zero-Shot Cross-Domain Matrix (`pilot_cross_domain.py`, `cross_domain_safety.json`):**
    - `zh`-only (`Q→N`) transfers zero-shot to `maths` (`-0.0189` MoE / `-0.0304` resid), `de` (`-0.0175` resid), `code_repo` (`-0.0155` resid); `prose_2026` `+0.0069` (ns).
    - `maths`-only (`Q→N`) transfers zero-shot to `zh` (`-0.0121` MoE / `-0.0195` resid), `code_repo` (`-0.0111` MoE / `-0.0148` resid); `de` `-0.0005` (ns), `prose_2026` `all23_safe +0.0112` (ns), while `all22_nofinal` shows small significant harm (`+0.0118 [+0.0018,+0.0204]`).
    - `de`-only (`N→Q`, reverse!) transfers zero-shot to `code_repo` (`-0.0099 [-0.0169,-0.0026]` MoE), improves `prose_2026` (`-0.0045` MoE / `-0.0080` resid, `-dommean -0.0114/-0.0126`), with no significant harm on `zh` (`+0.0078/+0.0030`) or `maths` (`+0.0116/-0.0002`).
  - **Exact Residual Decomposition Control — 3-Seed Confirmation (`probe_nq_zh2` & `probe_nq_maths2`, `seeds=[0,1,2]`, 3-seed+doc bootstrap CIs, closing Round-2 C1):**
    - `embed + cum_attn + cum_moe == resid` (`<1e-10` algebra check verified in `test_expert_router.py`).
    - **`zh2`** (5 hub layers `L22,29,34,36,38`): `virgin_test` / `std_eval` **`cum_moe = -0.0511 / -0.0554`** (68–71% of `resid -0.0755 / -0.0783`) vs `cum_attn = -0.0209 / -0.0230` vs `embed = -0.0020 / -0.0009` (null across 3 seeds); **paired 3-seed+doc `cum_moe − cum_attn` = `-0.0302 [-0.0382,-0.0225]` virgin / `-0.0324 [-0.0410,-0.0233]` eval.**
    - **`maths2`** (5 late hub layers `L31,34,38,45,47`): `virgin_test` / `std_eval` **`cum_moe = -0.0738 / -0.0453`** (76% / 59% of `resid -0.0969 / -0.0765`) vs `cum_attn = -0.0370 / -0.0216` vs `embed = -0.0023 / +0.0005` (null across 3 seeds); **paired 3-seed+doc `cum_moe − cum_attn` = `-0.0369 [-0.0507,-0.0242]` virgin / `-0.0237 [-0.0347,-0.0140]` eval.**
  - **Bidirectional Self-Donor & Capacity-Matched Constant-Adapter Controls (`pilot_self_donor.py`, all 3 probes):**
    - Self-donor (reader reading its own 9 layers including final layer) is near-null on virgin (`-0.0004` to `-0.0052`; note small significant exceptions `zh self_content -0.0057`, `const -0.0035`, and some controls stopped at step 0/40).
    - Paired `real_moe_cum − self_all9_safe` (virgin / eval): `zh` **`-0.0488 / -0.0532`**, `maths` **`-0.0652 / -0.0349`**, reverse `de` **`-0.0131 [-0.0224,-0.0046]`** virgin; on `de` `std_eval`, `all23` crosses 0 against all 3 controls while `all22_nofinal - self_safe = -0.0044 [-0.0087,-0.0000]` (`resid` beats all 3 controls strictly on BOTH splits across all 3 domains).
  - **3-Seed Write-to-Write Additive Per-Expert Selection (`probe_nq_zh2/expert_select/expert_select.json`, 24 active Qwen experts `Q35/Q41/Q47`):**
    - Additive write-to-write single-layer experts transfer cleanly across 3 seeds (`C0_native = -0.0129 [-0.0204,-0.0053]` virgin / `-0.0099` eval; discrete hard top-6 `C2_sparse6 = -0.0102 / -0.0109`, `-mean = -0.0125 / -0.0118`, retaining 79% virgin / ~100% eval of 3-layer native gain using 6 of 24 experts).
    - Causal hiding passes strictly on BOTH splits: `C5_hide_top4 − C5_hide_bot4 = +0.0052 [+0.0004,+0.0097]` virgin / `+0.0055 [+0.0010,+0.0101]` eval (`C5_sp_hide_top2 − bot2 = +0.0049 / +0.0050`).
    - **Honest attribution finding (mirrors toy `toy-char-gate2`):** `C2_learned` does NOT beat `C0_native` (`+0.0026 / +0.0009`), shuffling expert IDs costs `0.0000` (`C3_shuf_id`), and 3-seed expert-ID Jaccard is low (`0.05–0.25`, `Q41` LOO Spearman `+0.14`), whereas shuffling Qwen's native weights (`C4_shuf_w`) cuts `std_eval` gain (`-0.0045 [-0.0092,-0.0004]`) while null on `virgin_test`. Cumulative depth hidden-state blending (`cum_moe = -0.0513 / -0.0596`) delivers ~4× larger total gain than 3-layer additive write-to-write injection (`-0.0129 / -0.0099`, noting different injection operators).
  - **Unified 5-Domain Bidirectional MoE Sharing v1 (`blammoe/pilot/multidomain.py`, `scripts/pilot_multidomain.py`, `tests/test_multidomain.py`, `multidomain_{nq,qn}/multidomain_summary.json`) — COMPLETED ACROSS 3 SEEDS (with Round-2 Audit errata below):**
    - Balanced 5-domain source-disjoint plans (`en, code, maths, de, zh`; `4,200 fit / 900 val / 900 sealed` per domain; `150/150` sealed sources absent from prior probe training on `en/code/maths/de`, `0/150` on `zh` because prior `zh` probes covered all 3,600 sources; exact-prefix cache hit `93.2%` `Q→N` / `94.5%` `N→Q`). *Round-2 caveat:* v1 had 16–18/150 `code` 200-char near-duplicates across splits and 94/750 `nq`-sealed sources inside `qn` fit (fixed in `sealed_v2`).
    - **Pooled 5-domain WP4 ridge vs single-domain at one mid/late hub layer (`val`):** `Q→N` `resid 1.03×–1.21×`, `moe_cum 0.93×–1.06×`; `N→Q` `resid 1.00×–1.29×`, `moe_cum 0.79×–0.99×`.
    - **`Q → N` (23 Nemotron MoE layers reading Qwen, 3 seeds, zero domain labels at inference):**
      - ALL 3 variants improve all 11/11 domain×split cells in point estimate (note v1 `std_eval -dommean` was transductive `He.mean(0)`, fixed to fit-only in `v2`).
      - Pre-reg `moe_cum_conf_safe` (100% MoE): `sealed_test` macro = **`-0.0189`** (worst = `-0.0048` on `en` [ns]; `code -0.0185`, `maths -0.0197`, `de -0.0303`, `zh -0.0210`, 4/5 CIs strictly `< 0`); `std_eval` `prose_2026 -0.0028` (ns), `code_repo -0.0139`, `maths -0.0252`, `de -0.0199`, `zh -0.0218`, untouched `code_tf2026 -0.0188` (5/6 CIs strictly `< 0`).
      - `moe_cum_noconf_safe` (100% MoE): `sealed_test` macro = **`-0.0222`** (3/3 seeds `< 0` on all 5/5 domains: `en -0.0059` [CI hi `+0.0088`], `code -0.0205`, `maths -0.0250`, `de -0.0322`, `zh -0.0274`; untouched `code_tf2026 -0.0187`); `resid_conf_safe` macro = **`-0.0346`**.
      - Partner-confidence gating (`conf` vs `noconf`, affected by Round-2 double-norm bug A2) lowered `wr-base` in `9/11` `Q→N` cells (exceptions: sealed `maths .0073 vs .0066`, `de .0034 vs .0016`).
    - **Reverse `N → Q` (24 Qwen MoE layers reading Nemotron's routed-only MoE excluding shared expert, 3 seeds, zero domain labels at inference):**
      - **Pre-registered primary `moe_cum_conf_safe` FAILED** (macro `-0.0003`, worst sealed `+0.0081`, seed 0 spiked `+0.006/+0.018/+0.029` while seeds 1–2 were negative; affected by Round-2 double-norm bug A2 and `8×` fast LR on `gate_extra_*`).
      - Post-hoc `moe_cum_noconf_safe` (100% MoE, chosen after seeing v1 `sealed_test` — requires fresh `sealed_v2` confirmation!) achieved macro **`-0.0070`**, worst sealed **`+0.0012`** (passing the point-estimate `≤+0.005` sealed gate; `code` CI upper bound `+0.0098`; `std_eval` seed-0 `maths +0.0056`, `zh` positive 3/3 seeds at `+0.0018` mean): **`sealed_test [en] = -0.0181 [-0.0308,-0.0068]`** (only sealed domain with CI excluding 0; 3/3 seeds `[-0.0224,-0.0156,-0.0162]`, `wr-base +0.0004`), `de -0.0092` sealed / **`-0.0078 [-0.0148,-0.0014]`** eval, `zh -0.0052`, `maths -0.0037`.
      - `resid_conf_safe` macro **`-0.0088`**, worst sealed `+0.0022` (`en -0.0199 [-0.0381,-0.0052]`, `zh -0.0094 [-0.0203,-0.0001]`, `prose_2026 -0.0125`, `code_repo -0.0065`, `code_tf2026 -0.0066`).
    - **Definitive 3-Space Partner Shift on Unified 5-Domain `sealed_test` (`scripts/pilot_multidomain_shift.py`, seed 0 only):**
      - **`Q → N` (pooled 4,500 sealed pos):** ALL 3 variants pass **`DEFINITIVE_PARTNER_SHIFT = True`** (`moe_cum_noconf_safe`: `flip 4.56%`, `byte_net_m +0.0029`, `adopt 7.92%` vs `4.96%`, `pw_adopt 6.76%` vs `3.95%` `+2.81% [+1.28,+4.36]`; `moe_cum_conf_safe`: `pw_adopt +2.68% [+1.44,+4.05]`; `resid_conf_safe`: `pw_adopt +4.08%`). Strictly positive `byte_net_m` on 5/5 domains individually (per-domain full `DEF_SHIFT` passes on `de` all 3 + `maths` resid).
      - **Reverse `N → Q` (pooled 4,500 sealed pos):** **pooled `DEF_SHIFT = False` for all 3 variants** and pooled `pw_adopt` is null (`noconf +1.11% [-0.12,+2.42]`, `conf -0.11%`). Per-domain, only 1/15 domain×variant cell (`noconf` on `en`) passes full `DEF_SHIFT = True` (`byte_net_m +0.0006 [+0.0003,+0.0008]`, `adopt 9.33%` vs `4.44%`, `pw_adopt 6.90%`, `+4.02%` vs mean), while `byte_net_m` is strictly positive on 5/5 domains individually (pooled `+0.0013 [+0.0010,+0.0015]`).
    - **Live 5-Domain Bidirectional 30B↔30B Generation (`scripts/pilot_live_twoway.py`, 45.00 GB VRAM):**
      - `live_twoway_moe_cum_noconf_safe.json`: `Q→N` `fused≠solo 76.7% (23/30)` matching `mean≠solo 76.7% (23/30)` (`fused≠mean 63.3%`); `N→Q` `fused≠solo 70.0% (21/30)` vs `mean≠solo 46.7% (14/30)` (`fused≠mean 63.3%`). No truth-scored fluency metric on these rollouts.
      - *Invalidated:* `live_twoway_moe_cum_conf_safe.json` is invalid as a test of the trained router due to Round-2 A2/A3 double-norm train/serve skew (`multidomain.py` normed twice vs `live_gen.py` normed once).
  - **Beam-Approximated Two-Way Product-of-Experts (`blammoe/pilot/twoway_poe.py`, `scripts/pilot_twoway_poe.py`, `tests/test_twoway_poe.py`, `twoway_poe_moe_cum_noconf_safe.json`, 45.0 GB VRAM, frozen v1 `moe_cum_noconf_safe` routers):**
    - 256-way next-byte marginalization (`max_beams=4`, `rel_beam_log_thresh=9.0`, 0 beam deaths; exact `<1e-12` on toy vocab with `max_beams=8`) with incremental UTF-8 validity masking.
    - **Teacher-forced 5-domain benchmark (`n=40` `std_eval` docs = 8/domain × 36 bytes across `zh, maths, de, prose_2026, code_repo`, bits/byte):**
      - All 10/10 single-model arms improved: `N: 1.1546 → 1.1262 (-0.0284 [-0.0437,-0.0150] bpb)`, `Q: 1.1599 → 1.1488 (-0.0111 [-0.0175,-0.0049] bpb)`.
      - `FusedPoE − SoloPoE (α=0.5)`: `1.0696 → 1.0610` (**`-0.0086 [-0.0161,-0.0022]` bpb**; `code_repo -0.0152 [-0.0304,-0.0013]`, `prose_2026 -0.0131`, `de -0.0089`, `maths -0.0072`, `zh +0.0014`).
      - **Controls & attribution:** `FusedLinMix − SoloLinMix = -0.0092 [-0.0169,-0.0027]` bpb (negative in 5/5 domains); LOO-calibrated per-domain `α` PoE = `-0.0083 [-0.0172,+0.0011]` (crosses 0); half-fused attribution shows `PoE(N_fused, Q_solo) − SoloPoE = -0.0080 [-0.0152,-0.0016]` (~92% from `Q→N`) vs `PoE(N_solo, Q_fused) − SoloPoE = -0.0006 [-0.0032,+0.0021]`. *(Round-3 caveats: small 1.4k-byte v1 `std_eval` sample, beam approximation error not yet measured vs `max_beams=16`, no learned per-position `α/β` Solo-PoE gate or late-fusion control, and no wrong/mean-partner PoE controls yet; conditional `SoloPoE`-wrong `-0.084` subset suffers regression-to-the-mean without complement/wrong control.)*
    - **Live single-stream two-way generation & Carwash Riddle:** `5/10` prompts diverged cleanly between `SoloPoE` and `FusedPoE` (100% valid UTF-8 across all 5 languages, e.g. `wiki-de#93` fixed `'- tschen'` → `'- tischen'`); on the Carwash Riddle, forced-choice `drive_share` shifted `32.0% → 32.7%` and free-running sampled rollouts shifted from `0/8` clear "drive" (`SoloPoE`) to `4/8` clear "drive" (`FusedPoE`).
  - **Confirmatory `sealed_v2` & Vertical Cross-Layer Latent Controller ("Latent Model v1", `blammoe/pilot/latent_controller.py`, `tests/test_latent_controller.py`, `multidomain_v2_{nq,qn}`):**
    - Built canonical shared `sealed_v2` split (`plan-seed 2027`, within-v2 alignment-invariant 200-char content-deduped — verified brute-force zero 200-char overlap across all 5,000 v2 windows; `750/750` sealed sources disjoint from v1 [12/750 share a 200-char span with a v1 source]; `600/750` untouched by any prior probe [`zh=0/150`]; `no_harm_ci_hi_0p005=False` across all variants in both directions).
    - Tested 4 pre-registered 100%-routed-MoE (`moe_cum`) variants across 3 seeds (`0,1,2`, 400 steps) with all Round-2 bugs fixed (`head_from_normed`, cross-domain `p_wrong=0.15`, `1×` LR on `gate_extra_*`, fit-only `std_eval` dommean, all seeds' checkpoints + `sealed_nats.pt` saved): `indep_noconf`, `vgru_reset`, `vgru_vertical` (+ `vgru_tokshuf`), and `indep_conf_fixed`.
    - **Reverse `N → Q` (`multidomain_v2_qn`, 24 Qwen MoE layers reading Nemotron routed-only MoE excluding shared expert) — all 4 variants × 3 seeds improve pooled `sealed_v2`:**
      - **`indep_conf_fixed`** (single-norm + 1× LR): 5-dom macro & pooled **`-0.0094 [-0.0141,-0.0047]`** (seeds `[-.0103,-.0095,-.0084]`, 15/15 domain×seed cells negative, worst `-0.0024` [CI hi `+0.0054`], `wr-base -0.0008 [-0.0053,+0.0043]`; `std_eval` significant on `prose_2026 -0.0090*`, `de -0.0121*`, untouched `code_tf2026 -0.0078*`, while `maths +0.0037` and `zh +0.0053` worsen ns). *(Note: v2 changed split, roll, and both bugs together; 1-seed double-norm ablation needed to isolate cause.)*
      - **`vgru_reset`:** macro **`-0.0088 [-0.0146,-0.0032]`** (all 5/5 domains negative, worst `-0.0023` [CI hi `+0.0059`], `wr-base +0.0031`).
      - **`vgru_vertical` (primary):** macro **`-0.0086 [-0.0133,-0.0042]`** (all 5/5 domains negative: `en -0.0152*`, `de -0.0138*`, `zh -0.0067`, `maths -0.0057`, `code -0.0017`, pooled `wr-base -0.0018 [-0.0062,+0.0030]`).
      - **`indep_noconf`:** macro **`-0.0077 [-0.0117,-0.0039]`** (`en -0.0106*`, `de -0.0125*`, `zh -0.0106*`, worst `+0.0003`; seed 1 leaked `wr-base +0.1372` pooled).
      - **Vertical latent state contrasts (`N → Q`):** clean CE null (`vgru_vertical − vgru_reset = +0.0002 [-0.0044,+0.0051]`, `vgru_vertical − vgru_tokshuf = +0.0005 [-0.0014,+0.0023]`), and paired wrong-donor `vgru_vertical − vgru_reset = -0.0049 [-0.0178,+0.0029]` crosses 0 (suggestive, seed 1 driven).
      - **3-Seed Partner Shift (`multidomain_v2_qn/multidomain_shift.json`):** `5/12` variant×seed runs pass pooled `DEF_SHIFT = True` (`vgru_reset 2/3`, `indep_conf_fixed 2/3`, `vgru_vertical 1/3`, `indep_noconf 0/3`), and `2/12` pass pooled `adopt_on_partner_wrong` CI > 0 (both `vgru_reset`: `+2.08% [+0.78,+3.34]`, `+1.86% [+0.42,+3.44]`). All `12/12` have strictly positive `byte_net_m`.
    - **Forward `Q → N` (`multidomain_v2_nq`, 23 Nemotron MoE layers reading Qwen's 100% routed MoE; 11/12 routers picked `best_step=400`, likely slightly undertrained) — all 4 variants × 3 seeds improve pooled `sealed_v2`:**
      - **`vgru_vertical` (primary):** 5-dom macro & pooled **`-0.0231 [-0.0325,-0.0142]`** (seeds `[-.0237,-.0220,-.0237]`, 15/15 domain×seed cells negative, worst `-0.0025` [CI hi `+0.0117`]: `zh -0.0487*`, `maths -0.0263*`, `code -0.0224*`, `de -0.0159`, `en -0.0025` [ns]; `std_eval` significant on `maths -0.0438*`, `zh -0.0389*`, `de -0.0210*`, untouched `code_tf2026 -0.0211*`, while `prose_2026` worsens `+0.0066` ns across all 4 variants `+0.0061..+0.0096`).
      - **`indep_noconf`:** macro **`-0.0224 [-0.0316,-0.0131]`** (`zh -0.0469*`, `code -0.0257*`, `maths -0.0247*`, `de -0.0155`, `en +0.0008`).
      - **`vgru_reset`:** macro **`-0.0223 [-0.0319,-0.0121]`** (`zh -0.0465*`, `maths -0.0270*`, `code -0.0248*`, `de -0.0149`, `en +0.0016`).
      - **`indep_conf_fixed`:** macro **`-0.0193 [-0.0293,-0.0083]`** (`zh -0.0312` [seed 0 `-0.0140` vs seeds 1–2 `-0.0394/-0.0402`; paired vs `indep_noconf` `+0.0157 [+0.0003,+0.0496]` on `zh`], `maths -0.0249*`, `code -0.0230*`, `de -0.0181*`, `en +0.0007`).
      - **Vertical latent state contrasts (`Q → N`):** clean CE null (`vgru_vertical − vgru_reset = -0.0008 [-0.0042,+0.0022]`, `vgru_vertical − indep_noconf = -0.0008 [-0.0045,+0.0029]`, `vgru_vertical − vgru_tokshuf = -0.0002 [-0.0016,+0.0013]`). On wrong-donor safety (paired pooled `sealed_nats.pt`): `vgru_vertical` beats `indep_noconf` strictly (`-0.0107 [-0.0187,-0.0039]`, 3/3 seeds), while `vgru_vertical − vgru_reset = -0.0066 [-0.0188,+0.0035]` crosses 0 (not shown vs capacity control).
      - **3-Seed Partner Shift (`multidomain_v2_nq/multidomain_shift.json`):** **`12/12` (all 4 variants × all 3 seeds) pass pooled `DEF_SHIFT = True` AND pooled `adopt_on_partner_wrong` CI > 0** (`vgru_reset +3.29%` mean [up to `+4.64% [+3.00,+6.24]`], `vgru_vertical +2.94%`, `indep_noconf +2.44%`, `indep_conf_fixed +2.44%`; `byte_net_m +0.0033..+0.0042`).
  - **Overnight Flagship Milestones & Round-5 Independent Dual-Model CPU Audit (2026-12-02, `review_20261202_r5_{claude,codex}.md`):**
    - **Milestone 1 — 30B↔30B Split Compositional Super-Additivity + Rule-8 Attribution Decomposition (`blammoe/pilot/split_compose_30b.py`, `scripts/pilot_split_compose_30b.py`, `scripts/pilot_split30b_rule8_decomp.py`, `results/split_compose_30b/{split_compose_30b_summary,rule8_decomposition_and_cluster_ci}.json`):**
      - *Setup & scope boundary:* Two frozen 30B MoEs from separate labs (`Qwen3-30B-A3B-Base` Donor A, 48L Transformer MoE, 152k vocab; `Nemotron-3-Nano-30B-A3B-Base` Receiver B, 52L Mamba2/Attention/MoE hybrid, 131k vocab) on 12×12 = 144 natural `(color, animal)` bridges (`b_train=108`, `b_val=12`, `b_test=24`; every `b_test` color and animal appears 9× in `b_train` so generalization is to unseen *combinations*) and 576 orthogonal 2-word single-token English codenames (`ent_per_b=4`, disjoint from colors/animals/ops -> `UNSEEN_B = 384` queries, chance `3.85%`, uniform CE `4.7004` bits). Donor A memorizes all 576 codenames -> `{color, animal}` via dense SwiGLU adapters on `L40,42,44,46,47` (`btest_top2_both = 1.0`, training recall; `without_moe_lora = 0.0`, `comp_acc_on_g_b_chance = 0.0495`, zero `G_B`). Receiver B memorizes its private random 26-way table `G_B` across all 144 natural pairs strictly in `L43,45,47,49,51` (after Nemotron's final full-attention block `L42`; Mamba2 layers `44,46,48,50` still carry prompt SSM state; `direct_op_b_test = 1.0` is an in-distribution table-recall check, `codename_solo = 0.0469`, `oracle_l42_swap = 1.0`, zero-shot Nemotron `L42` natural probe `81.25%`). Translators are trained strictly on paired cross-domain activations `(Donor A codename_train, Nemotron L42 natural_train)` over the `108` `b_train` bridges (zero `G_B`, zero `b_test`, zero text at inference; calibration temp `T` fitted on disjoint `b_val`).
      - *Rule-8 Decomposition (`rule8_decomposition_and_cluster_ci.json`, addressing Opus B1 & B4 with 24-bridge cluster-bootstrap 95% CIs):* Separating frozen Qwen3 routed experts from the dense SwiGLU adapter delta proves **Qwen3's unmodified frozen routed MoE experts carry ~93% of the transfer**:
        - **`WP4 cum_routed_only` (100% frozen Qwen3 routed experts, ZERO adapter delta):** **`22.66%` `[17.19%, 28.12%]`** (`5.9×` chance), **`cal_CE = 3.801` `[3.612, 4.000]`**, `raw_CE = 7.864`, `seen_b = 30.56%`, Donor A probe **`92.71%`** (`routed_only_layer`: `22.66% [18.23%, 27.34%]`, `cal_CE = 3.790 [3.597, 4.006]`).
        - **`WP4 cum_adapter_delta` (dense SwiGLU adapter delta ONLY):** **`8.33%` `[5.20%, 11.72%]`**, `cal_CE = 4.531 [4.412, 4.647]`, `raw_CE = 12.069`, `seen_b = 10.19%`, probe `37.50%` (`adapter_delta_layer`: `10.42% [7.29%, 13.80%]`). Non-overlapping 24-bridge cluster CIs!
        - **`WP4 cum_combined` (`routed_only + adapter_delta`):** `24.48% [19.27%, 29.43%]`, `cal_CE = 3.777 [3.597, 3.965]`, `raw_CE = 7.745`.
      - *5-seed 17-arm benchmark (`split_compose_30b_summary.json`, fixed `world_seed=42` — translator-seed variability only; primary inference is 24-bridge cluster CIs above):*
        - Output ensembles (at chance by construction on i.i.d. `G_B(b_test)`): `Qwen3_solo 4.95%/4.710`, `Nemotron_solo 4.43%/4.731`, `SoloPoE_50 4.43%/4.708`, `SoloPoE_gate 4.01%/4.700`, `LateFusion_MLP 4.43%/4.726`, `LateFusion_OracleBridge 3.75%/4.721`.
        - Matched negative & attribution controls: `WP4_Linear_PreLoRA_L39 3.65%/4.754 (probe 0.0%)`, `WP4_Linear_WrongDonor 3.38%/4.831 (probe 0.0%)`, `LatentTF_4L_WrongDonor 2.60%/4.816 (0.0%)`, `LatentTF_4L_PreLoRA_L39 3.96%/4.763 (0.0%)`, `LatentTF_4L_AttnOnly 13.07%/4.333 (35.9%, downstream echo of adapter at L40..47)`, `WP4_Linear_AttnOnly 17.19%/4.256 (43.2%)`, `WP4_Linear_Resid 20.83%/3.892 (72.9%)`. Smaller-budget task-only E2E (`Bus_E2E_TaskOnly_RoutedMoE`, 1+1L, 250 steps, zero activation targets): `4.17%/4.754`, `seen_b = 24.54%`, `probe = 0.6%` (failed at smaller budget; confounded with hero budget).
        - Heroes: **`WP4_Linear_RoutedMoE`** `22.92%/3.781` (`seen_b = 29.86%`, `probe = 84.6%`); **`LatentTF_4L_ZeroGB_RoutedMoE`** (self-contained 4-layer Activation-Space Latent Transformer replacing `L42` via `self_rank=8`) **`23.44% ± 1.68%`**, **`cal_CE = 3.722 ± 0.049`** (`raw_CE = 7.82`), **`seen_b = 50.93%`**, `probe = 73.0%` (acc diff vs deterministic `WP4_Linear` `+0.52%` is noise, one-sample `t=+0.69`; `cal_CE -0.058`, `seen_b +21.1` pts); `LatentTF_4L_WP4_PlusE2E` `22.08%/3.840`, `seen_b = 60.32%`. *Text-relay ceiling:* Donor A `top2 = 1.0` + `oracle_l42_swap = 1.0` -> trivial text relay scores ~100%, so latent activation transfer recovers ~23% of text-relay ceiling.
    - **Milestone 2 — 30B 4-Layer Vertically-Causal `LatentDecisionTransformer` (`blammoe/pilot/latent_translator.py`, `scripts/pilot_latent_dt.py`, `latent_dt_summary.json`, 430,280 params across all 23 Nemotron MoE layers, `sealed_v2`, 3 seeds):**
      - Early high-rank E2E residual adapters (2.7M–8.3M params) overfit 21k fit tokens (`const` blew up `val` to `+0.07..+0.12` b/t); removing the residual memorizer yielded a lean 4-layer Transformer over WP4 basis (`mean_gate ≈ 0.016`).
      - Pooled `sealed_v2`: **`dt_real_vs_base = -0.01466 b/t [-0.02279, -0.00663]`** (0.6% relative; 3/3 seeds negative; `best_step = 500` not fully converged), `dt_const_vs_base = +0.00032 [-0.00242, +0.00293]` (no gain without donor info), `dt_real_vs_const = -0.01498 [-0.02280, -0.00739]`, `dt_real_vs_dm = -0.02135 [-0.03269, -0.01227]`, `dt_real_vs_wr = -0.03414 [-0.05302, -0.02026]`. Per-domain: only `zh` (`-0.0345 [-0.0580, -0.0135]`) excludes zero (`en -0.0018`, `code -0.0160`, `maths -0.0177`, `de -0.0032` all cross zero). Pooled 3-space `DEF_SHIFT = 3/3` (driven by `en` 3/3, `0/3` other domains) and `pw_adopt = +2.14% (3/3)`.
      - *Honest nulls / historical benchmark:* Vertical self-attention contributes nothing on CE (`dt_real_vs_rst_real = +0.00027 [-0.00646, +0.00509]`), and historically trails 37k-param 2,500-step `vgru_vertical` (`-0.0231` b/t; approximate paired bootstrap `dt_real − vgru_vertical = +0.00637 [+0.00116, +0.01146]` b/t across `sealed_nats.pt` base `2.48295` vs `latent_dt` base `2.48083`, `max_abs_diff = 1.11` nats due to bf16 batching; `delta_vs_own_base` gap `+0.00849` b/t).
    - **Milestone 3 — Toy v3 Calibrated-CE + 4L Latent Transformer & Toy v4 Diagnostic (`scripts/toy_v3_calibrated_and_latent_tf.py`, `scripts/toy_split_compose_v4.py`, `results/toy_compose_v3/toy_v3_calibrated_and_latent_tf.json`, `results/toy_compose_v4/split_compose_v4_summary.json`):**
      - Toy v3 (`d_model=128`, `8×8`, 5 seeds on fixed world, `G_B`-supervised unlike 30B `ZeroGB`, chance `3.125%`, uniform `5.000` bits): **`Bus_L2_CumMoE_Linear`** **`8.12% ± 1.39%`**, **`cal_CE = 4.922 ± 0.017`** (`raw_CE ~ 7.5`; `5/5` seed wins over `SoloPoE_gate` `4.96%/4.999`, `LateFusion_MLP` `3.36%/5.031`, cyclic-roll `WrongDonor` `3.59%/5.040`, `CumAttn` `3.40%/5.027`; ~2σ at 128-label cluster level). **`LatentTransformer_4L_Hybrid`**: **`6.48% ± 0.61%` / `4.935 ± 0.041`** (~1.4σ cluster level; `seen_b = 44.12%`, highest zero-shot bridge probe `7.8%`). **`LatentTransformer_4L_Pure`** fails vs `SoloPoE_gate` (`5.04% / 4.987`, `t=+0.18`).
      - Toy v4 (`d_model=96`, `12×12`): confounded negative joint scale-up diagnostic (width & world size changed simultaneously; linear bridge probes fell `38.1%->21.6%` / `54.9%->38.9%` and `unseen_b` dropped to `3.0%–4.1%`).
    - **Milestone 4 — 30B Dual-GPU Live Persistent-State Generation (`blammoe/pilot/live_gen.py`, `scripts/pilot_live_latent.py`, `live_persistent_latent_dt_4L_s0.json`) — Exploratory Smoke Test:**
      - Implemented `receiver_step_latent_logits` and `generate_latent_live` (`solo/mean/merged/persistent`), verified float64 Rule-7 future-perturbation invariance (`<1e-6`) and persistent Mamba2/attention state propagation for both `VerticallyCausalLatentTranslator` and `LatentDecisionTransformer` (`tests/test_live_gen.py`). Fixed dual-GPU Triton device context bug in `score_continuation_bpc` AND fixed Nemotron-Base `</s>` (id=2) EOS stop + `strict=False` missing-key assertion after Opus B2.
      - Saved 10-prompt + 10-carwash run is strictly an exploratory smoke test (not evidence of quality/factuality gain): on 8 non-Chinese prompts, constant fit-mean (`bpc_Q = 0.3719`) matches `merged` (`0.3691`) and `persistent` (`0.3707`); `bpc_Q` is a biased donor judge while receiver `bpc_N` favors `solo` (`0.304` vs `0.361`/`0.419`); cross-script `bpc` is incomparable across ASCII English vs Chinese; `persistent` mode is OOD vs single-position training; and carwash shows no mode difference once truncated at `</s>` (`walk`-dominant across all modes).
    - **Round-5 Independent CPU Audits (`review_20261202_r5_{claude,codex}.md`):** Both Claude Opus and Codex `gpt-6-luna` audited all 4 milestones read-only. Every blocker caught (`B1` Rule-8 decomposition, `B2` `</s>` EOS stop, `B3` `vgru_vertical` provenance, `B4` 24-bridge cluster CIs + raw CE + one-sample label, stale docstrings, cache signature, and missing unit tests for `ent_per_b=4`, `LatentDecisionTransformer` Rule-7, and toy vertical causality) was resolved and verified by full CPU pytest.
    - **5-Independent-World Confirmation (`w=42, 101, 202, 303, 404`, `scripts/pilot_split30b_confirm.py`, `results/split_compose_30b_w{101,202,303,404}/confirm_w*_summary.json` + `w42` `rule8_decomposition_and_cluster_ci.json` / `split30b_param_scale_summary.json` — 120 independent unseen bridges, 1,920 unseen queries, chance `3.85%`, uniform `4.700` bits):**
      - Closes the Round-5 single-world and task-only budget-confounding caveats across **5/5 completely independent worlds** (fresh `b_train/b_val/b_test` splits, fresh codename assignments, fresh random `G_B`, freshly trained Donor A & Receiver B LoRAs):
        - Output ensembles & negative controls: `SoloPoE_gate` **`5.02% ± 1.80%`** (`cal_CE = 4.699`), `LateFusion_OracleBridge` **`3.08% ± 0.92%`** (`4.743`), pre-adapter `WP4_PreLoRA_L39` **`4.58% ± 0.86%`** (`4.753`), strict-derangement `WP4_WrongDonor` **`3.49% ± 0.70%`** (`4.792`; `w42` used `cum_moe` basis), `LatentTF_WrongDonor` **`3.42% ± 0.50%`** (`4.790`; 4L on `w42`, 6L on `w101..404`).
        - **`Bus_E2E_TaskOnly_MatchedBudget`** (`n=4` fresh worlds `w101..404`, 2 seeds/world vs 3 seeds/world for 4L `LatentTF_M`, same `d_lat=128, 2+2L, rank=48, self_rank=8, 1,000 steps` architecture): **`2.90% ± 0.39%`**, `cal_CE = 4.730` (`2.34% | 2.99% | 3.00% | 3.26%`) — matched-capacity `LatentTF_M − TaskOnly = +17.59 pp (t = +9.57, 4/4), -0.686 cal bits (t = -12.77, 4/4)`.
        - Rule-8 channel readout comparison (separate ridge fits): dense adapter-delta only `WP4_AdapterDeltaOnly` **`8.28% ± 1.45%`** (`cal_CE = 4.610`: `8.33% | 6.25% | 9.90% | 7.55% | 9.38%`); frozen Qwen3 routed-MoE readout only **`WP4_RoutedExpertsOnly`** **`17.86% ± 3.65%`** (`cal_CE = 4.128`: `22.66% | 12.76% | 19.53% | 17.71% | 16.67%`; beats `WP4_AdapterDeltaOnly` by **`+9.58 pp, t = +7.00, 5/5`** and **`-0.482 cal bits, t = -5.88, 5/5`**; alone recovers **`94.4%`** of `WP4_Combined` `19.01% ± 4.18%` as mean of 5 world ratios `86.5%–100.0%`, or `94.0%` as ratio of pooled means; console-verified same-pass `w101` `ro+ad` vs `cb` gives `median_abs = 0.00195, rel_l2 = 2.33e-3`, while saved `w42` `rule8_decomposition_and_cluster_ci.json` records cross-run `max_abs_decomp_diff = 8.0` with `median_abs = 0.00293`). *(Note: separate ridge accuracies sum to `26.1% > 19.0%`, and at `L41..47` frozen routed experts read a residual stream already written by `L40..46` adapters — proving the routed-MoE channel carries the transferable signal.)*
        - **`LatentTF_M_RoutedOnly` (4L, `1.76M`, `cum_routed_only`):** **`21.11% ± 3.74%`**, `cal_CE = 3.980` (`23.61% | 14.67% | 23.87% | 21.79% | 21.61%`; beats `WP4_RoutedExpertsOnly` by **`+3.25 pp, t = +4.22, 5/5`** and **`-0.148 cal bits, t = -7.30, 5/5`**).
        - **`LatentTF_L_RoutedOnly` (6L, `5.58M`, `cum_routed_only`):** **`21.30% ± 3.34%`**, **`cal_CE = 3.970`** (`24.39% | 15.80% | 23.35% | 22.05% | 20.92%`; **`5.5×` chance**, beats `WP4_RoutedExpertsOnly` by **`+3.44 pp, t = +7.11, 5/5`** and **`-0.158 cal bits, t = -9.64, 5/5`**, beats `SoloPoE_gate` by `+16.28 pp, t = +7.12, 5/5`, and beats `LateFusion_OracleBridge` by `+18.23 pp, t = +13.38, 5/5`; ties `LatentTF_M` `+0.19 pp, t = +0.54`).
    - **Live NemoQwen / Qwenotron Chat Interface + Real-Time Dual-Model Expert Visualizer + Live 30B Dual-GPU Smoke Test (Claude Opus handoff + Round-6 Codex & Opus audit fixes, `blammoe/chat/{telemetry,engine,server}.py`, `blammoe/chat/static/index.html`, `scripts/nemoqwen_chat.py`, `tests/test_chat_ui.py` — `37 passed`, 0 warnings under `-X dev -W error`):**
      - Zero-overhead `RecordingMoE.gate` hooks stream per-token routed expert IDs & weights across all MoE layers of both models (48 Qwen3 layers × 128 experts × top-8; 23 Nemotron layers × 128 experts × top-6) + live translator gates & donor-slot weights via SSE.
      - Token-for-token verified against `live_gen.generate_latent_live` across `solo/mean/merged/persistent` + `compare` mode, Rule-7 prefix honesty, `</s>` / `<|im_end|>` / `\nUser:` stopping, clickable token snapshot inspection, `--mock` / `--tiny` CPU modes, and strict `CMP 170HX` + distinct-GPU verification (`--allow-same-gpu` opt-in).
      - **Round-6 Codex (`review_20261202_r6_codex.md`) & Opus (`review_20261202_r6_claude.md`) fixes applied:** escaped `ev.text` via `escapeHtml(...)` in inspector (`index.html:767`), refused `gpu_q == gpu_n` unless `--allow-same-gpu` (`nemoqwen_chat.py:75`), fixed `/api/clear`-vs-`stream()` race via `_clearing` event with `_cancel.clear()` strictly before the post-lock `_clearing` check (`engine.py:178-265`, `server.py:168-185`; a `/api/stop` landing in the pre-start microsecond window before `start` emits remains a benign no-op), and registered `XXS_reset`, `M_geom`, `L_geom` (`latent_dt_scale_geom3s_ckpt.pt`; default `--arm XXS` still maps to 1-seed `low` `XXS`).
      - **Live 30B Dual-GPU Smoke Test PASSED (`2026-12-02` evening):** loaded real 4-bit `Qwen3-30B-A3B-Base` on GPU 0 (`19.40 GB`) + `Nemotron-3-Nano-30B-A3B-Base` on GPU 1 (`23.22 GB`) + `L_geom` (`1,200,520` params) in `47s`; verified `/api/info`, `/api/chat/stream` (`compare`: `solo` vs `merged` on carwash prompt at `1.00 tok/s`, `mean_gate = 0.0316`, plus multi-turn `persistent` at `1.02 tok/s`, `mean_gate = 0.0348`), all 48×8 Qwen3 & 23×6 Nemotron routed experts + 23-layer gates/9-slot weights per token, `/api/usage`, `/api/history`, `/api/clear`, and clean GPU memory release (`14 MiB`).
    - **Controlled Parameter-Scaling Curves & 3-Seed Bidirectional Pure-Geometric `LatentDecisionTransformer` (`2026-12-02`, `pilot_split30b_param_scale.py`, `pilot_latent_dt_scale.py`):**
      - *Regime A — Full Cross-Model Vector Translation (`2048 → 2688`, `w=42`, 3 seeds, `UNSEEN_B = 384`, chance `3.85%`, uniform `4.700` bits):* Descriptive inverted-U across `218k → 13.3M` params (`XS..XL` bridge-cluster CIs overlap; only `XXS 14.67%` is clearly lower). On **100% Rule-8 frozen Qwen3 routed experts (`cum_routed_only`)**: `XXS (218k)` `14.67% [10.33%, 19.71%] / 4.241 cal CE / 24.9% probe` → `XS (387k)` `21.09% / 3.974 / 64.8%` → `S (780k)` `21.61% / 3.818 / 73.3%` → `M (1.76M)` `23.61% / 3.724 / 75.3%` → **`L (5.58M)` `24.39% [17.36%, 31.68%] / 3.691 cal CE / seen 54.7% / probe 76.5%`** → `XL (13.29M)` turns down to `21.96% [16.41%, 28.39%] / 3.813 / seen 29.9%`. (On `cum_combined`: peaks at `M 1.76M` `25.78% [18.83%, 32.99%] / 3.694`.)
      - *Regime B — WP4-Aligned Latent Routing/Gating, 1-Seed Descriptive Sweep (`latent_dt_scale_{low,high}_summary.json`, `Q → N`, 21k fit tokens, 1,500 steps, bit-for-bit identical batches across GPU 0 + GPU 1):* Every tier retaining learned raw `2048/2688` input matrices plateaus around `-0.016..-0.018` (`XS -0.01726, S -0.01849, M -0.01644, L -0.01737, XL -0.01686; XL_const -0.00165; XL_wr +0.02775`), peaking at epoch 4–5 (`step 450–600`) and then overfitting `21k` fit tokens. Stripping learned raw projections (`geom_only=True`, keeping donor `log rms`/`mean abs`, donor confidence, and frozen WP4 ridge geometric cues) reached `-0.02039` with `best_step = 1500` (1-seed `low` `XXS` only) and `wr = -0.00230`.
      - *Confirmatory 3-Seed `Q → N` Pure-Geometric Scaling & Vertical Ablation (`latent_dt_scale_geom3s_summary.json`, `sealed_v2`, 3 seeds × 1,200 steps; val early-stopping selects `best_step = 400..1200`):*
        - **`XXS` (`28,776`, `reset=False`):** **`-0.02082 [-0.02919, -0.01300]`** (`3/5` domains CI < 0: `zh -0.0435*, maths -0.0228*, code -0.0213*`), `vs_dm = -0.01892*`, `wr = -0.00054`, `DEF = 3/3`, **`pw_adopt = +3.97%`** (`3/3` CI > 0: `+4.09%, +4.56%, +3.27%`). Vs raw 430k `latent_dt_4L` (`0.00179` b/t bf16 base drift, max token diff `0.735` nats): clean CE `-0.00616 [-0.01177, -0.00057]` delta-vs-own-base but `-0.00436 [-0.00966, +0.00115]` raw (crosses 0), while wrong-donor safety holds either way (`-0.02003 [-0.03684, -0.00806]`* own-base / `-0.01824*` raw, mostly seed 2: `-0.0116 / -0.0123 / -0.0362`). Vs historical 37k `vgru_vertical`: clean CE tie (`+0.00233 [-0.00311, +0.00792]` own-base / `+0.00200` raw) and strictly safer on wrong-donor either way (**`-0.01174 [-0.02144, -0.00379]`* own-base / `-0.01207*` raw**).
        - **`XXS_reset` (`28,776`, `reset=True`):** **`-0.02186 [-0.03057, -0.01348]`** (`3/5` domains CI < 0), `wr = +0.00270`, `DEF = 3/3`, `pw_adopt = +3.08%` (`3/3`). Paired `XXS − XXS_reset`: clean CE null (`+0.00104 [-0.00210, +0.00394]`), `wr` crosses zero (`-0.00324 [-0.01052, +0.00151]`), `dm` strictly safer (`-0.00510 [-0.01030, -0.00133]`*).
        - **`M_geom` (`205,896`, 4L):** **`-0.02054 [-0.02909, -0.01198]`** (`3/5` domains CI < 0), `wr = +0.00030` (`-0.01089*` vs `vgru`), `DEF = 3/3`, `pw_adopt = +3.00%` (`3/3`).
        - **`L_geom` (`1,200,520`, 6L):** **`-0.02102 [-0.03085, -0.01145]`** (`zh -0.0477*, code -0.0250*`), **`wr = -0.00189`** (`-0.01308 [-0.02351, -0.00479]`* vs `vgru`), `DEF = 3/3`, **`pw_adopt = +4.40%`** (`3/3` CI > 0: `+4.56%, +3.62%, +5.02%`) — flat CE plateau across `42×` params (`L_geom − XXS = -0.00020 [-0.00355, +0.00277]`) with zero wrong-donor degradation (`L_geom − dt_real` clean CE `-0.00636` own-base, crosses 0 raw).
      - *Reverse-Direction `N → Q` (Qwenotron) 1-Seed Descriptive Check (`multidomain_v2_qn/latent_dt_scale_geom_qn_summary.json`, 24 Qwen3 MoE layers reading 9 Nemotron routed-only depths):* `M_geom` (`best_step = 400`, `-0.00446 [-0.00780, -0.00077]*`, `vs_dm -0.00646*`, `vs_wr -0.00588*`, `5/5` domains negative, `DEF=False`) and `L_geom` (`best_step = 200`, `-0.00378 [-0.00724, -0.00020]*`, `DEF=False, pw=-0.44%`) lower CE with flat `mean_gate = 0.0071–0.0073` across `real/dm/wr`; `XXS` (`-0.00326 [-0.00708, +0.00090]`) is the only `DEF=True` tier (`pw +0.88% [-0.12%, +1.92%]`), `XXS − XXS_reset = -0.00005` null. Simpler direct-`conf` `vgru_vertical` (`-0.00862*`) and `indep_conf_fixed` (`-0.00938*`) still outperform `M_geom` (`+0.00539*` / `+0.00580*` seed-0 own-base paired; `0.0042–0.0049` subtracting 3-seed means).
  - **Stage 2b (30B Additive Low-Rank PoE + 5-Fold CV LateFusion) & Toy Split-Composition Super-Additivity (2026-12-01, post-Round-4):**
    - **Stage 2b — 30B End-to-End Additive Low-Rank PoE (`poe_synergy.py`, `pilot_poe_stage2b.py`, `poe_stage2b_add_lr.json`, `n=4,413` aligned first-bytes, 3 seeds, full `val=4,420`):**
      - **5-fold source-disjoint cross-fitted `LateFusion_cv` (Claude C3 fix):** `0.57902` vs `SoloGate 0.57786` (`+0.00116 [-0.00000,+0.00463]`), confirming `SoloPoE_gate` remains the strongest output ensemble even without in-sample ridge inflation.
      - **Additive low-rank `x + g·U(GELU(V(h_Q)))` (zero MSE ridge bottleneck, 8 Nemotron hubs `[20,24,29,34,38,43,47,51]`, rank 64):** `solo_gate = 0.57787`, `add_poe_real = 0.57573` (`-0.00214 [-0.00601,+0.00106]`, `mean_gate = 0.317`), conservative domain-labeled `add_poe_const = 0.57599` (`-0.00188 [-0.00440,+0.00023]`, `mean_gate = 0.200`). Both arms de-correlated `N` from `Q` equally (`JS(N, Q)`: `0.05617 -> 0.05732` real vs `0.05728` const, `+2.0%`), giving a **clean NULL on `add_poe_real − add_poe_const = -0.00026 [-0.00372,+0.00287]`** (`add_poe_real_wr − solo_gate = -0.00015 [-0.00129,+0.00099]`). Settles Claude C2 ("channel vs information") on 30B naturalistic next-byte LM perplexity: the limit is the output-ensemble information ceiling, not just the MSE ridge.
    - **Toy Split Compositional Two-Hop Super-Additivity Benchmark (`blammoe/toy/compose.py`, `scripts/toy_split_compose.py`, `results/toy_compose_v3/split_compose_summary.json`, 5 seeds, chance `3.125%`):**
      - Two independently seeded frozen 6L MoE models (`Donor A` seed 303 grokked `97.07%` held-out-op two-hop, `fact_acc = 100% -> 17.2%` under MoE ablation; `Receiver B` seed 202 grokked `92.38%` held-out-op two-hop, `op_q = 100%`, B-only `L2` `(b1, b2)` bridge probe `96.73%`).
      - **Donor A linear `(b1, b2)` probe on `UNSEEN_B COMP`:** 100% routed-only `cum_moe(0..2)` **`36.33%`** (`b1=68.6%, b2=57.6%`) vs attention-only `cum_attn(0..2)` **`0.39%`** (dead zero!) vs `resid_l2` `30.47%`.
      - **Primary zero-loophole `test_unseen_b` (`16` held-out `(b1, b2)` bridge pairs, `512` queries — where `G_B(b_test, op)` is an i.i.d. random table frozen strictly inside Receiver B's upper layers, so every output ensemble is provably at `3.125%` chance):**
        - **`Bus_L2_CumMoE_Linear` (100% routed-only MoE, zero `(b1, b2)` supervision):** **`8.36% ± 1.29%`** (`6.2%–9.8%`, **wins `5/5` seeds over EVERY single control!**: `+3.75%` vs `SoloPoE_gate` [`4.61%`, `t=+6.14`], `+5.00%` vs `LateFusion_MLP` [`3.36%`, `t=+5.69`], `+4.88%` vs `Bus_L2_CumMoE_WrongDonor` [`3.48%`, `t=+11.52`], `+4.81%` vs `Bus_L2_CumAttn_Linear` [`3.55%`, `t=+12.02`], `+3.05%` vs `Bus_L2_Resid_Linear` [`5.31%`, `t=+8.78`], `+4.10%` vs `Bus_MSE_Ridge_RoutedMoE` [`4.26%`, `t=+6.04`], and `+3.83%..+4.49%` vs all 4 `LeapC` arms [`3.87%–4.53%`, `t=+5.70..+8.58`]).
        - **Zero-shot Receiver-B-only `(b1, b2)` linear probe** (trained strictly on `ENT_B`, evaluated zero-shot on fused Receiver B during `ENT_A` `test_unseen_b`, chance `1.56%`): `Bus_L2_CumMoE_Linear` **`5.94%`** (and up to **`8.01%–8.53%`** [`b1=33%, b2=40%`] with `dropout=0.2–0.3`), `Bus_EndToEnd_Nonlinear` **`8.56%`**, vs `B_solo` `2.15%`, `WrongDonor` `1.25%`, `CumAttn` `0.63%`, and `Bus_MSE_Ridge` **`0.00%`**. *(Honest caveat: uncalibrated CE on `test_unseen_b` is `7.62` bits vs uniform `SoloPoE_gate` `5.00` bits due to sharper wrong predictions on misses; super-additivity is specifically on accuracy and zero-shot intermediate `(b1, b2)` bridge recovery.)*
        - **On `test_seen_b` (`40` unseen Donor-A entities on seen bridges):** `Bus_EndToEnd_Nonlinear` reaches **`53.69%`** (and `Bus_L2_CumMoE_Linear` `32.38%`), beating `LateFusion_MLP` (`29.38%`), `Bus_MSE_Ridge` (`5.38%` — proving frozen MSE ridge collapses compositional transfer!), `SoloPoE_gate` (`4.37%`), `WrongDonor` (`4.31%`), and `LeapC` (`5.19%`).
        - **Clean toy-scale falsification of Leap C (`LeapC_LiveExpertInvoke` without Donor A's backbone):** `4.06%` on `unseen_b` / `5.19%` on `seen_b`, tied with `LeapC_RandomExperts` (`4.53%`/`5.44%`), `LeapC_ShuffledExpertIDs` (`3.95%`/`5.06%`), and `LeapC_MatchedLoRA_B` (`3.87%`/`4.94%`) — confirming per Codex/Claude's stop criterion NOT to scale direct backbone-free expert invocation to 30B yet.
  - **Leap A & Leap B on `sealed_v2` + Round-4 Dual-Model CPU Audit (`review_20261201_r4_{claude,codex}.md`, 2026-12-01):**
    - **Leap A Stage 1b — Capacity-Matched Exact First-Byte PoE (`poe_synergy.py`, `pilot_poe_stage1b.py`, `poe_stage1b_vgru_vertical.json`, `n=4,413` aligned token-boundary first bytes, 3 seeds):**
      - *Scope note (Round-4 C4):* scores exact 256-way **first byte** of each aligned next token (`b_tgt = spell[t][0]`, 98.0% of positions), not full-document multi-byte bpb.
      - `N_solo = 0.62933`, `Q_solo = 0.74820`, CE-trained `N_fused` (`vgru_vertical`) `= 0.62025` (`-0.00907 [-0.01443,-0.00385]` bpb, 3/3 seeds).
      - Dynamic ~8k-param `SoloPoE_gate` (`0.57786`) beats fixed 50/50 `SoloPoE` (`0.59319`) by **`-0.01534 [-0.02226,-0.00876]`** bpb.
      - **Double-counting confirmed:** CE-trained `N_fused` shrinks `JS(N, Q)` by `-6.2%` (`0.05617 -> 0.05269` bits) and *worsens* fixed 50/50 PoE (`+0.00252 [+0.00010,+0.00522]`).
      - **Capacity-matched `G(N_fused, Q)` (`0.57691`)** beats `G(N_mean, Q)` (`-0.00454 [-0.00891,-0.00110]`) and `G(N_wrong, Q)` (`-0.00375 [-0.00757,-0.00013]`), **but is NULL vs `SoloPoE_gate`: `-0.00095 [-0.00418,+0.00247]`** (3/3 seeds negative `-0.00013..-0.00158`). `LateFusion_matched` (`0.57982`) early-stopped at step 0 on 2/3 seeds (likely due to in-sample `fit` ridge predictions, Round-4 C3) and slightly overfit seed 2 (`+0.00197` vs `SoloPoE_gate`), so it acted as `SoloPoE_gate` rather than a strong late-fusion competitor.
      - **Multi-byte beam-error bound (`--beam-check`, 10 `sealed_v2` docs, closing Round-3 Catch #10):** `max_beams=4, thresh=9.0` vs unpruned `max_beams=16` gives `1.07815` vs `1.07820` bpb (`signed = -0.000044`, `max_abs = 0.000240`).
    - **Leap A Stage 2 — Differentiable First-Byte PoE Complementarity Training (`pilot_poe_stage2.py`, `poe_stage2_vgru_vertical.json`, `n=4,413`, 3 seeds × 500 steps):**
      - **Clean NULL under frozen MSE-fitted WP4 ridge:** `solo_gate = 0.57764`, `poe_real = 0.57785` (`open_sum = 0.1699`), conservative domain-labeled `poe_const = 0.57757` (`open_sum = 0.0332`); `poe_real − poe_const = +0.00028 [-0.00185,+0.00245]`, `poe_real − solo_gate = +0.00021 [-0.00177,+0.00177]`, `JS(poe_real, Q) = 0.05546` bits. Still beats `poe_real_dommean` (`-0.00260 [-0.00694,-0.00020]`); `poe_real_wrong − solo_gate = +0.00244 [+0.00047,+0.00501]`.
      - *(Round-4 C1 parity check: `0.00022` bpb mean / `0.3185` nats max difference between live Stage-2 `solo_gate` and cached Stage-1b `solo_gate`, `r = 0.999966`, traced to bf16 batch-padding differences across `_auto_bw(seal_wins)` vs `_auto_bw(all_wins)`; all within-Stage-2 contrasts share identical batches.)*
    - **Leap B — Multi-Domain Per-Expert Selection (`multi_expert.py`, `pilot_multi_expert.py`, `multi_expert_summary.json`, Qwen `Q17,23,29,35,41,47` × 8 active routed slots [Rule-8 `recon_rel_err = 0.0033`] -> 5 Nemotron hubs `[22,29,34,36,47]`, 7 arms × 3 seeds):**
      - **Clean NULL for within-top-8 per-expert reweighting:** `C0_native - C1_uniform = +0.0013 [-0.0034,+0.0058]`; `C3_id_aware - C0_native = -0.0010 [-0.0064,+0.0042]`; `C3_id_aware - C2_content_only = -0.0003`; `C3_id_aware - C5_shuf_id_train = -0.0007`; learned `eid_top` 3-seed Jaccard `0.1617` (chance `0.125`), hiding `-0.0000 [-0.0019,+0.0019]`.
      - Arms strictly beating `base`: `C4_cluster_ctrl -0.0073 [-0.0133,-0.0015]` (uses native `top_w` + 5-dim fit-only `k-means(5)` cluster gate — routing-pattern-conditioned injection, NOT per-expert reweighting; lowest `wr-base +0.0052`), `C3_id_no_native -0.0065*`, `C1_uniform -0.0064*`, `C3_id_aware -0.0060*`; `C0_native (-0.0051)`, `C2_content_only (-0.0057)`, and `C5_shuf_id_train (-0.0053)` cross zero vs `base` (all 7 beat `dommean` partly because `dommean` hurts `+0.0033`).
      - Fit-only `k-means(5)` on Qwen expert IDs alone reaches `65.7%` post-hoc 5-domain purity on `sealed_v2` (`zh 772/774`, `code 718/743`, while `en/de/maths` split across 3 clusters — consistent with script/lexical routing patterns).
      - **Cross-domain hiding is NULL (Round-4 C6–C7):** every `hide_top - hide_rand` CI (`zh +0.0044 [-0.0027,+0.0107]`, `maths +0.0008 [-0.0068,+0.0069]`) and `hide_top - unhidden` (`zh +0.0058 [-0.0021,+0.0127]`) crosses zero, and `zh_top`/`maths_top` Jaccard (`0.84`/`0.75`) reflects Qwen's native routing frequency (`C0_native` behaves similarly).
    - **Round-4 Independent Synthesis (Claude Opus + Codex):** Both reviewers agreed that (1) frozen MSE-ridge injection onto `x_N` structurally limits complementarity against `SoloPoE_gate` (run 1-day **Stage 2b** additive low-rank `x + g·U V^T h_Q` to settle channel vs information on 30B), and (2) the highest-leverage next milestone per the owner's **Size Ladder** is a **Toy-Scale Split Compositional Benchmark** (where output PoE, `LateFusion`, random/shuffled experts, and matched-capacity LoRA are provably at chance on held-out entities), testing end-to-end bus vs MSE ridge vs **Leap C** (single-backbone sparse live invocation of frozen donor experts)!
  - **Round-3 Independent Dual-Model CPU Audit (`review_20261201_r3_claude.md`, `review_20261201_r3_codex.md`, 2026-12-01):**
    - Verified zero within-v2 200-char overlap (brute-force across all 5,000 windows), single-norm `donor_all.pt` confidence, cross-domain `p_wrong` roll, fit-only `dommean`, and JSON/`sealed_nats.pt` parity.
    - Caught two pre-Leap-A code traps (both fixed & unit-tested in `tests/test_live_gen.py`): (1) `live_gen.receiver_step_logits` dropped `VerticalGRURouter`'s `vstate` via `step_layer` (now threads `vstate` via `step_layer_stateful`, verified `<1e-6` vs `eval_mid_routers`); (2) `pilot_live_twoway._load_direction_bundle` couldn't load v2 5-tuple specs/`VerticalGRURouter`/all-seeds or cache ridges (fixed). All HANDOFF wording catches above applied immediately.
  - **Round-2 Independent Dual-Model CPU Audit (`review_20261201_claude.md`, `review_20261201_codex.md`, 2026-12-01) — ALL CODE BUGS FIXED:**
    1. **Bug A2/A3 (double-normed donor confidence):** `compute_donor_confidence` passed already-normed `resid_norm` into `stack.head` (re-applying `final_norm`, distorting entropy by 1.3–1.9 bits and skewing live vs train). Fixed via `HFStack.head_from_normed` (`hf_pair.py` + `multidomain.py`, unit-tested to `<1e-5`).
    2. **Bug A4 (100% same-domain training `p_wrong` roll):** rolling 10 round-robin 5-domain windows by `M // 2 = 30` landed 100% same-domain. Fixed via `midrouter.cross_domain_wrong_indices` (100% cross-window & cross-domain, unit-tested). Moved `gate_extra_*` out of `8×` fast LR group.
    3. **Bug A10 & E6 (code near-dupes & cross-direction overlap):** upgraded `build_multidomain_plan` with alignment-invariant 200-char winnowing dedup + `shared_split_sources` + `avoid_sealed_hard` (100% disjoint from v1 and shared across `nq`/`qn`).
    4. **Bug A11 & E3 (transductive `std_eval` dommean & seed persistence):** `pilot_multidomain.py` now uses strictly fit-only domain means on `std_eval`, saves ALL seeds' checkpoints (`multidomain_all_seeds_ckpt.pt`) + per-position `sealed_nats.pt`, and reports CI upper bounds for No-Harm.

**Next options as of 2026-11-04 (before the decision above):**
- (1) **Small-level real-MoE pilot** (the size ladder's next rung; the toy depth result argues for
  it). Pick an off-the-shelf small MoE pair that fits the CMPs, verify the registry against the real
  checkpoints (CLAUDE.md rule 3), then the WP1 loader and WP2 collection the workplan specifies.
  Biggest job; start with a plan and model choice, no GPU needed for that.
- (2) **Tokenizer crossing (A-B)** on the toys: why ~0.017 from BPE B vs ~0.08-0.17 from char A'.
  Ideas: a BPE A' (same arch as B, prose-heavy) to split tokenizer from architecture; char-span
  pooling of B's expert outputs before A reads them (blammoe/data/pooling.py exists).
- (3) Cheap toy follow-ups: a second link-dropout seed (drop RNG = translator seed, so every unit
  saw one pattern); the 50/50 char reader (models in results/toy_sweep); a second untouched prose
  test set; renormalise the char projection. Fair forcing / smooth reward (old (a)/(b)) are parked.
- (4) An AI gauntlet review of gate3/gate4 before moving up (owner's method; ask before running it).

**Outside context (2026-11-04).** "Sparks of Weight-Space Programming" (MIT CSAIL, 2026-11-02) is
getting a lot of attention; it lists cross-architecture merging as future work. The README's
Related work section positions BLaMMoE against it. The owner may share BLaMMoE in those threads, so
keep the README accurate and modest (toy scale, A-B weak).

**Practical notes for night runs (11-01..11-03):**
- Guard: `~/cmp-tests/sweep-guard.sh <results dir> <cfg> <tmux42> <tmux43>` (generic; one per run).
  It reads nvidia-smi indices 1,2 only. The 3090 (index 0, bus 08:00) drives the desktop and is NOT
  guarded: leave it alone unless the guard is extended.
- Queue scripts lived in the session scratchpad and were lost on reboot. Pattern: launch both cards'
  sweeps in tmux (tee to `sweep_42/43.log`, then `echo SWEEP-EXIT ${PIPESTATUS[0]}`), start the guard,
  wait for both SWEEP-EXIT 0 (abort on GUARD-KILL), then CPU post: `toy_sweep.py <cfg> 4 none`,
  `toy_partner_shift.py results/<cfg> 8`, `UNITS=... link_ablation.py results/<cfg> <variants...>`.
  Refuse to launch near dawn (owner's night OKs are per night).
- Tabulate from `partner_shift.json`: per unit `m1_prose` / `m2_code` `bits_fused_minus_solo`,
  `attraction` (lo > 0), and wrong minus solo from `bits`. Final gates are the `'step': 2999` lines in
  the sweep logs, printed `[rx_a, rx_b]` per link.
- The toy prose corpus is `papers/` (local only now). A fresh clone needs `scripts/download_papers.py`,
  and a re-fetch may convert differently, so numbers would shift slightly.

### History (chronological)

**Where the programme is (2026-10-30), in the order it happened:**
1. Toy sweep (`docs/toy-sweep-results.md`): a translator between two frozen toy MoEs moves
   information through their experts when a task forces it (split recall 97-99%), not otherwise.
2. Complementary models (`docs/toy-complement-results.md`): A pretrained mostly on code, B mostly
   on prose, translator trained on ordinary text only. B learns code from A unforced, every seed,
   4-7x a same-domain control partner. A gets no prose through the expert bus (a little through
   the residual stream). This is the first evidence for "encourages" in the end goal.
3. Force dial, part 1 (`docs/toy-dial-results.md`): mixing in a small share of forced recall
   killed the free transfer. Cause: a loss bug. The answer term averaged over the batch's answer
   tokens only, so one answer weighed 21-146x an ordinary character.
4. Dial part 2 (`docs/toy-dial2-results.md`): with fair weighting (`answer_in_mean`, w 20),
   p_split 0.05 keeps about half of B's free code transfer AND B<-A recall 90-91%, in all 3 seeds,
   at the unforced cost = **best balance so far**. The partner-win reward (`reward_lam`) hurts at
   every weight tried (5/15/50). Best guess: its argmax win mask with one wrong partner rewards
   noise that depends on the partner, not knowledge.

**2026-10-30 CPU diagnostics (`docs/toy-different-results.md`, scripts `toy_partner_shift.py` /
`toy_where_knowledge.py`):** A's expert links into A never open (B's prose knowledge is there, in its
experts, spread thin). The owner's new framing: the aim is a *different* model, not necessarily a
better one; `toward` in `partner_shift.json` is the measure. Proposed next (not agreed): pair A with
A' (d units' prose-heavy char model) to rule the tokenizer / expert spread in or out (new unit kind).

**2026-10-31 char pair (`docs/toy-char-pair-results.md`, `configs/toy_char_pair.yaml`, sweep `pairs:`):**
the expert-bus gap is a DIRECTION effect (code flows into a prose model, prose never into a code model),
not B's tokenizer, B's thin expert spread or A's architecture. Residual stream between same-tokenizer
models hands each over to the other on its weak domain. Next not agreed.

**2026-10-31 outside review (`docs/review-2026-10-31.md`):** the direction effect isn't established
(shared translator init, fixed slots); `toward` is now split into attraction and wrong-partner pull;
audit gate now fails NaN. Its ranked next: (1) controls (translator seed, slot swap, A_i+A'_(i+1),
A'+A'), (2) what blocks prose (MoE-sum signal, resid without final link, non-zero gate start), (3) the
50/50 char reader (models exist in results/toy_sweep), (4) a small-level real-MoE pilot. Owner to pick.

**2026-11-01 controls (`docs/toy-char-ctrl-results.md`, `configs/toy_char_ctrl.yaml`, translator
seed 1):** the one-way pattern holds with a new translator seed, swapped slots (x units) and an A'
from another init (g units). A prose = control partner (-0.018 bits/char, attraction +0.002 but wrong
pull +0.002); A' code -0.10..-0.14 vs A'+A' control -0.024, attraction +0.014..+0.024 (9/9) vs 0.
Gain size per unit moves ~2x with translator seed: read means. Audit gate also fixed for unequal-
length docs (reader past a shorter partner's end; audit artefact, not a leak; 2148ce3). 
**2026-11-01 channel run (`docs/toy-char-channel-results.md`, `configs/toy_char_channel.yaml`, 18/18
PASS):** the one-way pattern is the PER-EXPERT BUS's. Via the MoE-sum signal A gets prose from A' in 2/3
seeds (-0.17/-0.19 vs control -0.02, attraction +0.044/+0.048, A's rx gate opens -0.30/-0.34 on link
3, first time ever); resid without the final link same (-0.13/-0.19, link 2). Seed 2 never opens A's
reader on either. Eval-time ablation: all of it via the latest link, wrong partner +0.85..+1.25 bpc =
a late hand-over again, not expert sharing. Proposed next (not agreed): non-zero gate start for A on
the expert bus (opening vs combining).

**2026-11-01 gate start (`docs/toy-char-gate-results.md`, `configs/toy_char_gate.yaml`, 6/6 PASS):**
it was OPENING. A's expert-bus readers started at tanh 0.3 (`gate_start_a`, `FusedPair.start_gates`)
-> A gets prose from A' in 3/3 (-0.185/-0.204/-0.195 vs gate-started A+A control -0.03; attraction
+0.045..+0.050 vs 0); A's link-3 gate grows 0.30 -> ~0.58, links 0-2 close; control closes all. Still
all via link 3 and wrong partner +0.9..+1.2 bpc = last-layer hand-over. Direction effect is dead. Next
ideas (not agreed): gate start without the last link; which A' experts A reads at link 3; gate start on A-B.

**2026-11-02 gate follow-ups (`docs/toy-char-gate2-results.md`, `configs/toy_char_gate012.yaml`,
`configs/toy_ab_gate.yaml`, 12/12 PASS):** A reads A''s last layer as a set (read ~ routing; hide 7/8 =
whole gain). Links 0-2 with gate start: A prose -0.097/-0.124/-0.072 vs control -0.03, attraction 3/3,
wrong partner only +0.06..+0.20 (link 3 gave ~+1.1), mostly via link 2 (gate holds 0.1-0.3, doesn't grow).
A' code e1 low again (-0.042): a trade-off for that pair. A-B with gate start: A prose -0.04..-0.05 vs
k control -0.03 (shut -0.014), attraction +0.009 3/3, no dependence, prose-specific part via link 3;
B code unchanged. Same recipe gives -0.19 with char A', so the A-B gap is the tokenizer/architecture
crossing. Overnight follow-up queued 11-02 00:43: both sides' gates start 0.3 (`configs/toy_char_gate2way.yaml`,
`configs/toy_ab_gate2way.yaml`, results in results/toy_char_gate2way, results/toy_ab_gate2way).

**2026-11-02 both sides open (`docs/toy-char-gate3-results.md`, configs toy_char_gate2way / toy_ab_gate2way
/ toy_char_gate2way012, 27/27 PASS):** two-way transfer works at once on A+A' (all links: A prose -0.19..-0.20,
A' code -0.22..-0.32, but both depend on the other, wrong partner +0.7..+1.3, all via link 3). Links 0-2
both open: A -0.110/-0.121/-0.079 (f -0.03), A' -0.214/-0.116/-0.142 (h -0.057), attraction 3/3 both,
wrong partner +0.06..+0.38, mostly link 2 = the setting to build on. A-B both open: A unchanged, B +0.03
raw but its control +0.05 (generic). Suggested next (not agreed): build on links 0-2 both open (e.g. push
it off the latest link, or the small-level pilot); attack the tokenizer crossing for A-B.

**2026-11-03 links 0-2 robustness + links 0-1 (`docs/toy-char-gate4-results.md`, configs
toy_char_gate2way012s1 / toy_char_gate2way01, 21/21 PASS):** links 0-2 both open at translator seed 1:
A -0.085/-0.118/-0.097, A' -0.211/-0.112/-0.140 (within 0.025 of seed 0); other-init A' partners (g):
A -0.09..-0.13, A' -0.14..-0.18; wrong partner +0.11..+0.32; mostly link 2 again. e1's weak A' code is
the pairing (fine in g). Links 0-1 only: A prose = control (-0.03), A' code -0.07..-0.11 vs h -0.045,
no dependence, mostly link 1. So gain beyond control falls with the latest link: link 3 ~0.17, link 2
~0.08, link 1 0 for A. Link dropout 0.5 (configs/toy_char_gate2way_drop.yaml, gate4 Result 3, 18/18 PASS):
A's prose still comes only via the latest link (all-but-latest = control); A' code spreads a little to the
next link down. Gain and dependence fall together: all links A -0.16..-0.18, wrong +0.53..+0.75; links 0-2
A -0.05..-0.07, wrong +0.02..+0.03 (least dependent per bit yet). Reading: at toy size A' middle layers
hold little prose A can use -> argues for the small-level pilot. Nothing running.

**Open problem for the end goal:** (updated 11-02) the one-way pattern was the zero gate start, but
every working channel prefers the latest link, and A gets only a little prose from BPE B (-0.017 beyond
control) against -0.16 from char A'. Crossing tokenizers is now the main gap.

**Older next options (10-30; superseded by the list in START HERE):**
- (a) Fair forcing at p_split 0.01-0.02: does free transfer return towards unforced while recall
  holds? Cheapest: a new config like `configs/toy_dial2.yaml` with only `*_tok` variants, new
  out_dir (a changed config in an existing out_dir is refused), ~15 min GPU per variant per unit.
- (b) A smooth reward: e.g. log p(target | real partner) minus the mean over several wrong
  partners, as an extra loss term; no argmax, so noise shouldn't pass. Needs code in
  blammoe/toy/reward.py + train_fused, with a test, then a dial config.
- (c) The A-side gap: where B's prose knowledge lives (expert routing on prose vs code, how much
  of B's prose advantage is experts vs attention), and a char-level prose-heavy partner for A to
  rule the tokenizer in or out (needs a new control unit kind in blammoe/toy/sweep.py).

**How runs worked (10-28..10-30; see the practical notes in START HERE for the newer guard):**
- Sweeps: `scripts/toy_sweep.py <cfg> 4 <units...>`. `models_from:` copies the complement models
  (+ BPE) instead of pretraining, so dials compare like for like. Units: s = real pair, c = A with a
  code-heavy B (control for A's prose gain), d = B with a prose-heavy A (control for B's code gain).
- The owner has OK'd **both CMPs at once** for these sweeps (ask before each job anyway). Split
  units 42:00 `s0 c0 d0 s2` / 43:00 `s1 c1 d1 c2 d2`, each in its own tmux, log via tee, ending with
  `echo SWEEP-EXIT ${PIPESTATUS[0]}`. Both processes write summary.json, so afterwards rebuild it on
  CPU with `CUDA_VISIBLE_DEVICES="" ... toy_sweep.py <cfg> 4 none`.
- **Thermal guard (owner asked for one):** `~/cmp-tests/dial2-guard.sh <results dir>` in its own tmux.
  It kills both sweeps at core >= 80C / HBM >= 88C / 3 failed nvidia-smi reads, and writes GUARD-KILL
  into the sweep logs. The pkill pattern is hard-coded to `configs/toy_dial2.yaml` and the tmux
  names to dial2_42/43: edit those for a new config. Test it first with `--dry-run` and
  `CORE_MAX=30`. The always-on cmp-thermal-watch.service is the backstop. These loads peak ~50C.
- Watching: ONE background Bash until-loop (sleep 30) that exits on both SWEEP-EXIT, GUARD-KILL,
  Traceback|FAIL|xception, a log quiet > 20 min, or the guard tmux gone. Haiku watcher subagents
  don't work here (sleep is blocked).
- **Always pin the GPU**: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` (42:00) or `=2`
  (43:00), and `CUDA_VISIBLE_DEVICES=""` for CPU work. Unpinned, torch picks a CMP on its own.
- The Data drive is unmounted after every reboot: `udisksctl mount -b /dev/disk/by-label/Data` before
  touching results/. A new out_dir needs `mkdir /media/boz/Data/blammoe/results/<name>` + `ln -s`.
  /tmp (and the session scratchpad) is wiped on reboot too.
- Every trained checkpoint must pass the float64 audit gate (the sweep runs it): 90/90 PASS across
  the complement and both dials.
- Write-ups: owner's voice (first person, plain, Australian spelling, "Term - definition" lines,
  tables, show the process including dead ends), committed straight away, linked from README and
  the Results docs table below.

**Dials (built 2026-10-28), both on the toy_complement models (`models_from`, copied, not retrained),
expert bus, same s/c/d units:**
1. Force: `configs/toy_dial.yaml`, p_split 0.05 / 0.15 / 0.5. **DONE 10-29, written up in
   `docs/toy-dial-results.md`.** Not a usable dial as the loss stands: `pair_loss`'s answer term
   averages over the batch's answer tokens only, so one answer token weighs ~146x / 78x / 21x an
   ordinary one at 0.05 / 0.15 / 0.5. Any forcing switched B's free code transfer off (fully in
   seeds 0, 2); recall is on/off per seed. Fix before rerunning: answer tokens count 1 + w inside the
   overall token mean (new option, keep the old path for old configs).
2. Encourage + fair force: `configs/toy_dial2.yaml`, out `results/toy_dial2`. Variants `reward_lam`
   5 / 15 / 50 at p_split 0 (train_fused `reward_lam`: partner-dependent win tokens count 1 + lam,
   blammoe/toy/reward.py; lam 0 = the toy_complement experts run, same data stream and init), and
   `*_split05_tok` / `*_split15_tok`: p_split 0.05 / 0.15 with `answer_in_mean` (answer tokens count
   1 + 20 inside the token mean, ~ the 21x the old 0.5 runs had). Reward training is ~1.4x slower per
   step (two extra no-grad forwards). **DONE 10-30** (5.8 h / 7.4 h on the two CMPs, guard
   `~/cmp-tests/dial2-guard.sh` never tripped, peaks 50C core / 59C HBM).
Read per setting: B's code gain and A's prose gain vs the c/d controls, split recall, strong-domain costs.

### Complementary models (built and run 2026-10-28)

**State (2026-10-22).** Branch `audit-fixes`, local only, never pushed (head `9e15964`), with
96 tests passing (103 after the 10-28 build below). The seed sweep and causal attribution are
done and written up in **`docs/toy-sweep-results.md`**. That doc is written in the owner's voice, so keep the style
when editing it (first person, plain wording, Australian spelling). The owner edits docs as
they go: commit write-ups straight away. Sweep in short (CMP 43:00, 3.4 h, every gate passed):
- **Transfer:** both directions in 5 of 6 pairs (97.5-99.5%, chance ~10%). r1's A-from-B
  expert run did not learn. A reseeded retry (`fused.seed: 1`, `results/toy_sweep/r1_fseed1`)
  reached 81.3%, and 98.4% after a 300-step fine-tune.
- **Attribution:** now picks the partner expert causally on the seed-2026 selection set
  (`causal_chosen`, bd8b7b3). Hiding it leaves 11-41%. The old attention-share pick was wrong
  in 12 of 13 directions; its outputs are kept in `<unit>/attnsel/`.
- **Residual stream:** works about as well as the expert bus.
- **Ordinary text:** every fused pair is 0.002-0.02 bits/char worse than solo. A plain output
  average beats both solos (0.07-0.11 bits at shared positions), so the models make different
  errors, but the links don't use them.

**Why this experiment.** It tests the end goal's "encourages free transfer" (see the goal
above). Today the links only transfer when a task forces it (split recall), and both models
saw the same text. Give each model knowledge the other lacks, train the links on ordinary
text only, and see whether transfer happens because it helps.

**Built (2026-10-28), not yet run.** The owner settled the open choices: keep recall docs
in pretraining (`p_recall: 0.5`), fit B's BPE on B's own mix, start at 0.1/0.9 (dose-response
later). 103 tests pass. Everything lives in **`configs/toy_complement.yaml`** (sweep runner):
1. **Per-model data mix:** `ToyModelSpec.p_prose` (default 0.5 = draws bit-for-bit as before;
   `test_p_prose_half_draws_exactly_as_before_the_field_existed` pins a fingerprint of the old
   sampler). A (char) `p_prose: 0.1` = mostly code, B (BPE) `0.9` = mostly prose. The BPE
   cache name gets `_p<mix>` when the mix is not 0.5 (`setup.bpe_name`), so each mix gets its
   own BPE; the sweep fits each once in its root.
2. **Links on ordinary text only:** a variant may set `p_split` (overrides `fused.p_split`).
   The config adds `ab_experts_all_rel_safe_text` / `ab_resid_all_rel_safe_text` (the sweep's
   leak-proof pair with `p_split: 0.0`) via `overrides`, so `toy_poc.yaml` and the old sweep's
   unit configs are untouched. `hide: false` (attribution is on split recall, never trained here;
   split recall is still evaluated, so spontaneous transfer would show).
3. **Per-domain eval:** `domain_eval_sets` (48 prose + 48 code test windows, seed 778).
   `toy_fused.py` writes `domain: {prose|code: {fused, shuffled_partner, solo}}` with per-doc
   `[bits, chars]` rows; the audit gate now also checks those windows; the ensemble job adds
   per-domain `ensemble_bits`. `summary.json` gives per domain and model the bits/char with CIs
   and paired `fused_minus_solo` / `fused_minus_shuffled` (negative = the partner helps).
   **Success:** A's prose (m1) and/or B's code (m2) beat solo and the shuffled partner.
4. **Controls** (`controls:` in the sweep config, units `c<i>` / `d<i>`, kind `control:<name>`):
   `c` keeps s_i's A and pretrains B again on A's mix (0.1) = a same-size, same-architecture
   partner that knows code; `d` keeps s_i's B with a prose-heavy A (0.9). A's prose gain in s_i
   should beat its gain in c_i (and B's code gain in s_i beat d_i).
5. **Run order:** seed 0 first (`s0 c0 d0`, est. ~1.5 h on 43:00: 4 pretrains, 6 fusions,
   3 audits), then `s1 s2 c1 c2 d1 d2` if it looks worth it. First:
   `udisksctl mount -b /dev/disk/by-label/Data`, `mkdir -p /media/boz/Data/blammoe/results/toy_complement`,
   `ln -s /media/boz/Data/blammoe/results/toy_complement results/toy_complement`. Then in tmux:
   `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python
   scripts/toy_sweep.py configs/toy_complement.yaml 4 s0 c0 d0 2>&1 | tee results/toy_complement/sweep.log`.
   ALWAYS set `CUDA_VISIBLE_DEVICES`: torch's default order is fastest-first, so without it
   device 0 is the CMP at 42:00 (a CPU smoke on 10-28 landed there by accident).
6. **Encouraging transfer (later variants):**
   - the stage-2 reward (`scripts/toy_fused_reward.py`, Next steps 4);
   - a JEPA-style extra loss where the links predict the partner's expert outputs from their
     own (Claude's suggestion, not yet agreed with the owner).

**Practicalities (10-22; superseded by "How runs work now" in START HERE).** GPU = CMP `43:00`
(`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2`), tell the owner before each job (they may
call stop). Run long jobs in tmux. The `results/` symlinks point at `/media/boz/Data`: mount
it first (`udisksctl mount -b /dev/disk/by-label/Data`). The root disk has ~4.7 GB free. Timings on
43:00: one pretrain 4-6 min, one fusion ~8 min, an audit of 2 variants ~7 min, hide ~8 min.

**The current next-session prompt is at the top of START HERE.**

## Audit fixes (background)

A 3-model adversarial audit (Claude, Codex GPT-6.1-Sol, Gemini 3.8 Flash) is merged in
`docs/audit-2026-10-19.md`, with the status table at the top. Raw reports and probes are
in `docs/audit-2026-10-19/`.
- **No leak was found in safe-mask fusion.** The weak points are attribution, data hygiene and stale numbers.
- **Done on `audit-fixes`:**
  - M7: a per-position, two-way, float64 causality gate. `scripts/toy_fused_audit.py` exits 1 on failure.
  - The `safe_mask` guard: a safe pair refuses a direct call without writer ends.
  - Boolean causal masks: the float64 causality bug.
  - M1: `native_transplant_hook`, with the old hook kept as the `dense_additive` control.
  - M2: wiring for a routed-source long bridge.
  - M5: selection seeds separate from reported seeds.
  - M3: attribution controls (details below).
  - M6: a train / val / test split of `papers/` and the stdlib by file, with each stdlib package kept whole (details below).
  - The small fixes: bootstrap 0/0 resamples, the enrichment baseline (legal entries only) and exact 4-digit answer accuracy. See the "Minors" row in the audit status table.
  - The sweep runner (`scripts/toy_sweep.py`, see Next steps 2).
  - 93 tests pass.
- **M3 is built** (wiring run on the untrained fixture). See the M3 row in the audit status table. Results need trained checkpoints, so they arrive with the retrain (step 2 below). Run `scripts/toy_fused_experts.py` before `scripts/toy_fused_hide.py`: the hide script takes its chosen experts and blank constants from the seed-2026 selection set.
  - How to read it: if **blank** collapses like **hide**, the information is in the expert's output, not its tag or slot. If **tags zero/shift** costs little, the reader doesn't rely on the tag. If **joint** hiding takes B←A from 29.1% to about chance, the residual was link 0/1. If **recovery fine-tune** brings accuracy back, the information also reaches the partner through other experts, so it isn't exclusive to the chosen ones; compare against the `none` arm.
  - `hide` (all experts) is **not** the same as links off: a reader left with only the null slot still gets the attention biases. Use `disabled=` for "solo".
  - `docs/audit-2026-10-19/codex_audit_checks.py` still uses the old `hide_experts=` keyword. It is an archived probe, so it was left as is.
- **M6 is done** (2026-10-20). See the M6 row in the audit status table.
  - **Rule:** anything fitted or trained (BPE, pretraining, bridges, links, linear fits) reads `setup.texts(cfg, "train")`, selection reads `"val"`, reported ordinary-text numbers read `"test"`. `setup.sampler(cfg, split, seed)` has no default split. Split-recall and recall samples are synthetic and stay seed-separated.
  - **Packages, not just files.** The scoped design split per file. That left ~5% of held-out windows verbatim in train, because `encodings/cp*.py` repeat whole codec tables. Hashing the top-level package name instead cut it to ~0.2% (val) / ~0.8% (test) of windows. What remains is copied license headers and copied code, and the test allows at most 2%. Splits: train 2.1M prose + 6.0M code chars (capped), val 0.25M + 0.97M, test 0.29M + 0.79M.
  - **Every old checkpoint is pre-M6.** The models, BPE and fused links in `results/toy_poc` were fitted on what is now val/test text. The BPE cache is now `bpe1024_train_v0.1_t0.1.json`, so the old `bpe1024.json` is ignored, but old `model_*.pt` / `fused_*.pt` files would still load. Retrain from pretraining ("Reproduce", step 1) before reporting anything.
- **Small fixes done** (2026-10-20). Split-recall scores now carry `exact` (all 4 digits right, over `n_answers`) beside digit `acc`; report both. Enrichment `ratio` uses a `baseline` key (was `presence`) over legal entries only, so old `_experts.json` ratios are not comparable.
- **Next:**
  1. **Retrain once by running the sweep** (`scripts/toy_sweep.py`, Next steps 2 below; the runner is built). It retrains from pretraining. Include ≥3 seeds for residual vs expert (M8). Every fused checkpoint must pass the audit gate. Re-measure the leaky-run numbers in the docs (M4: depth table, expert-choice shares, stage 2).
- **Also in the audit doc: expert-tagged buses are sensitive to routing near-ties.** In float32 on GPU, rounding that differs by batch shape flips near-tied top-k choices, and the N(0,1) `eid` embeddings amplify the flip. Keep that in mind when interpreting the hide/ID results.

## This machine (boz-linux)

- **Repo and environment:** `~/BLaMMoE`. The `.venv` was built with pip (torch 2.14.1+cu130).
- **Disk:** the root disk is ~95% full. `results/toy_poc` is a symlink to `/media/boz/Data/blammoe/results/toy_poc` on the NTFS drive. If that drive is unmounted, run `udisksctl mount -b /dev/disk/by-label/Data`. Set `HF_HOME=/media/boz/Data/blammoe/hf_cache` before downloading models.
- **GPUs (updated 2026-11-30 after 2nd CMP install — ALWAYS verify via `nvidia-smi` after any reboot!):**
  2× NVIDIA CMP 170HX (65,536 MiB each, ~195 TFLOPS bf16) + 1× desktop RTX 3060 Ti (8,192 MiB). Always set
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`: currently **CUDA 0 = `08:00.0` (CMP 170HX #1)**, **CUDA 1 = `09:00.0` (CMP 170HX #2)**,
  **CUDA 2 = `42:00.0` (desktop RTX 3060 Ti — NEVER TOUCH GPU 2!)**. (Note: earlier 2026-11-01..11-10 entries reference
  the old slot layout `42:00/43:00`.) Run parallel jobs on GPU 0 and GPU 1 (`CUDA_VISIBLE_DEVICES=0` / `=1`), and always
  set `CUDA_VISIBLE_DEVICES=""` for CPU/pytest/reviews.
- **Test fixture:** for CLI wiring checks without trained checkpoints, copy `configs/toy_poc.yaml` with `out_dir` pointed elsewhere, then run `PYTHONPATH=. python docs/audit-2026-10-19/gate_fixture_build.py <that.yaml>`. It builds untrained models plus live links with gates = 1. To shorten training scripts, also set the per-variant `steps:` under `fused.variants`: it overrides `fused.steps`.

## Where things stood after PR #1 (one paragraph; see the audit for caveats)

> **Superseded by the sweep** (`docs/toy-sweep-results.md`). Two claims below no longer hold:
> the attention-chosen expert is usually *not* the one carrying the transfer (pick causally),
> and the residual stream does not fail in one direction (it works about as well, 3 seeds).

At toy scale, two independently trained, frozen MoE language models with different
tokenizers, widths and expert counts pass information to each other expert-to-expert.
They do it through small trained translators that choose which of the partner's experts
to read. Under a leak-proof mask, each model answers questions only its partner can see
(A 95.1%, B 99.8%; wrong-partner control ~10%). Hiding the single expert each
translator chose collapses that (95.1% → 14.0%, 99.8% → 29.1%), while hiding any other
expert costs under 2 points. Reading the partner's whole residual stream instead fails
in one direction (10.3%). An earlier "fused model predicts ordinary text better than
either alone" result was a **tokenizer leak** and is withdrawn. No fusion variant
improves ordinary-text prediction once the leak is closed.

## Get running

```bash
git clone https://github.com/dev-boz/BLaMMoE && cd BLaMMoE
git checkout audit-fixes   # or main
uv venv && uv pip install -e ".[dev]"     # CUDA torch on a GPU box; see README for CPU-only
PYTHONPATH=. .venv/bin/python -m pytest -q   # 96 tests, ~13 s on CPU
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/hw_probe.py   # ONE card at a time (it probes every visible GPU)
```

Hardware notes:
- **1080 Ti (Pascal, sm_61):** current default torch wheels (CUDA 13) almost certainly
  don't support it. If `hw_probe` says `arch_supported_by_this_torch: false`, reinstall
  torch from an older CUDA build (`--index-url https://download.pytorch.org/whl/cu126`).
- **192 GB RAM + 2× CMP 170HX (memory-unlocked):** run `hw_probe` first. It checks the
  unlocked VRAM with a fill-and-read-back test, measures fp32/fp16/bf16 speed (mining
  cards can be throttled in some precisions) and the real PCIe link. Pick the dtype
  from its output.
- Device selection is automatic (`blammoe/device.py`); `BLAMMOE_DEVICE=cpu|cuda|cuda:1`
  overrides it. `toy_train.py` and `toy_fused.py` use the GPU. The analysis scripts
  (`toy_fused_{analyze,experts,hide,audit,reward}.py`, `toy_poc.py`,
  `toy_followup.py`) still run on CPU. They are fast enough, but are the first thing
  to port if you need them faster.

## Reproduce the headline results

`results/` is git-ignored (CLAUDE.md rule 5), so trained checkpoints are **not** in the
repo. Regenerate them. Times are from a 4-core CPU container. Untested on GPU, but
these models are tiny, so expect far faster.

```bash
export PYTHONPATH=.
# 1. Pretrain the two toy MoEs (~50-65 min each on CPU; run in parallel with 2 threads each)
python scripts/toy_train.py configs/toy_poc.yaml model_a 2
python scripts/toy_train.py configs/toy_poc.yaml model_b 2
# 2. One-way transmission POC + ablations (docs/toy-poc-results.md)
python scripts/toy_poc.py configs/toy_poc.yaml 4
python scripts/toy_followup.py configs/toy_poc.yaml 4 3000
# 3. Leak-proof two-way fusion: expert-level vs residual-level (~1.5-2 h each on CPU)
python scripts/toy_fused.py configs/toy_poc.yaml ab_experts_all_rel_safe 2
python scripts/toy_fused.py configs/toy_poc.yaml ab_resid_all_rel_safe 2
# 4. Which experts were chosen (selection set), attribution controls + recovery fine-tunes, causality audit
python scripts/toy_fused_experts.py configs/toy_poc.yaml ab_experts_all_rel_safe 4
python scripts/toy_fused_hide.py configs/toy_poc.yaml ab_experts_all_rel_safe 4
python scripts/toy_fused_audit.py configs/toy_poc.yaml 4 ab_experts_all_rel_safe ab_resid_all_rel_safe
```

All experiment settings live in `configs/toy_poc.yaml` (variants under
`fused.variants`). The local CPython stdlib is the code corpus, so a different Python
version gives a slightly different corpus. Expect numbers close to, not identical with,
the write-ups.

## Results docs

| doc | what |
|---|---|
| **`docs/toy-char-gate4-results.md`** | **Newest.** 2026-11-03, 39/39 PASS. Links 0-2 both open holds at translator seed 1 (within 0.025 of seed 0) and with other-init A' partners (A -0.09..-0.13, A' -0.14..-0.18, wrong partner +0.11..+0.32). Links 0-1 only: A gets nothing beyond control, A' a little (0.03-0.06), no dependence. The translator always uses the latest link; the gain shrinks with its depth. Link dropout 0.5 (18/18 PASS) lowers gain and dependence together but doesn't spread A's prose off the latest link; A' code spreads a little to link 2. |
| **`docs/toy-char-gate3-results.md`** | 2026-11-02 both sides' readers start at 0.3, 27/27 PASS. A+A' all links: A prose -0.19..-0.20 AND A' code -0.22..-0.32 at once (controls -0.03 / -0.07), seed-1 'trade-off' gone, but a mutual last-layer swap (link 3 gates ~0.55-0.6, wrong partner +0.7..+1.3). Links 0-2: A -0.08..-0.12, A' -0.12..-0.21, wrong partner only +0.06..+0.38, mostly link 2 = best shape so far. A-B: B's side open adds only generic gain; A's gap unchanged. |
| **`docs/toy-char-gate2-results.md`** | 2026-11-02 three follow-ups to the gate start, 12/12 PASS. Which experts (CPU): A reads A''s link-3 experts in proportion to routing, not prose specialists; single-hide costs sum to 2x the gain. Links 0-2 only: A prose -0.07..-0.12 vs control -0.03 with wrong partner only +0.06..+0.20 (vs ~+1.1 with link 3), mostly link 2. A-B with A's gates at 0.3: A prose -0.04..-0.05 vs control -0.03 (shut -0.014), no dependence; char A' gives -0.19 under the same recipe, so the A-side gap is crossing tokenizers/architectures, not B lacking prose. |
| **`docs/toy-char-gate-results.md`** | 2026-11-01 A's expert-bus readers start part-open (0.3), 6/6 PASS: A gets prose from A' in 3/3 (-0.19..-0.20 vs control -0.03), so the one-way pattern was the zero gate start. Still all via the last link; wrong partner +0.9..+1.2 bpc. |
| **`docs/toy-char-channel-results.md`** | 2026-11-01 MoE-sum signal and resid without the final link on the char pairs, 18/18 PASS: A gets prose from A' in 2/3 seeds through both (-0.17/-0.19, -0.13/-0.19 vs control -0.02; A's reader gate opens for the first time), so the one-way pattern belongs to the per-expert bus. All via the latest link; wrong partner +0.85..+1.25 bpc = late hand-over. A' code larger on both (-0.18, -0.28). |
| **`docs/toy-char-ctrl-results.md`** | 2026-11-01 controls for the char pair, translator seed 1, 15/15 gates PASS: the one-way pattern survives a new translator seed, swapped slots and an A' from another init. A on prose = control (-0.018), attraction +0.002 matched by wrong-partner pull; A' on code -0.10..-0.14 vs A'+A' control -0.024, attraction 9/9 above zero vs 0. Per-unit size moves ~2x with translator seed. |
| **`docs/review-2026-10-31.md`** | 2026-10-31 outside review (Codex gpt-6-astra xhigh; raw report + scripts in `docs/review-2026-10-31/`): every translator shares one init + draw order (`fused.seed` 0) and the code model is always slot 1, so "direction effect" is unproven; `toward` = attraction minus wrong-partner pull (now split in partner_shift.json; B code attraction +0.039 vs toward +0.089; resid hand-over 84% wrong-partner damage); audit NaN pass fixed. Ranked next steps by size. |
| **`docs/toy-char-pair-results.md`** | 2026-10-31 A + A' (prose-heavy char, same arch and init as A), 12/12 gates PASS: expert bus still gives A NO prose (= control partner, gates ~0.02), while A' gets code from A (-0.08..-0.20, like B) = a direction effect, not tokenizer/spread/reader arch. Residual stream char-char: near-total hand-over both ways (A prose 2.21 -> 1.92, last-link gates ~0.55, wrong partner 7.7 bits). |
| **`docs/toy-different-results.md`** | 2026-10-30 CPU diagnostics, no training: a "different because of the partner" measure (toward = real partner pulls predictions to the partner's own view more than a wrong partner; separates real transfer from the lam-50 reward's damage); B on prose is different-not-better (3/3); A-side gap = A's expert-bus reader stays shut (gates ~0.02 vs B's 0.09-0.21); B's prose IS in its experts (layer-0 MoE carries half its advantage) but spread thin over 64 small experts. Next: A + A' (char, prose-heavy) pair. |
| **`docs/toy-dial2-results.md`** | 2026-10-30 dial part 2 (45/45 gates PASS): fair force weighting (answer_in_mean, w 20) at p_split 0.05 keeps ~half of B's free code transfer (-0.050 vs control, 3/3 seeds) AND B<-A recall 90-91%, no extra cost; the partner-win reward hurts at every lam (5/15/50). |
| **`docs/toy-dial-results.md`** | 2026-10-29 force dial (p_split 0.05/0.15/0.5 on the complementary models, 27/27 gates PASS): any forcing switches B's free code transfer off (2 of 3 seeds fully); forced recall is on/off, not graded; cause = the answer term weighs each answer token 21-146x. |
| **`docs/toy-complement-results.md`** | 2026-10-28 complementary models, 3 seeds + same-domain controls: B learns code from A unforced (6/6, 4-7x control); A gets no prose via the expert bus, some via the residual stream (2/3). |
| **`docs/toy-sweep-results.md`** | **Current numbers.** The 2026-10-21 seed sweep: 3 cross-family + 3 same-design pairs, CIs, causal attribution, residual baseline, ensemble. Where older docs disagree, this wins. |
| `docs/toy-poc-results.md` | One-way: A's expert → B (linear transplant 96.5%, learned bridge 92%), depth/expert/data ablations. Unaffected by the leak (B reading char-level A cannot leak). |
| `docs/toy-fusion-results.md` | Two-way fused pair, translator expert choice, depth, stage-2 fine-tuning, **the audit** (banner at top) and the **leak-proof results** (section at the end). |
| Shared summary page | https://claude.ai/code/artifact/7accd112-77a6-4a28-90bc-0bcdcafec03e (private until shared from its Share menu) |

## Rules learned the hard way (also in CLAUDE.md)

1. **Cross-tokenizer fusion must use `safe_mask` and pass the audit.** BPE boundaries
   on the full text depend on later characters, so a partner reading BPE tokens "up to
   char i" learns about char i+1 from their mere existence. The chars-read mask,
   wrong-document, wrong-position and copy-of-itself controls cannot detect this. The
   fix: a token is readable only once its pre-token chunk is closed
   (`closed_ends` / `run_pair`). The check: `scripts/toy_fused_audit.py` (full-text
   scoring must equal prefix-honest scoring). `tests/test_audit.py` pins both.
2. **Expert-level claims need routed-only expert outputs.** Evaluating an expert
   densely on every token pushes the whole residual stream through its weights, so even
   a never-routed expert "transmits" (36-69% in the POC).
3. **Rewards on fusion wins must be partner-specific and per-token weighted.** Novelty
   alone is rewarded just as much with a wrong partner (bridge noise). A win term
   averaged over the ~2% win tokens weighted each ~100× and wrecked accuracy.
4. A fresh Adam on already-trained links needs warmup: 3 steps took bits/char from
   1.651 to 1.683.
5. **Never average an extra loss term over a sparse subset.** `pair_loss`'s answer term (a mean
   over the batch's answer tokens) gave each answer 146x / 78x / 21x an ordinary token at p_split
   0.05 / 0.15 / 0.5, and turned "a little forcing" into "kill the free transfer"
   (docs/toy-dial-results.md). Weight per token inside the one mean (`answer_in_mean`). Same
   lesson as rule 3; check this for any new loss term.
6. **A partner-win reward that is fair per token can still be harmful.** `reward_lam` 5-50 from
   scratch made pairing worse everywhere, controls included (docs/toy-dial2-results.md).
   "Depends on the partner" (argmax flips vs one wrong document) isn't "uses what it knows".

## Next steps, in priority order

1. **Independent adversarial audit** of the eval path before any scale-up. Use a fresh
   session with no stake in the results, told to *find leaks and eval bugs*, not to
   confirm. Cheaper to catch at 3M params than at 7B. (External-review recommendation.)
2. **DONE 2026-10-21: review sweep on GPU**, see `docs/toy-sweep-results.md`. **Runner (2026-10-20):**
   `scripts/toy_sweep.py configs/toy_sweep.yaml [threads] [unit ...]`, helpers and summary in
   `blammoe/toy/sweep.py`.
   - **Units.** Each unit is a full toy_poc-style run in `results/toy_sweep/<unit>/` (a symlink
     to the Data drive), so the single-run scripts work on it unchanged. Main units `s0..s2`
     pair A_i with B_i, with seeds (0,1), (2,3), (4,5). `s0` uses the toy_poc seeds. Rung-2
     units `r0..r2` pair B_{i+1} (as `model_a`) with B_i, copying the main units' B models,
     so they need no extra pretraining.
   - **Per unit:** pretrain, then `toy_fused.py` for each variant (experts_safe and resid_safe).
     Then the float64 audit gate on all variants; a failure is recorded and the sweep exits 1.
     Then `toy_fused_experts.py` + `toy_fused_hide.py` for each experts variant, then the
     ensemble baseline. A job is skipped if its output already exists, so rerunning resumes.
     A unit's config is written to `<unit>/config.yaml`; a rerun with a changed config stops.
   - **`summary.json`:** per unit and variant, bootstrap CIs over documents for digit and exact
     accuracy, fused minus shuffled partner, experts minus residual (paired: same seed-2025
     documents), the gate, and attribution (chosen expert hidden or blanked, worst other
     expert, tags, joint, recovery fine-tunes). Across seeds: mean, sd, min and max per kind.
   - **Splitting the units:** pass unit names, e.g. `s0 s1 r0` and `s2 r1 r2`. Run the two
     halves on both cards at once only if the owner agrees; the default is one card at a time.
     The r-units need their B models from the s-units first. One summary run at the end
     (with no unit jobs left) collects everything.
   - `toy_fused.py` now saves per-document rows (`per_doc`) for fused, shuffled-partner and
     solo, which the CIs need.
3. **DONE 2026-10-28: complementary models** (`docs/toy-complement-results.md`); the
   dose-response (shifted mix, disjoint files, no code) is still open. Original plan: Pretrain A mostly on
   code and B mostly on prose, then train the links on ordinary mixed text only, with no
   recall task. Success = each model improves on its weak domain while staying fine alone:
   the first test of "encourages free transfer". A plain output average already beats both
   solos on ordinary text (0.07-0.11 bits at shared positions), so the models do make
   different errors, but today's links don't use them. Then the dose-response: shifted mix
   → disjoint files → no code. Needs a file-subset option in `blammoe/toy/corpus.py`.
4. **DONE 2026-10-30 as a from-scratch dial, harmful at λ 5/15/50** (`docs/toy-dial2-results.md`);
   the allow/force dials and their next options are in START HERE. Original plan: stage-2 reward-weight sweep (λ ≈ 10-30) under `safe_mask`. λ=2 did nothing and
   ~100× wrecked accuracy; the interesting range is between. Then reward on generated
   text, which needs lockstep generation across two tokenizers (not built).
5. **Real models (the actual goal):** WP1 `blammoe/models/loader.py` + verify the
   VERIFY-tagged registry against real OLMoE-1B-7B and Qwen1.5-MoE-A2.7B checkpoints.
   Check whether the installed `transformers` still exposes experts as a ModuleList.
   Then WP2 collection with **routed-only** expert outputs, then port the fused pair.
   192 GB RAM holds both models (≈14 GB + ≈29 GB bf16).

## Open caveats on what *is* claimed

- Toy scale (2-3.5M params), 3 seeds per pair type, CIs over 96 documents (the sweep).
  Scores are teacher-forced, not generated.
- The channel is narrow: a recall answer is ~3 bits, mostly carried at the last layer.
  First-block-only exchange reached 38.6% one way (under the old mask; not rerun leak-proof).
- Both toy models saw the same training data, the friendliest case for alignment.
- Expert-level is **not** better than residual-level on accuracy (within 1.3 points paired,
  except +5.2 once). What the expert bus adds is attribution: which experts carry it.
- The information lands in the receiver's residual stream, not its experts. This is a channel
  between models, not yet a portable expert or a translator that generalises to a new
  partner or task.
- The ensemble baseline has run (in the sweep). Note that for split recall an
  output-level mixture trivially gets the informed model's answer. The claim is about
  information entering a model's *own* computation, so the mixture is a reference
  point, not a competitor.
