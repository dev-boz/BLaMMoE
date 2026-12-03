# Glossary — spec & project terms → what they mean → where they live in code

| Term | Meaning | Code location |
|---|---|---|
| Micro-Alignment Problem | Can routed experts from independently trained MoE models share a latent space without interference? | whole project |
| Expert-level hook point (Rule 8) | Routed expert FFN output ONLY, strictly excluding Nemotron's shared expert and separating any adapter deltas | `blammoe/models/moe_record.py` (`RecordingMoE`), `blammoe/hooks.py` |
| Strict prefix honesty (Rule 7) | Donor only sees `text[:p]` (complete UTF-8 bytes strictly before the predicted token) — zero lookahead | `blammoe/pilot/probe.py`, `blammoe/pilot/live_gen.py` (`strict_utf8_prefix`) |
| WP4 Ridge / Geometric Map | Closed-form regularized linear map from donor routed MoE outputs into receiver residual coordinates (fitted strictly on `fit`/`val`) | `blammoe/pilot/midprobe.py`, `blammoe/pilot/multidomain.py` (`fit_mid_ridge_balanced`) |
| `moe_cum` vs `moe_band` | Cumulative routed-MoE sum (`L0..l`) vs disjoint depth-band routed-MoE sum (`l_{k-1}+1 .. l_k`) | `scripts/pilot_all_layers.py` (`_stack_family_raw`), `scripts/pilot_latent_dt_scale.py` |
| `LatentDecisionTransformer` (`XXS`, `M_geom`, `L_geom`) | Activation-space latent translator with persistent vertical state across depth deciding per-token/layer gate + donor-band weights | `blammoe/pilot/latent_translator.py` |
| `Dual50` | Same-path 50/50 combination of lean `XXS` (~29k) + wide `L_geom` (~1.20M) predictions | `scripts/pilot_dual_translator.py` |
| `VerticalGRURouter` | Compact vertical-state gated slot router over folded WP4 ridge predictions | `blammoe/pilot/latent_controller.py` |
| `CoupledStageLaM30B` | ONE shared 2-layer Latent Attention Model coordinating BOTH frozen 30B models simultaneously across 3 depth stages in one pass (`Q ⇄ LaM ⇄ N`) | `blammoe/pilot/coupled_lam_30b.py`, `scripts/pilot_coupled_lam_30b.py` |
| 3-Hop Simultaneous Ping-Pong (`Q → LaM → N → LaM → Q`) | 30B×30B compositional benchmark with a private non-factorized random bijection `T_N` in Nemotron so all solo, ensemble, 1-hop, and `Q1→Q3` shortcuts sit at 3.85% chance | `blammoe/pilot/pingpong_30b.py`, `scripts/pilot_pingpong_30b.py` |
| Cross-Model Expert Decoupling (`DecoupledExpertLaM` / `CascadedDecoupledChain30B`) | Directly invoking frozen foreign MoE experts inside the receiver with ZERO donor backbone at inference, tested against `Permuted`, `Random_MoE`, and `Bypass` controls | `blammoe/toy/decouple.py`, `blammoe/pilot/decouple_30b.py` |
| `DEFINITIVE_PARTNER_SHIFT` (Test B / C analogue) | Causal test proving live partner experts beat BOTH constant-mean donor (`Transmission Illusion` check) and wrong-document partner (`Shuffled-Position` check) | `blammoe/pilot/shift.py`, `scripts/pilot_multidomain_shift.py` |
| `sealed_v2` | Source-disjoint, content-shingle-deduplicated 5-domain (`en, code, maths, de, zh`) 30B evaluation split (750 untouched docs, 4,500 tokens) | `blammoe/pilot/multidomain.py` (`build_multidomain_plan`) |
| Live Chat & Visualizer (`NemoQwen` / `Qwenotron` / `bi` / `coupled`) | Streaming web UI showing real-time 48×128 Qwen + 23×128 Nemotron expert heatmaps and live latent bridge arcs | `blammoe/chat/engine.py`, `blammoe/chat/server.py`, `blammoe/chat/static/index.html`, `scripts/nemoqwen_chat.py` |
