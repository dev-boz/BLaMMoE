"""CPU unit tests for multi-token persistent training (`pilot_multitoken_persist.py`) and
verifiable multi-token translator GRPO RL (`pilot_translator_rl.py`)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from blammoe.pilot import latent_translator as lt, live_gen
from blammoe.pilot.data import TokView, reader_ends
from scripts import pilot_multitoken_persist as pmp, pilot_translator_rl as prl
from tests.test_live_gen import _tiny_pair


def test_build_rule7_span_records_strict_causality():
    # Synthetic TokViews with staggered multi-char tokens
    nv = TokView(
        ids=list(range(1, 51)),
        offsets=[(i * 3, (i + 1) * 3) for i in range(50)],
        closed=[(i + 1) * 3 for i in range(50)],
        text_len=150,
    )
    qv = TokView(
        ids=list(range(10, 40)),
        offsets=[(i * 5, (i + 1) * 5) for i in range(30)],
        closed=[(i + 1) * 5 + 2 for i in range(30)],  # delayed closure by +2 chars
        text_len=150,
    )
    wins = [{"window": 0, "domain": "en", "source": "s0"}]
    recs = pmp.build_rule7_span_records(wins, [nv], [qv], span_len=8, skip_chars=30, max_per_dom=5, max_seq_len=100)
    assert len(recs) == 1
    r = recs[0]
    assert len(r["n_tgts"]) == 8 and len(r["q_idx"]) == 8
    n_ends = reader_ends(nv.offsets)
    for s, qp in enumerate(r["q_idx"]):
        if qp >= 0:
            assert qv.closed[qp] <= n_ends[r["t0"] + s]
            if qp + 1 < len(qv.closed):
                assert qv.closed[qp + 1] > n_ends[r["t0"] + s]


def test_persistent_span_matches_live_gen_and_backpropagates():
    nstack, qstack = _tiny_pair(41)
    r_layers = [1, 4]
    d_layers = sorted(qstack.moe)  # [0, 1, 2]
    K = len(d_layers)
    torch.manual_seed(42)
    W = {l: torch.randn(K, qstack.d_model, nstack.d_model) * 0.05 for l in r_layers}
    b = {l: torch.randn(K, nstack.d_model) * 0.05 for l in r_layers}
    tr = lt.LatentDecisionTransformer(
        r_layers, nstack.d_model, qstack.d_model, K, W, b,
        d_lat=16, n_heads=2, n_enc=1, n_dec=1, d_ff=32, d_recv_proj=0, conf_dim=3,
        dropout=0.0, null_bias_init=1.0, geom_only=True,
    ).eval()

    rec = {
        "n_ids": [3, 5, 7, 9, 11, 13, 15, 17],
        "n_tgts": [13, 15, 17, 19],
        "t0": 4,
        "span_len": 4,
        "q_ids": [4, 8, 12, 16, 20],
        "q_idx": [1, 2, 3, 4],
    }
    # 1. Verify extract_qwen_span_features matches live_gen.donor_live_features
    Hr, Cr, Vr = pmp.extract_qwen_span_features(qstack, [rec], d_layers, pad_q=0, batch_size=1)
    assert Vr.all()
    for s_i, qp in enumerate(rec["q_idx"]):
        h_ref, c_ref = live_gen.donor_live_features(qstack, rec["q_ids"][: qp + 1], d_layers, family="moe_cum", return_conf=True)
        assert torch.allclose(Hr[0, s_i].float(), h_ref[0].to(torch.bfloat16).float(), atol=5e-2)
        assert torch.allclose(Cr[0, s_i], c_ref[0], atol=1e-4)

    # 2. Verify forward_persistent_span matches live_gen.receiver_step_latent_logits at final span position
    H_n = Hr.float()
    H_r = Hr.float()
    C_n = Cr.float()
    logits_span, mg = pmp.forward_persistent_span(nstack, tr, [rec], H_n, H_r, C_n, pad_n=0, use_checkpoint=False)
    assert logits_span.shape == (4, 64) and 0.0 < mg < 1.0
    h_map = {rec["t0"] + s: H_n[0, s : s + 1] for s in range(4)}
    hr_map = {rec["t0"] + s: H_r[0, s : s + 1] for s in range(4)}
    c_map = {rec["t0"] + s: C_n[0, s : s + 1] for s in range(4)}
    logits_ref, _ = live_gen.receiver_step_latent_logits(
        nstack, rec["n_ids"], translator=tr, donor_H_by_pos=h_map, donor_H_raw_by_pos=hr_map, conf_by_pos=c_map,
    )
    assert torch.allclose(logits_span[-1], logits_ref.float(), atol=1e-5)

    # 3. Verify gradients flow cleanly through checkpointed frozen Nemotron into tr
    tr.train()
    tr.zero_grad(set_to_none=True)
    logits_ck, _ = pmp.forward_persistent_span(nstack, tr, [rec], H_n, H_r, C_n, pad_n=0, use_checkpoint=True)
    loss = F.cross_entropy(logits_ck, torch.tensor(rec["n_tgts"], dtype=torch.long))
    loss.backward()
    grads = [p.grad.abs().sum().item() for p in tr.parameters() if p.grad is not None]
    assert grads and max(grads) > 0.0


def test_math_split_disjoint_and_grpo_score_gradient():
    tr = prl.build_verifiable_math_split(40, seed=101)
    sigs = {p["sig"] for p in tr}
    va = prl.build_verifiable_math_split(20, seed=202, exclude_sigs=sigs)
    assert len(sigs) == 40 and not (sigs & {p["sig"] for p in va})
    assert not (sigs & prl.FEW_SHOT_SIGS) and not ({p["sig"] for p in va} & prl.FEW_SHOT_SIGS)
    assert prl.int_to_zh(17) == "十七" and prl.int_to_zh(40) == "四十" and prl.int_to_zh(89) == "八十九"
    assert prl.extract_final_int(" 178\n问：next") == 178
    assert prl.extract_final_int("-42") == -42
    assert prl.extract_final_int("not a number 20") is None

    # Schulman KL is strictly non-negative and 0 on identical log-probs
    lp = torch.tensor([-1.2, -0.4, -3.5])
    assert torch.allclose(prl.schulman_kl(lp, lp), torch.zeros_like(lp), atol=1e-7)
    assert (prl.schulman_kl(lp, lp + torch.tensor([0.3, -0.5, 0.2])) >= -1e-7).all()

    # Verify score_rollout_logprobs matches live_gen & produces non-zero GRPO gradients
    nstack, qstack = _tiny_pair(51)
    r_layers = [1, 4]
    d_layers = sorted(qstack.moe)
    K = len(d_layers)
    torch.manual_seed(52)
    W = {l: torch.randn(K, qstack.d_model, nstack.d_model) * 0.05 for l in r_layers}
    b = {l: torch.randn(K, nstack.d_model) * 0.05 for l in r_layers}
    mod = lt.LatentDecisionTransformer(
        r_layers, nstack.d_model, qstack.d_model, K, W, b,
        d_lat=16, n_heads=2, n_enc=1, n_dec=1, d_ff=32, d_recv_proj=0, conf_dim=3,
        dropout=0.0, null_bias_init=1.0, geom_only=True,
    ).eval()

    rollout = {
        "r_ids": [2, 4, 6, 8, 10, 12, 14],
        "prompt_len": 4,
        "gen_ids": [10, 12, 14],
        "hist_H": {p: torch.randn(1, K, qstack.d_model) for p in (3, 4, 5)},
        "hist_Hr": {p: torch.randn(1, K, qstack.d_model) for p in (3, 4, 5)},
        "hist_C": {p: torch.randn(1, 3) for p in (3, 4, 5)},
    }
    lp_eval = prl.score_rollout_logprobs(nstack, mod, rollout, temperature=0.8, use_checkpoint=False)
    # Check final generated token's log-prob against live_gen.receiver_step_latent_logits at exact temperature=0.8
    logits_last, _ = live_gen.receiver_step_latent_logits(
        nstack, rollout["r_ids"][:-1], translator=mod,
        donor_H_by_pos=rollout["hist_H"], donor_H_raw_by_pos=rollout["hist_Hr"], conf_by_pos=rollout["hist_C"],
    )
    lp_last_ref = F.log_softmax(logits_last.float() / 0.8, dim=-1)[rollout["gen_ids"][-1]]
    assert torch.allclose(lp_eval[-1], lp_last_ref, atol=1e-5)

    mod.train()
    mod.zero_grad(set_to_none=True)
    lp_tr = prl.score_rollout_logprobs(nstack, mod, rollout, temperature=0.8, use_checkpoint=True)
    loss = -(0.5 * lp_tr.mean()) + 0.04 * prl.schulman_kl(lp_tr, lp_eval.detach()).mean()
    loss.backward()
    grads = [p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None]
    assert grads and max(grads) > 0.0


class _DummyCharTok:
    """Minimal deterministic tokenizer mapping ASCII chars into [1..60] for unit tests."""
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + (ord(c) % 60) for c in text]


def test_batched_rollout_matches_single_rollout():
    nstack, qstack = _tiny_pair(61)
    r_layers = [1, 4]
    d_layers = sorted(qstack.moe)
    K = len(d_layers)
    torch.manual_seed(62)
    W = {l: torch.randn(K, qstack.d_model, nstack.d_model) * 0.05 for l in r_layers}
    b = {l: torch.randn(K, nstack.d_model) * 0.05 for l in r_layers}
    mod = lt.LatentDecisionTransformer(
        r_layers, nstack.d_model, qstack.d_model, K, W, b,
        d_lat=16, n_heads=2, n_enc=1, n_dec=1, d_ff=32, d_recv_proj=0, conf_dim=3,
        dropout=0.0, null_bias_init=1.0, geom_only=True,
    ).eval()

    tok = _DummyCharTok()
    spell = [bytes([65 + (i % 26)]) for i in range(64)]
    stats = {
        "h_mu": torch.zeros(1, K, qstack.d_model),
        "h_rms": torch.ones(1, K, 1),
        "conf_mu": torch.zeros(1, 3),
        "conf_sd": torch.ones(1, 3),
        "H_const_n1": torch.zeros(1, K, qstack.d_model, dtype=torch.bfloat16),
        "H_const_r1": torch.zeros(1, K, qstack.d_model, dtype=torch.bfloat16),
        "C_const_1": torch.zeros(1, 3),
    }
    # Intentionally varying prompt lengths to exercise right-padding!
    prompts = ["hi", "hello world!", "abc1234"]
    singles = [
        prl.rollout_persistent_one(
            nstack, qstack, mod, p, tok, tok, spell, set(), d_layers, stats,
            donor_mode="real", max_new_tokens=4, temperature=0.0,
        )
        for p in prompts
    ]
    batched = prl.rollout_persistent_batch(
        nstack, qstack, mod, prompts, tok, tok, spell, set(), 0, 0, d_layers, stats,
        donor_mode="real", max_new_tokens=4, temperature=0.0,
    )
    assert len(batched) == len(singles)
    for s, bt in zip(singles, batched):
        assert bt["gen_ids"] == s["gen_ids"]
        assert bt["text"] == s["text"]
        assert abs(bt["mean_gate"] - s["mean_gate"]) < 1e-4

    # Also verify batched solo Qwen eval matches batch_size=1
    probs = [{"prompt": p, "answer": 0} for p in prompts]
    e1 = prl.eval_solo_qwen(qstack, probs, tok, spell, set(), pad_q=0, max_new=4, batch_size=1)
    e3 = prl.eval_solo_qwen(qstack, probs, tok, spell, set(), pad_q=0, max_new=4, batch_size=3)
    assert e1 == e3


def test_dual_translator_wrapper_same_path_eval():
    """Verify DualTranslatorWrapper runs cleanly inside lt.eval_translators and matches tr_a/tr_b at alpha=0/1."""
    from scripts.pilot_dual_translator import DualTranslatorWrapper

    nstack, qstack = _tiny_pair(71)
    r_layers = [1, 4]
    K = 3
    torch.manual_seed(72)
    W = {l: torch.randn(K, qstack.d_model, nstack.d_model) * 0.1 for l in r_layers}
    b = {l: torch.randn(K, nstack.d_model) * 0.05 for l in r_layers}
    tr_a = lt.LatentDecisionTransformer(
        r_layers, nstack.d_model, qstack.d_model, K, W, b,
        d_lat=16, n_heads=2, n_enc=1, n_dec=1, d_ff=32, d_recv_proj=0, conf_dim=3, dropout=0.0, geom_only=True,
    ).eval()
    torch.manual_seed(73)
    tr_b = lt.LatentDecisionTransformer(
        r_layers, nstack.d_model, qstack.d_model, K, W, b,
        d_lat=16, n_heads=2, n_enc=1, n_dec=1, d_ff=32, d_recv_proj=0, conf_dim=3, dropout=0.0, geom_only=True,
    ).eval()

    rows = [[2, 4, 6, 8, 10, 12], [3, 5, 7, 9, 11, 13]]
    pos = [[2, 4], [1, 3]]
    tgts = [[8, 12], [7, 11]]
    H = torch.randn(4, K, qstack.d_model)
    C = torch.randn(4, 3)
    trs = {
        "a": tr_a,
        "b": tr_b,
        "d0": DualTranslatorWrapper(tr_a, tr_b, alpha=0.0, mode="convex").eval(),
        "d1": DualTranslatorWrapper(tr_a, tr_b, alpha=1.0, mode="convex").eval(),
        "d50": DualTranslatorWrapper(tr_a, tr_b, alpha=0.5, mode="convex").eval(),
        "dadd": DualTranslatorWrapper(tr_a, tr_b, alpha=0.5, mode="add").eval(),
    }
    res = lt.eval_translators(
        nstack, trs, rows, pos, tgts, r_layers,
        {k: H for k in trs}, {k: C for k in trs}, pad=0,
        donor_raw_tensors={k: H for k in trs}, batch_windows=2, cond_batch=6,
    )
    assert torch.allclose(res["nats"]["d0"], res["nats"]["a"], atol=1e-6)
    assert torch.allclose(res["nats"]["d1"], res["nats"]["b"], atol=1e-6)
    assert res["nats"]["d50"].shape == (4,) and res["nats"]["dadd"].shape == (4,)
    assert torch.isfinite(res["nats"]["d50"]).all() and torch.isfinite(res["nats"]["dadd"]).all()
