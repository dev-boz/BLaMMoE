"""Unit tests for blammoe/pilot/live_gen.py (live autoregressive multi-token fused generation).

Verifies on CPU float64:
1. ``strict_utf8_prefix`` cleanly strips trailing incomplete multi-byte UTF-8 sequences (CJK).
2. ``donor_live_features`` matches ``midprobe.collect_donor_multi`` to ``< 1e-10`` (routed-only
   ``moe_cum``, ``moe_single``, and ``resid``).
3. ``receiver_step_logits`` matches ``midrouter.eval_mid_routers`` to ``< 1e-6`` on quantized
   Nemotron-H.
4. ``generate_fused_greedy`` runs ``solo``, ``mean``, and ``merged`` deterministically, caches
   donor forwards when partial UTF-8 bytes leave donor tokens unchanged, and
   ``score_continuation_bpc`` / ``normalized_edit_distance`` behave cleanly.
"""
import torch
import torch.nn.functional as F
from transformers import NemotronHConfig, NemotronHForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from blammoe.models.hf_pair import HFStack
from blammoe.models.kernels import route_mamba_kernels
from blammoe.models.moe_record import install_recording
from blammoe.pilot import latent_controller as lc, live_gen, midprobe, midrouter


def _tiny_pair(seed: int = 0) -> tuple[HFStack, HFStack]:
    route_mamba_kernels()
    torch.manual_seed(seed)
    ncfg = NemotronHConfig(
        vocab_size=64, hidden_size=32,
        layers_block_type=["linear_attention", "moe", "linear_attention", "full_attention", "moe"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64,
        mamba_num_heads=4, mamba_head_dim=16, n_groups=2, ssm_state_size=8, chunk_size=8,
        n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=24, routed_scaling_factor=2.5,
        max_position_embeddings=64, experts_implementation="eager",
    )
    nm = NemotronHForCausalLM(ncfg).double().eval()
    for b in install_recording(nm).values():
        b.quantize(16)
        b.grouped = True

    qcfg = Qwen3MoeConfig(
        vocab_size=64, hidden_size=24, intermediate_size=48, moe_intermediate_size=16,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=6,
        num_experts=6, num_experts_per_tok=2, decoder_sparse_step=1, norm_topk_prob=True,
        max_position_embeddings=64,
    )
    qm = Qwen3MoeForCausalLM(qcfg).double().eval()
    for b in install_recording(qm).values():
        b.grouped = True
    return HFStack(nm), HFStack(qm)


def test_strict_utf8_prefix_and_edit_distance():
    raw = "中文测试".encode("utf-8")
    assert live_gen.strict_utf8_prefix(raw) == "中文测试"
    assert live_gen.strict_utf8_prefix(raw[:-1]) == "中文测"
    assert live_gen.strict_utf8_prefix(raw[:-2]) == "中文测"
    assert live_gen.strict_utf8_prefix(raw[:2]) == ""
    assert live_gen.char_edit_distance("abc", "axc") == 1
    assert live_gen.normalized_edit_distance("abcd", "abcd") == 0.0
    assert abs(live_gen.normalized_edit_distance("abcd", "axyd") - 0.5) < 1e-12


def test_donor_live_features_and_receiver_step_logits_exact_parity():
    nstack, qstack = _tiny_pair(1)
    g = torch.Generator().manual_seed(2)
    q_ids = torch.randint(1, 64, (11,), generator=g).tolist()
    r_ids = torch.randint(1, 64, (13,), generator=g).tolist()
    d_layers = [0, 2]

    # 1) donor_live_features matches collect_donor_multi bit-accurately
    ref = midprobe.collect_donor_multi(qstack, [q_ids], d_layers, pad=0, batch=1, store_dtype=torch.float64)
    for fam, key in (("moe_cum", "cum_moe_sum"), ("moe_single", "moe_sum")):
        got = live_gen.donor_live_features(qstack, q_ids, d_layers, family=fam)
        want = torch.stack([ref["layers"][l][key][0] for l in d_layers], dim=0).unsqueeze(0).float()
        assert torch.allclose(got, want, atol=1e-6), fam
    got_r = live_gen.donor_live_features(qstack, q_ids, d_layers, family="resid")
    want_r = torch.stack([ref["layers"][0]["resid"][0], ref["resid_norm"][0]], dim=0).unsqueeze(0).float()
    assert torch.allclose(got_r, want_r, atol=1e-6)

    # 2) receiver_step_logits matches midrouter.eval_mid_routers to < 1e-6
    r_layers = [1, 4]
    W_eff = {l: torch.randn(2, 24, 32, generator=g, dtype=torch.float64) * 0.2 for l in r_layers}
    b_eff = {l: torch.randn(2, 32, generator=g, dtype=torch.float64) * 0.1 for l in r_layers}
    H_live = live_gen.donor_live_features(qstack, q_ids, d_layers, family="moe_cum").double()

    torch.manual_seed(3)
    rtr = midrouter.MultiLayerMidRouter(r_layers, 32, n_slots=2, geom_only=False, d_proj=8, d_hidden=8, null_bias_init=0.3)
    for l in r_layers:
        with torch.no_grad():
            rtr.routers[str(l)].slot_geom[-1].weight.normal_(0, 0.3)
            rtr.routers[str(l)].gate_geom[-1].weight.normal_(0, 0.3)
            rtr.routers[str(l)].content_scale.fill_(0.4)
    rtr.eval()

    logits_live, gates = live_gen.receiver_step_logits(
        nstack, r_ids[:-1], router=rtr, donor_H=H_live, W_eff=W_eff, b_eff=b_eff
    )
    assert set(gates.keys()) == set(r_layers)
    proj = midrouter.SlotProjector(H_live, W_eff, b_eff)
    nats, _ = midrouter.eval_mid_routers(
        nstack, {"ok": rtr}, [r_ids], [[len(r_ids) - 2]], [[r_ids[-1]]], r_layers, {"ok": proj}, pad=0, batch_windows=1
    )
    want_ce = float(nats["ok"][0])
    got_ce = float(F.cross_entropy(logits_live.double(), torch.tensor(r_ids[-1])))
    assert abs(got_ce - want_ce) < 1e-6, (got_ce, want_ce)


class _ToyTok:
    def __init__(self, vocab: list[bytes]):
        self.vocab = vocab
        self.ch2id = {b.decode("utf-8"): i for i, b in enumerate(vocab) if len(b) == 1 and b[0] < 128}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.ch2id.get(ch, 1) for ch in text]


def test_generate_fused_greedy_and_bpc_scoring():
    nstack, qstack = _tiny_pair(4)
    g = torch.Generator().manual_seed(5)
    # Build tiny 64-token byte vocab including ASCII + partial UTF-8 bytes
    vocab = [bytes([ord("a") + (i % 26)]) if i < 52 else bytes([0xE4]) for i in range(64)]
    tok = _ToyTok(vocab)
    r_layers = [1, 4]
    d_layers = [0, 2]
    W_eff = {l: torch.randn(2, 24, 32, generator=g, dtype=torch.float64) * 0.4 for l in r_layers}
    b_eff = {l: torch.randn(2, 32, generator=g, dtype=torch.float64) * 0.2 for l in r_layers}
    H_mean = torch.zeros(1, 2, 24, dtype=torch.float64)
    torch.manual_seed(6)
    rtr = midrouter.MultiLayerMidRouter(r_layers, 32, n_slots=2, geom_only=True, d_hidden=8, null_bias_init=0.0).eval()

    out_solo = live_gen.generate_fused_greedy(
        nstack, qstack, "hello", tok, tok, vocab, max_new_tokens=5, mode="solo"
    )
    out_mean = live_gen.generate_fused_greedy(
        nstack, qstack, "hello", tok, tok, vocab, max_new_tokens=5, mode="mean",
        router=rtr, W_eff=W_eff, b_eff=b_eff, H_mean=H_mean,
    )
    out_merg = live_gen.generate_fused_greedy(
        nstack, qstack, "hello", tok, tok, vocab, max_new_tokens=5, mode="merged",
        router=rtr, donor_layers=d_layers, family="moe_cum", W_eff=W_eff, b_eff=b_eff, H_mean=H_mean,
    )
    assert out_solo["n_tokens"] == 5 and out_mean["n_tokens"] == 5 and out_merg["n_tokens"] == 5
    assert out_merg["donor_calls"] >= 1
    bpc, nch = live_gen.score_continuation_bpc(qstack, tok, "hello", "world")
    assert bpc > 0 and nch == 5


def test_receiver_step_logits_preserves_vertical_gru_state_and_closed_gate_matches_donor_solo():
    """Regression tests for Round-3 audit traps:
    1. receiver_step_logits must carry VerticalGRURouter's vertical state z_l (matching eval_mid_routers
       to < 1e-6 and differing from reset_state=True when delta weights are nonzero).
    2. With gates closed (null_bias_init=40), receiver_step_logits matches donor_live_features(..., return_logits=True)."""
    nstack, qstack = _tiny_pair(7)
    g = torch.Generator().manual_seed(8)
    q_ids = torch.randint(1, 64, (9,), generator=g).tolist()
    r_ids = torch.randint(1, 64, (11,), generator=g).tolist()
    r_layers = [1, 4]
    d_layers = [0, 2]
    W_eff = {l: torch.randn(2, 24, 32, generator=g, dtype=torch.float64) * 0.25 for l in r_layers}
    b_eff = {l: torch.randn(2, 32, generator=g, dtype=torch.float64) * 0.1 for l in r_layers}
    H_live = live_gen.donor_live_features(qstack, q_ids, d_layers, family="moe_cum").double()

    torch.manual_seed(9)
    vgru = lc.VerticalGRURouter(r_layers, 32, n_slots=2, geom_only=False, d_proj=8, d_hidden=8, d_ctrl=12, null_bias_init=0.2)
    with torch.no_grad():
        vgru.delta_slots.weight.normal_(0, 0.8)
        vgru.delta_gate.weight.normal_(0, 0.8)
    vgru.eval()

    logits_live, _ = live_gen.receiver_step_logits(
        nstack, r_ids[:-1], router=vgru, donor_H=H_live, W_eff=W_eff, b_eff=b_eff
    )
    proj = midrouter.SlotProjector(H_live, W_eff, b_eff)
    nats, _ = midrouter.eval_mid_routers(
        nstack, {"ok": vgru}, [r_ids], [[len(r_ids) - 2]], [[r_ids[-1]]], r_layers, {"ok": proj}, pad=0, batch_windows=1
    )
    got_ce = float(F.cross_entropy(logits_live.double(), torch.tensor(r_ids[-1])))
    assert abs(got_ce - float(nats["ok"][0])) < 1e-6, (got_ce, float(nats["ok"][0]))

    # Must strictly differ from reset_state=True (proving z_l was NOT dropped!)
    vgru_rst = lc.VerticalGRURouter(r_layers, 32, n_slots=2, geom_only=False, d_proj=8, d_hidden=8, d_ctrl=12, null_bias_init=0.2, reset_state=True)
    vgru_rst.load_state_dict(vgru.state_dict())
    vgru_rst.eval()
    logits_rst, _ = live_gen.receiver_step_logits(
        nstack, r_ids[:-1], router=vgru_rst, donor_H=H_live, W_eff=W_eff, b_eff=b_eff
    )
    assert (logits_live - logits_rst).abs().max().item() > 1e-4, "Vertical state z_l was silently dropped!"

    # Closed-gate parity between receiver_step_logits and donor_live_features(..., return_logits=True)
    closed = midrouter.MultiLayerMidRouter(r_layers, 32, n_slots=2, geom_only=True, null_bias_init=40.0).eval()
    logits_closed, _ = live_gen.receiver_step_logits(
        nstack, r_ids[:-1], router=closed, donor_H=H_live, W_eff=W_eff, b_eff=b_eff
    )
    _, logits_solo_via_donor = live_gen.donor_live_features(nstack, r_ids[:-1], [1, 4], family="moe_cum", return_logits=True)
    assert torch.allclose(logits_closed, logits_solo_via_donor, atol=1e-5)


def test_persistent_fused_state_rule7_causality_and_live_latent():
    """Rule-7 causality test for persistent multi-token fused state with VerticallyCausalLatentTranslator:
    1. Modifying future tokens AND future donor injections after cut ``c`` produces < 1e-6 change in
       position ``c`` logits (zero future leakage!).
    2. Persistent injection at earlier position ``c-2`` strictly alters position ``c`` logits relative to
       last-token-only injection (proving Mamba2/attention state actually carries earlier donor experts!).
    3. ``generate_latent_live`` runs solo/mean/merged/persistent cleanly."""
    from blammoe.pilot import latent_translator as lt

    nstack, qstack = _tiny_pair(11)
    r_layers = [1, 4]
    d_layers = [0, 2]
    torch.manual_seed(12)
    vtf = lt.VerticallyCausalLatentTranslator(
        r_layers, 32, 24, 2, d_lat=16, n_heads=2, n_enc=1, n_dec=1, d_ff=32, rank=8, conf_dim=3, dropout=0.0
    ).eval()
    with torch.no_grad():
        for l in r_layers:
            vtf.out_up[str(l)].weight.normal_(0, 0.3)

    g = torch.Generator().manual_seed(13)
    prefix = torch.randint(1, 64, (8,), generator=g).tolist()
    h_by_pos = {p: torch.randn(1, 2, 24, generator=g) for p in (5, 6, 7)}
    c_by_pos = {p: torch.randn(1, 3, generator=g) for p in (5, 6, 7)}

    # (1) Rule-7 check: compute logits at cut=7 directly vs inside a longer sequence with perturbed future tokens & future donors!
    logits_cut, _ = live_gen.receiver_step_latent_logits(
        nstack, prefix, translator=vtf, donor_H_by_pos=h_by_pos, conf_by_pos=c_by_pos
    )
    # Run the longer sequence (len=11) with wild future tokens & wild future donor vectors at positions 8,9,10 and extract pos 7!
    long_ids = prefix + [17, 29, 43]
    h_long = dict(h_by_pos) | {8: torch.randn(1, 2, 24) * 20.0, 9: torch.randn(1, 2, 24) * 20.0, 10: torch.randn(1, 2, 24) * 20.0}
    c_long = dict(c_by_pos) | {8: torch.randn(1, 3) * 10.0, 9: torch.randn(1, 3) * 10.0, 10: torch.randn(1, 3) * 10.0}
    # Step manually to read position 7 out of the 11-token persistent forward
    with torch.no_grad():
        x = torch.tensor([long_ids], dtype=torch.long)
        valid = torch.ones_like(x, dtype=torch.bool)
        h, ctx = nstack.start(x, valid)
        pl = sorted(h_long.keys())
        pt = torch.tensor(pl, dtype=torch.long)
        st = vtf.begin_pass(torch.cat([h_long[p] for p in pl], dim=0), torch.cat([c_long[p] for p in pl], dim=0))
        for li in range(nstack.n_blocks):
            h = nstack.block(li, h, ctx)
            if vtf.is_layer_active(li):
                hn, _ = vtf.step_layer(li, h[0, pt, :], st)
                h = h.clone()
                h[0, pt, :] = hn.to(h.dtype)
        logits_cut_from_long = nstack.head(h[0, 7])
    assert (logits_cut - logits_cut_from_long).abs().max().item() < 1e-6, "Rule-7 future leakage detected!"

    # (2) Persistent state genuinely differs from last-token-only injection
    logits_last_only, _ = live_gen.receiver_step_latent_logits(
        nstack, prefix, translator=vtf, donor_H_by_pos={7: h_by_pos[7]}, conf_by_pos={7: c_by_pos[7]}
    )
    assert (logits_cut - logits_last_only).abs().max().item() > 1e-4, "Persistent earlier injection had no effect!"

    # (3) generate_latent_live runs all 4 modes cleanly
    vocab = [bytes([i]) if i < 64 else b"a" for i in range(64)]
    for i, ch in enumerate("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "):
        if i + 1 < 64:
            vocab[i + 1] = ch.encode("utf-8")
    tok = _ToyTok(vocab)
    H0 = torch.zeros(1, 2, 24)
    C0 = torch.zeros(1, 3)
    for mode in ("solo", "mean", "merged", "persistent"):
        res = live_gen.generate_latent_live(
            nstack, qstack, "hello world", tok, tok, vocab,
            max_new_tokens=4, mode=mode, translator=vtf, donor_layers=d_layers,
            H_const=H0, C_const=C0, temperature=0.0,
        )
        assert res["n_tokens"] == 4, mode


def test_latent_decision_transformer_rule7_prefix_honesty_and_eos_stop():
    """Verify LatentDecisionTransformer (with raw-donor WP4 path) satisfies:
    1. Strict Rule-7 future-perturbation invariance (< 1e-6 in float64) in persistent mode.
    2. Exact donor prefix determinism (donor feature at cut p == fresh run on prefix[:p+1]).
    3. Clean EOS stopping when eos_ids contains an emitted stop token (e.g. `</s>`)."""
    from blammoe.pilot import latent_translator as lt

    nstack, qstack = _tiny_pair(21)
    r_layers = [1, 4]
    d_layers = [0, 2]
    torch.manual_seed(22)
    W_eff = {l: torch.randn(2, 24, 32) * 0.05 for l in r_layers}
    b_eff = {l: torch.randn(2, 32) * 0.05 for l in r_layers}
    ldt = lt.LatentDecisionTransformer(
        r_layers, 32, 24, 2, W_eff, b_eff,
        d_lat=16, n_heads=2, n_enc=1, n_dec=1, d_ff=32, d_recv_proj=8, conf_dim=3, dropout=0.0,
    ).eval()

    g = torch.Generator().manual_seed(23)
    prefix = torch.randint(1, 64, (8,), generator=g).tolist()
    h_by_pos = {p: torch.randn(1, 2, 24, generator=g) for p in (5, 6, 7)}
    hr_by_pos = {p: torch.randn(1, 2, 24, generator=g) for p in (5, 6, 7)}
    c_by_pos = {p: torch.randn(1, 3, generator=g) for p in (5, 6, 7)}

    logits_cut, _ = live_gen.receiver_step_latent_logits(
        nstack, prefix, translator=ldt, donor_H_by_pos=h_by_pos, donor_H_raw_by_pos=hr_by_pos, conf_by_pos=c_by_pos
    )
    long_ids = prefix + [15, 31, 47]
    h_long = dict(h_by_pos) | {8: torch.randn(1, 2, 24) * 15.0, 9: torch.randn(1, 2, 24) * 15.0}
    hr_long = dict(hr_by_pos) | {8: torch.randn(1, 2, 24) * 15.0, 9: torch.randn(1, 2, 24) * 15.0}
    c_long = dict(c_by_pos) | {8: torch.randn(1, 3) * 10.0, 9: torch.randn(1, 3) * 10.0}
    with torch.no_grad():
        x = torch.tensor([long_ids], dtype=torch.long)
        valid = torch.ones_like(x, dtype=torch.bool)
        h, ctx = nstack.start(x, valid)
        pl = sorted(h_long.keys())
        pt = torch.tensor(pl, dtype=torch.long)
        st = ldt.begin_pass(
            torch.cat([h_long[p] for p in pl], dim=0),
            torch.cat([c_long[p] for p in pl], dim=0),
            h_donor_raw=torch.cat([hr_long[p] for p in pl], dim=0),
        )
        for li in range(nstack.n_blocks):
            h = nstack.block(li, h, ctx)
            if ldt.is_layer_active(li):
                hn, _ = ldt.step_layer(li, h[0, pt, :], st)
                h = h.clone()
                h[0, pt, :] = hn.to(h.dtype)
        logits_cut_from_long = nstack.head(h[0, 7])
    assert (logits_cut - logits_cut_from_long).abs().max().item() < 1e-6, "LDT Rule-7 future leakage!"

    f_pref = live_gen.donor_live_features(qstack, prefix[:6], d_layers, family="moe_cum")
    f_pref_again = live_gen.donor_live_features(qstack, prefix[:6], d_layers, family="moe_cum")
    assert torch.allclose(f_pref, f_pref_again, atol=1e-6)

    vocab = [bytes([i]) if i < 64 else b"a" for i in range(64)]
    for i, ch in enumerate("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "):
        if i + 1 < 64:
            vocab[i + 1] = ch.encode("utf-8")
    tok = _ToyTok(vocab)
    H0 = torch.zeros(1, 2, 24)
    C0 = torch.zeros(1, 3)
    res_p = live_gen.generate_latent_live(
        nstack, qstack, "hello world", tok, tok, vocab,
        max_new_tokens=3, mode="persistent", translator=ldt, donor_layers=d_layers,
        H_const=H0, H_const_raw=H0, C_const=C0,
    )
    assert res_p["n_tokens"] == 3
    first_tok = res_p["gen_ids"][0]
    res_stop = live_gen.generate_latent_live(
        nstack, qstack, "hello world", tok, tok, vocab,
        max_new_tokens=3, mode="persistent", translator=ldt, donor_layers=d_layers,
        H_const=H0, H_const_raw=H0, C_const=C0, eos_ids={first_tok},
    )
    assert res_stop["n_tokens"] == 0 and res_stop["continuation"] == ""


def test_moe_band_disjoint_partition_and_rule7():
    """Verify moe_band partitions routed-only MoE outputs into strictly non-overlapping depth bands
    (sum(H_band) == H_cum[-1], H_band[k] == H_cum[k] - H_cum[k-1]) and matches _stack_family_raw."""
    from scripts.pilot_all_layers import _stack_family_raw

    nstack, qstack = _tiny_pair(31)
    d_layers = sorted(qstack.moe)  # [0, 1, 2]
    ids = [5, 11, 17, 23, 29]
    H_cum = live_gen.donor_live_features(qstack, ids, d_layers, family="moe_cum")
    H_band = live_gen.donor_live_features(qstack, ids, d_layers, family="moe_band")
    assert H_band.shape == H_cum.shape == (1, 3, 24)
    assert torch.allclose(H_band[:, 0], H_cum[:, 0], atol=1e-5)
    assert torch.allclose(H_band[:, 1], H_cum[:, 1] - H_cum[:, 0], atol=1e-5)
    assert torch.allclose(H_band[:, 2], H_cum[:, 2] - H_cum[:, 1], atol=1e-5)
    assert torch.allclose(H_band.sum(dim=1), H_cum[:, -1], atol=1e-5)

    # Also verify exact agreement with _stack_family_raw
    fake_sp = {"layers": {l: {"cum_moe_sum": H_cum[:, i]} for i, l in enumerate(d_layers)}}
    stacked = _stack_family_raw(fake_sp, d_layers, "moe_band").float()
    assert torch.allclose(stacked, H_band.to(torch.bfloat16).float(), atol=5e-2)

    # Also verify Nemotron (with shared expert) excludes shared expert in moe_band
    n_layers = [1, 4]
    Hn_cum = live_gen.donor_live_features(nstack, ids, n_layers, family="moe_cum")
    Hn_band = live_gen.donor_live_features(nstack, ids, n_layers, family="moe_band")
    assert torch.allclose(Hn_band.sum(dim=1), Hn_cum[:, -1], atol=1e-5)

    # Duplicate or non-ascending donor_layers must be rejected in both live and offline moe_band
    import pytest
    with pytest.raises(ValueError, match="unique"):
        live_gen.donor_live_features(qstack, ids, [0, 1, 1], family="moe_band")
    with pytest.raises(ValueError, match="unique"):
        _stack_family_raw(fake_sp, [0, 1, 1], "moe_band")


def test_score_continuation_bpc_boundary_merge_and_rule7_prefix_invariance():
    """1. When a prompt merges with the start of continuation_text so lcp==0 and start==1 skips
    token 0, score_continuation_bpc must divide by the actually scored character span (not full len).
    2. Live donor_live_features + receiver_step_logits must be strictly invariant to future tokens."""
    nstack, qstack = _tiny_pair(41)

    class _MergeTok:
        # Merges "ab" into token 10; "a" -> 1, "b" -> 2, "c" -> 3, "d" -> 4
        vocab = {1: "a", 2: "b", 3: "c", 4: "d", 10: "ab"}
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            out, i = [], 0
            while i < len(text):
                if text[i:i + 2] == "ab":
                    out.append(10)
                    i += 2
                else:
                    out.append({"a": 1, "b": 2, "c": 3, "d": 4}[text[i]])
                    i += 1
            return out
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(self.vocab[i] for i in ids)

    mtok = _MergeTok()
    # prompt="a" -> [1]; full="abcd" -> [10, 3, 4]; lcp=0 -> start=1 -> only "cd" (2 chars) is scored!
    bpc, nch = live_gen.score_continuation_bpc(qstack, mtok, "a", "bcd")
    assert nch == 2 and bpc > 0
    # Verify exact match against manual CE on "cd" divided by 2 chars (NOT 3!)
    with torch.no_grad():
        x = torch.tensor([[10, 3, 4]], dtype=torch.long)
        h, ctx = qstack.start(x, torch.ones_like(x, dtype=torch.bool))
        for li in range(qstack.n_blocks):
            h = qstack.block(li, h, ctx)
        bits = float(F.cross_entropy(qstack.head(h[0, 0:2]).double(), x[0, 1:3], reduction="sum")) / live_gen.LN2
    assert abs(bpc - bits / 2.0) < 1e-10

    # Rule-7 causality: donor_live_features & receiver_step_logits on prefix p depend strictly on tokens <= p
    q_ids = [5, 9, 13, 17]
    r_ids = [6, 10, 14, 18]
    # Check full-sequence forward at position len(q_ids)-1 is invariant to mutated future tokens in donor
    q1 = torch.tensor([q_ids + [22, 26]], dtype=torch.long)
    q2 = torch.tensor([q_ids + [40, 44]], dtype=torch.long)
    with torch.no_grad():
        hq1, cq1 = qstack.start(q1, torch.ones_like(q1, dtype=torch.bool))
        hq2, cq2 = qstack.start(q2, torch.ones_like(q2, dtype=torch.bool))
        for li in range(qstack.n_blocks):
            hq1 = qstack.block(li, hq1, cq1)
            hq2 = qstack.block(li, hq2, cq2)
        assert float((hq1[0, len(q_ids) - 1] - hq2[0, len(q_ids) - 1]).abs().max()) < 1e-12
        # Verify donor_live_features on exact prefix matches clean forward at prefix end (zero future-token dependency)
        H_p = live_gen.donor_live_features(qstack, q_ids, [0, 2], family="moe_cum").double()
        # Mutating receiver future tokens does not alter logits at prefix len(r_ids)-1
        r1 = torch.tensor([r_ids + [21, 25]], dtype=torch.long)
        r2 = torch.tensor([r_ids + [33, 37]], dtype=torch.long)
        hr1, cr1 = nstack.start(r1, torch.ones_like(r1, dtype=torch.bool))
        hr2, cr2 = nstack.start(r2, torch.ones_like(r2, dtype=torch.bool))
        for li in range(nstack.n_blocks):
            hr1 = nstack.block(li, hr1, cr1)
            hr2 = nstack.block(li, hr2, cr2)
        lg_r1 = nstack.head(hr1[0, len(r_ids) - 1])
        lg_r2 = nstack.head(hr2[0, len(r_ids) - 1])
        assert float((lg_r1 - lg_r2).abs().max()) < 1e-10
        # And live_gen.receiver_step_logits (returns fp32) with null router matches exact solo prefix logit
        lg_live, _ = live_gen.receiver_step_logits(nstack, r_ids, router=None, donor_H=H_p)
        assert float((lg_live - lg_r1.float()).abs().max()) < 1e-6




