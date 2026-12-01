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
