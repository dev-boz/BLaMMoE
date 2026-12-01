"""CPU unit tests for Capacity-Matched Byte-PoE Synergy (`poe_synergy.py`)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from blammoe.pilot import poe_synergy as ps, twoway_poe as tp


def test_byte_bucket_projector_exact_and_differentiable():
    """ByteBucketProjector matches VocabByteIndex.first_byte_probs to < 1e-12 in float64
    and passes finite-difference gradient checks with zero underflow on extreme logits."""
    spell = [b"", b"a", b"ab", b"apple", b"b", b"ball", b"\xe4\xb8\xad", b"\xe4\xb8\x80", b" "]
    vidx = tp.VocabByteIndex(spell)
    proj = ps.ByteBucketProjector(spell)

    torch.manual_seed(0)
    # Include wide logit spread (-40 .. +10) to test underflow stability!
    logits = torch.randn(5, len(spell), dtype=torch.float64) * 15.0
    logits.requires_grad_(True)
    log_pb = proj.logits_to_byte_logprobs(logits)
    pb = log_pb.exp()

    # Exact match vs VocabByteIndex on every row
    valid_mask = torch.tensor([bool(b) for b in spell])
    p_tok = torch.zeros_like(logits)
    p_tok[:, valid_mask] = F.softmax(logits[:, valid_mask], dim=-1)
    for i in range(5):
        ref = vidx.first_byte_probs(p_tok[i].detach())
        assert torch.allclose(pb[i].detach(), ref, atol=1e-12), (pb[i] - ref).abs().max()

    # Exact gradient check against manual log-prob of target byte ord('a')!
    tgt = torch.tensor([ord("a"), ord("b"), 0xE4, ord(" "), ord("a")], dtype=torch.long)
    loss = F.nll_loss(log_pb, tgt)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[:, 0].abs().max() == 0.0  # empty token gets zero grad
    # Finite-difference check on one active token
    eps = 1e-6
    with torch.no_grad():
        l_p = logits.detach().clone(); l_p[0, 1] += eps
        l_m = logits.detach().clone(); l_m[0, 1] -= eps
        fd = (F.nll_loss(proj.logits_to_byte_logprobs(l_p), tgt) - F.nll_loss(proj.logits_to_byte_logprobs(l_m), tgt)) / (2 * eps)
    assert abs(float(logits.grad[0, 1]) - float(fd)) < 1e-6


def test_byte_poe_gate_head_zero_init_and_dynamic_weighting():
    """BytePoEGateHead starts at exact 50/50 PoE and learns to shift weight onto whichever model
    has lower entropy per position."""
    torch.manual_seed(1)
    N = 400
    tgt = torch.randint(0, 16, (N,))
    # First half: N is sharp & accurate, Q is flat; second half: Q is sharp & accurate, N is flat!
    ln = torch.full((N, 256), -10.0)
    lq = torch.full((N, 256), -10.0)
    for i in range(N):
        wrong = (int(tgt[i]) + 1) % 16
        ln[i, :16] = 0.0
        lq[i, :16] = 0.0
        if i < N // 2:
            ln[i, tgt[i]] = 3.0  # N sharp & right
            lq[i, wrong] = 2.5   # Q wrong, softer (higher entropy)
            lq[i, (wrong + 1) % 16] = 1.5
        else:
            lq[i, tgt[i]] = 3.0  # Q sharp & right
            ln[i, wrong] = 2.5   # N wrong, softer (higher entropy)
            ln[i, (wrong + 1) % 16] = 1.5
    ln = F.log_softmax(ln, dim=-1)
    lq = F.log_softmax(lq, dim=-1)
    feats = ps.pair_byte_features(ln, lq)
    mu, sd = feats.mean(0, keepdim=True), feats.std(0, keepdim=True).clamp_min(1e-5)
    fn = (feats - mu) / sd

    head = ps.BytePoEGateHead(in_dim=10, hidden=32, dropout=0.0).eval()
    # Step-0 check: matches exact 50/50 PoE to < 1e-2 (w_lin=sigmoid(-6)≈0.0025)
    logp0 = head(ln, lq, fn)
    ref50 = F.log_softmax(0.5 * ln + 0.5 * lq, dim=-1)
    assert (logp0 - ref50).abs().mean() < 0.02

    doms = ["a"] * (N // 2) + ["b"] * (N // 2)
    def _fwd(sp, idx, dev):
        return head(ln[idx].to(dev), lq[idx].to(dev), fn[idx].to(dev))

    ps.train_byte_head(head, _fwd, tgt, tgt, doms, doms, steps=120, batch_size=128, lr=2e-2, val_every=30, seed=0)
    with torch.no_grad():
        a, b, _ = head.params_for(fn)
        assert float(a[: N // 2].mean()) > float(b[: N // 2].mean()) + 0.5
        assert float(b[N // 2 :].mean()) > float(a[N // 2 :].mean()) + 0.5
        ce_gate = float(F.nll_loss(head(ln, lq, fn), tgt))
        ce_50 = float(F.nll_loss(ref50, tgt))
        assert ce_gate < ce_50 - 0.1


def test_late_fusion_byte_head_zero_init_matches_gate_head():
    torch.manual_seed(2)
    M, D, K = 12, 16, 4
    ln = F.log_softmax(torch.randn(M, 256), dim=-1)
    lq = F.log_softmax(torch.randn(M, 256), dim=-1)
    feats = torch.randn(M, 10)
    h_n = torch.randn(M, D)
    q_p = torch.randn(M, K, D)
    lf = ps.LateFusionByteHead(D, K, feat_dim=10, d_bottleneck=8).eval()
    out_lf = lf(ln, lq, feats, h_n, q_p)
    out_g = lf.gate_head(ln, lq, feats)
    assert torch.allclose(out_lf, out_g, atol=1e-6)



def test_combine_byte_poe_logspace_and_stage2_complementarity():
    """Verify underflow-proof log-space combine_byte_poe matches linear arithmetic and that
    Stage-2 train_poe_routers drives poe_real strictly below poe_const and solo_gate."""
    from blammoe.pilot import midrouter

    torch.manual_seed(7)
    # 1) Extreme-logit finite gradient test for combine_byte_poe
    ln = F.log_softmax(torch.randn(8, 256) * 20.0, dim=-1).requires_grad_(True)
    lq = F.log_softmax(torch.randn(8, 256) * 20.0, dim=-1)
    al = torch.full((8, 1), 0.7)
    be = torch.full((8, 1), 0.5)
    wl = torch.full((8, 1), 0.15)
    comb = ps.combine_byte_poe(ln, lq, al, be, wl)
    assert torch.isfinite(comb).all()
    assert torch.allclose(comb.exp().sum(dim=-1), torch.ones(8), atol=1e-5)
    tgt = torch.randint(0, 256, (8,))
    F.nll_loss(comb, tgt).backward()
    assert torch.isfinite(ln.grad).all()

    # 2) Real 5-layer Nemotron-H HFStack where donor carries complementary byte signal on Q's blind spots
    from transformers import NemotronHConfig, NemotronHForCausalLM
    from blammoe.models.hf_pair import HFStack
    from blammoe.models.kernels import route_mamba_kernels
    from blammoe.models.moe_record import install_recording

    route_mamba_kernels()
    D, V = 32, 32
    cfg = NemotronHConfig(
        vocab_size=V, hidden_size=D,
        layers_block_type=["linear_attention", "moe", "linear_attention", "full_attention", "moe"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64,
        mamba_num_heads=4, mamba_head_dim=16, n_groups=2, ssm_state_size=8, chunk_size=8,
        n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=24, routed_scaling_factor=2.5,
        max_position_embeddings=64, experts_implementation="eager",
    )
    m = NemotronHForCausalLM(cfg).float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    install_recording(m)
    stack = HFStack(m)
    spell = [bytes([ord("a") + i]) for i in range(V)]
    bproj = ps.ByteBucketProjector(spell)

    # Build 12 windows x 4 positions = 48 samples
    N_win, K_p = 12, 4
    rows = [[(w * 3 + t) % V for t in range(K_p + 2)] for w in range(N_win)]
    pos = [[t for t in range(K_p)] for _ in range(N_win)]
    N = N_win * K_p
    y_tok = torch.randint(0, V, (N,))
    b_tgt = torch.tensor([spell[int(t)][0] for t in y_tok], dtype=torch.long)

    # Donor H_real directly aligns with Nemotron's lm_head weight row for target token y_tok!
    lm_w = m.lm_head.weight.detach().float()  # [V, D]
    H_real = (lm_w[y_tok] * 4.0).unsqueeze(1).contiguous()  # [N, 1, D]
    H_const = H_real.mean(0, keepdim=True).expand(N, -1, -1).contiguous()
    W_eff = {1: torch.eye(D).unsqueeze(0), 4: torch.eye(D).unsqueeze(0)}
    b_eff = {1: torch.zeros(1, D), 4: torch.zeros(1, D)}
    p_real = midrouter.SlotProjector(H_real, W_eff, b_eff)
    p_const = midrouter.SlotProjector(H_const, W_eff, b_eff)

    # Q_solo is intentionally uniform (uncertain) across bytes a..z+6
    lq_all = torch.full((N, 256), -1e3)
    for b in [ord("a") + i for i in range(V)]:
        lq_all[:, b] = 0.0
    lq_all = F.log_softmax(lq_all, dim=-1)
    pack = {
        "log_p_q": lq_all,
        "alpha": torch.full((N, 1), 0.7),
        "beta": torch.full((N, 1), 0.5),
        "w_lin": torch.full((N, 1), 0.05),
        "b_tgt": b_tgt,
        "valid_pos": torch.ones(N, dtype=torch.bool),
    }

    r_real = midrouter.MultiLayerMidRouter([1, 4], D, n_slots=1, d_proj=8, dropout=0.0, null_bias_init=1.5)
    r_const = midrouter.MultiLayerMidRouter([1, 4], D, n_slots=1, d_proj=8, dropout=0.0, null_bias_init=1.5)
    r_const.load_state_dict(r_real.state_dict())

    ps.train_poe_routers(
        stack, {"poe_real": r_real, "poe_const": r_const},
        rows, pos, {"poe_real": p_real, "poe_const": p_const}, pack,
        rows, pos, {"poe_real": p_real, "poe_const": p_const}, pack,
        [1, 4], bproj, pad=0, steps=30, batch_windows=6, val_batch_windows=6,
        lr=3e-2, geom_lr_mult=4.0, val_every=15, seed=0,
        p_wrong={"poe_real": 0.0, "poe_const": 0.0},
    )
    ev = ps.eval_poe_routers(
        stack, {"poe_real": r_real, "poe_const": r_const},
        rows, pos, [1, 4], {"poe_real": p_real, "poe_const": p_const}, bproj,
        pack["log_p_q"], pack["alpha"], pack["beta"], pack["w_lin"], pack["b_tgt"],
        pad=0, batch_windows=6,
    )
    loss_real = float(ev["poe_nats"]["poe_real"].mean())
    loss_const = float(ev["poe_nats"]["poe_const"].mean())
    loss_solo = float(ev["poe_nats"]["solo_gate"].mean())
    assert loss_real < loss_const - 0.15, (loss_real, loss_const, loss_solo)
    assert loss_real < loss_solo - 0.15, (loss_real, loss_solo)



def test_eval_poe_routers_live_solo_gate_matches_offline_combine():
    """Verify Round-4 C12: eval_poe_routers live solo_gate NLL matches offline BytePoEGateHead
    to < 1e-5 when run on identical logits with zero batch-padding discrepancy."""
    from transformers import NemotronHConfig, NemotronHForCausalLM
    from blammoe.models.hf_pair import HFStack
    from blammoe.models.kernels import route_mamba_kernels
    from blammoe.models.moe_record import install_recording
    from blammoe.pilot import midprobe, midrouter

    route_mamba_kernels()
    torch.manual_seed(11)
    D, V = 32, 32
    cfg = NemotronHConfig(
        vocab_size=V, hidden_size=D,
        layers_block_type=["linear_attention", "moe", "linear_attention", "full_attention", "moe"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64,
        mamba_num_heads=4, mamba_head_dim=16, n_groups=2, ssm_state_size=8, chunk_size=8,
        n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=24, routed_scaling_factor=2.5,
        max_position_embeddings=64, experts_implementation="eager",
    )
    m = NemotronHForCausalLM(cfg).float().eval()
    install_recording(m)
    stack = HFStack(m)
    spell = [bytes([ord("a") + i]) for i in range(V)]
    bproj = ps.ByteBucketProjector(spell)

    rows = [[(w * 2 + t) % V for t in range(6)] for w in range(4)]
    pos = [[0, 1, 2, 3] for _ in range(4)]
    N = 16
    b_tgt = torch.tensor([ord("a") + (i % V) for i in range(N)], dtype=torch.long)

    # Compute reference N_solo byte log-probs with identical single-batch pass
    with torch.no_grad():
        x_c, past, _, wi, pi = midprobe._clean_pass_with_past(stack, rows, pos, [1], 2, pad=0)
        hb = x_c[1].unsqueeze(0)
        for li in range(2, stack.n_blocks):
            hb = midprobe._step_block_1tok(stack, li, hb, past.get(li), wi, pi)
        ln_ref = bproj.logits_to_byte_logprobs(stack.head(hb[0]))
        lq = F.log_softmax(torch.randn(N, 256), dim=-1)
        head = ps.BytePoEGateHead(in_dim=10, hidden=16, dropout=0.0).eval()
        feats = ps.pair_byte_features(ln_ref, lq)
        al, be, wl = head.params_for(feats)
        offline_nats = F.nll_loss(head(ln_ref, lq, feats), b_tgt, reduction="none")

    rtr = midrouter.MultiLayerMidRouter([1, 4], D, n_slots=1, d_proj=8, dropout=0.0, null_bias_init=4.0).eval()
    proj = midrouter.SlotProjector(torch.zeros(N, 1, D), {1: torch.zeros(1, D, D), 4: torch.zeros(1, D, D)}, {1: torch.zeros(1, D), 4: torch.zeros(1, D)})
    ev = ps.eval_poe_routers(
        stack, {"r": rtr}, rows, pos, [1, 4], {"r": proj}, bproj,
        lq, al, be, wl, b_tgt, pad=0, batch_windows=4,
    )
    assert torch.allclose(ev["poe_nats"]["solo_gate"].float(), offline_nats.float(), atol=1e-5), (
        (ev["poe_nats"]["solo_gate"].float() - offline_nats.float()).abs().max()
    )



def test_additive_low_rank_poe_router_zero_init_and_learns():
    """Verify AdditiveLowRankPoERouter starts with exact zero perturbation (step-0 == N_solo)
    and learns an orthogonal/complementary additive update beating add_poe_const."""
    torch.manual_seed(13)
    D_r, D_d, K = 16, 12, 3
    rtr = ps.AdditiveLowRankPoERouter([1, 4], D_r, D_d, K, rank=8, d_attn=8, dropout=0.0).eval()
    x = torch.randn(10, D_r)
    hd = torch.randn(10, K, D_d)
    xo, g = rtr.step_layer_raw(1, x, hd)
    assert torch.allclose(xo, x, atol=1e-6)
    assert float(g.detach().mean()) > 0.1 and float(g.detach().mean()) < 0.3

    # Verify gradients flow through both down/up and gate_lin when matching an additive target
    rtr.train()
    target = x + 0.5 * hd[:, 0, :D_d].repeat(1, 2)[:, :D_r]
    opt = torch.optim.Adam(rtr.parameters(), lr=3e-2)
    for _ in range(80):
        opt.zero_grad()
        xo, _ = rtr.step_layer_raw(1, x, hd)
        F.mse_loss(xo, target).backward()
        opt.step()
    rtr.eval()
    with torch.no_grad():
        xo_f, _ = rtr.step_layer_raw(1, x, hd)
    assert float(F.mse_loss(xo_f, target)) < 0.1 * float(F.mse_loss(x, target))
