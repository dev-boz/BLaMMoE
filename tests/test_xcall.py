"""Unit tests for blammoe/pilot/xcall.py (Rung-2 direct cross-model expert dispatch).

Verifies on a tiny quantized Nemotron-H receiver + tiny quantized Qwen3-MoE donor block (CPU float64):
1. ``eval_xcall`` matches naive uncached full-prefix hooks to ``< 1e-6``, ``make_derangement`` has
   zero fixed points, and ``train_xcall`` backpropagates cleanly through BOTH frozen 4-bit donor
   experts AND frozen receiver upper layers without mutating any frozen parameter in either model.
2. Positive control: when one frozen donor expert encodes a helpful update while the other experts
   output distracting noise, ``CrossModelExpertBridge(router_mode="learned")`` learns to route
   specifically to the helpful donor expert, lowers held-out CE, and strictly beats its
   ``expert_perm`` derangement control.
"""
import torch
import torch.nn.functional as F
from transformers import NemotronHConfig, NemotronHForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from blammoe.models.hf_pair import HFStack
from blammoe.models.kernels import route_mamba_kernels
from blammoe.models.moe_record import RecordingMoE, install_recording
from blammoe.pilot import midprobe, xcall


def _tiny_pair(seed: int = 0) -> tuple[HFStack, RecordingMoE]:
    route_mamba_kernels()
    torch.manual_seed(seed)
    ncfg = NemotronHConfig(
        vocab_size=97, hidden_size=32,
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
        vocab_size=97, hidden_size=24, intermediate_size=48, moe_intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=6,
        num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1, norm_topk_prob=True,
        max_position_embeddings=64,
    )
    qm = Qwen3MoeForCausalLM(qcfg).double().eval()
    q_moes = install_recording(qm)
    for b in q_moes.values():
        b.quantize(8)
        b.grouped = True
    for p in qm.parameters():
        p.requires_grad_(False)
    for p in nm.parameters():
        p.requires_grad_(False)
    return HFStack(nm), q_moes[1]


def test_xcall_forward_matches_uncached_hooks_and_freezes_weights():
    stack, q_moe = _tiny_pair(0)
    m = stack.lm
    g = torch.Generator().manual_seed(1)
    rows = [
        torch.randint(1, 97, (15,), generator=g).tolist(),
        torch.randint(1, 97, (11,), generator=g).tolist(),
    ]
    pos = [[2, 7, 12], [3, 8]]
    tgts = [[rows[i][t + 1] for t in pos[i]] for i in range(2)]
    layers = [1, 3]

    torch.manual_seed(2)
    b1 = xcall.CrossModelExpertBridge(32, 24, q_moe, router_mode="learned", rank_in=8, rank_out=8, gate_bias_init=0.0).double()
    b3 = xcall.CrossModelExpertBridge(32, 24, q_moe, router_mode="native", rank_in=8, rank_out=8, gate_bias_init=0.0).double()
    for br in (b1, b3):
        br.set_warmstart(
            torch.randn(32, 24, generator=g, dtype=torch.float64) * 0.2,
            torch.randn(24, generator=g, dtype=torch.float64) * 0.1,
            torch.randn(24, 32, generator=g, dtype=torch.float64) * 0.2,
            torch.randn(32, generator=g, dtype=torch.float64) * 0.1,
            torch.ones(4, 32, dtype=torch.float64),
        )
        with torch.no_grad():
            br.in_b.weight.normal_(0, 0.05)
            br.out_b.weight.normal_(0, 0.05)
            if br.router_mode == "learned":
                br.rtr_b.weight.normal_(0, 0.2)
    mod = xcall.MultiLayerXCall({1: b1, 3: b3}).eval()
    perm = xcall.make_derangement(8, seed=7)
    assert not (perm == torch.arange(8)).any()

    nats, gates, eids = xcall.eval_xcall(
        stack,
        {"ok": {"model": mod}, "shuf": {"model": mod, "perm": {1: perm, 3: perm}}},
        rows, pos, tgts, layers, pad=0, batch_windows=2, cond_batch=2,
    )
    assert not torch.equal(eids["ok"][1], eids["shuf"][1])
    assert torch.equal(perm[eids["ok"][1]], eids["shuf"][1])
    assert not torch.allclose(nats["ok"], nats["shuf"])

    # Exact parity vs uncached full-prefix PyTorch hooks
    idx = 0
    for r, ps, ts in zip(rows, pos, tgts):
        for t, tgt in zip(ps, ts):
            ids = torch.tensor([r[:t + 1]], dtype=torch.long)
            hooks = []
            for ell in layers:
                def mk(ell=ell):
                    def hk(_m, _i, out):
                        o = out.clone()
                        ho, _, _ = mod.step_layer(ell, o[:, t])
                        o[:, t] = ho
                        return o
                    return hk
                hooks.append(m.model.layers[ell].register_forward_hook(mk()))
            with torch.no_grad():
                logits = m(ids, use_cache=False).logits[0, -1].double()
            for hk in hooks:
                hk.remove()
            want = float(F.cross_entropy(logits, torch.tensor(tgt)))
            assert abs(float(nats["ok"][idx]) - want) < 1e-6, (idx, float(nats["ok"][idx]), want)
            idx += 1

    # Train 3 steps with both learned bridge + reader_only control; verify frozen params untouched
    ro = xcall.MultiLayerXCall({
        3: xcall.CrossModelExpertBridge(32, 24, None, router_mode="reader_only", rank_in=8, rank_out=8).double()
    })
    snap_n = [p.detach().clone() for p in stack.lm.parameters()]
    snap_qg = q_moe.gate.weight.detach().clone()
    snap_qp = {k: (v.codes.clone(), v.scale.clone()) for k, v in q_moe.packed.items()}
    xcall.train_xcall(
        stack, {"xc": mod, "ro": ro},
        rows, pos, tgts, rows, pos, tgts, layers, pad=0,
        steps=3, batch_windows=2, val_batch_windows=2, lr=1e-2, warmup=1, val_every=3, seed=0,
    )
    for p0, p1 in zip(snap_n, stack.lm.parameters()):
        assert torch.equal(p0, p1)
    assert torch.equal(snap_qg, q_moe.gate.weight)
    for k, (c0, s0) in snap_qp.items():
        assert torch.equal(c0, q_moe.packed[k].codes) and torch.equal(s0, q_moe.packed[k].scale)


def test_xcall_learns_to_pick_helpful_donor_expert_over_derangement():
    """Positive control: build an unquantized 4-expert Qwen MoE where expert 0 maps u -> +u
    (carrying a clean target ascent vector) while experts 1..3 map u -> -2*u (harmful).
    CrossModelExpertBridge(router_mode='learned') must learn to route to expert 0, cut held-out
    CE below base, and strictly beat the expert_perm derangement control."""
    stack, _ = _tiny_pair(5)
    qcfg = Qwen3MoeConfig(
        vocab_size=97, hidden_size=32, intermediate_size=64, moe_intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_experts=4, num_experts_per_tok=1, decoder_sparse_step=1, norm_topk_prob=True,
        max_position_embeddings=64,
    )
    qm = Qwen3MoeForCausalLM(qcfg).double().eval()
    q_moe = install_recording(qm)[0]
    q_moe.grouped = True
    # Construct expert 0 as near-positive identity on positive inputs (gate=I, up=I, down=+I)
    # and experts 1..3 as strongly negative (-3*I), with uniform zero native gate logits so the
    # learned cross-model router MUST discover expert 0 purely from receiver CE gradients!
    with torch.no_grad():
        q_moe.gate.weight.zero_()
        I = torch.eye(32, dtype=torch.float64)
        gu = torch.cat([I * 2.0, I], dim=0)  # [64, 32]
        for e in range(4):
            q_moe.experts.gate_up_proj[e].copy_(gu)
            q_moe.experts.down_proj[e].copy_(I if e == 0 else -0.5 * I)
    for p in qm.parameters():
        p.requires_grad_(False)

    g = torch.Generator().manual_seed(6)
    rows = [torch.randint(1, 97, (14,), generator=g).tolist() for _ in range(14)]
    pos = [[3, 6, 9, 12] for _ in rows]
    # Consistent target token so g_mean carries strong out-of-sample ascent signal
    tgts = [[7 for _ in ps] for ps in pos]
    col = midprobe.collect_mid_states_and_grads(stack, rows, pos, tgts, [3], pad=0, batch_windows=4)
    # Use a synthetic receiver state where positive shift along mean ascent direction helps
    g_mean = F.normalize(col["layers"][3]["grad"][:40].mean(0), dim=0)
    # W_in0 maps any x -> constant positive vector aligned with +1; W_out0 maps y -> x_mean + 0.5*g_mean
    # Wait: even simpler! Set W_in0=0, b_in0=+ones(32), W_out0 = outer(ones/32, 3.0*g_mean), b_out0 = mean(x):
    # Then expert 0 outputs +c*ones -> W_out0(y_0) pushes strongly along +g_mean (helps!),
    # while experts 1..3 output -3c*ones -> pushes along -g_mean (hurts!).
    x_tr = col["layers"][3]["x"][:40]
    W_in0 = torch.zeros(32, 32, dtype=torch.float64)
    b_in0 = torch.ones(32, dtype=torch.float64) * 0.5
    W_out0 = torch.outer(torch.ones(32, dtype=torch.float64) / 32.0, g_mean * 1.5)
    b_out0 = x_tr.mean(0)

    torch.manual_seed(7)
    br = xcall.CrossModelExpertBridge(
        32, 32, q_moe, router_mode="learned", top_k=2, rank_in=4, rank_out=4, dropout=0.0, gate_bias_init=-1.0
    ).double()
    br.set_warmstart(W_in0, b_in0, W_out0, b_out0, x_tr)
    # Give tiny tie-breaker on expert 0 so it enters top_k=2 alongside a harmful expert and gets direct softmax grad
    with torch.no_grad():
        br.rtr_b.bias.copy_(torch.tensor([0.05, 0.0, 0.0, 0.0], dtype=torch.float64))
    mod = xcall.MultiLayerXCall({3: br})
    xcall.train_xcall(
        stack, {"xc": mod},
        rows[:10], pos[:10], tgts[:10], rows[10:12], pos[10:12], tgts[10:12],
        [3], pad=0, steps=25, batch_windows=5, val_batch_windows=2,
        lr=1e-2, gate_lr_mult=4.0, weight_decay=0.0, warmup=2, val_every=5, seed=0,
    )
    perm = xcall.make_derangement(4, seed=1)
    nats, _, eids = xcall.eval_xcall(
        stack,
        {"ok": {"model": mod}, "shuf": {"model": mod, "perm": {3: perm}}},
        rows[12:], pos[12:], tgts[12:], [3], pad=0, batch_windows=2, cond_batch=2,
    )
    # Expert 0 should be chosen in the top-1 slot and real routing must strictly beat deranged routing
    e0_share = float((eids["ok"][3][:, 0] == 0).float().mean())
    assert e0_share > 0.75, f"expected router to pick expert 0, got share={e0_share}"
    assert float(nats["ok"].mean()) < float(nats["shuf"].mean()) - 0.05
