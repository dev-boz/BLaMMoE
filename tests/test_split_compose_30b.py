"""CPU unit tests for 30B↔30B Zero-Loophole Split Compositional Super-Additivity."""
from __future__ import annotations

import torch

from blammoe.models.hf_pair import HFStack
from blammoe.pilot import split_compose_30b as sc30


def test_natural_split_world_30b_disjointness():
    w = sc30.NaturalSplitWorld30B.build(seed=42, ent_per_b=3)
    st, sv, ste = set(w.b_train), set(w.b_val), set(w.b_test)
    assert len(st) == 108 and len(sv) == 12 and len(ste) == 24
    assert not (st & sv) and not (st & ste) and not (sv & ste)
    assert len(st | sv | ste) == 144
    # Every color and every animal is represented in b_train
    assert {b // w.n_b2 for b in w.b_train} == set(range(12))
    assert {b % w.n_b2 for b in w.b_train} == set(range(12))
    # Entity splits strictly disjoint & exhaustive (216 + 108 + 36 + 72 = 432)
    es = [set(w.e_train), set(w.e_test_seen_b), set(w.e_val), set(w.e_test_unseen_b)]
    assert sum(len(s) for s in es) == 432
    assert len(set().union(*es)) == 432
    assert {int(w.f_a[e]) for e in w.e_test_unseen_b} == ste
    assert not ({int(w.f_a[e]) for e in w.e_train} & ste)


def test_natural_split_world_30b_run_config_ent4_and_query_disjointness():
    """Verify the actual 30B benchmark config (ent_per_b=4 -> 576 orthogonal 2-word codenames,
    384 UNSEEN_B queries) has strict query/bridge disjointness and zero vocabulary overlap."""
    w = sc30.NaturalSplitWorld30B.build(seed=42, ent_per_b=4)
    assert w.n_ent == 576
    assert len(set(w.codenames)) == 576
    # Codenames strictly disjoint from colors, animals, and ops
    forbidden = set(w.colors) | set(w.animals) | set(w.ops)
    for cn in w.codenames:
        toks = cn.split()
        assert len(toks) == 2 and not (set(toks) & forbidden)
    r_tr = w.comp_records(w.e_train, use_g_b=True)
    r_va = w.comp_records(w.e_val, use_g_b=True)
    r_se = w.comp_records(w.e_test_seen_b, use_g_b=True)
    r_un = w.comp_records(w.e_test_unseen_b, use_g_b=True)
    assert len(r_tr) == 1296 and len(r_va) == 192 and len(r_se) == 432 and len(r_un) == 384
    # Strict query-level prompt disjointness across all four splits
    ps = [{r["prompt"] for r in rs} for rs in (r_tr, r_va, r_se, r_un)]
    assert sum(len(s) for s in ps) == 1296 + 192 + 432 + 384
    assert len(set().union(*ps)) == 1296 + 192 + 432 + 384
    # Bridge-level strict disjointness of val and unseen_b from train and each other
    b_tr = {r["b"] for r in r_tr}
    b_va = {r["b"] for r in r_va}
    b_un = {r["b"] for r in r_un}
    assert not (b_tr & b_va) and not (b_tr & b_un) and not (b_va & b_un)


def test_moe_lora_adapter_and_translators_step0_and_hook_cleanup():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=32,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
        decoder_sparse_step=1, use_cache=False,
    )
    lm = Qwen3MoeForCausalLM(cfg).eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    stack = HFStack(lm)

    class _FakeTok:
        def encode(self, s, add_special_tokens=False):
            return [1 + (ord(c) % 60) for c in s[:6]]

    tok = _FakeTok()
    prompts = ["Lookup red fox:", "Lookup Z001:"]
    ans_ids = list(range(10, 36))

    # Baseline extraction (no adapter)
    f0 = sc30.extract_qwen_donor_features_30b(stack, prompts, tok, 0, [0, 1, 2], ans_ids)

    # Zero-init MoELoRAAdapter matches baseline bit-for-bit
    lora = sc30.MoELoRAAdapter([1, 2], 32, rank=4, dropout=0.0).eval()
    f1 = sc30.extract_qwen_donor_features_30b(stack, prompts, tok, 0, [0, 1, 2], ans_ids, adapter=lora)
    for k in ("cum_moe", "cum_attn", "resid", "h_fin", "logits_ans"):
        assert torch.allclose(f0[k].float(), f1[k].float(), atol=1e-4), k

    # Non-zero LoRA on layer 2 modifies cum_moe[2] while leaving cum_attn[0..2] strictly unchanged!
    with torch.no_grad():
        lora.up["2"].weight.normal_(0, 0.5)
    f2 = sc30.extract_qwen_donor_features_30b(stack, prompts, tok, 0, [0, 1, 2], ans_ids, adapter=lora)
    assert torch.allclose(f0["cum_attn"].float(), f2["cum_attn"].float(), atol=1e-4)
    assert not torch.allclose(f0["cum_moe"][:, 2].float(), f2["cum_moe"][:, 2].float(), atol=1e-3)

    # Hooks are completely removed after context exit
    f3 = sc30.extract_qwen_donor_features_30b(stack, prompts, tok, 0, [0, 1, 2], ans_ids)
    assert torch.allclose(f0["cum_moe"].float(), f3["cum_moe"].float(), atol=1e-5)

    # Step-0 parity of 30B translators
    x = torch.randn(4, 40)
    hd = torch.randn(4, 3, 32)
    m_lin = sc30.MultiDepthLowRankLinear30B(31, 32, 40, 3, rank=8, dropout=0.0).eval()
    m_lt = sc30.LatentTransformerHybrid30B(32, 40, 3, d_lat=32, n_heads=4, n_enc=1, n_dec=1, rank=8, dropout=0.0).eval()
    assert torch.allclose(m_lin(x, hd), x, atol=1e-6)
    assert torch.allclose(m_lt(x, hd), x, atol=1e-6)

    # Self-filtering LatentTransformerHybrid30B + strict bridge derangement + auto-op projector
    m_lt_sf = sc30.LatentTransformerHybrid30B(32, 40, 3, d_lat=32, n_heads=4, n_enc=1, n_dec=1, rank=8, self_rank=4, dropout=0.0).eval()
    assert m_lt_sf(x, hd).shape == x.shape
    b1 = torch.arange(12).repeat_interleave(4)
    b2 = torch.arange(4).repeat(12)
    p = sc30.strict_bridge_derangement(b1, b2, seed=123)
    assert int(((b1[p] == b1) | (b2[p] == b2)).sum()) == 0
    rx_mu, y_mu, W_lr = sc30.fit_auto_op_projector(torch.randn(32, 40), torch.randn(32, 40), lam=10.0, rank=3)
    assert rx_mu.shape == (1, 40) and y_mu.shape == (1, 40) and W_lr.shape == (40, 40)
