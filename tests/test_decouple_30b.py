"""CPU unit tests for 6-layer cascaded virtual-stream 30B expert decoupling (`decouple_30b.py`)."""
from __future__ import annotations

import torch
import torch.nn as nn

from blammoe.pilot import decouple_30b as d30


class _DummyMoE(nn.Module):
    def __init__(self, d: int = 16, n_exp: int = 6, top_k: int = 2):
        super().__init__()
        self.num_experts = n_exp
        self.top_k = top_k
        self.gate = nn.Linear(d, n_exp, bias=False)
        self.w = nn.Parameter(torch.randn(n_exp, d, d) * 0.2, requires_grad=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def _experts_grouped(self, flat: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        # flat [M, d], idx [M, k] -> [M, k, d] differentiable w.r.t. flat!
        ws = self.w[idx]  # [M, k, d, d]
        return torch.einsum("md,mked->mke", flat, ws)


def test_cascaded_chain_grad_flow_and_param_parity():
    torch.manual_seed(0)
    pairs = ((0, 10), (1, 11), (2, 12))
    d_r, d_d = 12, 16
    moes = {dl: _DummyMoE(d_d, n_exp=6, top_k=2) for _, dl in pairs}
    m_real = d30.CascadedDecoupledChain30B(pairs, d_r, d_d, moes, mode="real", n_experts=6, rank=4, dropout=0.0)
    m_byp = d30.CascadedDecoupledChain30B(pairs, d_r, d_d, None, mode="bypass", n_experts=6, rank=4, dropout=0.0)

    p_real = sum(p.numel() for p in m_real.parameters() if p.requires_grad)
    p_byp = sum(p.numel() for p in m_byp.parameters() if p.requires_grad)
    assert p_real == p_byp, f"Param mismatch: real={p_real} vs bypass={p_byp}"

    # Verify non-zero gradient flow through virtual stream z + frozen dummy experts into encoder, z_scale, meta_router!
    x = torch.randn(5, d_r)
    for st in m_real.stages.values():
        st.set_warmstart(torch.randn(d_r, d_d) * 0.1, torch.zeros(d_d), torch.randn(d_d, d_r) * 0.1, torch.zeros(d_r), x)
        if st.use_z_in:
            st.z_scale.data.fill_(0.2)
    h, z = x, None
    for rl, _ in pairs:
        h, z, _ = m_real.stages[str(rl)](h, z)
    loss = h.pow(2).mean()
    loss.backward()

    assert m_real.stages["0"].in_b.weight.grad.abs().sum() > 0
    assert m_real.stages["1"].z_scale.grad.abs().sum() > 0
    assert m_real.stages["2"].rtr_b.weight.grad.abs().sum() > 0
    for dl, moe in moes.items():
        for p in moe.parameters():
            assert p.grad is None
