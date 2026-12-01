"""CPU unit tests for Unified 5-Domain Bidirectional MoE Sharing (`multidomain.py` + `midrouter.py`)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from blammoe.pilot import midrouter, multidomain as md


def test_balanced_ridge_protects_minority_domain():
    """When domain A has 20x more samples and 10x larger variance than domain B with different
    linear maps, domain-balanced ridge keeps high R² on BOTH domains instead of sacrificing B."""
    g = torch.Generator().manual_seed(42)
    D_in, D_out = 16, 12
    W_a = torch.randn(D_in, D_out, generator=g) * 0.5
    W_b = torch.randn(D_in, D_out, generator=g) * 0.5
    # Orthogonal subspaces so a single linear map CAN fit both domains cleanly if balanced!
    Xa_tr = torch.zeros(1000, D_in)
    Xa_tr[:, :8] = torch.randn(1000, 8, generator=g) * 4.0
    Ya_tr = Xa_tr @ W_a + torch.randn(1000, D_out, generator=g) * 0.1
    Xb_tr = torch.zeros(50, D_in)
    Xb_tr[:, 8:] = torch.randn(50, 8, generator=g) * 0.5
    Yb_tr = Xb_tr @ W_b + torch.randn(50, D_out, generator=g) * 0.02

    Xa_va = torch.zeros(200, D_in)
    Xa_va[:, :8] = torch.randn(200, 8, generator=g) * 4.0
    Ya_va = Xa_va @ W_a + torch.randn(200, D_out, generator=g) * 0.1
    Xb_va = torch.zeros(50, D_in)
    Xb_va[:, 8:] = torch.randn(50, 8, generator=g) * 0.5
    Yb_va = Xb_va @ W_b + torch.randn(50, D_out, generator=g) * 0.02

    X_tr = torch.cat([Xa_tr, Xb_tr], dim=0)
    Y_tr = torch.cat([Ya_tr, Yb_tr], dim=0)
    dom_tr = ["big"] * 1000 + ["small"] * 50
    X_va = torch.cat([Xa_va, Xb_va], dim=0)
    Y_va = torch.cat([Ya_va, Yb_va], dim=0)
    dom_va = ["big"] * 200 + ["small"] * 50

    aff, st = md.fit_mid_ridge_balanced(
        X_tr, {0: Y_tr}, dom_tr, X_va, {0: Y_va}, dom_va,
        lambdas=(0.1, 1.0, 10.0, 100.0, 1000.0),
    )
    assert st[0]["per_domain_val_r2"]["big"] > 0.95
    assert st[0]["per_domain_val_r2"]["small"] > 0.95
    assert st[0]["macro_val_r2"] > 0.95


def test_donor_confidence_exact():
    """compute_donor_confidence applies lm_head ONCE (head_from_normed) without double-norming,
    matching stack.head(h_raw) to < 1e-5 (regression test for Round-2 audit A2)."""
    class _FakeStack:
        def __init__(self):
            self.norm = torch.nn.RMSNorm(8)
            self.lm = torch.nn.Module()
            self.lm.lm_head = torch.nn.Linear(8, 10, bias=False)
        def final_norm(self, h):
            return self.norm(h)
        def head_from_normed(self, h_normed):
            return self.lm.lm_head(h_normed)
        def head(self, h_raw):
            return self.head_from_normed(self.final_norm(h_raw))

    torch.manual_seed(7)
    st = _FakeStack()
    # Non-unit norm input where double-norming would measurably distort logits!
    h_raw = torch.randn(15, 8) * 3.5 + 1.2
    h_normed = st.final_norm(h_raw)
    got = md.compute_donor_confidence(st, h_normed, chunk=4)
    logits = st.head(h_raw)
    p = F.softmax(logits, dim=-1)
    ent = -(p * p.clamp_min(1e-12).log()).sum(dim=-1) / math.log(2.0)
    top2 = torch.topk(p, k=2, dim=-1).values
    assert torch.allclose(got[:, 0], ent, atol=1e-5)
    assert torch.allclose(got[:, 1], top2[:, 0], atol=1e-5)
    assert torch.allclose(got[:, 2], top2[:, 0] - top2[:, 1], atol=1e-5)

    mu, sd, normed = md.standardize_extra(got[:10], got[10:])
    assert normed[0].mean(0).abs().max() < 1e-5
    assert (normed[0].std(0, unbiased=False) - 1.0).abs().max() < 1e-4


def test_cross_domain_wrong_indices_never_same_domain_or_window():
    """Regression test for Round-2 audit A4: a 10-window balanced 5-domain batch must roll
    100% of samples to BOTH a different window AND a different domain."""
    win_lens = [6] * 10
    win_doms = ["code", "de", "en", "maths", "zh"] * 2
    samp_win = [w for w, ln in enumerate(win_lens) for _ in range(ln)]
    samp_dom = [win_doms[w] for w in samp_win]
    gen = torch.Generator().manual_seed(123)
    for _ in range(20):
        wi = midrouter.cross_domain_wrong_indices(win_lens, win_doms, gen).tolist()
        for i, j in enumerate(wi):
            assert samp_win[i] != samp_win[j], "wrong donor landed in same window"
            assert samp_dom[i] != samp_dom[j], "wrong donor landed in same domain"


def test_extra_gate_dim_zero_init_and_learns_confidence_gating():
    """LayerSlotRouter(extra_gate_dim=3) matches extra_gate_dim=0 at step 0, and learns to open
    strictly when partner confidence is high and shut when partner confidence is low."""
    torch.manual_seed(0)
    r0 = midrouter.LayerSlotRouter(16, 2, geom_only=True, extra_gate_dim=0, null_bias_init=1.0).eval()
    torch.manual_seed(0)
    r3 = midrouter.LayerSlotRouter(16, 2, geom_only=True, extra_gate_dim=3, null_bias_init=1.0).eval()
    x = torch.randn(32, 16)
    preds = torch.randn(32, 2, 16)
    eg = torch.randn(32, 3)
    w0 = r0.route_weights(x, preds)
    w3 = r3.route_weights(x, preds, extra_gate=eg)
    w3_none = r3.route_weights(x, preds, extra_gate=None)
    assert torch.allclose(w0, w3, atol=1e-6), "extra_gate_dim must be zero-initialized at step 0"
    assert torch.allclose(w3_none, w3, atol=1e-6), "extra_gate contribution must be exact zero at init"
    r3.train()

    # Synthetic task: identical geometry (same norm/cos), ONLY extra_gate[:, 0] distinguishes
    # helpful partner (eg[:, 0] = -2 -> target = p0) from harmful partner (eg[:, 0] = +2 -> target = x).
    opt = torch.optim.Adam(r3.parameters(), lr=3e-2)
    N = 128
    x_tr = F.normalize(torch.randn(N, 16), dim=-1)
    p_dir = F.normalize(torch.randn(N, 16), dim=-1)
    p_tr = torch.stack([p_dir, p_dir], dim=1)
    helpful = torch.arange(N) < (N // 2)
    eg_tr = torch.zeros(N, 3)
    eg_tr[helpful, 0] = -2.0
    eg_tr[~helpful, 0] = +2.0
    target = torch.where(helpful[:, None], p_dir, x_tr)
    for _ in range(150):
        opt.zero_grad()
        out, _ = r3(x_tr, p_tr, extra_gate=eg_tr)
        loss = F.mse_loss(out, target)
        loss.backward()
        opt.step()
    r3.eval()
    with torch.no_grad():
        w = r3.route_weights(x_tr, p_tr, extra_gate=eg_tr)
        open_help = float((1.0 - w[helpful, 0]).mean())
        open_harm = float((1.0 - w[~helpful, 0]).mean())
    assert open_help > 0.75 and open_harm < 0.25, f"open_help={open_help:.3f}, open_harm={open_harm:.3f}"


def test_text_shingles_alignment_invariant_200_char_overlap():
    """Winnowing fingerprints must catch any >=200-char shared span regardless of offset alignment."""
    shared = "def compute_eigenvalues(matrix, tol=1e-9):\n" * 6  # > 240 chars
    doc_a = ("A" * 37) + shared + ("B" * 180)
    doc_b = ("C" * 113) + shared + ("D" * 90)
    doc_c = "completely different document text " * 20
    fa = md._text_shingles(doc_a, span=200)
    fb = md._text_shingles(doc_b, span=200)
    fc = md._text_shingles(doc_c, span=200)
    assert fa & fb, "Failed to detect offset-shifted >200-char overlap!"
    assert not (fa & fc), "Unexpected collision between disjoint documents!"
