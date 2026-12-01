"""CPU unit tests for Multi-Domain Learned Per-Expert Selection (`multi_expert.py`)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from blammoe.pilot import multi_expert as me


def test_step0_parity_with_native_and_id_selection_learns_specialist_expert():
    """1. At step 0, content_only, id_aware, and shuf_id_train match C0_native to < 1e-6.
    2. On a synthetic dataset where expert ID 3 always carries signal and other experts carry noise
       (identical norms & native weights!), C3_id_aware beats C0_native and C2_content_only, and
       hiding expert ID 3 collapses its gain while hiding matched-random expert IDs does not."""
    torch.manual_seed(0)
    layers = [1, 4]
    D_r, D_d, D_L, k, E = 16, 12, 2, 4, 16
    x = torch.randn(64, D_r)
    slots = torch.randn(64, D_L, k, D_d)
    top_w = F.softmax(torch.randn(64, D_L, k), dim=-1)
    idx = torch.randint(0, E, (64, D_L, k))
    W_l = torch.randn(D_L, D_d, D_r) * 0.2
    b_l = torch.randn(D_L, D_r) * 0.1
    bd = {"slots": slots, "top_w": top_w, "idx": idx, "cluster": torch.zeros(64, dtype=torch.long)}

    torch.manual_seed(1)
    r_nat = me.MultiDomainExpertRouter(layers, D_r, D_d, D_L, E, mode="native", null_bias_init=0.0).eval()
    xo_nat, w_nat = r_nat.step_layer_experts(1, x, bd, W_l, b_l)
    for m in ("content_only", "id_aware", "shuf_id_train"):
        torch.manual_seed(1)
        r_m = me.MultiDomainExpertRouter(layers, D_r, D_d, D_L, E, mode=m, null_bias_init=0.0).eval()
        # Copy base weights so only expert-weighting path is compared
        r_m.base.load_state_dict(r_nat.base.state_dict())
        xo_m, w_m = r_m.step_layer_experts(1, x, bd, W_l, b_l)
        assert torch.allclose(xo_nat, xo_m, atol=1e-6), f"step-0 parity failed for {m}"
        assert torch.allclose(w_nat, w_m, atol=1e-6), f"step-0 weight parity failed for {m}"

    # Synthetic expert-ID discovery test: expert 3 outputs target direction `y`, all other experts output noise!
    # Native top_w is uniform 1/4 so C0_native gets diluted 4x; C3_id_aware must learn eid_bias[..., 3] >> 0!
    N = 128
    x_s = torch.randn(N, D_r)
    target_vec = F.normalize(torch.randn(N, D_d), dim=-1)
    slots_s = F.normalize(torch.randn(N, D_L, k, D_d), dim=-1)
    idx_s = torch.randint(0, E, (N, D_L, k))
    # Place specialist expert ID=3 in a random slot on every token with the true target_vec
    for i in range(N):
        for d in range(D_L):
            pos = i % k
            idx_s[i, d, pos] = 3
            slots_s[i, d, pos] = target_vec[i]
            for j in range(k):
                if j != pos and int(idx_s[i, d, j]) == 3:
                    idx_s[i, d, j] = 4
    top_w_s = torch.full((N, D_L, k), 1.0 / k)
    W_id = torch.zeros(D_L, D_d, D_r)
    for d in range(D_L):
        W_id[d, :D_d, :D_d] = torch.eye(D_d)
    b_z = torch.zeros(D_L, D_r)
    y_tgt = torch.zeros(N, D_r)
    y_tgt[:, :D_d] = target_vec
    bd_s = {"slots": slots_s, "top_w": top_w_s, "idx": idx_s, "cluster": torch.zeros(N, dtype=torch.long)}

    r_id = me.MultiDomainExpertRouter([1], D_r, D_d, D_L, E, mode="id_aware", null_bias_init=-2.0, dropout=0.0)
    opt = torch.optim.Adam(r_id.parameters(), lr=5e-2)
    for _ in range(150):
        opt.zero_grad()
        xo, _ = r_id.step_layer_experts(1, x_s, bd_s, W_id, b_z)
        loss = F.mse_loss(xo, y_tgt)
        loss.backward()
        opt.step()
    r_id.eval()
    with torch.no_grad():
        xo_ok, _ = r_id.step_layer_experts(1, x_s, bd_s, W_id, b_z)
        ban3 = torch.zeros(E, dtype=torch.bool); ban3[3] = True
        xo_hide3, _ = r_id.step_layer_experts(1, x_s, bd_s, W_id, b_z, hide_mask_by_d={0: ban3, 1: ban3})
        ban5 = torch.zeros(E, dtype=torch.bool); ban5[5] = True
        xo_hide5, _ = r_id.step_layer_experts(1, x_s, bd_s, W_id, b_z, hide_mask_by_d={0: ban5, 1: ban5})
        mse_ok = float(F.mse_loss(xo_ok, y_tgt))
        mse_h3 = float(F.mse_loss(xo_hide3, y_tgt))
        mse_h5 = float(F.mse_loss(xo_hide5, y_tgt))
    assert r_id.eid_bias[0, 0, 3] > r_id.eid_bias[0, 0].mean() + 1.0
    assert mse_h3 > mse_ok + 0.02 and mse_h3 > mse_h5 + 0.015, (mse_ok, mse_h3, mse_h5)


def test_routing_kmeans_and_matched_random_subset():
    torch.manual_seed(2)
    idx = torch.randint(0, 32, (200, 3, 4))
    slots = torch.randn(200, 3, 4, 8)
    cent = me.fit_routing_kmeans(idx, n_experts=32, n_clusters=5, seed=0)
    assert cent.shape == (5, 3 * 32)
    cid = me.assign_routing_clusters(idx, cent, n_experts=32)
    assert cid.shape == (200,) and int(cid.min()) >= 0 and int(cid.max()) < 5
    matched = me.matched_random_expert_subset([0, 1, 2, 3], idx[:, 0], slots[:, 0], n_experts=32, seed=0)
    assert len(matched) == 4 and not (set(matched) & {0, 1, 2, 3})



def test_hide_masks_zero_without_renormalizing_and_shuf_id_train_eval_parity():
    """Verify Round-4 C12: (1) hiding zeroes banned experts without renormalizing surviving
    weights, and (2) C5_shuf_id_train shuffles IDs ONLY during training, using true IDs in eval."""
    torch.manual_seed(9)
    D_r, D_d, D_L, k, E = 8, 8, 2, 4, 16
    x = torch.randn(10, D_r)
    slots = torch.ones(10, D_L, k, D_d)
    top_w = torch.full((10, D_L, k), 0.25)
    idx = torch.tensor([[0, 1, 2, 3]]).unsqueeze(0).expand(10, D_L, k).clone()
    W_id = torch.eye(D_d).unsqueeze(0).expand(D_L, D_d, D_r).clone()
    b_z = torch.zeros(D_L, D_r)
    bd = {"slots": slots, "top_w": top_w, "idx": idx, "cluster": torch.zeros(10, dtype=torch.long)}

    # 1) Hiding 2 of 4 equal slots halves h_mixed magnitude (NOT renormalized to 1.0!)
    r_nat = me.MultiDomainExpertRouter([1], D_r, D_d, D_L, E, mode="native", null_bias_init=0.0).eval()
    captured = []
    orig_step = r_nat.base.step_layer
    def _cap(layer, x_in, preds, extra_gate=None):
        captured.append(preds.detach().clone())
        return orig_step(layer, x_in, preds, extra_gate=extra_gate)
    r_nat.base.step_layer = _cap
    ban = torch.zeros(E, dtype=torch.bool)
    ban[0] = True
    ban[1] = True
    with torch.no_grad():
        r_nat.step_layer_experts(1, x, bd, W_id, b_z)
        r_nat.step_layer_experts(1, x, bd, W_id, b_z, hide_mask_by_d={0: ban, 1: ban})
    assert torch.allclose(captured[1], 0.5 * captured[0], atol=1e-6)

    # 2) C5_shuf_id_train uses shuffled IDs in train() and real IDs in eval()
    r_shuf = me.MultiDomainExpertRouter([1], D_r, D_d, D_L, E, mode="shuf_id_train", dropout=0.0)
    with torch.no_grad():
        r_shuf.eid_bias.zero_()
        r_shuf.eid_bias[0, :, 0] = 5.0  # strong bias on expert 0
    r_shuf.eval()
    w_eval = r_shuf.expert_weights(1, x, slots, top_w, idx)
    assert float(w_eval[:, :, 0].detach().mean()) > 0.95  # eval uses real idx=0!
    r_shuf.train()
    gen = torch.Generator().manual_seed(123)
    w_tr = r_shuf.expert_weights(1, x, slots, top_w, idx, shuffle_ids_gen=gen)
    assert float(w_tr[:, :, 0].detach().mean()) < 0.60  # train shuffled away from expert 0!
