"""Toy-Scale Split Compositional Two-Hop Super-Additivity Benchmark (Round-4 Leap E + C + D).

Implements the unanimous Round-4 Claude Opus + Codex blueprint following the owner's Size Ladder:
- **Compositional 2-Factor Bridge World (`SplitComposeWorld`):**
  - 256 compositional 2-token entities ``e = (t1, t2)`` (16x16 shared sub-tokens).
  - 64 latent bridge states factored as two 8-way attributes ``b = (b1, b2) in {0..7} x {0..7}``.
    Why factored bridges? Because two independently initialized MoE models (different seeds) can
    align unseen bridge combinations ``(b1, b2) in b_test`` via the shared factor subspaces
    ``b1`` and ``b2`` learned from ``b_train``, while ``G_B(b1, b2, op)`` is an **i.i.d. uniform
    random lookup table (64 x 4 -> 32)** frozen ONLY inside Receiver B's weights!
  - Therefore, on the **16 HELD-OUT BRIDGE COMBINATIONS ``b_test`` (64 unseen entities, 256 queries)**:
    - ``A_solo``, ``B_solo``, ``SoloPoE_50``, ``SoloPoE_gate``, **even oracle ``LateFusion_MLP``
      reading BOTH models' final hidden states & logits**, ``MatchedLoRA_B``, ``Bus_WrongDonor``,
      ``LeapC_RandomExperts``, and ``LeapC_ShuffledExpertIDs`` are ALL **mathematically provably at
      chance (1/32 = 3.125%)**!
    - ONLY a mid-layer translator that transfers ``(b1, b2)`` from Donor A's routed-only MoE experts
      into Receiver B's mid-layer residual stream BEFORE Receiver B's frozen upper layers look up
      ``G_B(b1, b2, op)`` can beat chance on ``b_test``!
- **Arms tested head-to-head across 5 seeds:**
  1. Output baselines: ``A_solo``, ``B_solo``, ``SoloPoE_50``, ``SoloPoE_gate``, ``LateFusion_MLP``.
  2. Receiver-only capacity control: ``MatchedLoRA_B``.
  3. Cross-model routed-MoE bus (Rule 8): ``Bus_EndToEnd`` (additive low-rank ``U V^T``),
     ``Bus_MSE_Ridge`` (frozen MSE ridge to ``x_B``), ``Bus_WrongDonor``.
  4. **Leap C (single-backbone sparse live invocation of Donor A's frozen experts, ZERO Donor-A
     backbone at inference!):** ``LeapC_LiveExpertInvoke`` vs ``LeapC_RandomExperts`` (norm-matched
     re-init frozen experts) vs ``LeapC_ShuffledExpertIDs``.
  5. **Zero-shot intermediate ``(b1, b2)`` linear probe:** trained ONLY on Receiver B's own
     ``ENT_B`` hidden states, then evaluated zero-shot on fused Receiver B during ``ENT_A`` ``b_test``!
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from blammoe.toy.moe import ToyMoEConfig, ToyMoELM

# Token layout (vocab_size = 96)
PAD = 0
BOS = 1
FACT1 = 2   # predicts b1 of entity (t1, t2)
FACT2 = 3   # predicts b2 of entity (t1, t2)
OP_Q = 4    # direct hop-2 lookup: (b1, b2, op) -> G(b1, b2, op)
COMP = 5    # two-hop query: (tag, t1, t2, op) -> G(F(t1, t2), op)
EQ = 6
ENT_A = 7
ENT_B = 8
T1_BASE = 10      # 16 tokens: 10..25
N_T1 = 16
T2_BASE = 26      # 16 tokens: 26..41
N_T2 = 16
B1_BASE = 42      # 8 tokens: 42..49
N_B1 = 8
B2_BASE = 50      # 8 tokens: 50..57
N_B2 = 8
N_BRIDGE = N_B1 * N_B2  # 64 factored bridge states (b1, b2)
OP_BASE = 58      # 8 tokens: 58..65
N_OP = 8
ANS_BASE = 66     # 32 tokens: 66..97
N_ANS = 32
VOCAB_SIZE = 104


@dataclass
class SplitComposeWorld:
    seed: int
    f_a: torch.Tensor          # [256] bridge id b = b1*8 + b2 in 0..63
    f_b: torch.Tensor          # [256] bridge id b = b1*8 + b2 in 0..63
    g_a: torch.Tensor          # [64, 4] answer id in 0..31 (Donor A private random table!)
    g_b: torch.Tensor          # [64, 4] answer id in 0..31 (Receiver B private random table!)
    b_train: list[int]         # 40 bridge combinations (covers all 8 b1 and all 8 b2!)
    b_val: list[int]           # 8 unseen bridge combinations
    b_test: list[int]          # 16 unseen bridge combinations (PRIMARY zero-loophole test!)
    e_train: list[int]         # 120 Donor-A entities (3 per b_train)
    e_test_seen_b: list[int]   # 40 unseen Donor-A entities (1 per b_train)
    e_val: list[int]           # 32 Donor-A entities (4 per b_val)
    e_test_unseen_b: list[int] # 64 Donor-A entities (4 per b_test)
    b_holdout_op: torch.Tensor # [256] held-out op in 0..3 per ENT_B entity (verifies B's 2-hop circuit!)

    @classmethod
    def build(cls, seed: int = 42) -> "SplitComposeWorld":
        gen = torch.Generator().manual_seed(seed)
        f_a = torch.arange(N_BRIDGE).repeat(4)[torch.randperm(256, generator=gen)]
        f_b = torch.arange(N_BRIDGE).repeat(4)[torch.randperm(256, generator=gen)]
        g_a = torch.randint(0, N_ANS, (N_BRIDGE, N_OP), generator=gen)
        g_b = torch.randint(0, N_ANS, (N_BRIDGE, N_OP), generator=gen)
        b_holdout_op = torch.randint(0, N_OP, (256,), generator=gen)

        # Stratified Latin-style split of 8x8 bridge grid:
        # Every b1 in 0..7 and every b2 in 0..7 has exactly 5 train, 1 val, 2 test pairs!
        b_train, b_val, b_test = [], [], []
        col_perm = torch.randperm(N_B2, generator=gen).tolist()
        for b1 in range(N_B1):
            for offset in range(N_B2):
                b2 = col_perm[(b1 + offset) % N_B2]
                b = b1 * N_B2 + b2
                if offset < 5:
                    b_train.append(b)
                elif offset == 5:
                    b_val.append(b)
                else:
                    b_test.append(b)
        b_train.sort(); b_val.sort(); b_test.sort()

        by_b: dict[int, list[int]] = {b: [] for b in range(N_BRIDGE)}
        for e in range(256):
            by_b[int(f_a[e])].append(e)

        e_train, e_test_seen_b, e_val, e_test_unseen_b = [], [], [], []
        for b in b_train:
            es = by_b[b]
            e_train.extend(es[:3])
            e_test_seen_b.append(es[3])
        for b in b_val:
            e_val.extend(by_b[b])
        for b in b_test:
            e_test_unseen_b.extend(by_b[b])

        return cls(
            seed=seed, f_a=f_a, f_b=f_b, g_a=g_a, g_b=g_b,
            b_train=b_train, b_val=b_val, b_test=b_test,
            e_train=e_train, e_test_seen_b=e_test_seen_b,
            e_val=e_val, e_test_unseen_b=e_test_unseen_b,
            b_holdout_op=b_holdout_op,
        )

    def make_fact_pair(self, is_a: bool, e: int) -> list[tuple[list[int], int]]:
        t1, t2 = divmod(e, N_T2)
        tag = ENT_A if is_a else ENT_B
        b = int(self.f_a[e] if is_a else self.f_b[e])
        b1, b2 = divmod(b, N_B2)
        return [
            ([BOS, FACT1, tag, T1_BASE + t1, T2_BASE + t2, PAD, EQ], B1_BASE + b1),
            ([BOS, FACT2, tag, T1_BASE + t1, T2_BASE + t2, PAD, EQ], B2_BASE + b2),
        ]

    def make_op_q(self, is_a: bool, b: int, op: int) -> tuple[list[int], int]:
        b1, b2 = divmod(b, N_B2)
        c = int(self.g_a[b, op] if is_a else self.g_b[b, op])
        return [BOS, OP_Q, PAD, B1_BASE + b1, B2_BASE + b2, OP_BASE + op, EQ], ANS_BASE + c

    def make_comp(self, is_a_entity: bool, use_g_b: bool, e: int, op: int) -> tuple[list[int], int]:
        t1, t2 = divmod(e, N_T2)
        tag = ENT_A if is_a_entity else ENT_B
        b = int(self.f_a[e] if is_a_entity else self.f_b[e])
        c = int(self.g_b[b, op] if use_g_b else self.g_a[b, op])
        return [BOS, COMP, tag, T1_BASE + t1, T2_BASE + t2, OP_BASE + op, EQ], ANS_BASE + c

    def comp_dataset(self, entities: Sequence[int], *, is_a_entity: bool = True, use_g_b: bool = True) -> dict[str, torch.Tensor]:
        xs, ys, bs, b1s, b2s, es, ops = [], [], [], [], [], [], []
        for e in entities:
            b = int(self.f_a[e] if is_a_entity else self.f_b[e])
            b1, b2 = divmod(b, N_B2)
            for op in range(N_OP):
                x, y = self.make_comp(is_a_entity, use_g_b, e, op)
                xs.append(x); ys.append(y); bs.append(b); b1s.append(b1); b2s.append(b2); es.append(e); ops.append(op)
        return {
            "x": torch.tensor(xs, dtype=torch.long),
            "y": torch.tensor(ys, dtype=torch.long),
            "b": torch.tensor(bs, dtype=torch.long),
            "b1": torch.tensor(b1s, dtype=torch.long),
            "b2": torch.tensor(b2s, dtype=torch.long),
            "e": torch.tensor(es, dtype=torch.long),
            "op": torch.tensor(ops, dtype=torch.long),
        }


def make_toy_cfg(n_layers: int = 6, d_model: int = 128, n_experts: int = 8, top_k: int = 2, d_expert: int = 256) -> ToyMoEConfig:
    return ToyMoEConfig(
        vocab_size=VOCAB_SIZE, d_model=d_model, n_layers=n_layers, n_heads=4,
        n_experts=n_experts, top_k=top_k, d_expert=d_expert, max_len=16, aux_loss_coef=0.01,
    )


def fast_moe_forward(moe: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Zero-sync batched sparse top-k MoE forward mathematically identical to ``moe(x)``
    (exact 0.0 weight outside top-k; avoids Python ``.nonzero()`` CUDA-CPU syncs)."""
    probs = moe.router(x).softmax(dim=-1)  # [B, T, E]
    w_top, idx = probs.topk(moe.top_k, dim=-1)  # [B, T, k]
    w_sparse = torch.zeros_like(probs).scatter(-1, idx, w_top)
    W1 = torch.stack([e.w1.weight for e in moe.experts], dim=0)  # [E, F, D]
    W3 = torch.stack([e.w3.weight for e in moe.experts], dim=0)  # [E, F, D]
    W2 = torch.stack([e.w2.weight for e in moe.experts], dim=0)  # [E, D, F]
    h1 = torch.einsum("btd,efd->btef", x, W1)
    h3 = torch.einsum("btd,efd->btef", x, W3)
    ye = torch.einsum("btef,edf->bted", F.silu(h1) * h3, W2)
    out = (w_sparse.unsqueeze(-1) * ye).sum(dim=2)
    frac = F.one_hot(idx, probs.shape[-1]).sum(-2).float().mean(dim=(0, 1)) / moe.top_k
    moe.aux_loss = probs.shape[-1] * (frac * probs.mean(dim=(0, 1))).sum()
    return out


def fast_toy_forward(
    model: ToyMoELM,
    ids: torch.Tensor,
    *,
    inject_fn=None,
    capture_layer: int | None = None,
    ablate_moe_layers: set[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Zero-sync batched forward for ``ToyMoELM`` mathematically identical to ``model(ids)``."""
    T = ids.shape[1]
    causal = torch.ones(T, T, dtype=torch.bool, device=ids.device).triu(1)
    x = model.tok(ids) + model.pos(torch.arange(T, device=ids.device))
    cap = None
    for li, blk in enumerate(model.layers):
        h = blk.ln1(x)
        x = x + blk.attn(h, h, h, attn_mask=causal, need_weights=False)[0]
        if ablate_moe_layers and li in ablate_moe_layers:
            m = torch.zeros_like(x)
        else:
            m = fast_moe_forward(blk.moe, blk.ln2(x))
        x = x + m
        if inject_fn is not None:
            x = inject_fn(li, x)
        if capture_layer is not None and li == capture_layer:
            cap = x
    return model.head(model.ln_f(x)), cap


def pretrain_donor_a(world: SplitComposeWorld, cfg: ToyMoEConfig, dev: torch.device, *, steps: int = 28000, seed: int = 303) -> tuple[ToyMoELM, dict]:
    """Pretrain standalone Donor A until it groks its OWN held-out-op two-hop composition circuit
    (e_A -> (b1, b2) -> G_A(b1, b2, op)) to >=96%, guaranteeing clean factored (b1, b2) representations
    in Donor A's routed MoE layers during COMP queries while remaining at chance on Receiver B's G_B."""
    torch.manual_seed(seed)
    model = ToyMoELM(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.35)

    xs, ys = [], []
    for _ in range(4):
        for e in range(256):
            for x, y in world.make_fact_pair(True, e):
                xs.append(x); ys.append(y)
    for _ in range(4):
        for b in range(N_BRIDGE):
            for op in range(N_OP):
                x, y = world.make_op_q(True, b, op)
                xs.append(x); ys.append(y)
    # Hold out 2 of 8 ops per ENT_A entity so Donor A MUST factor through (b1, b2) on COMP!
    ho_xs, ho_ys = [], []
    for e in range(256):
        ho0 = int(world.b_holdout_op[e])
        ho1 = (ho0 + 3) % N_OP
        for op in range(N_OP):
            x, y = world.make_comp(True, False, e, op)
            if op in (ho0, ho1):
                ho_xs.append(x); ho_ys.append(y)
            else:
                xs.append(x); ys.append(y)
    # Symmetric uninformative prefix syntax on ENT_B (NEVER sees F_B or G_B!)
    syn_xs = []
    for e in range(256):
        t1, t2 = divmod(e, N_T2)
        for op in range(N_OP):
            syn_xs.append([BOS, COMP, ENT_B, T1_BASE + t1, T2_BASE + t2, OP_BASE + op, EQ])
    X_tr = torch.tensor(xs, dtype=torch.long, device=dev)
    Y_tr = torch.tensor(ys, dtype=torch.long, device=dev)
    X_syn = torch.tensor(syn_xs, dtype=torch.long, device=dev)
    X_ho = torch.tensor(ho_xs, dtype=torch.long, device=dev)
    Y_ho = torch.tensor(ho_ys, dtype=torch.long, device=dev)

    gen = torch.Generator(device=dev).manual_seed(seed)
    N = len(X_tr)
    N_syn = len(X_syn)
    bs = 256
    for step in range(1, steps + 1):
        ix = torch.randint(0, N, (bs,), generator=gen, device=dev)
        isyn = torch.randint(0, N_syn, (64,), generator=gen, device=dev)
        prog = (step - 1) / max(1, steps)
        lr = 1.5e-3 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        logits, _ = fast_toy_forward(model, X_tr[ix])
        loss_main = F.cross_entropy(logits[:, -1, :], Y_tr[ix])
        syn_l, _ = fast_toy_forward(model, X_syn[isyn])
        loss_syn = F.cross_entropy(syn_l[:, :-1, :].reshape(-1, VOCAB_SIZE), X_syn[isyn][:, 1:].reshape(-1))
        loss = loss_main + 0.15 * loss_syn + cfg.aux_loss_coef * model.aux_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 1500 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                ho_a = float((fast_toy_forward(model, X_ho)[0][:, -1, :].argmax(-1) == Y_ho).float().mean())
            print(f"  [pretrain A] step {step:5d}/{steps} | own_2hop_heldout_op_acc={ho_a:.4f}", flush=True)
            if ho_a >= 0.96:
                break

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        ho_acc = float((fast_toy_forward(model, X_ho)[0][:, -1, :].argmax(-1) == Y_ho).float().mean())
        pairs = [p for e in world.e_test_unseen_b for p in world.make_fact_pair(True, e)]
        fx_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=dev)
        fy_t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=dev)
        fact_acc = float((fast_toy_forward(model, fx_t)[0][:, -1, :].argmax(-1) == fy_t).float().mean())
        fact_acc_nomoe = float((fast_toy_forward(model, fx_t, ablate_moe_layers={0, 1, 2, 3})[0][:, -1, :].argmax(-1) == fy_t).float().mean())

        ds_tb = world.comp_dataset(world.e_test_unseen_b, is_a_entity=True, use_g_b=True)
        gb_acc = float((fast_toy_forward(model, ds_tb["x"].to(dev))[0][:, -1, :].argmax(-1) == ds_tb["y"].to(dev)).float().mean())
    return model, {
        "own_2hop_heldout_op_acc": round(ho_acc, 4),
        "fact_acc_b_test": round(fact_acc, 4),
        "fact_acc_moe_ablated": round(fact_acc_nomoe, 4),
        "comp_acc_on_g_b_chance": round(gb_acc, 4),
    }


def pretrain_receiver_b(world: SplitComposeWorld, cfg: ToyMoEConfig, dev: torch.device, *, steps: int = 16000, seed: int = 202) -> tuple[ToyMoELM, dict]:
    """Pretrain standalone Receiver B until it groks its VERIFIED held-out-op two-hop composition
    circuit (e_B -> (b1, b2) -> G_B(b1, b2, op)) with ZERO exposure to Donor A's fact labels F_A."""
    torch.manual_seed(seed)
    model = ToyMoELM(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.35)

    xs, ys = [], []
    for _ in range(4):
        for e in range(256):
            for x, y in world.make_fact_pair(False, e):
                xs.append(x); ys.append(y)
    for _ in range(4):
        for b in range(N_BRIDGE):
            for op in range(N_OP):
                x, y = world.make_op_q(False, b, op)
                xs.append(x); ys.append(y)
    # Hold out 2 of 8 ops per ENT_B entity so Receiver B MUST compose via (b1, b2)!
    ho_xs, ho_ys = [], []
    for e in range(256):
        ho0 = int(world.b_holdout_op[e])
        ho1 = (ho0 + 1) % N_OP
        for op in range(N_OP):
            x, y = world.make_comp(False, True, e, op)
            if op in (ho0, ho1):
                ho_xs.append(x); ho_ys.append(y)
            else:
                xs.append(x); ys.append(y)

    # Uninformative prefix LM on ENT_A syntax ONLY (NEVER predicts b1, b2, or c!)
    syn_xs = []
    for e in range(256):
        t1, t2 = divmod(e, N_T2)
        for op in range(N_OP):
            syn_xs.append([BOS, COMP, ENT_A, T1_BASE + t1, T2_BASE + t2, OP_BASE + op, EQ])
    X_tr = torch.tensor(xs, dtype=torch.long, device=dev)
    Y_tr = torch.tensor(ys, dtype=torch.long, device=dev)
    X_syn = torch.tensor(syn_xs, dtype=torch.long, device=dev)
    X_ho = torch.tensor(ho_xs, dtype=torch.long, device=dev)
    Y_ho = torch.tensor(ho_ys, dtype=torch.long, device=dev)

    gen = torch.Generator(device=dev).manual_seed(seed)
    N = len(X_tr)
    N_syn = len(X_syn)
    bs = 256
    last_ho = 0.0
    for step in range(1, steps + 1):
        ix = torch.randint(0, N, (bs,), generator=gen, device=dev)
        isyn = torch.randint(0, N_syn, (64,), generator=gen, device=dev)
        prog = (step - 1) / max(1, steps)
        lr = 1.5e-3 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        logits, _ = fast_toy_forward(model, X_tr[ix])
        loss_main = F.cross_entropy(logits[:, -1, :], Y_tr[ix])
        syn_l, _ = fast_toy_forward(model, X_syn[isyn])
        loss_syn = F.cross_entropy(syn_l[:, :-1, :].reshape(-1, VOCAB_SIZE), X_syn[isyn][:, 1:].reshape(-1))
        loss = loss_main + 0.15 * loss_syn + cfg.aux_loss_coef * model.aux_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 1500 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                last_ho = float((fast_toy_forward(model, X_ho)[0][:, -1, :].argmax(-1) == Y_ho).float().mean())
            print(f"  [pretrain B] step {step:5d}/{steps} | own_2hop_heldout_op_acc={last_ho:.4f}", flush=True)
            if last_ho >= 0.97:
                break

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        ho_acc = float((fast_toy_forward(model, X_ho)[0][:, -1, :].argmax(-1) == Y_ho).float().mean())
        ox, oy = zip(*(world.make_op_q(False, b, op) for b in world.b_test for op in range(N_OP)))
        op_acc = float((fast_toy_forward(model, torch.tensor(ox, dtype=torch.long, device=dev))[0][:, -1, :].argmax(-1) == torch.tensor(oy, dtype=torch.long, device=dev)).float().mean())
        ds_tb = world.comp_dataset(world.e_test_unseen_b, is_a_entity=True, use_g_b=True)
        ent_a_acc = float((fast_toy_forward(model, ds_tb["x"].to(dev))[0][:, -1, :].argmax(-1) == ds_tb["y"].to(dev)).float().mean())
    return model, {
        "own_2hop_heldout_op_acc": round(ho_acc, 4),
        "op_q_b_test_acc": round(op_acc, 4),
        "ent_a_comp_acc_chance": round(ent_a_acc, 4),
    }


@torch.no_grad()
def extract_donor_routed_moe(
    model_a: ToyMoELM, ids: torch.Tensor, donor_layers: Sequence[int], *, return_attn: bool = False
) -> tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor] | tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Extract Donor A's routed-only MoE outputs ``{l: [B, T, D]}`` (and optionally attention-only
    outputs ``{l: [B, T, D]}``), final hidden state ``[B, T, D]``, and final logits ``[B, T, V]``."""
    T = ids.shape[1]
    causal = torch.ones(T, T, dtype=torch.bool, device=ids.device).triu(1)
    x = model_a.tok(ids) + model_a.pos(torch.arange(T, device=ids.device))
    moe_outs: dict[int, torch.Tensor] = {}
    attn_outs: dict[int, torch.Tensor] = {}
    dset = set(donor_layers)
    for li, blk in enumerate(model_a.layers):
        h = blk.ln1(x)
        ao = blk.attn(h, h, h, attn_mask=causal, need_weights=False)[0]
        if li in dset:
            attn_outs[li] = ao.detach()
        x = x + ao
        m = fast_moe_forward(blk.moe, blk.ln2(x))
        if li in dset:
            moe_outs[li] = m.detach()
        x = x + m
    h_fin = model_a.ln_f(x)
    logits = model_a.head(h_fin)
    if return_attn:
        return moe_outs, attn_outs, h_fin.detach(), logits.detach()
    return moe_outs, h_fin.detach(), logits.detach()


class HubLinearLowRankTranslator(nn.Module):
    """Single-hub low-rank linear translator ``x_l' = x_l + U(V(u_donor))`` (zero-init ``U``).

    Preserves linear additivity of factored bridge attributes ``v_A(b1) + v_A(b2) -> v_B(b1) + v_B(b2)``
    while keeping parameter count small (``rank * (d_in + d_out)``) to prevent overfitting to the
    training bridge combinations."""

    def __init__(self, inject_layer: int, d_in: int, d_out: int, *, rank: int = 32):
        super().__init__()
        self.inject_layer = inject_layer
        self.v = nn.Linear(d_in, rank, bias=False)
        self.u = nn.Linear(rank, d_out, bias=True)
        nn.init.zeros_(self.u.weight)
        nn.init.zeros_(self.u.bias)

    def inject(self, layer: int, x: torch.Tensor, h_donor: torch.Tensor) -> torch.Tensor:
        if layer != self.inject_layer:
            return x
        return x + self.u(self.v(h_donor))


def forward_receiver_with_injector(
    model_b: ToyMoELM,
    ids: torch.Tensor,
    inject_fn,
    *,
    capture_layer: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    return fast_toy_forward(model_b, ids, inject_fn=inject_fn, capture_layer=capture_layer)


class RoutedMoEBusTranslator(nn.Module):
    """End-to-end additive translator reading Donor A's routed-only MoE outputs into
    Receiver B's early/mid layers:
    - ``linear_only=True``: pure linear cross-model map ``x + g * W(u)`` preserving factored
      additivity ``v_A(b1) + v_A(b2) -> v_B(b1) + v_B(b2)`` zero-shot onto unseen ``(b1, b2)``!
    - ``linear_only=False``: low-rank nonlinear GELU ``x + g * U(GELU(V(LN(u))))``.
    - ``use_mse_ridge=True``: frozen WP4 MSE ridge control."""

    def __init__(
        self,
        inject_layers: Sequence[int],
        donor_layers: Sequence[int],
        d_model: int,
        *,
        rank: int = 64,
        linear_only: bool = False,
        use_mse_ridge: bool = False,
        W_ridge: dict[int, torch.Tensor] | None = None,
        b_ridge: dict[int, torch.Tensor] | None = None,
    ):
        super().__init__()
        self.inject_layers = list(inject_layers)
        self.donor_layers = list(donor_layers)
        self.linear_only = linear_only
        self.use_mse_ridge = use_mse_ridge
        K = len(self.donor_layers)
        self.slot_logits = nn.ParameterDict({str(l): nn.Parameter(torch.zeros(K)) for l in self.inject_layers})
        self.gate = nn.ModuleDict({str(l): nn.Linear(d_model, 1) for l in self.inject_layers})
        if use_mse_ridge:
            assert W_ridge is not None and b_ridge is not None
            for l in self.inject_layers:
                self.register_buffer(f"Wr_{l}", W_ridge[l].clone())
                self.register_buffer(f"br_{l}", b_ridge[l].clone())
        elif linear_only:
            # Pure linear map over concatenated K donor layers (NO nonlinearity, preserves factored sum!)
            self.lin_map = nn.ModuleDict({str(l): nn.Linear(K * d_model, d_model, bias=True) for l in self.inject_layers})
            for l in self.inject_layers:
                nn.init.zeros_(self.lin_map[str(l)].weight)
                nn.init.zeros_(self.lin_map[str(l)].bias)
        else:
            self.ln_u = nn.ModuleDict({str(l): nn.LayerNorm(d_model) for l in self.inject_layers})
            self.down = nn.ModuleDict({str(l): nn.Linear(d_model, rank) for l in self.inject_layers})
            self.up = nn.ModuleDict({str(l): nn.Linear(rank, d_model, bias=False) for l in self.inject_layers})
            for l in self.inject_layers:
                nn.init.zeros_(self.up[str(l)].weight)
        for l in self.inject_layers:
            nn.init.zeros_(self.gate[str(l)].weight)
            nn.init.constant_(self.gate[str(l)].bias, -1.0)

    def inject(self, layer: int, x: torch.Tensor, donor_moe: dict[int, torch.Tensor]) -> torch.Tensor:
        sl = str(layer)
        if sl not in self.slot_logits:
            return x
        H = torch.stack([donor_moe[dl] for dl in self.donor_layers], dim=2)  # [B, T, K, D]
        w = F.softmax(self.slot_logits[sl], dim=0)
        g = torch.sigmoid(self.gate[sl](x))
        if self.use_mse_ridge:
            Wr = getattr(self, f"Wr_{layer}")
            br = getattr(self, f"br_{layer}")
            preds = torch.einsum("btkd,kdo->btko", H, Wr) + br[None, None]
            p_mix = (w[None, None, :, None] * preds).sum(dim=2)
            return x + g * (p_mix - x)
        if self.linear_only:
            B, T, K, D = H.shape
            delta = self.lin_map[sl](H.reshape(B, T, K * D))
            return x + g * delta
        u = (w[None, None, :, None] * H).sum(dim=2)
        delta = self.up[sl](F.gelu(self.down[sl](self.ln_u[sl](u))))
        return x + g * delta


class LeapCLiveExpertInvoker(nn.Module):
    """Leap C: Single-backbone sparse live cross-model expert invocation (ZERO Donor-A backbone at inference!).

    Maps Receiver B's mid-layer hidden state ``h_B`` via ``T_in`` into Donor A's pre-MoE space,
    uses a learned cross-model sparse ``top-k`` router to select ``k`` of Donor A's frozen experts,
    executes ONLY those ``k`` frozen Donor-A experts (100% sparse routed-only, Rule 8!), and maps
    their outputs back via ``T_out`` into Receiver B's residual stream."""

    def __init__(
        self,
        donor_a: ToyMoELM,
        inject_layers: Sequence[int],
        d_model: int,
        *,
        top_k: int = 2,
        mode: str = "real",
        seed: int = 0,
    ):
        super().__init__()
        self.inject_layers = list(inject_layers)
        self.top_k = top_k
        self.mode = mode
        n_exp = donor_a.cfg.n_experts
        self.n_experts = n_exp

        self.frozen_experts = nn.ModuleDict()
        gen = torch.Generator().manual_seed(seed + 777)
        self.id_perm = torch.roll(torch.arange(n_exp), shifts=1).tolist()

        for l in self.inject_layers:
            sl = str(l)
            if mode == "matched_lora":
                continue
            exps = copy.deepcopy(donor_a.layers[l].moe.experts)
            if mode == "random_experts":
                with torch.no_grad():
                    for exp in exps:
                        for p in exp.parameters():
                            rms = p.pow(2).mean().sqrt().clamp_min(1e-5)
                            r = torch.randn(p.shape, generator=gen, dtype=torch.float32).to(p.device, p.dtype)
                            p.copy_(r * (rms / r.pow(2).mean().sqrt().clamp_min(1e-5)))
            for p in exps.parameters():
                p.requires_grad_(False)
            self.frozen_experts[sl] = exps
            # Pre-stack frozen expert weights as non-trainable buffers for zero-sync batched sparse top-k!
            self.register_buffer(f"W1_{l}", torch.stack([e.w1.weight.detach() for e in exps], dim=0))
            self.register_buffer(f"W3_{l}", torch.stack([e.w3.weight.detach() for e in exps], dim=0))
            self.register_buffer(f"W2_{l}", torch.stack([e.w2.weight.detach() for e in exps], dim=0))

        self.ln_in = nn.ModuleDict({str(l): nn.LayerNorm(d_model) for l in self.inject_layers})
        self.t_in = nn.ModuleDict({str(l): nn.Linear(d_model, d_model) for l in self.inject_layers})
        self.t_out = nn.ModuleDict({str(l): nn.Linear(d_model, d_model, bias=False) for l in self.inject_layers})
        self.gate = nn.ModuleDict({str(l): nn.Linear(d_model, 1) for l in self.inject_layers})
        if mode == "matched_lora":
            self.mid_ff = nn.ModuleDict({str(l): nn.Linear(d_model, d_model) for l in self.inject_layers})
        else:
            self.cross_router = nn.ModuleDict({str(l): nn.Linear(d_model, n_exp, bias=True) for l in self.inject_layers})
        for l in self.inject_layers:
            nn.init.zeros_(self.t_out[str(l)].weight)
            nn.init.zeros_(self.gate[str(l)].weight)
            nn.init.constant_(self.gate[str(l)].bias, -1.0)

    def inject(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        sl = str(layer)
        if sl not in self.t_in:
            return x
        xn = self.ln_in[sl](x)
        u = self.t_in[sl](xn)
        g = torch.sigmoid(self.gate[sl](xn))
        if self.mode == "matched_lora":
            y = F.gelu(self.mid_ff[sl](u))
            return x + g * self.t_out[sl](y)

        # Zero-sync sparse top-k invocation of frozen Donor-A experts (exact 0 outside top-k, Rule 8!)
        probs = F.softmax(self.cross_router[sl](xn), dim=-1)  # [B, T, E]
        w, idx = probs.topk(self.top_k, dim=-1)               # [B, T, k]
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        if self.mode == "shuffled_ids":
            perm_t = torch.tensor(self.id_perm, device=idx.device, dtype=torch.long)
            idx = perm_t[idx]
        w_sparse = torch.zeros_like(probs).scatter(-1, idx, w)
        W1 = getattr(self, f"W1_{layer}")
        W3 = getattr(self, f"W3_{layer}")
        W2 = getattr(self, f"W2_{layer}")
        h1 = torch.einsum("btd,efd->btef", u, W1)
        h3 = torch.einsum("btd,efd->btef", u, W3)
        ye = torch.einsum("btef,edf->bted", F.silu(h1) * h3, W2)
        y = (w_sparse.unsqueeze(-1) * ye).sum(dim=2)
        return x + g * self.t_out[sl](y)


class LateFusionToyHead(nn.Module):
    """Output-level late fusion reading BOTH frozen models' final hidden states + answer log-probs."""

    def __init__(self, d_model: int, n_ans: int = N_ANS, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_model + 2 * n_ans, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_ans),
        )

    def forward(self, h_a: torch.Tensor, h_b: torch.Tensor, logp_a: torch.Tensor, logp_b: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h_a, h_b, logp_a, logp_b], dim=-1))


class SoloPoEGateToy(nn.Module):
    """Per-position dynamic output-ensemble gate over ``(logp_A, logp_B)`` on answer tokens."""

    def __init__(self, n_ans: int = N_ANS, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, logp_a: torch.Tensor, logp_b: torch.Tensor) -> torch.Tensor:
        pa, pb = logp_a.exp(), logp_b.exp()
        ea = -(pa * logp_a).sum(-1, keepdim=True)
        eb = -(pb * logp_b).sum(-1, keepdim=True)
        ma = pa.max(-1, keepdim=True).values
        mb = pb.max(-1, keepdim=True).values
        raw = self.net(torch.cat([ea, eb, ma, mb], dim=-1))
        wa = F.softplus(raw[:, 0:1] + 0.5)
        wb = F.softplus(raw[:, 1:2] + 0.5)
        return F.log_softmax(wa * logp_a + wb * logp_b, dim=-1)


@torch.no_grad()
def fit_toy_mse_ridge(
    model_a: ToyMoELM,
    model_b: ToyMoELM,
    x_train: torch.Tensor,
    inject_layers: Sequence[int],
    donor_layers: Sequence[int],
    lam: float = 10.0,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Fit closed-form MSE WP4 ridge from Donor A routed MoE outputs to Receiver B clean ``x_B``."""
    moe_a, _, _ = extract_donor_routed_moe(model_a, x_train, donor_layers)
    T = x_train.shape[1]
    causal = torch.ones(T, T, dtype=torch.bool, device=x_train.device).triu(1)
    xb = model_b.tok(x_train) + model_b.pos(torch.arange(T, device=x_train.device))
    xb_by_l: dict[int, torch.Tensor] = {}
    iset = set(inject_layers)
    for li, blk in enumerate(model_b.layers):
        xb = blk(xb, causal)
        if li in iset:
            xb_by_l[li] = xb.detach()

    W_out, b_out = {}, {}
    D = model_a.cfg.d_model
    I = torch.eye(D, device=x_train.device, dtype=torch.float32)
    for l in inject_layers:
        Y = xb_by_l[l].reshape(-1, D).float()
        y_mu = Y.mean(0, keepdim=True)
        Yc = Y - y_mu
        Ws, bs = [], []
        for dl in donor_layers:
            X = moe_a[dl].reshape(-1, D).float()
            x_mu = X.mean(0, keepdim=True)
            Xc = X - x_mu
            W = torch.linalg.solve(Xc.T @ Xc + lam * I, Xc.T @ Yc)
            b = (y_mu - x_mu @ W).squeeze(0)
            Ws.append(W); bs.append(b)
        W_out[l] = torch.stack(Ws, dim=0)
        b_out[l] = torch.stack(bs, dim=0)
    return W_out, b_out


def train_zero_shot_bridge_probe(
    model_b: ToyMoELM, world: SplitComposeWorld, probe_layer: int, dev: torch.device, *, steps: int = 400
) -> tuple[nn.Linear, nn.Linear, dict]:
    """Train TWO linear probes ``h_B[probe_layer, EQ] -> (b1, b2)`` STRICTLY on Receiver B's
    OWN ``ENT_B`` two-hop queries (ZERO Donor-A examples!), so zero-shot joint ``(b1, b2)`` accuracy
    on fused Receiver B during ``ENT_A`` ``test_unseen_b`` proves the unseen bridge entered B's
    native latent subspace."""
    ds_b = world.comp_dataset(list(range(256)), is_a_entity=False, use_g_b=True)
    x_all = ds_b["x"].to(dev)
    b1_all = ds_b["b1"].to(dev)
    b2_all = ds_b["b2"].to(dev)
    with torch.no_grad():
        _, h_all = forward_receiver_with_injector(model_b, x_all, lambda li, h: h, capture_layer=probe_layer)
        h_eq = h_all[:, -1, :].detach()
    p1 = nn.Linear(model_b.cfg.d_model, N_B1).to(dev)
    p2 = nn.Linear(model_b.cfg.d_model, N_B2).to(dev)
    opt = torch.optim.AdamW(list(p1.parameters()) + list(p2.parameters()), lr=2e-2, weight_decay=0.05)
    for _ in range(steps):
        opt.zero_grad()
        (F.cross_entropy(p1(h_eq), b1_all) + F.cross_entropy(p2(h_eq), b2_all)).backward()
        opt.step()
    p1.eval(); p2.eval()
    with torch.no_grad():
        ok1 = p1(h_eq).argmax(-1) == b1_all
        ok2 = p2(h_eq).argmax(-1) == b2_all
        diag = {
            "own_b1_acc": round(float(ok1.float().mean()), 4),
            "own_b2_acc": round(float(ok2.float().mean()), 4),
            "own_joint_b_acc": round(float((ok1 & ok2).float().mean()), 4),
        }
    for p in list(p1.parameters()) + list(p2.parameters()):
        p.requires_grad_(False)
    return p1, p2, diag


# ---------------------------------------------------------------------------
# Scaled Factored-Bridge Split-Composition World (v4: 12x12 overdetermined
# factored bridge grid + calibrated CE + True Latent Transformer translator)
# ---------------------------------------------------------------------------

@dataclass
class ScaledComposeWorld:
    """Parameterized zero-loophole factored-bridge split-composition world.

    With ``n_b1=12, n_b2=12`` (``144`` bridges, ``576`` entities = ``24x24``):
    - ``b_train = 108`` pairs (9 per ``b1``, 9 per ``b2`` — overdetermined vs ``d_model=96``!)
    - ``b_val = 12`` unseen bridge pairs (1 per ``b1``, 1 per ``b2`` — strictly for early stop & temp scaling)
    - ``b_test = 24`` unseen bridge pairs (2 per ``b1``, 2 per ``b2`` — 96 entities x 8 ops = 768 test queries)
    - ``G_B((b1, b2), op)`` is an i.i.d. uniform random lookup table ``144 x 8 -> 32`` frozen ONLY in Receiver B!
    """

    seed: int
    n_b1: int
    n_b2: int
    n_t1: int
    n_t2: int
    n_op: int
    n_ans: int
    t1_base: int
    t2_base: int
    b1_base: int
    b2_base: int
    op_base: int
    ans_base: int
    vocab_size: int
    f_a: torch.Tensor
    f_b: torch.Tensor
    g_a: torch.Tensor
    g_b: torch.Tensor
    b_train: list[int]
    b_val: list[int]
    b_test: list[int]
    e_train: list[int]
    e_test_seen_b: list[int]
    e_val: list[int]
    e_test_unseen_b: list[int]
    b_holdout_op: torch.Tensor

    @property
    def n_bridge(self) -> int:
        return self.n_b1 * self.n_b2

    @property
    def n_ent(self) -> int:
        return self.n_t1 * self.n_t2

    @classmethod
    def build(
        cls,
        seed: int = 42,
        *,
        n_b1: int = 12,
        n_b2: int = 12,
        n_t1: int = 24,
        n_t2: int = 24,
        n_op: int = 8,
        n_ans: int = 32,
        n_val_per_row: int = 1,
        n_test_per_row: int = 2,
    ) -> "ScaledComposeWorld":
        n_bridge = n_b1 * n_b2
        n_ent = n_t1 * n_t2
        assert n_ent % n_bridge == 0 and n_ent // n_bridge >= 4
        ent_per_b = n_ent // n_bridge
        assert n_b1 == n_b2 and (n_val_per_row + n_test_per_row) < n_b2

        t1_base = 10
        t2_base = t1_base + n_t1
        b1_base = t2_base + n_t2
        b2_base = b1_base + n_b1
        op_base = b2_base + n_b2
        ans_base = op_base + n_op
        vocab_size = ((ans_base + n_ans + 7) // 8) * 8

        gen = torch.Generator().manual_seed(seed)
        f_a = torch.arange(n_bridge).repeat(ent_per_b)[torch.randperm(n_ent, generator=gen)]
        f_b = torch.arange(n_bridge).repeat(ent_per_b)[torch.randperm(n_ent, generator=gen)]
        g_a = torch.randint(0, n_ans, (n_bridge, n_op), generator=gen)
        g_b = torch.randint(0, n_ans, (n_bridge, n_op), generator=gen)
        b_holdout_op = torch.randint(0, n_op, (n_ent,), generator=gen)

        n_tr_per_row = n_b2 - n_val_per_row - n_test_per_row
        b_train, b_val, b_test = [], [], []
        col_perm = torch.randperm(n_b2, generator=gen).tolist()
        for b1 in range(n_b1):
            for offset in range(n_b2):
                b2 = col_perm[(b1 + offset) % n_b2]
                b = b1 * n_b2 + b2
                if offset < n_tr_per_row:
                    b_train.append(b)
                elif offset < n_tr_per_row + n_val_per_row:
                    b_val.append(b)
                else:
                    b_test.append(b)
        b_train.sort(); b_val.sort(); b_test.sort()

        by_b: dict[int, list[int]] = {b: [] for b in range(n_bridge)}
        for e in range(n_ent):
            by_b[int(f_a[e])].append(e)

        e_train, e_test_seen_b, e_val, e_test_unseen_b = [], [], [], []
        for b in b_train:
            es = by_b[b]
            e_train.extend(es[:-1])
            e_test_seen_b.append(es[-1])
        for b in b_val:
            e_val.extend(by_b[b])
        for b in b_test:
            e_test_unseen_b.extend(by_b[b])

        return cls(
            seed=seed, n_b1=n_b1, n_b2=n_b2, n_t1=n_t1, n_t2=n_t2, n_op=n_op, n_ans=n_ans,
            t1_base=t1_base, t2_base=t2_base, b1_base=b1_base, b2_base=b2_base,
            op_base=op_base, ans_base=ans_base, vocab_size=vocab_size,
            f_a=f_a, f_b=f_b, g_a=g_a, g_b=g_b,
            b_train=b_train, b_val=b_val, b_test=b_test,
            e_train=e_train, e_test_seen_b=e_test_seen_b,
            e_val=e_val, e_test_unseen_b=e_test_unseen_b,
            b_holdout_op=b_holdout_op,
        )

    def make_fact_pair(self, is_a: bool, e: int) -> list[tuple[list[int], int]]:
        t1, t2 = divmod(e, self.n_t2)
        tag = ENT_A if is_a else ENT_B
        b = int(self.f_a[e] if is_a else self.f_b[e])
        b1, b2 = divmod(b, self.n_b2)
        return [
            ([BOS, FACT1, tag, self.t1_base + t1, self.t2_base + t2, PAD, EQ], self.b1_base + b1),
            ([BOS, FACT2, tag, self.t1_base + t1, self.t2_base + t2, PAD, EQ], self.b2_base + b2),
        ]

    def make_op_q(self, is_a: bool, b: int, op: int) -> tuple[list[int], int]:
        b1, b2 = divmod(b, self.n_b2)
        c = int(self.g_a[b, op] if is_a else self.g_b[b, op])
        return [BOS, OP_Q, PAD, self.b1_base + b1, self.b2_base + b2, self.op_base + op, EQ], self.ans_base + c

    def make_comp(self, is_a_entity: bool, use_g_b: bool, e: int, op: int) -> tuple[list[int], int]:
        t1, t2 = divmod(e, self.n_t2)
        tag = ENT_A if is_a_entity else ENT_B
        b = int(self.f_a[e] if is_a_entity else self.f_b[e])
        c = int(self.g_b[b, op] if use_g_b else self.g_a[b, op])
        return [BOS, COMP, tag, self.t1_base + t1, self.t2_base + t2, self.op_base + op, EQ], self.ans_base + c

    def comp_dataset(self, entities: Sequence[int], *, is_a_entity: bool = True, use_g_b: bool = True) -> dict[str, torch.Tensor]:
        xs, ys, bs, b1s, b2s, es, ops = [], [], [], [], [], [], []
        for e in entities:
            b = int(self.f_a[e] if is_a_entity else self.f_b[e])
            b1, b2 = divmod(b, self.n_b2)
            for op in range(self.n_op):
                x, y = self.make_comp(is_a_entity, use_g_b, e, op)
                xs.append(x); ys.append(y); bs.append(b); b1s.append(b1); b2s.append(b2); es.append(e); ops.append(op)
        return {
            "x": torch.tensor(xs, dtype=torch.long),
            "y": torch.tensor(ys, dtype=torch.long),
            "b": torch.tensor(bs, dtype=torch.long),
            "b1": torch.tensor(b1s, dtype=torch.long),
            "b2": torch.tensor(b2s, dtype=torch.long),
            "e": torch.tensor(es, dtype=torch.long),
            "op": torch.tensor(ops, dtype=torch.long),
        }


def pretrain_scaled_model(
    world: ScaledComposeWorld,
    cfg: ToyMoEConfig,
    dev: torch.device,
    *,
    is_donor_a: bool,
    steps: int = 36000,
    seed: int = 303,
    stop_acc: float = 0.96,
) -> tuple[ToyMoELM, dict]:
    """Pretrain a standalone frozen 6L MoE on ``ScaledComposeWorld`` (strictly zero exposure
    to the partner's fact labels or lookup table ``G``)."""
    torch.manual_seed(seed)
    model = ToyMoELM(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.35)

    xs, ys = [], []
    for _ in range(4):
        for e in range(world.n_ent):
            for x, y in world.make_fact_pair(is_donor_a, e):
                xs.append(x); ys.append(y)
    for _ in range(4):
        for b in range(world.n_bridge):
            for op in range(world.n_op):
                x, y = world.make_op_q(is_donor_a, b, op)
                xs.append(x); ys.append(y)

    ho_xs, ho_ys = [], []
    ho_shift = 3 if is_donor_a else 1
    for e in range(world.n_ent):
        ho0 = int(world.b_holdout_op[e])
        ho1 = (ho0 + ho_shift) % world.n_op
        for op in range(world.n_op):
            x, y = world.make_comp(is_donor_a, not is_donor_a, e, op)
            if op in (ho0, ho1):
                ho_xs.append(x); ho_ys.append(y)
            else:
                xs.append(x); ys.append(y)

    other_tag = ENT_B if is_donor_a else ENT_A
    syn_xs = []
    for e in range(world.n_ent):
        t1, t2 = divmod(e, world.n_t2)
        for op in range(world.n_op):
            syn_xs.append([BOS, COMP, other_tag, world.t1_base + t1, world.t2_base + t2, world.op_base + op, EQ])

    X_tr = torch.tensor(xs, dtype=torch.long, device=dev)
    Y_tr = torch.tensor(ys, dtype=torch.long, device=dev)
    X_syn = torch.tensor(syn_xs, dtype=torch.long, device=dev)
    X_ho = torch.tensor(ho_xs, dtype=torch.long, device=dev)
    Y_ho = torch.tensor(ho_ys, dtype=torch.long, device=dev)

    gen = torch.Generator(device=dev).manual_seed(seed)
    N = len(X_tr)
    N_syn = len(X_syn)
    bs = 384
    tag_name = "pretrain A" if is_donor_a else "pretrain B"
    for step in range(1, steps + 1):
        ix = torch.randint(0, N, (bs,), generator=gen, device=dev)
        isyn = torch.randint(0, N_syn, (64,), generator=gen, device=dev)
        prog = (step - 1) / max(1, steps)
        lr = 1.5e-3 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        logits, _ = fast_toy_forward(model, X_tr[ix])
        loss_main = F.cross_entropy(logits[:, -1, :], Y_tr[ix])
        syn_l, _ = fast_toy_forward(model, X_syn[isyn])
        loss_syn = F.cross_entropy(syn_l[:, :-1, :].reshape(-1, cfg.vocab_size), X_syn[isyn][:, 1:].reshape(-1))
        loss = loss_main + 0.15 * loss_syn + cfg.aux_loss_coef * model.aux_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 2000 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                ho_a = float((fast_toy_forward(model, X_ho)[0][:, -1, :].argmax(-1) == Y_ho).float().mean())
            print(f"  [{tag_name}] step {step:5d}/{steps} | own_2hop_heldout_op_acc={ho_a:.4f}", flush=True)
            if ho_a >= stop_acc:
                break

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        ho_acc = float((fast_toy_forward(model, X_ho)[0][:, -1, :].argmax(-1) == Y_ho).float().mean())
        ds_tb = world.comp_dataset(world.e_test_unseen_b, is_a_entity=True, use_g_b=True)
        gb_acc = float((fast_toy_forward(model, ds_tb["x"].to(dev))[0][:, -1, :].argmax(-1) == ds_tb["y"].to(dev)).float().mean())
        if is_donor_a:
            pairs = [p for e in world.e_test_unseen_b for p in world.make_fact_pair(True, e)]
            fx_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=dev)
            fy_t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=dev)
            fact_acc = float((fast_toy_forward(model, fx_t)[0][:, -1, :].argmax(-1) == fy_t).float().mean())
            fact_nomoe = float((fast_toy_forward(model, fx_t, ablate_moe_layers={0, 1, 2, 3})[0][:, -1, :].argmax(-1) == fy_t).float().mean())
            diag = {
                "own_2hop_heldout_op_acc": round(ho_acc, 4),
                "fact_acc_b_test": round(fact_acc, 4),
                "fact_acc_moe_ablated": round(fact_nomoe, 4),
                "comp_acc_on_g_b_chance": round(gb_acc, 4),
            }
        else:
            ox, oy = zip(*(world.make_op_q(False, b, op) for b in world.b_test for op in range(world.n_op)))
            op_acc = float((fast_toy_forward(model, torch.tensor(ox, dtype=torch.long, device=dev))[0][:, -1, :].argmax(-1) == torch.tensor(oy, dtype=torch.long, device=dev)).float().mean())
            diag = {
                "own_2hop_heldout_op_acc": round(ho_acc, 4),
                "op_q_b_test_acc": round(op_acc, 4),
                "ent_a_comp_acc_chance": round(gb_acc, 4),
            }
    return model, diag


class MultiDepthLinearLowRankTranslator(nn.Module):
    """Low-rank linear routed-MoE translator that learns soft weights across Donor A's
    routed-MoE depths ``donor_layers`` before applying ``U(V(u_donor))`` at ``inject_layer``."""

    def __init__(
        self,
        inject_layer: int,
        donor_layers: Sequence[int],
        d_in: int,
        d_out: int,
        *,
        rank: int = 24,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.inject_layer = inject_layer
        self.donor_layers = list(donor_layers)
        self.depth_logits = nn.Parameter(torch.zeros(len(self.donor_layers)))
        self.drop = nn.Dropout(dropout)
        self.v = nn.Linear(d_in, rank, bias=False)
        self.u = nn.Linear(rank, d_out, bias=True)
        nn.init.zeros_(self.u.weight)
        nn.init.zeros_(self.u.bias)

    def inject(self, layer: int, x: torch.Tensor, donor_by_layer: dict[int, torch.Tensor]) -> torch.Tensor:
        if layer != self.inject_layer:
            return x
        H = torch.stack([donor_by_layer[dl] for dl in self.donor_layers], dim=2)  # [B, T, K, D]
        w = F.softmax(self.depth_logits, dim=0)
        u = (w[None, None, :, None] * H).sum(dim=2)
        return x + self.u(self.drop(self.v(self.drop(u))))


class ToyLatentTransformerTranslator(nn.Module):
    """True multi-layer Latent Transformer operating strictly in activation space on Toy MoEs.

    - Encodes Donor A's ``K`` routed-only MoE depth vectors ``[B, T, K, D]`` through a 2-layer
      Donor Latent Transformer (self-attention + FFN across donor depths).
    - Runs a vertically-causal 2-layer Receiver Latent Decoder across ``inject_layers``:
      each receiver layer attends causally to earlier receiver layer latent tokens and cross-attends
      to the encoded Donor A routed-MoE memory, plus an optional low-rank linear bypass path for
      factored additivity. Zero-initialized output projections guarantee exact step-0 parity with B_solo.
    """

    def __init__(
        self,
        inject_layers: Sequence[int],
        donor_layers: Sequence[int],
        d_model: int,
        *,
        d_lat: int = 64,
        n_heads: int = 4,
        n_enc: int = 2,
        n_dec: int = 2,
        rank: int = 24,
        dropout: float = 0.2,
        linear_bypass: bool = True,
    ):
        super().__init__()
        self.inject_layers = sorted(set(inject_layers))
        self.donor_layers = list(donor_layers)
        self.d_lat = d_lat
        self.linear_bypass = linear_bypass
        K = len(self.donor_layers)
        R = len(self.inject_layers)

        self.donor_in = nn.Linear(d_model, d_lat)
        self.donor_pos = nn.Parameter(torch.randn(K, d_lat) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_lat, nhead=n_heads, dim_feedforward=2 * d_lat,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.donor_enc = nn.TransformerEncoder(enc_layer, num_layers=n_enc, enable_nested_tensor=False)

        self.recv_in = nn.ModuleDict({str(l): nn.Linear(d_model, d_lat) for l in self.inject_layers})
        self.recv_pos = nn.Parameter(torch.randn(R, d_lat) * 0.02)
        self.dec_ln1 = nn.ModuleList([nn.LayerNorm(d_lat) for _ in range(n_dec)])
        self.dec_self = nn.ModuleList([nn.MultiheadAttention(d_lat, n_heads, dropout=dropout, batch_first=True) for _ in range(n_dec)])
        self.dec_ln2 = nn.ModuleList([nn.LayerNorm(d_lat) for _ in range(n_dec)])
        self.dec_cross = nn.ModuleList([nn.MultiheadAttention(d_lat, n_heads, dropout=dropout, batch_first=True) for _ in range(n_dec)])
        self.dec_ln3 = nn.ModuleList([nn.LayerNorm(d_lat) for _ in range(n_dec)])
        self.dec_ffn = nn.ModuleList([
            nn.Sequential(nn.Linear(d_lat, 2 * d_lat), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d_lat, d_lat), nn.Dropout(dropout))
            for _ in range(n_dec)
        ])
        self.out_proj = nn.ModuleDict({str(l): nn.Linear(d_lat, d_model, bias=True) for l in self.inject_layers})
        self.gate_lin = nn.ModuleDict({str(l): nn.Linear(d_lat, 1, bias=True) for l in self.inject_layers})
        self.drop = nn.Dropout(dropout)
        for l in self.inject_layers:
            sl = str(l)
            nn.init.zeros_(self.out_proj[sl].weight)
            nn.init.zeros_(self.out_proj[sl].bias)
            nn.init.zeros_(self.gate_lin[sl].weight)
            nn.init.constant_(self.gate_lin[sl].bias, -1.0)

        if linear_bypass:
            self.bp_depth = nn.ParameterDict({str(l): nn.Parameter(torch.zeros(K)) for l in self.inject_layers})
            self.bp_v = nn.ModuleDict({str(l): nn.Linear(d_model, rank, bias=False) for l in self.inject_layers})
            self.bp_u = nn.ModuleDict({str(l): nn.Linear(rank, d_model, bias=True) for l in self.inject_layers})
            for l in self.inject_layers:
                sl = str(l)
                nn.init.zeros_(self.bp_u[sl].weight)
                nn.init.zeros_(self.bp_u[sl].bias)

    def encode_donor(self, donor_by_layer: dict[int, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode Donor A routed-MoE layers ``{dl: [B, T, D]}`` -> ``(D_enc [B*T, K, d_lat], H_raw [B, T, K, D])``."""
        H = torch.stack([donor_by_layer[dl] for dl in self.donor_layers], dim=2)  # [B, T, K, D]
        B, T, K, D = H.shape
        toks = self.donor_in(self.drop(H.reshape(B * T, K, D))) + self.donor_pos.unsqueeze(0)
        mem = self.donor_enc(toks)  # [B*T, K, d_lat]
        return mem, H

    def make_injector(self, donor_by_layer: dict[int, torch.Tensor]):
        mem, H = self.encode_donor(donor_by_layer)
        B, T, K, D = H.shape
        idx_map = {l: i for i, l in enumerate(self.inject_layers)}
        n_dec = len(self.dec_self)
        hist_by_dec: list[list[torch.Tensor]] = [[] for _ in range(n_dec)]

        def _inj(li: int, x: torch.Tensor) -> torch.Tensor:
            if li not in idx_map:
                return x
            ri = idx_map[li]
            sl = str(li)
            z = (self.recv_in[sl](self.drop(x.reshape(B * T, D))) + self.recv_pos[ri].unsqueeze(0)).unsqueeze(1)
            for i_dec in range(n_dec):
                hist_by_dec[i_dec].append(z)
                kv = torch.cat(hist_by_dec[i_dec], dim=1)  # [B*T, ri+1, d_lat] — strictly causal over receiver depth <= li!
                z_n = self.dec_ln1[i_dec](z)
                kv_n = self.dec_ln1[i_dec](kv)
                z = z + self.dec_self[i_dec](z_n, kv_n, kv_n, need_weights=False)[0]
                z = z + self.dec_cross[i_dec](self.dec_ln2[i_dec](z), mem, mem, need_weights=False)[0]
                z = z + self.dec_ffn[i_dec](self.dec_ln3[i_dec](z))
            z_flat = z.squeeze(1)
            g = torch.sigmoid(self.gate_lin[sl](z_flat))
            delta = (g * self.out_proj[sl](z_flat)).reshape(B, T, D)
            if self.linear_bypass:
                w = F.softmax(self.bp_depth[sl], dim=0)
                u = (w[None, None, :, None] * H).sum(dim=2)
                delta = delta + self.bp_u[sl](self.drop(self.bp_v[sl](self.drop(u))))
            return x + delta

        return _inj


def fit_val_temperature(val_logits: torch.Tensor, val_targets: torch.Tensor, *, steps: int = 200) -> float:
    """Fit a single positive scalar temperature ``T`` strictly on held-out validation logits
    to minimize NLL (zero test peeking!). Returns ``T >= 0.05``."""
    with torch.enable_grad():
        log_t = nn.Parameter(torch.zeros(1, device=val_logits.device, dtype=torch.float32))
        opt = torch.optim.Adam([log_t], lr=0.05)
        lv = val_logits.detach().float()
        yv = val_targets.detach().long()
        for _ in range(steps):
            opt.zero_grad()
            temp = torch.exp(log_t).clamp(min=0.05, max=20.0)
            loss = F.cross_entropy(lv / temp, yv)
            loss.backward()
            opt.step()
    return float(torch.exp(log_t.detach()).clamp(min=0.05, max=20.0).item())


@torch.no_grad()
def train_zero_shot_bridge_probe_scaled(
    model_b: ToyMoELM,
    world: ScaledComposeWorld,
    probe_layer: int,
    dev: torch.device,
    *,
    train_b_only: bool = True,
    steps: int = 400,
) -> tuple[nn.Linear, nn.Linear, dict]:
    """Train TWO linear probes ``h_B[probe_layer, EQ] -> (b1, b2)`` STRICTLY on Receiver B's OWN
    ``ENT_B`` queries (and when ``train_b_only=True``, strictly on ``b_train`` bridges so even the
    probe NEVER sees ``b_test`` bridge combinations!)."""
    ds_b = world.comp_dataset(list(range(world.n_ent)), is_a_entity=False, use_g_b=True)
    x_all = ds_b["x"].to(dev)
    b_all = ds_b["b"]
    b1_all = ds_b["b1"].to(dev)
    b2_all = ds_b["b2"].to(dev)
    _, h_all = forward_receiver_with_injector(model_b, x_all, lambda li, h: h, capture_layer=probe_layer)
    h_eq = h_all[:, -1, :].detach()

    tr_set = set(world.b_train)
    te_set = set(world.b_test)
    m_tr = torch.tensor([int(b) in tr_set for b in b_all], device=dev) if train_b_only else torch.ones(len(b_all), dtype=torch.bool, device=dev)
    m_te = torch.tensor([int(b) in te_set for b in b_all], device=dev)

    with torch.enable_grad():
        torch.manual_seed(0)
        p1 = nn.Linear(model_b.cfg.d_model, world.n_b1).to(dev)
        p2 = nn.Linear(model_b.cfg.d_model, world.n_b2).to(dev)
        opt = torch.optim.AdamW(list(p1.parameters()) + list(p2.parameters()), lr=2e-2, weight_decay=0.05)
        for _ in range(steps):
            opt.zero_grad()
            (F.cross_entropy(p1(h_eq[m_tr]), b1_all[m_tr]) + F.cross_entropy(p2(h_eq[m_tr]), b2_all[m_tr])).backward()
            opt.step()

    p1.eval(); p2.eval()
    ok1_tr = p1(h_eq[m_tr]).argmax(-1) == b1_all[m_tr]
    ok2_tr = p2(h_eq[m_tr]).argmax(-1) == b2_all[m_tr]
    ok1_te = p1(h_eq[m_te]).argmax(-1) == b1_all[m_te]
    ok2_te = p2(h_eq[m_te]).argmax(-1) == b2_all[m_te]
    diag = {
        "train_b_only": train_b_only,
        "own_train_joint_b_acc": round(float((ok1_tr & ok2_tr).float().mean()), 4),
        "own_b_test_b1_acc": round(float(ok1_te.float().mean()), 4),
        "own_b_test_b2_acc": round(float(ok2_te.float().mean()), 4),
        "own_b_test_joint_b_acc": round(float((ok1_te & ok2_te).float().mean()), 4),
    }
    for p in list(p1.parameters()) + list(p2.parameters()):
        p.requires_grad_(False)
    return p1, p2, diag

