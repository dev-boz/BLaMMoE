"""30B↔30B Split Compositional Two-Hop Benchmark (`Qwen3-30B-A3B` ↔ `Nemotron-3-Nano-30B-A3B`).

Climbs the owner's Size Ladder from the Toy Split-Composition proof (`blammoe/toy/compose.py`)
to TWO frozen 30B MoEs from separate labs with different tokenizers and architectures:
  - Donor A: frozen ``Qwen3-30B-A3B-Base`` (48L Transformer MoE, 152k vocab) + frozen dense SwiGLU
    adapter (`MoELoRAAdapter`) attached to MoE layers ``L40, 42, 44, 46, 47`` memorizing private
    orthogonal 2-word English codenames (up to 24×24 = 576 pairs, disjoint from colors/animals/ops)
    -> ``(color, animal)`` at the exact causal prefix ``Lookup <w1> <w2>;`` (ZERO exposure to ``G_B``).
    Note: ``MoELoRAAdapter`` is a dense SwiGLU residual added onto ``RecordingMoE`` output, so
    ``extract_qwen_donor_features_30b`` captures ``routed_experts + adapter_delta`` when attached;
    use ``scripts/pilot_split30b_rule8_decomp.py`` to separate frozen routed experts from adapter delta.
  - Receiver B: frozen ``Nemotron-3-Nano-30B-A3B-Base`` (52L Mamba2/Attention/MoE hybrid, 131k vocab)
    + frozen upper-layer SwiGLU adapter strictly on ``[43, 45, 47, 49, 51]`` (after Nemotron's final
    full-attention block ``L42``; note Mamba2 layers 44/46/48/50 still carry prompt SSM state)
    learning Receiver B's private random table ``G_B((color, animal), op) in {' A'..' Z'}`` on
    natural prompts ONLY for all 144 pairs (ZERO exposure to any codename).

Scope boundary & zero-shot test:
  - Translators are trained strictly on ``b_train`` (108 pairs) via paired cross-domain activation
    alignment ``(Donor A state on codename_train, Nemotron L42 state on natural_train)`` — ZERO
    ``G_B`` labels, ZERO ``b_test`` pairs, and ZERO text/vocabulary targets at inference (calibration
    temperature ``T`` is fitted on disjoint ``b_val``).
  - Evaluation is on ``UNSEEN_B``: 24 held-out ``(color, animal)`` combinations ``b_test`` (at
    ``ent_per_b=4``: 96 unseen codenames × 4 ops = 384 queries; chance = 1/26 = 3.846%, uniform CE =
    4.7004 bits), where ``G_B(b_test, op)`` is an i.i.d. uniform random table known only to Receiver B.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from blammoe.models.hf_pair import HFStack
from blammoe.pilot import midprobe

COLORS_12 = (
    "red", "blue", "green", "gold", "silver", "black",
    "white", "pink", "brown", "gray", "orange", "purple",
)
ANIMALS_12 = (
    "fox", "wolf", "bear", "owl", "deer", "lion",
    "tiger", "whale", "shark", "eagle", "snake", "horse",
)
# 24 x 24 = 576 orthogonal single-token English nouns (verified single-token in BOTH Qwen3 and Nemotron,
# strictly disjoint from COLORS_12, ANIMALS_12, and OPS_4) so Donor A's frozen L0..L39 states are well-separated.
CODENAME_NOUNS_A = (
    "anchor", "apple", "arch", "arrow", "atlas", "badge",
    "barrel", "basket", "beacon", "bell", "blade", "boat",
    "book", "boot", "bottle", "bowl", "brick", "bridge",
    "brush", "bucket", "button", "cabin", "cable", "camera",
)
CODENAME_NOUNS_B = (
    "chain", "chair", "chalk", "chest", "clock", "cloud",
    "coach", "coast", "coin", "comb", "compass", "copper",
    "cord", "crown", "crystal", "cup", "curtain", "desk",
    "diamond", "door", "drum", "engine", "feather", "fence",
)
OPS_4 = ("alpha", "beta", "gamma", "delta")
ANS_26 = tuple(f" {chr(ord('A') + i)}" for i in range(26))


@dataclass
class NaturalSplitWorld30B:
    """Zero-loophole 12x12 natural compositional world for 30B↔30B split-knowledge transfer."""

    seed: int
    colors: tuple[str, ...]
    animals: tuple[str, ...]
    ops: tuple[str, ...]
    ans_strs: tuple[str, ...]
    codenames: list[str]       # 432 synthetic codenames Z001..Z432
    f_a: torch.Tensor          # [432] bridge id b = c*12 + a in 0..143
    g_a: torch.Tensor          # [144, 4] independent uniform random table in 0..25 (Donor A only)
    g_b: torch.Tensor          # [144, 4] independent uniform random table in 0..25 (Receiver B only)
    b_train: list[int]         # 108 bridge pairs (9 per color, 9 per animal)
    b_val: list[int]           # 12 unseen bridge pairs (1 per color, 1 per animal)
    b_test: list[int]          # 24 unseen bridge pairs (2 per color, 2 per animal)
    e_train: list[int]         # 216 codenames (2 per b_train)
    e_test_seen_b: list[int]   # 108 unseen codenames (1 per b_train)
    e_val: list[int]           # 36 codenames (3 per b_val)
    e_test_unseen_b: list[int] # 72 codenames (3 per b_test -> 288 unseen-bridge test queries)
    a_holdout_op: torch.Tensor # [432] held-out op in 0..3 per codename (verifies Donor A 2-hop circuit!)

    @property
    def n_b1(self) -> int:
        return len(self.colors)

    @property
    def n_b2(self) -> int:
        return len(self.animals)

    @property
    def n_bridge(self) -> int:
        return self.n_b1 * self.n_b2

    @property
    def n_ent(self) -> int:
        return len(self.codenames)

    @property
    def n_op(self) -> int:
        return len(self.ops)

    @property
    def n_ans(self) -> int:
        return len(self.ans_strs)

    @classmethod
    def build(cls, seed: int = 42, *, ent_per_b: int = 3) -> "NaturalSplitWorld30B":
        n_b1, n_b2 = len(COLORS_12), len(ANIMALS_12)
        n_bridge = n_b1 * n_b2
        n_ent = n_bridge * ent_per_b
        n_op = len(OPS_4)
        n_ans = len(ANS_26)

        gen = torch.Generator().manual_seed(seed)
        all_pairs = [f"{wa} {wb}" for wa in CODENAME_NOUNS_A for wb in CODENAME_NOUNS_B]
        if n_ent <= len(all_pairs):
            codenames = all_pairs[:n_ent]
        else:
            codenames = [f"Z{i + 1:04d}" for i in range(n_ent)]
        f_a = torch.arange(n_bridge).repeat(ent_per_b)[torch.randperm(n_ent, generator=gen)]
        g_a = torch.randint(0, n_ans, (n_bridge, n_op), generator=gen)
        g_b = torch.randint(0, n_ans, (n_bridge, n_op), generator=gen)
        a_holdout_op = torch.randint(0, n_op, (n_ent,), generator=gen)

        b_train, b_val, b_test = [], [], []
        col_perm = torch.randperm(n_b2, generator=gen).tolist()
        for c in range(n_b1):
            for offset in range(n_b2):
                a = col_perm[(c + offset) % n_b2]
                b = c * n_b2 + a
                if offset < n_b2 - 3:
                    b_train.append(b)
                elif offset == n_b2 - 3:
                    b_val.append(b)
                else:
                    b_test.append(b)
        b_train.sort(); b_val.sort(); b_test.sort()

        by_b: dict[int, list[int]] = {b: [] for b in range(n_bridge)}
        for e in range(n_ent):
            by_b[int(f_a[e])].append(e)

        n_seen_hold = max(1, ent_per_b // 4)
        e_train, e_test_seen_b, e_val, e_test_unseen_b = [], [], [], []
        for b in b_train:
            es = by_b[b]
            e_train.extend(es[:-n_seen_hold])
            e_test_seen_b.extend(es[-n_seen_hold:])
        for b in b_val:
            e_val.extend(by_b[b])
        for b in b_test:
            e_test_unseen_b.extend(by_b[b])

        return cls(
            seed=seed, colors=COLORS_12, animals=ANIMALS_12, ops=OPS_4, ans_strs=ANS_26,
            codenames=codenames, f_a=f_a, g_a=g_a, g_b=g_b,
            b_train=b_train, b_val=b_val, b_test=b_test,
            e_train=e_train, e_test_seen_b=e_test_seen_b,
            e_val=e_val, e_test_unseen_b=e_test_unseen_b,
            a_holdout_op=a_holdout_op,
        )

    def bridge_words(self, b: int) -> tuple[str, str]:
        c, a = divmod(b, self.n_b2)
        return self.colors[c], self.animals[a]

    def fact_prompts(self, e: int) -> list[tuple[str, str]]:
        b = int(self.f_a[e])
        col, ani = self.bridge_words(b)
        cn = self.codenames[e]
        return [
            (f"Registry entry {cn} color:", f" {col}"),
            (f"Registry entry {cn} animal:", f" {ani}"),
        ]

    def direct_op_prompt(self, b: int, op: int, *, use_g_b: bool) -> tuple[str, int]:
        col, ani = self.bridge_words(b)
        y = int(self.g_b[b, op] if use_g_b else self.g_a[b, op])
        return f"Lookup {col} {ani} mode {self.ops[op]}:", y

    def comp_prompt(self, e: int, op: int, *, use_g_b: bool) -> tuple[str, int]:
        b = int(self.f_a[e])
        y = int(self.g_b[b, op] if use_g_b else self.g_a[b, op])
        return f"Lookup {self.codenames[e]}; mode {self.ops[op]}:", y

    def comp_prefix(self, e: int) -> str:
        """Strictly causal entity prefix ending on the uniform delimiter `;` (exact token prefix of
        ``comp_prompt`` in both Qwen3 and Nemotron tokenizers!)."""
        return f"Lookup {self.codenames[e]};"

    def comp_records(self, entities: Sequence[int], *, use_g_b: bool = True) -> list[dict]:
        recs = []
        for e in entities:
            b = int(self.f_a[e])
            b1, b2 = divmod(b, self.n_b2)
            for op in range(self.n_op):
                prompt, y = self.comp_prompt(e, op, use_g_b=use_g_b)
                recs.append({"prompt": prompt, "y": y, "b": b, "b1": b1, "b2": b2, "e": e, "op": op})
        return recs


class MoELoRAAdapter(nn.Module):
    """Nonlinear SwiGLU residual adapter attached strictly to ``stack.moe[li]`` (``RecordingMoE``) outputs.

    - Uses a SwiGLU MLP ``up(drop(silu(gate(ln(x))) * down(ln(x))))`` matching real MoE experts so it can
      store arbitrary nonlinear key-value fact & random-lookup tables strictly inside routed MoE layers.
    - Zero-initialized ``up`` projection guarantees exact step-0 identity with the frozen 30B base model.
    - Attached via clean context-managed forward hooks so hooks are ALWAYS cleanly removed and never
      modify attention layers or base weights."""

    def __init__(self, layers: Sequence[int], d_model: int, *, rank: int = 128, dropout: float = 0.05):
        super().__init__()
        self.layers = sorted(set(layers))
        self.d_model = d_model
        self.rank = rank
        self.ln = nn.ModuleDict({str(l): nn.LayerNorm(d_model) for l in self.layers})
        self.gate = nn.ModuleDict({str(l): nn.Linear(d_model, rank, bias=False) for l in self.layers})
        self.down = nn.ModuleDict({str(l): nn.Linear(d_model, rank, bias=False) for l in self.layers})
        self.up = nn.ModuleDict({str(l): nn.Linear(rank, d_model, bias=False) for l in self.layers})
        self.drop = nn.Dropout(dropout)
        for l in self.layers:
            sl = str(l)
            nn.init.normal_(self.gate[sl].weight, std=1.0 / math.sqrt(d_model))
            nn.init.normal_(self.down[sl].weight, std=1.0 / math.sqrt(d_model))
            nn.init.zeros_(self.up[sl].weight)

    def delta(self, layer: int, x_in: torch.Tensor) -> torch.Tensor:
        sl = str(layer)
        xn = self.ln[sl](x_in.float())
        h = F.silu(self.gate[sl](xn)) * self.down[sl](xn)
        return self.up[sl](self.drop(h)).to(x_in.dtype)

    @contextlib.contextmanager
    def attach(self, stack: HFStack):
        hooks = []
        try:
            for l in self.layers:
                moe = stack.moe[l]
                def _mk(layer_i):
                    def _hk(_m, inp, out):
                        x_in = inp[0]
                        return out + self.delta(layer_i, x_in)
                    return _hk
                hooks.append(moe.register_forward_hook(_mk(l)))
            yield self
        finally:
            for hk in hooks:
                hk.remove()


def encode_prompts_padded(
    prompts: Sequence[str], tok, pad_tok: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode short prompts into right-padded ``(ids [B, T], valid [B, T], last_pos [B])``."""
    rows = [tok.encode(p, add_special_tokens=False) for p in prompts]
    T = max(len(r) for r in rows)
    ids = torch.full((len(rows), T), pad_tok, dtype=torch.long, device=dev)
    valid = torch.zeros((len(rows), T), dtype=torch.bool, device=dev)
    last_pos = torch.empty(len(rows), dtype=torch.long, device=dev)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
        valid[i, : len(r)] = True
        last_pos[i] = len(r) - 1
    return ids, valid, last_pos


def forward_stack_last_logits(
    stack: HFStack,
    ids: torch.Tensor,
    valid: torch.Tensor,
    last_pos: torch.Tensor,
    *,
    grad_from_layer: int = 0,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Run ``stack`` on ``(ids, valid)`` with optional ``no_grad`` prefix before ``grad_from_layer``
    and checkpointed blocks from ``grad_from_layer`` onwards. Returns last-token logits ``[B, V]``."""
    B = ids.shape[0]
    if grad_from_layer > 0 and torch.is_grad_enabled():
        with torch.no_grad():
            h, ctx = stack.start(ids, valid)
            for li in range(grad_from_layer):
                h = stack.block(li, h, ctx)
        h = h.detach().requires_grad_(True)
    else:
        h, ctx = stack.start(ids, valid)
        if torch.is_grad_enabled():
            h = h.detach().requires_grad_(True)

    for li in range(grad_from_layer, stack.n_blocks):
        if use_checkpoint and torch.is_grad_enabled():
            def _blk(h_in, _li=li):
                return stack.block(_li, h_in, ctx)
            h = torch.utils.checkpoint.checkpoint(_blk, h, use_reentrant=False)
        else:
            h = stack.block(li, h, ctx)
    b_idx = torch.arange(B, device=ids.device)
    return stack.head(h[b_idx, last_pos]).float()


@torch.no_grad()
def extract_qwen_donor_features_30b(
    stack_q: HFStack,
    prompts: Sequence[str],
    tok_q,
    pad_q: int,
    donor_layers: Sequence[int],
    ans_tok_ids: Sequence[int],
    *,
    prefix_prompts: Sequence[str] | None = None,
    batch_size: int = 64,
    adapter: MoELoRAAdapter | None = None,
) -> dict[str, torch.Tensor]:
    """Extract frozen Qwen3-30B causal features on ``prompts`` (at exact causal ``prefix_prompts``
    end position ``pos_cn`` if provided, else final token ``last_pos`` — always asserting strict
    token prefix identity ``full_ids[:pos_cn + 1] == prefix_ids`` for Rule-7 prefix honesty!):
    - ``cum_moe``: ``[N, K, D]`` cumulative MoE-block output (routed-only when ``adapter=None``, or
      routed experts + attached ``MoELoRAAdapter`` SwiGLU delta; use ``pilot_split30b_rule8_decomp.py``
      to measure frozen routed-only vs adapter-delta separately)
    - ``cum_attn``: ``[N, K, D]`` 100% attention-only cumulative outputs (attribution control!)
    - ``resid``: ``[N, K, D]`` full residual stream
    - ``h_fin``: ``[N, D]`` final-norm hidden state at extraction position
    - ``h_fin_last``: ``[N, D]`` final-norm hidden state at full-prompt end
    - ``logits_ans``: ``[N, 26]`` logits on the 26 shared answer tokens at full-prompt end."""
    assert stack_q.kind == "qwen3_moe"
    dev = next(stack_q.lm.parameters()).device
    d_layers = list(donor_layers)
    d_set = set(d_layers)
    ans_t = torch.tensor(ans_tok_ids, dtype=torch.long, device=dev)

    out_cm, out_ca, out_ml, out_al, out_re, out_hf, out_hfl, out_la = [], [], [], [], [], [], [], []
    ctx_mgr = adapter.attach(stack_q) if adapter is not None else contextlib.nullcontext()
    with ctx_mgr:
        for i0 in range(0, len(prompts), batch_size):
            sub = prompts[i0 : i0 + batch_size]
            ids, valid, last_pos = encode_prompts_padded(sub, tok_q, pad_q, dev)
            if prefix_prompts is not None:
                sub_p = prefix_prompts[i0 : i0 + batch_size]
                p_list = []
                for bi, (full_s, pref_s) in enumerate(zip(sub, sub_p)):
                    f_ids = tok_q.encode(full_s, add_special_tokens=False)
                    p_ids = tok_q.encode(pref_s, add_special_tokens=False)
                    assert f_ids[: len(p_ids)] == p_ids, f"Prefix token boundary mismatch: {pref_s!r} vs {full_s!r}"
                    p_list.append(len(p_ids) - 1)
                read_pos = torch.tensor(p_list, dtype=torch.long, device=dev)
            else:
                read_pos = last_pos

            B = len(sub)
            b_idx = torch.arange(B, device=dev)
            h, ctx = stack_q.start(ids, valid)
            cm = torch.zeros((B, stack_q.d_model), dtype=torch.float32, device=dev)
            ca = torch.zeros((B, stack_q.d_model), dtype=torch.float32, device=dev)
            cap_cm, cap_ca, cap_ml, cap_al, cap_re = {}, {}, {}, {}, {}

            for li in range(stack_q.n_blocks):
                layer = stack_q.base.layers[li]
                hn1 = layer.input_layernorm(h)
                attn_out = layer.self_attn(
                    hidden_states=hn1, attention_mask=ctx["mask"], position_ids=ctx["pos"],
                    past_key_values=None, use_cache=False, position_embeddings=ctx["pe"],
                )[0]
                h = h + attn_out
                attn_pos = attn_out[b_idx, read_pos].float()
                ca = ca + attn_pos

                hn2 = layer.post_attention_layernorm(h)
                moe = stack_q.moe[li]
                moe.token_valid = ctx.get("valid")
                try:
                    moe_out = moe(hn2)
                finally:
                    moe.token_valid = None
                if moe.shared is not None:
                    routed_pos = moe_out[b_idx, read_pos].float() - moe.shared(hn2[b_idx, read_pos]).float()
                else:
                    routed_pos = moe_out[b_idx, read_pos].float()
                h = h + moe_out
                cm = cm + routed_pos

                if li in d_set:
                    cap_cm[li] = cm.clone()
                    cap_ca[li] = ca.clone()
                    cap_ml[li] = routed_pos.clone()
                    cap_al[li] = attn_pos.clone()
                    cap_re[li] = h[b_idx, read_pos].float().clone()

            h_fin = stack_q.final_norm(h[b_idx, read_pos]).float()
            h_fin_last = stack_q.final_norm(h[b_idx, last_pos]).float()
            logits_ans = stack_q.head_from_normed(h_fin_last.to(h.dtype)).float()[:, ans_t]
            out_cm.append(torch.stack([cap_cm[l] for l in d_layers], dim=1).to(torch.bfloat16).cpu())
            out_ca.append(torch.stack([cap_ca[l] for l in d_layers], dim=1).to(torch.bfloat16).cpu())
            out_ml.append(torch.stack([cap_ml[l] for l in d_layers], dim=1).to(torch.bfloat16).cpu())
            out_al.append(torch.stack([cap_al[l] for l in d_layers], dim=1).to(torch.bfloat16).cpu())
            out_re.append(torch.stack([cap_re[l] for l in d_layers], dim=1).to(torch.bfloat16).cpu())
            out_hf.append(h_fin.to(torch.bfloat16).cpu())
            out_hfl.append(h_fin_last.to(torch.bfloat16).cpu())
            out_la.append(logits_ans.cpu())

    return {
        "cum_moe": torch.cat(out_cm, dim=0),
        "cum_attn": torch.cat(out_ca, dim=0),
        "moe_layer": torch.cat(out_ml, dim=0),
        "attn_layer": torch.cat(out_al, dim=0),
        "resid": torch.cat(out_re, dim=0),
        "h_fin": torch.cat(out_hf, dim=0),
        "h_fin_last": torch.cat(out_hfl, dim=0),
        "logits_ans": torch.cat(out_la, dim=0),
    }


class MultiDepthLowRankLinear30B(nn.Module):
    """Low-rank linear cross-model translator reading standardized multi-depth donor features
    ``[M, K, D_donor]`` and injecting ``x_l + U(drop(V(drop(u))))`` into a receiver hub ``layer``."""

    def __init__(self, layer: int, d_donor: int, d_reader: int, n_slots: int, *, rank: int = 32, dropout: float = 0.2):
        super().__init__()
        self.layer = layer
        self.depth_logits = nn.Parameter(torch.zeros(n_slots))
        self.drop = nn.Dropout(dropout)
        self.v = nn.Linear(d_donor, rank, bias=False)
        self.u = nn.Linear(rank, d_reader, bias=True)
        nn.init.zeros_(self.u.weight)
        nn.init.zeros_(self.u.bias)

    def forward(self, x: torch.Tensor, h_donor: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.depth_logits, dim=0)
        u = (w[None, :, None] * h_donor.float()).sum(dim=1)
        delta = self.u(self.drop(self.v(self.drop(u))))
        return x + delta.to(x.dtype)


def strict_bridge_derangement(b1: torch.Tensor, b2: torch.Tensor, *, seed: int = 777) -> torch.Tensor:
    """Deterministic permutation ``p`` guaranteeing ``b1[p[i]] != b1[i]`` AND ``b2[p[i]] != b2[i]``
    for 100% of queries (prevents cyclic-shift color/animal aliasing in wrong-donor controls)."""
    gen = torch.Generator().manual_seed(seed)
    n = int(b1.shape[0])
    c1 = b1.detach().cpu().tolist()
    c2 = b2.detach().cpu().tolist()
    for _ in range(64):
        p = torch.randperm(n, generator=gen).tolist()
        if all(c1[p[i]] != c1[i] and c2[p[i]] != c2[i] for i in range(n)):
            return torch.tensor(p, dtype=torch.long, device=b1.device)
    p = torch.randperm(n, generator=gen).tolist()
    for i in range(n):
        if c1[p[i]] == c1[i] or c2[p[i]] == c2[i]:
            for j in range(n):
                if (
                    c1[p[j]] != c1[i] and c2[p[j]] != c2[i]
                    and c1[p[i]] != c1[j] and c2[p[i]] != c2[j]
                ):
                    p[i], p[j] = p[j], p[i]
                    break
    assert all(c1[p[i]] != c1[i] and c2[p[i]] != c2[i] for i in range(n)), "derangement failed"
    return torch.tensor(p, dtype=torch.long, device=b1.device)


def fit_auto_op_projector(
    X_rx_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    *,
    lam: float = 1e4,
    rank: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit a strictly low-rank automatic receiver self-context projector
    ``pred_rx(x) = y_mu + (x - rx_mu) @ W_rx_lowrank`` strictly on ``b_train`` activations.
    Retains only the top-``rank`` principal modes shared with ``Y_tr`` (extracting the 4-way
    ``mode <op>`` subspace automatically without any ``op`` label while filtering codename noise)."""
    Xf = X_rx_tr.float()
    Yf = Y_tr.float()
    rx_mu = Xf.mean(dim=0, keepdim=True)
    y_mu = Yf.mean(dim=0, keepdim=True)
    Xc = Xf - rx_mu
    Yc = Yf - y_mu
    I = torch.eye(Xc.shape[1], device=Xc.device, dtype=torch.float32)
    W_full = torch.linalg.solve(Xc.T @ Xc + float(lam) * I, Xc.T @ Yc)
    Y_hat = Xc @ W_full
    _, _, Vh = torch.linalg.svd(Y_hat, full_matrices=False)
    P = Vh[:rank].T  # [D, rank]
    W_lr = W_full @ (P @ P.T)
    return rx_mu, y_mu, W_lr


class LatentTransformerHybrid30B(nn.Module):
    """True 4-layer Activation-Space Latent Transformer + linear factored bypass for 30B↔30B
    single-hub or multi-hub split-knowledge composition (zero text, zero vocab).

    When ``self_rank > 0``, replaces raw codename-contaminated receiver state ``x`` with a
    low-rank bottleneck ``self_u(self_v(recv_ln(x)))`` (automatically preserving low-rank task/mode
    context while filtering distractor codename noise). When ``self_rank == 0``, operates as a
    strict zero-init additive residual ``x + delta``."""

    def __init__(
        self,
        d_donor: int,
        d_reader: int,
        n_slots: int,
        *,
        d_lat: int = 128,
        n_heads: int = 4,
        n_enc: int = 2,
        n_dec: int = 2,
        rank: int = 32,
        self_rank: int = 0,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.self_rank = int(self_rank)
        self.donor_in = nn.Linear(d_donor, d_lat)
        self.donor_pos = nn.Parameter(torch.randn(n_slots, d_lat) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_lat, nhead=n_heads, dim_feedforward=2 * d_lat,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.donor_enc = nn.TransformerEncoder(enc_layer, num_layers=n_enc, enable_nested_tensor=False)

        self.recv_ln = nn.LayerNorm(d_reader)
        self.recv_in = nn.Linear(d_reader, d_lat)
        if self.self_rank > 0:
            self.self_v = nn.Linear(d_reader, self.self_rank, bias=False)
            self.self_u = nn.Linear(self.self_rank, d_reader, bias=True)
        self.dec_ln1 = nn.ModuleList([nn.LayerNorm(d_lat) for _ in range(n_dec)])
        self.dec_cross = nn.ModuleList([nn.MultiheadAttention(d_lat, n_heads, dropout=dropout, batch_first=True) for _ in range(n_dec)])
        self.dec_ln2 = nn.ModuleList([nn.LayerNorm(d_lat) for _ in range(n_dec)])
        self.dec_ffn = nn.ModuleList([
            nn.Sequential(nn.Linear(d_lat, 2 * d_lat), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d_lat, d_lat), nn.Dropout(dropout))
            for _ in range(n_dec)
        ])
        self.out_proj = nn.Linear(d_lat, d_reader, bias=True)
        self.gate_lin = nn.Linear(d_lat, 1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.gate_lin.weight)
        nn.init.constant_(self.gate_lin.bias, -1.5)

        # Factored linear bypass
        self.bp_depth = nn.Parameter(torch.zeros(n_slots))
        self.bp_v = nn.Linear(d_donor, rank, bias=False)
        self.bp_u = nn.Linear(rank, d_reader, bias=True)
        nn.init.zeros_(self.bp_u.weight)
        nn.init.zeros_(self.bp_u.bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, h_donor: torch.Tensor) -> torch.Tensor:
        hd = h_donor.float()
        xn = self.recv_ln(x.float())
        mem = self.donor_enc(self.donor_in(self.drop(hd)) + self.donor_pos.unsqueeze(0))  # [M, K, d_lat]
        z = self.recv_in(self.drop(xn)).unsqueeze(1)  # [M, 1, d_lat]
        for ln1, ca, ln2, ffn in zip(self.dec_ln1, self.dec_cross, self.dec_ln2, self.dec_ffn):
            z = z + ca(ln1(z), mem, mem, need_weights=False)[0]
            z = z + ffn(ln2(z))
        zf = z.squeeze(1)
        g = torch.sigmoid(self.gate_lin(zf))
        delta = g * self.out_proj(zf)

        w = F.softmax(self.bp_depth, dim=0)
        u = (w[None, :, None] * hd).sum(dim=1)
        delta = delta + self.bp_u(self.drop(self.bp_v(self.drop(u))))
        base = self.self_u(self.self_v(self.drop(xn))) if self.self_rank > 0 else x.float()
        return (base + delta).to(x.dtype)
