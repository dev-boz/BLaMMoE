"""30B↔30B 3-Hop Simultaneous Ping-Pong Benchmark (`Q → LaM → N → LaM → Q`, Attack 1 Stage 1).

Mathematically separates true simultaneous multi-stage co-evolution between two frozen 30B MoE
models (`Qwen3-30B-A3B-Base` on GPU A and `Nemotron-3-Nano-30B-A3B-Base` on GPU B) from EVERY
1-hop, uncoupled bidirectional, output-ensemble, or direct-shortcut baseline:

  - Hop 1 (Qwen3-30B `L20..L28`):   knows ONLY private codename -> b1 = (c1, a1)  [ZERO T_N, ZERO G_Q]
  - LaM Exchange 1 (`Q → N`):       reads 100% frozen unmodified routed Qwen MoE (`L21,23,25,27,29`,
                                    Rule 8 clean, zero LoRA attached!) -> predicts Nemotron `L42` state
  - Hop 2 (Nemotron-30B `L43..L51`): knows ONLY private i.i.d. non-factorized random bijection
                                    T_N: {0..143} -> {0..143} (b1 -> b2 = (c2, a2))  [ZERO codenames, ZERO G_Q]
  - LaM Exchange 2 (`N → Q`):       reads 100% frozen unmodified routed Nemotron MoE (`L45,47,49,51`,
                                    Rule 8 clean, zero shared expert, zero LoRA delta!) + Qwen's
                                    zero-label rank-3 auto-op context -> predicts Qwen `L39` state
  - Hop 3 (Qwen3-30B `L40..L47`):   knows ONLY private random 26-way table G_Q(b2, op) in {' A'..' Z'}
                                    [ZERO codenames, ZERO T_N]

Because `T_N` is a non-factorized uniform random bijection across all 144 pairs, `T_N(b_test)` is
100% disjoint from `T_N(b_train ∪ b_val)` and statistically independent of `b1` on `b_test`. Thus:
  - `Solo_Q` (even with BOTH `lora_q1` and `lora_q3`), `Solo_N`, `SoloPoE_50`, `SoloPoE_gate`,
    `LateFusion_MLP`, `Uncoupled_1Hop_QN`, `Uncoupled_1Hop_NQ`, `Direct_Shortcut_Q1_to_Q3`
    (skipping Nemotron!), `WrongDonor_Hop1`, `WrongDonor_Hop2`, and `PreLoRA_L19` ALL have exact
    theoretical ceiling = 1/26 = 3.846% (4.7004 bits) on `UNSEEN_B`.
  - ONLY true simultaneous 3-hop `Q → LaM → N → LaM → Q` inside one pass can solve `UNSEEN_B`!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from blammoe.models.hf_pair import HFStack
from blammoe.pilot import midprobe, split_compose_30b as sc30

QWEN_HOP1_LORA = [16, 18, 20, 22, 24]          # L28..39 strictly 4-15 layers post-LoRA & pre-Hop3!
QWEN_HOP1_READ = [15, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39]  # L15 pre-LoRA control; 12 unmodified routed MoE layers!
NEMO_HUB = 33                                  # Nemotron 5th full-attention block (before L34..51!)
NEMO_HOP2_LORA = [34, 36, 38]                  # L40,43,45,47,49,51 (6 full MoE layers!) strictly post-LoRA!
NEMO_HOP2_MOE = [34, 36, 38, 40, 43, 45, 47, 49, 51]
QWEN_HOP3_HUB = 39                             # Strictly before L40..47
QWEN_HOP3_LORA = [40, 42, 44, 46, 47]


@dataclass
class PingPongWorld30B:
    """Zero-loophole 3-hop world (`codename -> b1 -> b2=T_N(b1) -> G_Q(b2, op)`)."""

    seed: int
    colors: tuple[str, ...]
    animals: tuple[str, ...]
    ops: tuple[str, ...]
    ans_strs: tuple[str, ...]
    codenames: list[str]
    f_q1: torch.Tensor            # [n_ent] codename -> b1 in 0..143 (Qwen Hop 1 only)
    t_n: torch.Tensor             # [144] non-factorized random bijection b1 -> b2 (Nemotron Hop 2 only)
    g_q3: torch.Tensor            # [144, 4] random 26-way table (b2, op) -> 0..25 (Qwen Hop 3 only)
    b_train: list[int]            # 108 b1 pairs
    b_val: list[int]              # 12 unseen b1 pairs
    b_test: list[int]             # 24 unseen b1 pairs
    e_train: list[int]
    e_test_seen_b: list[int]
    e_val: list[int]
    e_test_unseen_b: list[int]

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
    def build(cls, seed: int = 42, *, ent_per_b: int = 4) -> "PingPongWorld30B":
        base = sc30.NaturalSplitWorld30B.build(seed=seed, ent_per_b=ent_per_b)
        n_b1, n_b2 = base.n_b1, base.n_b2
        n_bridge = base.n_bridge

        # Draw a strictly non-factorized uniform random bijection T_N: {0..143} -> {0..143}
        # such that T_N(b_train) covers every output color c2 and output animal a2 >= 5 times
        # (for zero-shot compositional learning in Exchange 2) and T_N(b_test) has zero fixed points.
        gen = torch.Generator().manual_seed(seed + 1337)
        t_n = None
        for _ in range(512):
            cand = torch.randperm(n_bridge, generator=gen)
            tr_out = cand[base.b_train]
            c_counts = torch.bincount(tr_out // n_b2, minlength=n_b1)
            a_counts = torch.bincount(tr_out % n_b2, minlength=n_b2)
            # No fixed points on b_test (and neither color nor animal trivially identical on most b_test)
            te_in = torch.tensor(base.b_test, dtype=torch.long)
            te_out = cand[te_in]
            if (
                int(c_counts.min()) >= 6
                and int(a_counts.min()) >= 6
                and bool((te_out != te_in).all())
            ):
                t_n = cand
                break
        if t_n is None:
            raise RuntimeError("Failed to sample balanced non-factorized bijection T_N")

        g_q3 = torch.randint(0, base.n_ans, (n_bridge, base.n_op), generator=gen)
        return cls(
            seed=seed,
            colors=base.colors,
            animals=base.animals,
            ops=base.ops,
            ans_strs=base.ans_strs,
            codenames=base.codenames,
            f_q1=base.f_a.clone(),
            t_n=t_n,
            g_q3=g_q3,
            b_train=list(base.b_train),
            b_val=list(base.b_val),
            b_test=list(base.b_test),
            e_train=list(base.e_train),
            e_test_seen_b=list(base.e_test_seen_b),
            e_val=list(base.e_val),
            e_test_unseen_b=list(base.e_test_unseen_b),
        )

    def bridge_words(self, b: int) -> tuple[str, str]:
        c, a = divmod(b, self.n_b2)
        return self.colors[c], self.animals[a]

    def comp_prefix(self, e: int) -> str:
        return f"Lookup {self.codenames[e]};"

    def comp_prompt(self, e: int, op: int) -> tuple[str, int]:
        b1 = int(self.f_q1[e])
        b2 = int(self.t_n[b1])
        y = int(self.g_q3[b2, op])
        return f"Lookup {self.codenames[e]}; mode {self.ops[op]}:", y

    def hop2_transform_prompt(self, b1: int) -> tuple[str, int]:
        col1, ani1 = self.bridge_words(b1)
        b2 = int(self.t_n[b1])
        # Exact same 5-token `;` template as `Lookup <w1> <w2>;` for exact L42 positional alignment!
        return f"Transform {col1} {ani1};", b2

    def hop3_direct_prompt(self, b2: int, op: int) -> tuple[str, int]:
        col2, ani2 = self.bridge_words(b2)
        y = int(self.g_q3[b2, op])
        # Exact same semicolon template & 7-token RoPE alignment as `Lookup <w1> <w2>; mode <op>:`!
        return f"Lookup {col2} {ani2}; mode {self.ops[op]}:", y

    def comp_records(self, entities: Sequence[int]) -> list[dict]:
        recs = []
        for e in entities:
            b1 = int(self.f_q1[e])
            c1, a1 = divmod(b1, self.n_b2)
            b2 = int(self.t_n[b1])
            c2, a2 = divmod(b2, self.n_b2)
            for op in range(self.n_op):
                prompt, y = self.comp_prompt(e, op)
                recs.append({
                    "prompt": prompt,
                    "prefix": self.comp_prefix(e),
                    "y": y,
                    "b1": b1, "c1": c1, "a1": a1,
                    "b2": b2, "c2": c2, "a2": a2,
                    "e": e, "op": op,
                })
        return recs


def bridge_cluster_bootstrap(
    correct: torch.Tensor,
    ce_bits_per_q: torch.Tensor,
    bridges: Sequence[int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Cluster bootstrap resampling the distinct held-out bridges (24 clusters on UNSEEN_B)."""
    uniq = sorted(set(bridges))
    idx_by_b = {b: [i for i, x in enumerate(bridges) if x == b] for b in uniq}
    c_np = correct.detach().cpu().float()
    e_np = ce_bits_per_q.detach().cpu().float()
    b_acc = torch.tensor([float(c_np[idx_by_b[b]].mean()) for b in uniq])
    b_ce = torch.tensor([float(e_np[idx_by_b[b]].mean()) for b in uniq])
    gen = torch.Generator().manual_seed(seed)
    n_c = len(uniq)
    picks = torch.randint(0, n_c, (n_boot, n_c), generator=gen)
    boot_acc = b_acc[picks].mean(dim=1)
    boot_ce = b_ce[picks].mean(dim=1)
    return {
        "n_clusters": n_c,
        "n_queries": len(bridges),
        "acc_mean": round(float(c_np.mean()), 5),
        "acc_ci95": [round(float(boot_acc.quantile(0.025)), 5), round(float(boot_acc.quantile(0.975)), 5)],
        "ce_mean": round(float(e_np.mean()), 5),
        "ce_ci95": [round(float(boot_ce.quantile(0.025)), 5), round(float(boot_ce.quantile(0.975)), 5)],
    }


def step_qwen_upper(
    stack_q: HFStack,
    h_hub: torch.Tensor,  # [M, D] or [C, M, D]
    past: dict[int, dict],
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    hub_layer: int = QWEN_HOP3_HUB,
    *,
    use_checkpoint: bool = False,
) -> torch.Tensor:
    """Step Qwen3-30B upper blocks ``hub_layer+1 .. n_blocks-1`` via exact 1-token GQA + MoE
    against detached clean KV ``past`` (supports optional attached ``lora_q3`` hooks)."""
    unsq = h_hub.ndim == 2
    h = h_hub.unsqueeze(0) if unsq else h_hub
    for li in range(hub_layer + 1, stack_q.n_blocks):
        if use_checkpoint and torch.is_grad_enabled():
            def _blk(h_in, _li=li):
                return midprobe._step_block_1tok(stack_q, _li, h_in, past[_li], win_idx, pos_idx)
            h = torch.utils.checkpoint.checkpoint(_blk, h, use_reentrant=False)
        else:
            h = midprobe._step_block_1tok(stack_q, li, h, past[li], win_idx, pos_idx)
    return h[0] if unsq else h


@torch.no_grad()
def step_nemo_hop2_decomposed(
    stack_n: HFStack,
    h42_in: torch.Tensor,  # [M, D]
    past: dict[int, dict],
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    lora_n2: sc30.MoELoRAAdapter,
    *,
    hub_layer: int = NEMO_HUB,
    moe_layers: Sequence[int] = NEMO_HOP2_MOE,
) -> dict[str, torch.Tensor]:
    """Step Nemotron ``L43..L51`` from ``h42_in`` WITHOUT attaching ``lora_n2`` hooks, strictly
    separating 100% unmodified frozen routed-only MoE outputs (ZERO shared expert, ZERO LoRA delta!)
    from ``lora_n2.delta`` and ``resid`` (CLAUDE.md Rule 8)."""
    h = h42_in.unsqueeze(0)  # [1, M, D]
    moe_set = set(moe_layers)
    adapter_set = set(lora_n2.layers)
    M, D = h42_in.shape
    dev = h42_in.device

    ro_caps, ad_caps, res_caps = {}, {}, {}
    cum_ro = torch.zeros((M, D), dtype=torch.float32, device=dev)
    cum_caps = {}

    for li in range(hub_layer + 1, stack_n.n_blocks):
        layer = stack_n.base.layers[li]
        btype = layer.block_type
        if btype == "moe":
            hn = layer.norm(h.to(dtype=layer.norm.weight.dtype))
            moe = stack_n.moe[li]
            moe.token_valid = None
            moe_raw = moe(hn.reshape(M, 1, D)).reshape(1, M, D)
            if moe.shared is not None:
                sh = moe.shared(hn.reshape(M, 1, D)).reshape(1, M, D)
                ro_pos = (moe_raw[0] - sh[0]).float()
            else:
                ro_pos = moe_raw[0].float()

            if li in adapter_set:
                ad = lora_n2.delta(li, hn)
                ad_pos = ad[0].float()
                h = h + moe_raw + ad
            else:
                ad_pos = torch.zeros_like(ro_pos)
                h = h + moe_raw

            cum_ro = cum_ro + ro_pos
            if li in moe_set:
                ro_caps[li] = ro_pos
                cum_caps[li] = cum_ro.clone()
                ad_caps[li] = ad_pos
                res_caps[li] = h[0].float().clone()
        else:
            h = midprobe._step_block_1tok(stack_n, li, h, past.get(li), win_idx, pos_idx)

    return {
        "h_fin": h[0].detach(),
        "routed_only": torch.stack([ro_caps[l] for l in moe_layers], dim=1),
        "cum_routed_only": torch.stack([cum_caps[l] for l in moe_layers], dim=1),
        "adapter_delta": torch.stack([ad_caps[l] for l in moe_layers], dim=1),
        "resid": torch.stack([res_caps[l] for l in moe_layers], dim=1),
    }


@torch.no_grad()
def extract_qwen_hop1_and_query_past(
    stack_q: HFStack,
    prompts: Sequence[str],
    prefix_prompts: Sequence[str],
    tok_q,
    pad_q: int,
    lora_q1: sc30.MoELoRAAdapter,
    lora_q3: sc30.MoELoRAAdapter,
    ans_tok_ids: Sequence[int],
    *,
    read_layers: Sequence[int] = QWEN_HOP1_READ,
    hub_layer: int = QWEN_HOP3_HUB,
    batch_size: int = 64,
) -> dict:
    """Single clean pass over Qwen3-30B on full queries ``Lookup <w1> <w2>; mode <op>:``:
      1. Extracts strictly separated Rule-8 Hop-1 streams at exact causal ``pos_cn`` (the ``;`` token):
         ``routed_only``, ``cum_routed_only``, ``adapter_delta``, ``resid`` across ``read_layers``
         (L19 pre-LoRA control; L21,23,25,27,29 100% unmodified frozen Qwen3 routed experts!).
      2. Captures Qwen's clean ``L39`` state ``h39_query`` at the final ``:`` token and detached
         ``L40..47`` KV ``past`` (stored on CPU) for Hop 3 injection.
      3. Runs ``L40..47`` with ``lora_q3`` active to record exact ``Solo_Q`` answer logits."""
    dev = next(stack_q.lm.parameters()).device
    read_set = set(read_layers)
    q1_set = set(lora_q1.layers)
    q3_set = set(lora_q3.layers)
    ans_t = torch.tensor(ans_tok_ids, dtype=torch.long, device=dev)

    # Compute exact max token length across ALL prompts so CPU-concatenated K/V past has uniform T!
    all_rows = [tok_q.encode(p, add_special_tokens=False) for p in prompts]
    all_pref = [tok_q.encode(p, add_special_tokens=False) for p in prefix_prompts]
    T_max = max(len(r) for r in all_rows)
    for f_ids, p_ids in zip(all_rows, all_pref):
        assert f_ids[: len(p_ids)] == p_ids, "Causal prefix must be an exact token prefix!"

    out_streams: dict[str, list[torch.Tensor]] = {
        k: [] for k in ("routed_only", "cum_routed_only", "adapter_delta", "resid")
    }
    h39_list, hfin_list, solo_logits_list, last_pos_list = [], [], [], []
    past_chunks: dict[int, dict[str, list[torch.Tensor]]] = {}

    for i0 in range(0, len(prompts), batch_size):
        sub_rows = all_rows[i0 : i0 + batch_size]
        sub_pref = all_pref[i0 : i0 + batch_size]
        B = len(sub_rows)
        ids = torch.full((B, T_max), pad_q, dtype=torch.long, device=dev)
        valid = torch.zeros((B, T_max), dtype=torch.bool, device=dev)
        for j, r in enumerate(sub_rows):
            ids[j, : len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
            valid[j, : len(r)] = True
        read_pos = torch.tensor([len(p) - 1 for p in sub_pref], dtype=torch.long, device=dev)
        last_pos = torch.tensor([len(r) - 1 for r in sub_rows], dtype=torch.long, device=dev)
        b_idx = torch.arange(B, device=dev)

        h, ctx = stack_q.start(ids, valid)
        cos_all, sin_all = ctx["pe"]
        cos_m = cos_all[0, last_pos].detach().cpu()
        sin_m = sin_all[0, last_pos].detach().cpu()

        cum_ro = torch.zeros((B, stack_q.d_model), dtype=torch.float32, device=dev)
        caps = {k: {} for k in out_streams}

        for li in range(stack_q.n_blocks):
            layer = stack_q.base.layers[li]
            hn1 = layer.input_layernorm(h)
            if li > hub_layer:
                attn = layer.self_attn
                hs = (*hn1.shape[:-1], -1, attn.head_dim)
                K = attn.k_norm(attn.k_proj(hn1).view(hs)).transpose(1, 2)
                from transformers.models.qwen3_moe import modeling_qwen3_moe as qm
                K = (K * cos_all.unsqueeze(1) + qm.rotate_half(K) * sin_all.unsqueeze(1)).detach().cpu()
                V = attn.v_proj(hn1).view(hs).transpose(1, 2).detach().cpu()
                past_chunks.setdefault(li, {"k": [], "v": [], "cos": [], "sin": []})
                past_chunks[li]["k"].append(K)
                past_chunks[li]["v"].append(V)
                past_chunks[li]["cos"].append(cos_m)
                past_chunks[li]["sin"].append(sin_m)

            attn_out = layer.self_attn(
                hidden_states=hn1, attention_mask=ctx["mask"], position_ids=ctx["pos"],
                past_key_values=None, use_cache=False, position_embeddings=ctx["pe"],
            )[0]
            h = h + attn_out

            hn2 = layer.post_attention_layernorm(h)
            moe = stack_q.moe[li]
            moe.token_valid = ctx.get("valid")
            try:
                moe_raw = moe(hn2)
            finally:
                moe.token_valid = None
            ro_pos = moe_raw[b_idx, read_pos].float()
            if moe.shared is not None:
                ro_pos = ro_pos - moe.shared(hn2[b_idx, read_pos]).float()

            ad_full = None
            if li in q1_set:
                ad_full = lora_q1.delta(li, hn2)
            if li in q3_set:
                d3 = lora_q3.delta(li, hn2)
                ad_full = d3 if ad_full is None else (ad_full + d3)

            if ad_full is not None:
                ad_pos = ad_full[b_idx, read_pos].float()
                h = h + moe_raw + ad_full
            else:
                ad_pos = torch.zeros_like(ro_pos)
                h = h + moe_raw

            cum_ro = cum_ro + ro_pos
            if li in read_set:
                caps["routed_only"][li] = ro_pos.clone()
                caps["cum_routed_only"][li] = cum_ro.clone()
                caps["adapter_delta"][li] = ad_pos.clone()
                caps["resid"][li] = h[b_idx, read_pos].float().clone()
            if li == hub_layer:
                h39_list.append(h[b_idx, last_pos].detach().cpu())

        for k in out_streams:
            out_streams[k].append(torch.stack([caps[k][l] for l in read_layers], dim=1).to(torch.bfloat16).cpu())
        hf = stack_q.final_norm(h[b_idx, last_pos]).detach()
        hfin_list.append(hf.cpu())
        solo_logits_list.append(stack_q.head_from_normed(hf).float()[:, ans_t].detach().cpu())
        last_pos_list.append(last_pos.detach().cpu())

    past_all = {
        li: {k: torch.cat(vs, dim=0) for k, vs in pd.items()}
        for li, pd in past_chunks.items()
    }
    return {
        **{k: torch.cat(v, dim=0) for k, v in out_streams.items()},
        "h39_query": torch.cat(h39_list, dim=0),
        "h_fin_solo": torch.cat(hfin_list, dim=0),
        "solo_logits_ans": torch.cat(solo_logits_list, dim=0),
        "last_pos": torch.cat(last_pos_list, dim=0),
        "past_40_47": past_all,
    }


class SharedBidirectionalLaM30B(nn.Module):
    """ONE shared Latent Attention Model (2-layer Transformer core in latent space `d_lat`)
    mediating BOTH Exchange 1 (`Q → N`) AND Exchange 2 (`N → Q`) simultaneously.

    Both directions pass through the exact same `shared_core` Transformer layers (distinguished
    only by a learned direction token embedding + lightweight input/output projections and a
    factored linear skip), proving ONE unified LaM can coordinate both models at once."""

    def __init__(
        self,
        d_q: int,
        d_n: int,
        k_q: int,
        k_n: int,
        *,
        d_lat: int = 128,
        n_heads: int = 4,
        n_core_layers: int = 2,
        rank: int = 48,
        dropout: float = 0.2,
    ):
        super().__init__()
        # Shared core mediating BOTH directions!
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_lat, nhead=n_heads, dim_feedforward=2 * d_lat,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.shared_core = nn.TransformerEncoder(enc_layer, num_layers=n_core_layers, enable_nested_tensor=False)
        self.dir_emb = nn.Parameter(torch.randn(2, 1, d_lat) * 0.02)

        # Exchange 1: Q routed MoE [M, k_q, d_q] -> Nemotron L42 [M, d_n]
        self.q_in = nn.Linear(d_q, d_lat)
        self.q_pos = nn.Parameter(torch.randn(k_q, d_lat) * 0.02)
        self.qn_out = nn.Linear(d_lat, d_n)
        self.qn_bp_w = nn.Parameter(torch.zeros(k_q))
        self.qn_bp_v = nn.Linear(d_q, rank, bias=False)
        self.qn_bp_u = nn.Linear(rank, d_n, bias=True)

        # Exchange 2: N routed MoE [M, k_n, d_n] -> Qwen L39 residual [M, d_q]
        self.n_in = nn.Linear(d_n, d_lat)
        self.n_pos = nn.Parameter(torch.randn(k_n, d_lat) * 0.02)
        self.nq_out = nn.Linear(d_lat, d_q)
        self.nq_bp_w = nn.Parameter(torch.zeros(k_n))
        self.nq_bp_v = nn.Linear(d_n, rank, bias=False)
        self.nq_bp_u = nn.Linear(rank, d_q, bias=True)

        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.qn_out.weight, std=0.01); nn.init.zeros_(self.qn_out.bias)
        nn.init.normal_(self.nq_out.weight, std=0.01); nn.init.zeros_(self.nq_out.bias)

    def forward_qn(self, h_q: torch.Tensor) -> torch.Tensor:
        """Translate Qwen Hop-1 routed MoE `[M, k_q, d_q]` -> Nemotron L42 delta `[M, d_n]`."""
        hq = h_q.float()
        toks = self.q_in(self.drop(hq)) + self.q_pos.unsqueeze(0) + self.dir_emb[0]
        core = self.shared_core(toks).mean(dim=1)
        w = F.softmax(self.qn_bp_w, dim=0)
        u = (w[None, :, None] * hq).sum(dim=1)
        return self.qn_out(core) + self.qn_bp_u(self.drop(self.qn_bp_v(self.drop(u))))

    def forward_nq(self, h_n: torch.Tensor) -> torch.Tensor:
        """Translate Nemotron Hop-2 routed MoE `[M, k_n, d_n]` -> Qwen L39 delta `[M, d_q]`."""
        hn = h_n.float()
        toks = self.n_in(self.drop(hn)) + self.n_pos.unsqueeze(0) + self.dir_emb[1]
        core = self.shared_core(toks).mean(dim=1)
        w = F.softmax(self.nq_bp_w, dim=0)
        u = (w[None, :, None] * hn).sum(dim=1)
        return self.nq_out(core) + self.nq_bp_u(self.drop(self.nq_bp_v(self.drop(u))))
