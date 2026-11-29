"""Freshness probe on cached features (Astra review 4; docs/HANDOFF.md, 2026-11-10).

The bus lets a reader read a donor token only once it is closed (CLAUDE.md rule 7), and closure is per
pre-token, so the freshest readable donor state usually lags the reader (zh: median 5 chars). Would a
donor state that has read exactly the reader's prefix help? This asks cheaply, before building fresh
states into ``HFFusedPair``: each frozen model runs once to cache features, then small adapters train
on the cache (no backward pass through either model).

At a reader input position t that has read p whole chars (``data.reader_ends``):
- reader: its final hidden state after the final norm (``x``, what the LM head reads), its next token,
  and its solo nats there;
- stale donor: the donor's state at its freshest input token closed by p (closed end <= p, most chars
  read; ``stale_index``), from one full-window run: the freshest state the bus can read today. A
  closed token's state is final, so this equals a run on ``text[:p]`` at that token;
- fresh donor: the donor run on exactly ``text[:p]`` (every token an input; ``prefix_ids``), state at
  its last token: it has read exactly p chars (age 0), prefix-honest by construction.
Each donor state comes as two carriers: the routed expert outputs of one MoE block (``idx`` [k],
``slots`` [k, d], as the bus sees them; CLAUDE.md rule 8) and the final residual (pre-norm), an easier
control.

``ProbeAdapter`` adds ``MLP(LN x) + Attn(LN x -> donor slots + a null slot)`` to x; logits =
head(x + delta), CE against the reader's own next token. Both paths are low-rank deltas (hidden sizes
``d_mlp`` and ``d``, kept small: the first fit, d = 256 on 4.3k samples, overfit from epoch 1) and
``fit_adapter`` validates every few steps and stops early. The receiver-only control is the same
architecture with the donor information removed (zeroed): its MLP path can learn any reader-only
correction, though some donor weights go unused. Each
is scored on held-out documents with the correct donor and with a wrong one (another source,
``pair_partner``). Fresh states are useful only if fresh-correct beats stale-correct, receiver-only
AND fresh-wrong. "Fresh" means fresh through p whole chars: a reader token that ends inside a char has
some of its bytes, the donor none.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from blammoe.pilot.audit import consumed_chars
from blammoe.pilot.data import TokView, reader_ends
from blammoe.stats import paired_bootstrap_diff


@dataclass
class Sample:
    t: int  # reader input position
    p: int  # whole chars it has read
    stale: int  # donor input position of the freshest state closed by p
    age: int  # p minus the chars that state has read


def stale_index(donor: TokView, p: int) -> tuple[int, int] | None:
    """(donor input position, age) of the freshest donor state closed by char p: closed end <= p, the
    most whole chars read (ties: the later token). Zero-width tokens (BOS) read nothing and don't count;
    the donor's last token is only a target. None if nothing is closed yet."""
    ends, best = reader_ends(donor.offsets), None
    for j in range(len(donor.ids) - 1):
        s, e = donor.offsets[j]
        if e > s and donor.closed[j] <= p and (best is None or ends[j] >= ends[best]):
            best = j
    return None if best is None else (best, p - ends[best])


def sample_positions(reader: TokView, donor: TokView, skip_chars: int, n: int, gen: torch.Generator) -> list[Sample]:
    """Up to n reader input positions that have read >= ``skip_chars`` whole chars and have a closed
    donor state, drawn uniformly with ``gen``, in position order."""
    ends = reader_ends(reader.offsets)
    cand = [t for t in range(len(reader.ids) - 1) if ends[t] >= skip_chars]
    out = []
    for k in torch.randperm(len(cand), generator=gen).tolist():
        st = stale_index(donor, ends[cand[k]])
        if st is not None:
            out.append(Sample(cand[k], ends[cand[k]], *st))
            if len(out) == n:
                break
    return sorted(out, key=lambda s: s.t)


def prefix_ids(tokenizer, text: str, p: int) -> list[int]:
    """The donor's tokens for exactly ``text[:p]`` (special tokens as in ``data.tokenize``); checked
    against their bytes (``audit.consumed_chars``)."""
    ids = list(tokenizer(text[:p], add_special_tokens=True, split_special_tokens=True)["input_ids"])
    got = consumed_chars(tokenizer, ids, text)
    if got != p:
        raise ValueError(f"prefix tokens spell {got} chars, not {p}")
    return ids


@torch.no_grad()
def stack_states(stack, rows: list[list[int]], pos: list[list[int]], layer: int | None, pad: int) -> dict:
    """Run an ``HFStack`` on right-padded ``rows``; at positions ``pos[i]`` of row i: ``resid`` [n, d]
    (the last block's output, before the final norm) and, if ``layer`` is a MoE block, its routed
    ``idx`` [n, k] and ``slots`` [n, k, d]."""
    dev = next(stack.lm.parameters()).device
    x = torch.full((len(rows), max(len(r) for r in rows)), pad, dtype=torch.long)
    valid = torch.zeros(x.shape, dtype=torch.bool)
    for i, r in enumerate(rows):
        x[i, :len(r)] = torch.tensor(r)
        valid[i, :len(r)] = True
    h, ctx = stack.start(x.to(dev), valid.to(dev))
    moe = None if layer is None else stack.moe[layer]
    idx = slots = None
    try:
        if moe is not None:
            moe.record = True
        for i in range(stack.n_blocks):
            h = stack.block(i, h, ctx)
            if moe is not None and i == layer:
                idx, slots = moe.last_idx, moe.last_slots
                moe.record, moe.last_idx, moe.last_slots = False, None, None
    finally:
        if moe is not None:
            moe.record = False
    b = torch.tensor([i for i, ps in enumerate(pos) for _ in ps], device=dev)
    t = torch.tensor([q for ps in pos for q in ps], device=dev)
    out = {"resid": h[b, t]}
    if idx is not None:
        out["idx"], out["slots"] = idx[b, t], slots[b, t]
    return out


class ProbeAdapter(nn.Module):
    """x -> x + MLP(LN(std(x))) + out(Attn(LN(std(x)) -> [null; LN(std(slots)) + expert tag])).
    Both outputs start at zero, so an untrained adapter is the reader alone. ``idx`` < 0 marks a
    slot that is no expert (the final residual carrier, or a zeroed donor). ``d_mlp`` == 0 omits
    the reader MLP path (useful for donor-only adapters so a reader-only MLP cannot trigger early
    stopping before the donor path trains). ``set_input_stats`` registers train-split per-channel
    mean/std so LLM residual outlier channels do not crush ``LayerNorm``."""

    def __init__(self, d_reader: int, d_donor: int, n_experts: int, d: int = 256, heads: int = 4,
                 d_mlp: int | None = None, dropout: float = 0.0):
        super().__init__()
        if d % heads:
            raise ValueError("d must divide by heads")
        self.n_experts, self.heads = n_experts, heads
        self.register_buffer("x_mean", torch.zeros(d_reader))
        self.register_buffer("x_std", torch.ones(d_reader))
        self.register_buffer("s_mean", torch.zeros(d_donor))
        self.register_buffer("s_std", torch.ones(d_donor))
        self.ln_x, self.ln_s = nn.LayerNorm(d_reader), nn.LayerNorm(d_donor)
        d_mlp = d if d_mlp is None else d_mlp
        self.mlp = (nn.Sequential(nn.Linear(d_reader, d_mlp), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_mlp, d_reader))
                    if d_mlp > 0 else None)
        self.drop = nn.Dropout(dropout)
        self.q, self.k, self.v = nn.Linear(d_reader, d), nn.Linear(d_donor, d), nn.Linear(d_donor, d)
        self.tag = nn.Embedding(n_experts + 1, d)  # the last tag: not an expert
        # Match null's 0.02 scale (default N(0,1) swamps v(s) by ~3x in energy); keep the non-expert
        # tag at zero so resid/carrier inputs do not receive constant random noise at step 0.
        nn.init.normal_(self.tag.weight, std=0.02)
        with torch.no_grad():
            self.tag.weight[n_experts].zero_()
        self.null = nn.Parameter(torch.randn(2, d) * 0.02)
        self.out = nn.Linear(d, d_reader)
        zero_mods = (self.mlp[-1], self.out) if self.mlp is not None else (self.out,)
        for m in zero_mods:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    @torch.no_grad()
    def set_input_stats(self, x: torch.Tensor, slots: torch.Tensor, eps: float = 1e-5) -> None:
        """Register train-split per-channel mean and std for reader ``x`` [N, d_r] and donor
        ``slots`` [N, k, d_d] (falls back to unit std when a channel is constant, e.g. zeroed)."""
        self.x_mean.copy_(x.mean(0).to(self.x_mean.dtype))
        xs = x.std(0)
        self.x_std.copy_(torch.where(xs > eps, xs, torch.ones_like(xs)).to(self.x_std.dtype))
        self.s_mean.copy_(slots.mean((0, 1)).to(self.s_mean.dtype))
        ss = slots.std((0, 1))
        self.s_std.copy_(torch.where(ss > eps, ss, torch.ones_like(ss)).to(self.s_std.dtype))

    def forward(self, x: torch.Tensor, slots: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        n, k, _ = slots.shape
        z = self.ln_x((x - self.x_mean) / self.x_std)
        s = self.ln_s((slots - self.s_mean) / self.s_std)
        tag = self.tag(torch.where(idx < 0, self.n_experts, idx))
        K = torch.cat([self.null[0].expand(n, 1, -1), self.k(s) + tag], 1)  # [n, 1 + k, d]
        V = torch.cat([self.null[1].expand(n, 1, -1), self.v(s) + tag], 1)
        H, dh = self.heads, K.shape[-1] // self.heads
        Q = self.q(z).view(n, H, dh)
        att = torch.einsum("nhd,nshd->nhs", Q, K.view(n, k + 1, H, dh)) / math.sqrt(dh)
        o = torch.einsum("nhs,nshd->nhd", att.softmax(-1), V.view(n, k + 1, H, dh)).reshape(n, H * dh)
        delta = self.out(self.drop(o))
        if self.mlp is not None:
            delta = self.mlp(z) + delta
        return x + delta


def head_nats(x: torch.Tensor, target: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
    """[n] nats of ``target`` under logits ``x @ w.T + b`` (float32 or wider)."""
    return F.cross_entropy(F.linear(x, w, b), target, reduction="none")


def fit_adapter(ad: ProbeAdapter, train: tuple, w, b, *, steps: int, lr: float, batch: int, seed: int,
                track: tuple | None = None, val: tuple | None = None, weight_decay: float = 0.01,
                val_every: int = 50, patience: int = 0, warmup: int = 0) -> dict:
    """AdamW on mean CE through the frozen head, at most ``steps`` steps (batches from reshuffled passes
    over ``train``; lr rises linearly over ``warmup`` steps); ``train`` / ``track`` / ``val`` =
    (x, slots, idx, target). Every ``val_every`` steps (and at the last) the current model is scored on
    ``track`` (a fixed train subset) and ``val``; with ``val`` training stops after ``patience``
    scorings in a row without a new best (0: never) and the best-val weights are restored. Returns
    {"steps": [...], "track": [...], "val": [...], "best_step": k, "stopped": last step run} (mean nats;
    step 0 = before training)."""
    decay = [p for n, p in ad.named_parameters() if p.requires_grad and p.ndim >= 2 and not n.startswith(("tag.", "null"))]
    nodecay = [p for n, p in ad.named_parameters() if p.requires_grad and (p.ndim < 2 or n.startswith(("tag.", "null")))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": nodecay, "weight_decay": 0.0}], lr=lr)
    gen = torch.Generator().manual_seed(seed)

    def score(d):
        if d is None:
            return None
        ad.eval()
        return float(adapter_nats(ad, *d, w, b).mean())

    hist = {"steps": [0], "track": [score(track)], "val": [score(val)]}
    best, best_state = hist["val"][0], {k: v.clone() for k, v in ad.state_dict().items()}
    best_step = step = bad = 0
    x, slots, idx, target = train
    while step < steps and not (patience and bad >= patience):
        for k in torch.randperm(len(x), generator=gen).split(batch):
            k = k.to(x.device)
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / max(1, warmup))
            ad.train()
            loss = head_nats(ad(x[k], slots[k], idx[k]), target[k], w, b).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % val_every == 0 or step == steps:
                hist["steps"].append(step)
                hist["track"].append(score(track))
                hist["val"].append(score(val))
                if val is not None and hist["val"][-1] < best:
                    best, best_step, bad = hist["val"][-1], step, 0
                    best_state = {k: v.clone() for k, v in ad.state_dict().items()}
                elif val is not None:  # without validation there is nothing to be patient about
                    bad += 1
            if step == steps or (val is not None and patience and bad >= patience):
                break
    if val is not None:
        ad.load_state_dict(best_state)
    else:
        best_step = step
    ad.eval()
    hist["best_step"], hist["stopped"] = best_step, step
    return hist


@torch.no_grad()
def adapter_nats(ad: ProbeAdapter | None, x, slots, idx, target, w, b, batch: int = 256) -> torch.Tensor:
    """[n] float64 nats on the CPU, ``batch`` rows of logits at a time; ``ad`` None = the reader alone."""
    out = []
    if ad is not None and ad.training:
        raise ValueError("score an adapter in eval mode (dropout)")
    for s in range(0, len(x), batch):
        xs = x[s:s + batch] if ad is None else ad(x[s:s + batch], slots[s:s + batch], idx[s:s + batch])
        out.append(head_nats(xs, target[s:s + batch], w, b).double().cpu())
    return torch.cat(out)


def pair_partner(windows: list[int], sources: dict[int, str], seed: int) -> tuple[list[int], list[str]]:
    """Wrong donors from disjoint source pairs: the sources are shuffled (``seed``) into pairs (a three-way
    cycle if their number is odd) and swap donors within each pair, so a pair is one bootstrap cluster
    for wrong-donor comparisons (each outcome uses only its own pair's documents). The k-th window of a
    source takes the k-th (mod) window of its partner source, and sample j of a window that window's
    sample j (mod its count). Returns (wrong donor sample index, cluster) per sample."""
    wins = list(dict.fromkeys(windows))
    srcs = list(dict.fromkeys(sources[w] for w in wins))
    if len(srcs) < 2:
        raise ValueError("a wrong partner needs 2+ sources")
    perm = [srcs[i] for i in torch.randperm(len(srcs), generator=torch.Generator().manual_seed(seed)).tolist()]
    groups = [perm[i:i + 2] for i in range(0, len(perm) - len(perm) % 2, 2)]
    if len(perm) % 2:
        groups[-1].append(perm[-1])
    nxt, cluster = {}, {}
    for g, grp in enumerate(groups):
        for a, src in enumerate(grp):
            nxt[src], cluster[src] = grp[(a + 1) % len(grp)], f"pair{g}"
    by_src = {src: [w for w in wins if sources[w] == src] for src in srcs}
    members = {w: [i for i, x in enumerate(windows) if x == w] for w in wins}
    out = [0] * len(windows)
    for src in srcs:
        for k, w in enumerate(by_src[src]):
            mates = by_src[nxt[src]]
            v = mates[k % len(mates)]
            for j, i in enumerate(members[w]):
                out[i] = members[v][j % len(members[v])]
    return out, [cluster[sources[w]] for w in windows]


AGE_SPLITS = (("all", 0, 1 << 60), ("age0", 0, 0), ("stale", 1, 1 << 60))


def summarize(nats: dict[str, torch.Tensor], sources: list[str], ages: list[int],
              clusters: list[str] | None = None) -> dict:
    """Bits per reader token per condition, and the key differences with paired bootstrap CIs, for all
    samples and split by the stale state's age (0 = the stale state is already fresh). Correct-donor
    comparisons resample source documents; a comparison with a wrong donor resamples ``clusters``
    (``pair_partner``'s source pairs), since its outcomes depend on both documents of a pair.
    ``base`` is the reader through the cached float32 head (what every adapter is scored with),
    ``native_solo`` the reader's own head at collection (bf16 on the real model)."""
    LN2 = math.log(2)
    out = {}
    for split, lo, hi in AGE_SPLITS:
        keep = [i for i, a in enumerate(ages) if lo <= a <= hi]
        if not keep:
            out[split] = None
            continue

        def rows(c: str, group: list[str]) -> list[list[float]]:
            acc: dict[str, list] = {}
            for i in keep:
                r = acc.setdefault(group[i], [0.0, 0])
                r[0] += float(nats[c][i]) / LN2
                r[1] += 1
            return list(acc.values())

        r = {"n": len(keep), "bits": {c: sum(float(nats[c][i]) for i in keep) / LN2 / len(keep) for c in nats}}
        pairs = [("receiver", "base")] + ([("base", "native_solo")] if "native_solo" in nats else [])
        for car in ("slots", "resid"):
            if f"fresh_{car}" in nats:
                pairs += [(f"fresh_{car}", "receiver"), (f"fresh_{car}", f"stale_{car}"),
                          (f"fresh_{car}", f"fresh_{car}_wrong"), (f"stale_{car}", "receiver"),
                          (f"stale_{car}", f"stale_{car}_wrong")]
        r["diffs"] = {}
        for x, y in pairs:
            g = clusters if clusters is not None and "_wrong" in x + y else sources
            r["diffs"][f"{x}-{y}"] = paired_bootstrap_diff(rows(x, g), rows(y, g))
        out[split] = r
    return out


def seed_doc_bootstrap(x: torch.Tensor, y: torch.Tensor, groups: list[str], keep: list[int] | None = None,
                       n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Bits per reader token of condition x minus y, with a percentile CI that covers the trainer as
    well as the documents (Astra review 8): ``x`` / ``y`` are [fit seeds, samples] nats, paired by seed
    and sample; each draw resamples whole fit seeds and whole ``groups`` (source documents, or
    ``pair_partner``'s source pairs for a wrong-donor comparison) independently. ``keep`` restricts to
    some samples. With few seeds the interval is rough: read it next to the per-seed values."""
    d = (x.double() - y.double()) / math.log(2)
    keep = list(range(d.shape[1])) if keep is None else keep
    names = list(dict.fromkeys(groups[i] for i in keep))
    gi = torch.tensor([names.index(groups[i]) for i in keep])
    G = torch.zeros(d.shape[0], len(names), dtype=torch.float64).index_add_(1, gi, d[:, keep])
    c = torch.zeros(len(names), dtype=torch.float64).index_add_(0, gi, torch.ones(len(keep), dtype=torch.float64))
    gen = torch.Generator().manual_seed(seed)
    si = torch.randint(0, d.shape[0], (n_boot, d.shape[0]), generator=gen)
    di = torch.randint(0, len(names), (n_boot, len(names)), generator=gen)
    # per draw: the mean over the drawn seeds of (summed bits over the drawn groups / their tokens)
    stat = torch.stack([G[si[b]][:, di[b]].sum(1).mean() / c[di[b]].sum() for b in range(n_boot)])
    return {"diff": float(G.sum(1).mean() / c.sum()), "lo": float(stat.quantile(alpha / 2)),
            "hi": float(stat.quantile(1 - alpha / 2)), "per_seed": [float(v) for v in G.sum(1) / c.sum()],
            "n": len(keep), "n_groups": len(names), "n_seeds": d.shape[0]}


def planted_carrier(w: torch.Tensor, target: torch.Tensor, d_donor: int, alpha: float, scale: float,
                    seed: int, proj_seed: int = 0) -> torch.Tensor:
    """A donor state with a known answer in it, [n, 1, d_donor]: Gaussian noise of norm ~``scale`` plus
    ``alpha * scale`` times the unit direction of the true next token's head row, pushed through a fixed
    random projection (``proj_seed``) into the donor's width. alpha is the signal-to-noise norm ratio;
    0 = pure noise. Asks what the probe can find when the answer is certainly there (the known-answer
    check, docs/HANDOFF.md 2026-11-10 night); ``seed`` draws the noise (use another for eval)."""
    P = torch.randn(w.shape[1], d_donor, generator=torch.Generator().manual_seed(proj_seed), dtype=torch.float32)
    sig = F.normalize(w[target.cpu()].float().cpu() @ P, dim=-1)
    noise = torch.randn(len(target), d_donor, generator=torch.Generator().manual_seed(seed)) / math.sqrt(d_donor)
    return (scale * (alpha * sig + noise))[:, None]


class RidgeAligner(nn.Module):
    """WP4 full-rank vector aligner ``h_donor -> x_reader`` with per-channel donor standardization and
    a scalar blend ``(1 - a) * x + a * pred`` (arXiv 2603.18908 §3.2; spec 1.4 Rung 3)."""

    def __init__(self, d_donor: int, d_reader: int):
        super().__init__()
        self.register_buffer("h_mean", torch.zeros(d_donor))
        self.register_buffer("h_std", torch.ones(d_donor))
        self.lin = nn.Linear(d_donor, d_reader)
        self.alpha = nn.Parameter(torch.zeros(1))

    def predict(self, h: torch.Tensor) -> torch.Tensor:
        return self.lin((h - self.h_mean) / self.h_std)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        a = torch.tanh(self.alpha)
        return (1.0 - a) * x + a * self.predict(h)


@torch.no_grad()
def _linear_nats(x: torch.Tensor, target: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None,
                 batch: int = 256) -> torch.Tensor:
    out = []
    for s in range(0, len(x), batch):
        out.append(head_nats(x[s:s + batch], target[s:s + batch], w, b).double().cpu())
    return torch.cat(out)


def fit_ridge_probe(
    h_tr: torch.Tensor, x_tr: torch.Tensor, h_va: torch.Tensor, x_va: torch.Tensor, t_va: torch.Tensor,
    w: torch.Tensor, b: torch.Tensor | None, *,
    lambdas: tuple[float, ...] = (10.0, 100.0, 500.0, 2000.0, 5000.0, 10000.0, 25000.0),
    alphas: tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.35),
) -> tuple[RidgeAligner, dict]:
    """Closed-form standardized WP4 ridge regression ``h_tr -> x_tr``. Selects ``lambda`` on
    head-column-norm-weighted val MSE and scalar blend ``a`` on val CE."""
    dev = x_tr.device
    mu_h = h_tr.mean(0, keepdim=True)
    sd_h = h_tr.std(0, keepdim=True)
    sd_h = torch.where(sd_h > 1e-5, sd_h, torch.ones_like(sd_h))
    A = ((h_tr - mu_h) / sd_h).double()
    Av = ((h_va - mu_h) / sd_h).double()
    mu_x = x_tr.mean(0, keepdim=True)
    B = (x_tr - mu_x).double()
    AtA, AtB = A.T @ A, A.T @ B
    eye = torch.eye(A.shape[1], dtype=torch.float64, device=dev)
    col_w = w.norm(dim=0, keepdim=True)
    best_lam, best_mse, best_W = lambdas[0], float("inf"), None
    for lam in lambdas:
        W = torch.linalg.solve(AtA + lam * eye, AtB).float()
        pv = Av.float() @ W + mu_x
        mse = float(((pv - x_va) * col_w).pow(2).mean())
        if mse < best_mse:
            best_lam, best_mse, best_W = lam, mse, W
    pv = Av.float() @ best_W + mu_x
    denom = float((x_va - mu_x).pow(2).sum())
    r2 = 1.0 - float((pv - x_va).pow(2).sum()) / max(denom, 1e-30)
    val_base = float(_linear_nats(x_va, t_va, w, b).mean())
    best_a, best_vn = 0.0, val_base
    for a in alphas:
        if a == 0.0:
            continue
        vn = float(_linear_nats((1.0 - a) * x_va + a * pv, t_va, w, b).mean())
        if vn < best_vn:
            best_a, best_vn = a, vn
    aligner = RidgeAligner(h_tr.shape[-1], x_tr.shape[-1]).to(dev)
    with torch.no_grad():
        aligner.h_mean.copy_(mu_h[0])
        aligner.h_std.copy_(sd_h[0])
        aligner.lin.weight.copy_(best_W.T)
        aligner.lin.bias.copy_(mu_x[0])
        aligner.alpha.fill_(math.atanh(best_a))
    aligner.eval()
    return aligner, {"lambda": best_lam, "val_r2": r2, "alpha": best_a, "val_base": val_base, "val_nats": best_vn}


def refine_ridge_ce(
    aligner: RidgeAligner, h_tr: torch.Tensor, x_tr: torch.Tensor, t_tr: torch.Tensor,
    h_va: torch.Tensor, x_va: torch.Tensor, t_va: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, *,
    steps: int = 600, lr: float = 1e-4, alpha_lr: float = 5e-3, anchor: float = 0.05,
    weight_decay: float = 0.05, batch: int = 256, val_every: int = 50, patience: int = 6, seed: int = 0,
) -> dict:
    """Fine-tune a WP4 ``RidgeAligner`` on CE while anchoring ``W, b`` toward the closed-form ridge
    solution (normalized Frobenius drift ``anchor * ||dW||_F^2 / ||W0||_F^2``) so sparse next-token
    CE refines rather than destroys the vector alignment."""
    W0 = aligner.lin.weight.detach().clone()
    b0 = aligner.lin.bias.detach().clone()
    w0_norm2 = W0.pow(2).sum().clamp_min(1e-12)
    b0_norm2 = b0.pow(2).sum().clamp_min(1e-12)
    with torch.no_grad():
        best_v = float(_linear_nats(aligner(x_va, h_va), t_va, w, b).mean())
    # Snapshot BEFORE nudging a=0 -> 0.05 so restoring best_st preserves exact identity if no step beats val0.
    best_st = {k: v.clone() for k, v in aligner.state_dict().items()}
    with torch.no_grad():
        if float(torch.tanh(aligner.alpha.detach())) == 0.0:
            aligner.alpha.fill_(math.atanh(0.05))
    opt = torch.optim.AdamW([
        {"params": [aligner.lin.weight], "lr": lr, "weight_decay": weight_decay},
        {"params": [aligner.lin.bias], "lr": lr, "weight_decay": 0.0},
        {"params": [aligner.alpha], "lr": alpha_lr, "weight_decay": 0.0},
    ])
    gen = torch.Generator().manual_seed(seed)
    best_step = step = bad = 0
    val0 = best_v
    while step < steps and bad < patience:
        for ix in torch.randperm(len(x_tr), generator=gen).split(batch):
            ix = ix.to(x_tr.device)
            aligner.train()
            ce = head_nats(aligner(x_tr[ix], h_tr[ix]), t_tr[ix], w, b).mean()
            reg = anchor * ((aligner.lin.weight - W0).pow(2).sum() / w0_norm2
                            + (aligner.lin.bias - b0).pow(2).sum() / b0_norm2)
            loss = ce + reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % val_every == 0 or step == steps:
                aligner.eval()
                with torch.no_grad():
                    vn = float(_linear_nats(aligner(x_va, h_va), t_va, w, b).mean())
                if vn < best_v:
                    best_v, best_step, bad = vn, step, 0
                    best_st = {k: v.clone() for k, v in aligner.state_dict().items()}
                else:
                    bad += 1
            if step >= steps or bad >= patience:
                break
    aligner.load_state_dict(best_st)
    aligner.eval()
    return {"best_step": best_step, "stopped": step, "alpha": float(torch.tanh(aligner.alpha.detach())),
            "val": [val0, best_v]}


@torch.no_grad()
def fit_scalar_inject(
    x_va: torch.Tensor, c_va: torch.Tensor, t_va: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, *,
    grid: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0),
) -> tuple[float, dict]:
    """Fit a single scalar hidden-state injection gate ``g`` minimizing val CE of ``x + g * c``
    (with golden-section refinement around the best grid point)."""
    c2 = c_va[:, 0] if c_va.ndim == 3 else c_va
    score = lambda g: float(_linear_nats(x_va + g * c2, t_va, w, b).mean())  # noqa: E731
    scores = [score(g) for g in grid]
    best_i = min(range(len(grid)), key=lambda i: scores[i])
    lo = grid[max(0, best_i - 1)]
    hi = grid[min(len(grid) - 1, best_i + 1)]
    best_g, best_v = grid[best_i], scores[best_i]
    if hi > lo:
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        a, d = lo, hi
        c1, c2_ = d - phi * (d - a), a + phi * (d - a)
        f1, f2 = score(c1), score(c2_)
        for _ in range(8):
            if f1 < f2:
                d, c2_, f2 = c2_, c1, f1
                c1 = d - phi * (d - a)
                f1 = score(c1)
            else:
                a, c1, f1 = c1, c2_, f2
                c2_ = a + phi * (d - a)
                f2 = score(c2_)
        for cand_g, cand_v in ((c1, f1), (c2_, f2)):
            if cand_v < best_v:
                best_g, best_v = cand_g, cand_v
    return best_g, {"g": best_g, "val_base": scores[0], "val_nats": best_v}
