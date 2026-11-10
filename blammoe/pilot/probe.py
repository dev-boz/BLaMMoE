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
    """x -> x + MLP(LN x) + out(Attn(LN x -> [null; LN slots + expert tag])). Both outputs start at
    zero, so an untrained adapter is the reader alone. ``idx`` < 0 marks a slot that is no expert
    (the final residual carrier, or a zeroed donor). The reader path has rank <= ``d_mlp`` (None: d)
    and the donor path rank <= ``d``; ``dropout`` acts on both hidden layers (training only)."""

    def __init__(self, d_reader: int, d_donor: int, n_experts: int, d: int = 256, heads: int = 4,
                 d_mlp: int | None = None, dropout: float = 0.0):
        super().__init__()
        if d % heads:
            raise ValueError("d must divide by heads")
        self.n_experts, self.heads = n_experts, heads
        self.ln_x, self.ln_s = nn.LayerNorm(d_reader), nn.LayerNorm(d_donor)
        d_mlp = d if d_mlp is None else d_mlp
        self.mlp = nn.Sequential(nn.Linear(d_reader, d_mlp), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_mlp, d_reader))
        self.drop = nn.Dropout(dropout)
        self.q, self.k, self.v = nn.Linear(d_reader, d), nn.Linear(d_donor, d), nn.Linear(d_donor, d)
        self.tag = nn.Embedding(n_experts + 1, d)  # the last tag: not an expert
        self.null = nn.Parameter(torch.randn(2, d) * 0.02)
        self.out = nn.Linear(d, d_reader)
        for m in (self.mlp[-1], self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, slots: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        n, k, _ = slots.shape
        z, s = self.ln_x(x), self.ln_s(slots)
        tag = self.tag(torch.where(idx < 0, self.n_experts, idx))
        K = torch.cat([self.null[0].expand(n, 1, -1), self.k(s) + tag], 1)  # [n, 1 + k, d]
        V = torch.cat([self.null[1].expand(n, 1, -1), self.v(s) + tag], 1)
        H, dh = self.heads, K.shape[-1] // self.heads
        Q = self.q(z).view(n, H, dh)
        att = torch.einsum("nhd,nshd->nhs", Q, K.view(n, k + 1, H, dh)) / math.sqrt(dh)
        o = torch.einsum("nhs,nshd->nhd", att.softmax(-1), V.view(n, k + 1, H, dh)).reshape(n, H * dh)
        return x + self.mlp(z) + self.out(self.drop(o))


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
    opt = torch.optim.AdamW(ad.parameters(), lr=lr, weight_decay=weight_decay)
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
