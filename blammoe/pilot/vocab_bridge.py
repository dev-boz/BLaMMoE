"""Vocabulary-space bridge: a donor's next-token prediction as evidence about the reader's next token
(docs/HANDOFF.md, 2026-11-10 night).

The freshness probe's learned adapters got nothing from a Qwen state, fresh or stale. A reader of
another vocabulary needs a dictionary between the two token sets, and 32k samples don't teach one. Here
the dictionary is built, not learned: both tokenizers are byte-level, so a donor token and a reader
token agree when one's bytes are a prefix of the other's.

At a reader position the reader has consumed some bytes of the text; the donor state has consumed fewer
or as many. ``known`` = the bytes between the two (empty for a fresh donor state at a char boundary):
text the reader has read and the donor state has not. The donor's next-token distribution is first
conditioned on ``known``, then turned into a mass per reader token v (``compatible_mass``):

    m(v) = P(donor's continuation is compatible with v | it is consistent with the known bytes)

- a donor token whose bytes are a prefix of ``known`` (or that spells nothing) is consistent but says
  nothing about what follows: its mass counts for every v;
- a donor token that spells ``known`` + r (r not empty) counts for the v whose bytes are a prefix of r or
  start with r;
- a donor token that contradicts ``known`` is dropped;
- the mass outside the donor's top-k counts for every v (unknown, so uninformative).
This is a compatibility score, not an exact conditional probability of the continuation (Astra review 9):
the unexamined tail survives the conditioning, and a donor token already inside ``known`` counts for all.
In particular a donor state that is 2+ chars behind the reader usually has its whole next token inside
``known``, so its evidence is flat by construction: "stale ~ 0" here says what a stale state's NEXT-token
prediction is worth, not what the stale state holds.
The reader's logits become ``logits + g * log(m + eps)`` with two learned numbers (``BridgeGate``); g = 0
is the reader alone. Everything here reads only text the reader has consumed, so it is prefix-honest
whenever the donor state is (a closed stale state, or a run on exactly the reader's prefix).
"""
from __future__ import annotations

import torch
from torch import nn

from blammoe.pilot.audit import _BYTES


def vocab_bytes(tokenizer, size: int | None = None) -> list[bytes]:
    """The bytes each token id spells; b"" for special tokens and tokens outside the byte-level alphabet
    (added tokens), which then carry no spelling evidence. ``size`` pads with b"" up to the model head's
    rows (Qwen's head has 151,936 rows for 151,669 tokens)."""
    special = set(tokenizer.all_special_ids)
    out = []
    for i, tok in enumerate(tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))):
        if i in special or tok is None or any(ch not in _BYTES for ch in tok):
            out.append(b"")
        else:
            out.append(bytes(_BYTES[ch] for ch in tok))
    if size is not None:
        if size < len(out):
            raise ValueError(f"head has {size} rows, the tokenizer {len(out)} tokens")
        out += [b""] * (size - len(out))
    return out


class ByteTrie:
    """The reader's tokens by their bytes. Tokens are laid out in depth-first order, so the tokens whose
    bytes start with a string are one contiguous range ``[lo, hi)`` of ``order`` positions."""

    def __init__(self, spell: list[bytes]):
        ids = sorted((i for i, b in enumerate(spell) if b), key=lambda i: spell[i])  # byte order = DFS order
        self.n_tokens = len(spell)
        self.order = ids  # position -> token id
        self._sorted = [spell[i] for i in ids]
        self._at: dict[bytes, list[int]] = {}
        for i in ids:
            self._at.setdefault(spell[i], []).append(i)
        self._cache: dict[bytes, tuple[int, int, tuple[int, ...]]] = {}

    def compatible(self, r: bytes) -> tuple[int, int, tuple[int, ...]]:
        """For a non-empty continuation ``r``: (lo, hi, shorter) = the order range of the tokens whose
        bytes start with r, and the ids of the tokens whose bytes are a proper prefix of r."""
        got = self._cache.get(r)
        if got is None:
            import bisect
            lo = bisect.bisect_left(self._sorted, r)
            # the smallest byte string greater than every string starting with r
            end = r.rstrip(b"\xff")
            hi = len(self._sorted) if not end else bisect.bisect_left(self._sorted, end[:-1] + bytes([end[-1] + 1]))
            shorter = tuple(i for k in range(1, len(r)) for i in self._at.get(r[:k], ()))
            got = self._cache[r] = (lo, hi, shorter)
        return got


def compatible_mass(trie: ByteTrie, donor: list[tuple[bytes, float]], known: bytes) -> tuple[float, list, list]:
    """One sample's evidence, unnormalised: (const, ranges [(lo, hi, p)], points [(token id, p)]).
    ``donor`` = (bytes, probability) of the donor's top next tokens. m(v) = (const + the p of every range
    holding v's order position + the p of every point at v) / Z with Z = const + all range p's (each
    informative donor token has exactly one range entry, possibly empty) -- see ``dense_mass``."""
    const = max(0.0, 1.0 - sum(p for _, p in donor))  # outside the top-k: unknown
    ranges, points = [], []
    for b, p in donor:
        if not b or known.startswith(b):
            const += p
        elif b.startswith(known):
            lo, hi, shorter = trie.compatible(b[len(known):])
            ranges.append((lo, hi, p))
            points += [(i, p) for i in shorter]
    return const, ranges, points


class MassTable:
    """The evidence of many samples, packed for ``dense``: per sample const and Z, and flat lists of
    (sample, lo, hi, p) ranges and (sample, token, p) points."""

    def __init__(self, trie: ByteTrie, items: list[tuple[float, list, list]]):
        self.n, self.V, self.n_order = len(items), trie.n_tokens, len(trie.order)
        self.pos = torch.full((self.V,), len(trie.order), dtype=torch.long)  # token id -> order position (specials: a zero slot)
        self.pos[torch.tensor(trie.order, dtype=torch.long)] = torch.arange(len(trie.order))
        self.const = torch.tensor([c for c, _, _ in items], dtype=torch.float32)
        self.z = torch.tensor([c + sum(p for *_, p in r) for c, r, _ in items], dtype=torch.float32)
        rs = [(s, lo, hi, p) for s, (_, r, _) in enumerate(items) for lo, hi, p in r]
        ps = [(s, i, p) for s, (_, _, pt) in enumerate(items) for i, p in pt]
        self.r_idx = torch.tensor([r[:3] for r in rs], dtype=torch.long).reshape(-1, 3)
        self.r_p = torch.tensor([r[3] for r in rs], dtype=torch.float32)
        self.p_idx = torch.tensor([p[:2] for p in ps], dtype=torch.long).reshape(-1, 2)
        self.p_p = torch.tensor([p[2] for p in ps], dtype=torch.float32)
        # ranges and points are in sample order: [start, end) of each sample's entries
        self.r_ptr = torch.searchsorted(self.r_idx[:, 0].contiguous(), torch.arange(self.n + 1))
        self.p_ptr = torch.searchsorted(self.p_idx[:, 0].contiguous(), torch.arange(self.n + 1))

    def take(self, order: list[int]) -> "MassTable":
        """The table with sample k = this table's sample ``order[k]`` (a wrong-donor control)."""
        out = object.__new__(MassTable)
        out.n, out.V, out.pos, out.n_order = len(order), self.V, self.pos, self.n_order
        o = torch.tensor(order, dtype=torch.long)
        out.const, out.z = self.const[o], self.z[o]
        for name, ptr in (("r", self.r_ptr), ("p", self.p_ptr)):
            idx, p = getattr(self, f"{name}_idx"), getattr(self, f"{name}_p")
            sel = torch.cat([torch.arange(int(ptr[s]), int(ptr[s + 1])) for s in order] or [torch.zeros(0, dtype=torch.long)])
            new = idx[sel].clone()
            new[:, 0] = torch.repeat_interleave(torch.arange(len(order)), (ptr[o + 1] - ptr[o]))
            setattr(out, f"{name}_idx", new)
            setattr(out, f"{name}_p", p[sel])
            setattr(out, f"{name}_ptr", torch.searchsorted(new[:, 0].contiguous(), torch.arange(len(order) + 1)))
        return out

    def dense(self, s0: int, s1: int, device=None) -> torch.Tensor:
        """m [s1 - s0, V] for samples s0..s1-1, each in [0, 1]."""
        n, n_order = s1 - s0, self.n_order
        # order space: a range adds p at lo and takes it back at hi (<= n_order), so after the running sum
        # position n_order (where the tokens without bytes point) is always 0
        acc = torch.zeros(n, n_order + 1, dtype=torch.float64, device=device)
        a, b = int(self.r_ptr[s0]), int(self.r_ptr[s1])
        if b > a:
            ri, rp = self.r_idx[a:b].to(device), self.r_p[a:b].double().to(device)
            acc.index_put_((ri[:, 0] - s0, ri[:, 1]), rp, accumulate=True)
            acc.index_put_((ri[:, 0] - s0, ri[:, 2]), -rp, accumulate=True)
        m = acc.cumsum(1)[:, self.pos.to(device)]
        a, b = int(self.p_ptr[s0]), int(self.p_ptr[s1])
        if b > a:
            pi = self.p_idx[a:b].to(device)
            m.index_put_((pi[:, 0] - s0, pi[:, 1]), self.p_p[a:b].double().to(device), accumulate=True)
        m = (m + self.const[s0:s1].double().to(device)[:, None]) / self.z[s0:s1].double().to(device)[:, None].clamp_min(1e-30)
        return m.clamp(0.0, 1.0).float()


class BridgeGate(nn.Module):
    """logits + g * log(m + eps): g starts at 0 (the reader alone), eps = exp(log_eps) floors the evidence."""

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.g = nn.Parameter(torch.zeros(()))
        self.log_eps = nn.Parameter(torch.tensor(float(eps)).log())

    def forward(self, logits: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return logits + self.g * torch.log(m + self.log_eps.exp())


@torch.no_grad()
def bridge_nats(gate: BridgeGate | None, x, target, w, b, table: MassTable | None, batch: int = 256) -> torch.Tensor:
    """[n] float64 nats of ``target`` under the reader's head on ``x`` with the gated evidence added
    (``gate`` None: the reader alone)."""
    out = []
    for s in range(0, len(x), batch):
        logits = torch.nn.functional.linear(x[s:s + batch], w, b)
        if gate is not None:
            logits = gate(logits, table.dense(s, min(len(x), s + batch), x.device))
        out.append(torch.nn.functional.cross_entropy(logits, target[s:s + batch], reduction="none").double().cpu())
    return torch.cat(out)


def fit_gate(x, target, w, b, table: MassTable, *, steps: int = 300, lr: float = 0.05, batch: int = 256, seed: int = 0) -> BridgeGate:
    """Adam on the gate's two numbers (mean CE over random runs of ``batch`` consecutive samples). Two parameters on tens of thousands
    of samples: no early stop needed; the caller checks train against held-out."""
    gate = BridgeGate().to(x.device)
    opt = torch.optim.Adam(gate.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    batch = min(batch, len(x))
    for _ in range(steps):
        # a run of consecutive samples from a random start (the evidence is built per run)
        s = int(torch.randint(0, len(x) - batch + 1, (1,), generator=gen))
        kk = torch.arange(s, s + batch, device=x.device)
        m = table.dense(s, s + batch, x.device)
        loss = torch.nn.functional.cross_entropy(gate(torch.nn.functional.linear(x[kk], w, b), m), target[kk])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return gate
