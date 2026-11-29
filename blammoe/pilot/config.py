"""Pilot run config (docs/pilot-plan.md, P5): one YAML in configs/ drives every unit.

A unit is one translator: model ``a`` + model ``b`` (keys into ``models``), links at relative
``depths`` (the MoE block nearest each depth in each model, ``links_at_depths``), a
translator ``seed`` (init and batch draw order), and optionally ``rel_ends`` / ``freeze_gates``. The same model key on both sides is a control
(two separate copies of that model). ``probes`` are freshness probes on cached features (``ProbeSpec``).

Data layout: ``train_dir/train.jsonl`` and ``eval_dir/<domain>.jsonl`` hold the windows; each
model's tokenized views with closed ends sit next to them as ``<name>.<model key>.pt``
(``scripts/pilot_tokenize.py``).
"""
# NOTE: no `from __future__ import annotations` — blammoe.config._from_dict needs real types.
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from blammoe.config import _from_dict


@dataclass
class PilotUnit:
    name: str
    a: str
    b: str
    depths: list = field(default_factory=lambda: [0.25, 0.5, 0.75])
    seed: int = 0
    rel_ends: str = "closed"  # legacy default; set "token" explicitly on new units in configs/
    freeze_gates: bool = False  # keep reader gates at gate_start_* for the whole run
    d_bus: int = 0  # 0 = inherit PilotConfig.d_bus
    ffn_mult: int = 0  # >0 = add Flamingo GATED XATTN-DENSE FFN (arXiv 2204.14198)
    recency_prior: bool = False  # True = bias rel distance embeddings steeply toward recent tokens


@dataclass
class ProbeSpec:
    """One freshness probe (``blammoe/pilot/probe.py``, ``scripts/pilot_probe.py``): ``reader`` reads
    ``donor`` (model keys) on one domain's train windows, scored on its eval windows."""
    name: str
    reader: str
    donor: str
    domain: str = "zh"
    depth: float = 0.5  # the donor MoE block nearest this relative depth carries the slots
    train_windows: int = 600
    train_per_window: int = 8
    eval_windows: int = 64
    eval_per_window: int = 24
    seed: int = 0
    d: int = 32  # legacy default; override explicitly in configs/ for wider probes (e.g. d=256)
    heads: int = 4
    d_mlp: int = 16  # reader-only control MLP width
    donor_d_mlp: int = -1  # -1 = inherit d_mlp (legacy); 0 = omit competing reader MLP on donor adapters
    dropout: float = 0.1
    weight_decay: float = 0.1
    steps: int = 3000  # at most
    val_every: int = 25  # steps between scorings on the validation sources; the best one is kept
    patience: int = 8  # scorings in a row without a new best before stopping
    warmup: int = 50
    fit_seeds: list = field(default_factory=lambda: [0, 1, 2])  # init + batch order; an adapter's score is the mean
    val_frac: float = 0.1  # train sources held out for step selection (the eval set stays untouched)
    overfit_n: int = 256  # train samples for the can-it-fit check
    overfit_steps: int = 300
    pair_seeds: list = field(default_factory=lambda: [0, 1, 2])  # wrong-donor source pairings
    lr: float = 1.0e-4
    batch: int = 128
    run_batch: int = 8  # windows / prefixes per model forward when collecting
    known_alphas: list = field(default_factory=lambda: [0.0, 0.1, 0.3, 1.0, 3.0])  # scripts/pilot_probe_known.py: planted
    known_d: list = field(default_factory=lambda: [32, 256])  # signal-to-noise ratios and donor-path ranks to try


@dataclass
class PilotConfig:
    out_dir: str = "results/pilot_qn"
    models: dict = field(default_factory=dict)  # key -> 4-bit dir from scripts/pilot_quantize.py
    train_dir: str = ""
    eval_dir: str = ""
    eval_domains: list = field(default_factory=lambda: ["zh", "maths", "de", "prose_2026", "code_repo"])
    eval_n: int = 64  # windows per domain
    eval_batch: int = 4
    skip_chars: int = 64
    train_windows: int = 0  # 0 = all
    steps: int = 2000
    batch_size: int = 8
    lr: float = 1e-3
    warmup: int = 100
    link_drop: float = 0.0
    grad_clip: float = 1.0
    d_bus: int = 256
    n_heads: int = 8
    gate_start_a: float = 0.3
    gate_start_b: float = 0.3
    log_every: int = 25
    checkpoint_blocks: bool = True  # recompute block activations in backward (memory)
    ce_chunk: int = 1024  # tokens per chunk of the head + CE in training
    q_chunk: int = 256  # reader queries per attention chunk (0 = all at once)
    units: list = field(default_factory=list)
    probes: list = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path) -> "PilotConfig":
        cfg = _from_dict(cls, yaml.safe_load(Path(path).read_text()) or {})
        cfg.units = [u if isinstance(u, PilotUnit) else PilotUnit(**u) for u in cfg.units]
        for u in cfg.units:
            for k in (u.a, u.b):
                if k not in cfg.models:
                    raise ValueError(f"unit {u.name}: unknown model key {k!r}; models: {sorted(cfg.models)}")
        cfg.probes = [p if isinstance(p, ProbeSpec) else ProbeSpec(**p) for p in cfg.probes]
        for p in cfg.probes:
            for k in (p.reader, p.donor):
                if k not in cfg.models:
                    raise ValueError(f"probe {p.name}: unknown model key {k!r}; models: {sorted(cfg.models)}")
        names = [u.name for u in cfg.units] + [p.name for p in cfg.probes]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate unit names: {names}")
        return cfg

    def probe(self, name: str) -> ProbeSpec:
        for p in self.probes:
            if p.name == name:
                return p
        raise KeyError(f"no probe {name!r}; probes: {[p.name for p in self.probes]}")

    def unit(self, name: str) -> PilotUnit:
        for u in self.units:
            if u.name == name:
                return u
        raise KeyError(f"no unit {name!r}; units: {[u.name for u in self.units]}")


def views_path(jsonl: str | Path, model_key: str) -> Path:
    p = Path(jsonl)
    return p.with_name(f"{p.stem}.{model_key}.pt")
