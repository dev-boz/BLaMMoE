"""Vocabulary-space bridge on a probe's caches (``blammoe/pilot/vocab_bridge.py``; HANDOFF 2026-11-10 night).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<1|2> HF_HOME=... PYTHONPATH=. .venv/bin/python \
      scripts/pilot_probe_bridge.py configs/pilot_qn.yaml <probe>

The probe's learned adapters got nothing from the donor's states. Here the same cached donor states
(stale = freshest closed, fresh = run on exactly the reader's prefix) go through the donor's OWN head;
its top ``TOP_K`` next tokens are conditioned on the bytes the reader has read beyond the donor state
and matched to the reader's tokens by spelling; the reader's logits get ``g * log(m + eps)``, two
numbers fitted on the train samples. So: how much is a donor state worth to the reader when the
dictionary between the vocabularies is given, and how much of that survives staleness?
Scored on the eval samples with the correct donor and a wrong one (``probe.pair_partner``, first pair
seed): the wrong sample's donor prediction, conditioned on THIS sample's known bytes, so only the donor
state is wrong (Astra review 9). ``stale_fg`` = the stale evidence through the gate fitted on fresh
evidence (one fixed gate for both, so the two differ only in the state) -> bridge.json (+ bridge_nats.pt).

Second part, ``inject``: the same evidence enters the reader's hidden state instead of its logits. The
carrier is the evidence as a point in the reader's head space (``evidence_carrier``: the head rows
averaged with weights m above its floor), read by the probe's own ``ProbeAdapter`` (learned, low rank, the same
fit as ``pilot_probe.py``), which adds a delta to the final hidden state. Dictionary given, injection
learned: between the two-number gate and the adapters that had to learn the dictionary themselves. Needs the donor model (its final norm and head), so a GPU.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.pilot import probe
from blammoe.pilot import vocab_bridge as vb
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, reader_ends
from pilot_probe import _check_stamps, hf_id_of, splits

TOP_K = 128
LN2 = 0.6931471805599453


@torch.no_grad()
def top_next(stack, resid: torch.Tensor, dev, batch: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """(probabilities, token ids) [n, TOP_K] of the donor's next token from its cached final residuals."""
    ps, ids = [], []
    dtype = next(stack.lm.parameters()).dtype
    for s in range(0, len(resid), batch):
        pr = stack.head(resid[s:s + batch].to(dev, dtype)).double().softmax(-1)
        p, i = pr.topk(min(TOP_K, pr.shape[-1]), dim=-1)
        ps.append(p.cpu())
        ids.append(i.cpu())
    return torch.cat(ps), torch.cat(ids)


@torch.no_grad()
def evidence_carrier(table: vb.MassTable, w: torch.Tensor, batch: int = 256) -> torch.Tensor:
    """[n, 1, d_reader]: each sample's evidence as a weighted mean of the reader's head rows, with weights
    m minus its floor (the mass every token gets says nothing; left in, it swamps the mean with the
    average head row: the first run of this part was an exact null for that reason). Zeros when the
    evidence is flat."""
    out = []
    for s in range(0, table.n, batch):
        m = table.dense(s, min(table.n, s + batch), w.device)
        m = m - m.min(-1, keepdim=True).values
        out.append((m / m.sum(-1, keepdim=True).clamp_min(1e-30)) @ w)
    return torch.cat(out)[:, None]


def known_bytes(rows: list[dict], texts: dict, vr: list, vd: list, spell_r: list[bytes], spell_d: list[bytes]) -> dict:
    """Per sample, the bytes the reader has consumed beyond the donor state: {"stale": [...], "fresh": [...]},
    plus the chars the reader's next token spells (for bits per char)."""
    out = {"stale": [], "fresh": [], "chars": []}
    for r in rows:
        w = r["window"]
        tb = texts[w].encode()
        rcum, dcum = [0], [0]
        for i in vr[w].ids:
            rcum.append(rcum[-1] + len(spell_r[i]))
        for i in vd[w].ids:
            dcum.append(dcum[-1] + len(spell_d[i]))
        if rcum[-1] != len(tb) or dcum[-1] != len(tb):
            raise ValueError(f"window {w}: token bytes do not spell the text")
        ends = reader_ends(vr[w].offsets)
        for t, p, stale, _ in r["samples"]:
            rb, fb, sb = rcum[t + 1], len(texts[w][:p].encode()), dcum[stale + 1]
            if not sb <= fb <= rb:
                raise ValueError(f"window {w} t {t}: donor ahead of the reader")
            out["stale"].append(tb[sb:rb])
            out["fresh"].append(tb[fb:rb])
            out["chars"].append(max(0, ends[t + 1] - ends[t]))
    return out


def main() -> int:
    from blammoe.models.loader import load_quantized
    cfg = PilotConfig.from_yaml(sys.argv[1])
    spec = cfg.probe(sys.argv[2])
    out = Path(cfg.out_dir) / spec.name
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    P = json.loads((out / "plan.json").read_text())
    D, R, H = (torch.load(out / f, weights_only=False) for f in ("donor.pt", "reader.pt", "head.pt"))
    _check_stamps(cfg, spec, P, D, R, H)
    tok_r = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader]))
    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.donor]))
    stack = HFStack(load_quantized(cfg.models[spec.donor], dev))
    spell_r = vb.vocab_bytes(tok_r, H["w"].shape[0])
    spell_d = vb.vocab_bytes(tok_d, stack.lm.lm_head.weight.shape[0])
    trie = vb.ByteTrie(spell_r)
    top = {k: {st: top_next(stack, D[k][st]["resid"], dev) for st in ("stale", "fresh")} for k in ("train", "eval")}
    del stack, D
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"donor head on the cached states: {time.time() - t0:.0f}s; top-{TOP_K} mass (eval fresh) "
          f"{float(top['eval']['fresh'][0].sum(-1).mean()):.4f}", flush=True)
    w = H["w"].float().to(dev)
    b = None if H["b"] is None else H["b"].float().to(dev)
    tables, meta, data, mass = {}, {}, {}, {}
    for k, (jl, _, texts, _) in splits(cfg, spec).items():
        rows = [r for r in P[k] if r["samples"]]
        vr, vd = load_views(views_path(jl, spec.reader)), load_views(views_path(jl, spec.donor))
        kb = known_bytes(rows, texts, vr, vd, spell_r, spell_d)
        meta[k] = {"rows": rows, "chars": kb["chars"], "known_len": {st: [len(x) for x in kb[st]] for st in ("stale", "fresh")}}
        for st in ("stale", "fresh"):
            pr, ids = top[k][st]
            don = [[(spell_d[i], p) for i, p in zip(ids[n].tolist(), pr[n].tolist())] for n in range(len(pr))]
            mass[k, st] = lambda order, don=don, known=kb[st]: vb.MassTable(  # noqa: E731
                trie, [vb.compatible_mass(trie, don[j], known[n]) for n, j in enumerate(order)])
            tables[k, st] = mass[k, st](range(len(pr)))
        data[k] = (R[k]["x"].float().to(dev), R[k]["target"].to(dev))
        print(f"{k}: {len(kb['chars'])} samples, evidence built ({time.time() - t0:.0f}s); fresh states with partial-char bytes known: "
              f"{sum(n > 0 for n in meta[k]['known_len']['fresh']) / len(kb['chars']):.1%}", flush=True)

    xe, te = data["eval"]
    ev = meta["eval"]["rows"]
    windows = [r["window"] for r in ev for _ in r["samples"]]
    sources = [r["source"] for r in ev for _ in r["samples"]]
    ages = [s[3] for r in ev for s in r["samples"]]
    p_read = [s[1] for r in ev for s in r["samples"]]
    wrong, clusters = probe.pair_partner(windows, {r["window"]: r["source"] for r in ev}, spec.pair_seeds[0])
    nats = {"base": vb.bridge_nats(None, xe, te, w, b, None)}
    res = {"probe": spec.name, "top_k": TOP_K, "n_train": len(data["train"][0]), "n_eval": len(xe), "gates": {}}
    gates = {}
    for st in ("fresh", "stale"):
        xt, tt = data["train"]
        gate = gates[st] = vb.fit_gate(xt, tt, w, b, tables["train", st])
        tr0 = float(vb.bridge_nats(None, xt, tt, w, b, None).mean())
        tr1 = float(vb.bridge_nats(gate, xt, tt, w, b, tables["train", st]).mean())
        nats[st] = vb.bridge_nats(gate, xe, te, w, b, tables["eval", st])
        nats[f"{st}_wrong"] = vb.bridge_nats(gate, xe, te, w, b, mass["eval", st](wrong))
        res["gates"][st] = {"g": float(gate.g.detach()), "eps": float(gate.log_eps.detach().exp()), "train_nats": [tr0, tr1]}
        print(f"{st}: g {float(gate.g.detach()):.3f}, eps {float(gate.log_eps.detach().exp()):.2e}, train nats {tr0:.4f} -> {tr1:.4f} ({time.time() - t0:.0f}s)",
              flush=True)
    nats["stale_fg"] = vb.bridge_nats(gates["fresh"], xe, te, w, b, tables["eval", "stale"])
    max_train = max(s[1] for r in P["train"] for s in r["samples"])
    n = len(xe)
    split = {"all": list(range(n)), "stale": [i for i in range(n) if ages[i] > 0], "age0": [i for i in range(n) if ages[i] == 0],
             "matched": [i for i in range(n) if p_read[i] <= max_train]}
    for a in sorted({min(a, 8) for a in ages}):
        split[f"age{a}" + ("+" if a == 8 else "")] = [i for i in range(n) if min(ages[i], 8) == a]
    chars = torch.tensor(meta["eval"]["chars"], dtype=torch.float64)
    res["splits"] = {}
    for name, keep in split.items():
        if not keep:
            continue
        r = {"n": len(keep), "base_bits": float(nats["base"][keep].mean()) / LN2,
             "chars_per_token": float(chars[keep].mean())}
        for x, y in (("fresh", "base"), ("stale", "base"), ("fresh", "stale"), ("fresh", "fresh_wrong"), ("stale", "stale_wrong"),
                     ("fresh_wrong", "base"), ("stale_wrong", "base"), ("stale_fg", "base"), ("fresh", "stale_fg")):
            r[f"{x}-{y}"] = probe.seed_doc_bootstrap(nats[x][None], nats[y][None], clusters if "_wrong" in x + y else sources, keep)
        res["splits"][name] = r
        f = lambda k: f"{r[k]['diff']:+.4f} [{r[k]['lo']:+.4f},{r[k]['hi']:+.4f}]"  # noqa: E731
        print(f"{name:8s} n={len(keep):5d} base {r['base_bits']:.4f} bits/token ({r['chars_per_token']:.2f} chars/token) | "
              f"fresh-base {f('fresh-base')} | stale-base {f('stale-base')} | fresh-stale {f('fresh-stale')} | "
              f"fresh-wrong {f('fresh-fresh_wrong')} | stale-wrong {f('stale-stale_wrong')} | wrong-base {f('fresh_wrong-base')} | "
              f"stale via fresh gate - base {f('stale_fg-base')}", flush=True)
    # inject: the evidence into the hidden state through a learned adapter
    tr_src = [r["source"] for r in meta["train"]["rows"] for _ in r["samples"]]
    srcs = list(dict.fromkeys(tr_src))
    g = torch.Generator().manual_seed(spec.seed)
    val_src = {srcs[i] for i in torch.randperm(len(srcs), generator=g)[:max(1, round(spec.val_frac * len(srcs)))].tolist()}
    tr_i = torch.tensor([i for i, s in enumerate(tr_src) if s not in val_src], device=dev)
    va_i = torch.tensor([i for i, s in enumerate(tr_src) if s in val_src], device=dev)
    xt, tt = data["train"]
    none = lambda n: torch.full((n, 1), -1, device=dev)  # noqa: E731
    inj: dict[str, list] = {}
    inj_sc: dict[str, torch.Tensor] = {}
    res["inject"] = {"n_train": len(tr_i), "n_val": len(va_i), "fit": {}}
    res["inject_scalar"] = {"fit": {}, "splits": {}}
    for st in ("fresh", "stale"):
        ct, ce = evidence_carrier(tables["train", st], w), evidence_carrier(tables["eval", st], w)
        cw = evidence_carrier(mass["eval", st](wrong), w)
        # Direct 1-scalar hidden-state injection x + g * c (carrier already lives in reader head space;
        # avoids low-rank ProbeAdapter bottlenecking an identity-aligned 2688-d vector).
        g_sc, sc_info = probe.fit_scalar_inject(xt[va_i], ct[va_i], tt[va_i], w, b)
        res["inject_scalar"]["fit"][st] = sc_info
        inj_sc[st] = probe._linear_nats(xe + g_sc * ce[:, 0], te, w, b)
        inj_sc[f"{st}_wrong"] = probe._linear_nats(xe + g_sc * cw[:, 0], te, w, b)
        inj[st], inj[f"{st}_wrong"], res["inject"]["fit"][st] = [], [], []
        donor_mlp = spec.d_mlp if spec.donor_d_mlp < 0 else spec.donor_d_mlp
        for sd in spec.fit_seeds:
            torch.manual_seed(sd)
            ad = probe.ProbeAdapter(xe.shape[-1], w.shape[1], 1, spec.d, spec.heads, donor_mlp, spec.dropout).to(dev)
            ad.set_input_stats(xt[tr_i], ct[tr_i])
            h = probe.fit_adapter(ad, (xt[tr_i], ct[tr_i], none(len(tr_i)), tt[tr_i]), w, b, steps=spec.steps, lr=spec.lr,
                                  batch=spec.batch, seed=sd, val=(xt[va_i], ct[va_i], none(len(va_i)), tt[va_i]),
                                  weight_decay=spec.weight_decay, val_every=spec.val_every, patience=spec.patience,
                                  warmup=spec.warmup)
            res["inject"]["fit"][st].append({"best_step": h["best_step"], "stopped": h["stopped"], "val": [h["val"][0], min(h["val"])]})
            inj[st].append(probe.adapter_nats(ad, xe, ce, none(n), te, w, b))
            inj[f"{st}_wrong"].append(probe.adapter_nats(ad, xe, cw, none(n), te, w, b))
        f = res["inject"]["fit"][st]
        print(f"inject {st}: scalar g={g_sc:.2f} (val {sc_info['val_base']:.4f}->{sc_info['val_nats']:.4f}) | "
              f"adapter val nats {f[0]['val'][0]:.4f} -> " + ", ".join(f"{x['val'][1]:.4f}" for x in f)
              + f" (best step {[x['best_step'] for x in f]}) ({time.time() - t0:.0f}s)", flush=True)
    inj_sc["base"] = nats["base"]
    for name in ("all", "stale", "age0", "matched"):
        keep = split.get(name)
        if not keep:
            continue
        r = {f"{x}-{y}": probe.seed_doc_bootstrap(inj_sc[x][None], inj_sc[y][None], clusters if "_wrong" in x + y else sources, keep)
             for x, y in (("fresh", "base"), ("stale", "base"), ("fresh", "stale"), ("fresh", "fresh_wrong"),
                          ("stale", "stale_wrong"), ("fresh_wrong", "base"))}
        res["inject_scalar"]["splits"][name] = r
        f = lambda k: f"{r[k]['diff']:+.4f} [{r[k]['lo']:+.4f},{r[k]['hi']:+.4f}]"  # noqa: E731
        print(f"inject_scalar {name:8s} | fresh-base {f('fresh-base')} | stale-base {f('stale-base')} | fresh-stale {f('fresh-stale')} | "
              f"fresh-wrong {f('fresh-fresh_wrong')} | stale-wrong {f('stale-stale_wrong')} | wrong-base {f('fresh_wrong-base')}", flush=True)
    inj = {k: torch.stack(v) for k, v in inj.items()}
    inj["base"] = nats["base"].expand(len(spec.fit_seeds), -1)
    res["inject"]["splits"] = {}
    for name in ("all", "stale", "age0", "matched"):
        keep = split.get(name)
        if not keep:
            continue
        r = {f"{x}-{y}": probe.seed_doc_bootstrap(inj[x], inj[y], clusters if "_wrong" in x + y else sources, keep)
             for x, y in (("fresh", "base"), ("stale", "base"), ("fresh", "stale"), ("fresh", "fresh_wrong"),
                          ("stale", "stale_wrong"), ("fresh_wrong", "base"))}
        res["inject"]["splits"][name] = r
        f = lambda k: f"{r[k]['diff']:+.4f} [{r[k]['lo']:+.4f},{r[k]['hi']:+.4f}]"  # noqa: E731
        print(f"inject {name:8s} | fresh-base {f('fresh-base')} | stale-base {f('stale-base')} | fresh-stale {f('fresh-stale')} | "
              f"fresh-wrong {f('fresh-fresh_wrong')} | stale-wrong {f('stale-stale_wrong')} | wrong-base {f('fresh_wrong-base')}", flush=True)
    nats |= {f"inject_{k}": v for k, v in inj.items() if k != "base"}
    (out / "bridge.json").write_text(json.dumps(res))
    torch.save({"nats": nats, "sources": sources, "ages": ages, "windows": windows, "chars": meta["eval"]["chars"],
                "known_len": meta["eval"]["known_len"]}, out / "bridge_nats.pt")
    print(f"BRIDGE-DONE {spec.name} {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
