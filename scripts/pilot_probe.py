"""Freshness probe on cached features (``blammoe/pilot/probe.py``; Astra review 4).

    PYTHONPATH=. .venv/bin/python scripts/pilot_probe.py configs/pilot_qn.yaml <probe> plan
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<1|2> HF_HOME=/media/boz/Data/blammoe/hf_cache \
      PYTHONPATH=. .venv/bin/python scripts/pilot_probe.py configs/pilot_qn.yaml <probe> collect donor
    ... collect reader      (one model each, so the two can run on the two cards at once)
    ... collect donor --check   (only the batched-vs-alone check, a minute after load: look first)
    PYTHONPATH=. .venv/bin/python scripts/pilot_probe.py configs/pilot_qn.yaml <probe> fit

plan: the probe domain's train windows (round-robin over sources, ``train_windows``) and eval windows
(``eval_windows``, held-out documents: refuses a source in both), and per window up to
``*_per_window`` reader positions with their stale donor positions and ages -> plan.json.
collect donor: stale states (one run per window) and fresh states (one run per prefix ``text[:p]``)
at the MoE block nearest ``depth`` (routed slots) and the final residual -> donor.pt.
collect reader: normed final hidden states, next tokens, solo nats, and the LM head -> reader.pt,
head.pt. Each cache is stamped with the plan's hash and the model, and fit refuses a mismatch.
fit: the adapters (receiver-only, stale/fresh x slots/resid), each trained once per ``fit_seeds`` (init
and batch order) with validation every ``val_every`` steps on held-out train sources (``val_frac``),
early stop and the best step restored, and also overfit on ``overfit_n`` train samples (can it fit at
all?). An adapter's score is its mean nats over the fit seeds (``seed_diffs``: the key differences per
seed, to see the trainer noise the document bootstrap does not cover). Scored on the eval samples with the correct donor and with wrong donors from disjoint source
pairs (``pair_seeds``; the first in the summary, the rest as a sensitivity check) -> probe.json
(+ probe_nats.pt). ``base`` = the reader through the cached float32 head, ``native_solo`` = its own
head at collection (bf16 on the real model); all adapters share the former. All under <out_dir>/<probe>/.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path

import torch
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack, nearest_moe_block
from blammoe.pilot import probe
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id, source_order


def hf_id_of(qdir: str) -> str:
    return json.loads((Path(qdir) / "blammoe-quant.json").read_text())["name_or_path"]


def splits(cfg, spec) -> dict:
    """{split: (jsonl, [window index], texts (NFC, as tokenized), sources)}."""
    out = {}
    tr = Path(cfg.train_dir) / "train.jsonl"
    rows = [json.loads(line) for line in open(tr)]
    idx = [i for i, r in enumerate(rows) if r.get("domain") == spec.domain]
    src = [rows[i].get("source", f"train#{i}") for i in idx]
    out["train"] = (tr, [idx[k] for k in source_order(src)[:spec.train_windows]], rows)
    ev = Path(cfg.eval_dir) / f"{spec.domain}.jsonl"
    rows = [json.loads(line) for line in open(ev)]
    out["eval"] = (ev, source_order([r["source"] for r in rows])[:spec.eval_windows], rows)
    res = {}
    for k, (jl, wins, rows) in out.items():
        res[k] = (jl, wins, {w: unicodedata.normalize("NFC", rows[w]["text"]) for w in wins},
                  {w: rows[w].get("source", f"{k}#{w}") for w in wins})
    both = set(res["train"][3].values()) & set(res["eval"][3].values())
    if both:
        raise ValueError(f"sources in both train and eval: {sorted(both)[:5]}")
    return res


def plan(cfg, spec, out: Path) -> None:
    gen = torch.Generator().manual_seed(spec.seed)
    res = {"probe": vars(spec)}
    for k, (jl, wins, _, srcs) in splits(cfg, spec).items():
        vr, vd = load_views(views_path(jl, spec.reader)), load_views(views_path(jl, spec.donor))
        n = spec.train_per_window if k == "train" else spec.eval_per_window
        res[k] = [{"window": w, "source": srcs[w],
                   "samples": [[s.t, s.p, s.stale, s.age] for s in probe.sample_positions(vr[w], vd[w], cfg.skip_chars, n, gen)]}
                  for w in wins]
        ages = [s[3] for r in res[k] for s in r["samples"]]
        print(f"{k}: {len(wins)} windows, {len(ages)} samples, stale age 0 for {sum(a == 0 for a in ages) / max(1, len(ages)):.0%}",
              flush=True)
    res["data"] = _data_ids(cfg, spec)
    res["hash"] = hashlib.sha256(json.dumps({k: res[k] for k in ("train", "eval", "data")} | {"skip": cfg.skip_chars},
                                            sort_keys=True).encode()).hexdigest()
    (out / "plan.json").write_text(json.dumps(res))


def _file_id(f) -> list:
    st = Path(f).stat()
    return [str(f), st.st_size, st.st_mtime_ns]


def _data_ids(cfg, spec) -> list:
    return [_file_id(f) for jl, *_ in splits(cfg, spec).values()
            for f in (jl, views_path(jl, spec.reader), views_path(jl, spec.donor))]


def _check_data(cfg, spec, P: dict) -> None:
    if _data_ids(cfg, spec) != P["data"]:
        raise SystemExit("the data or token views changed since plan.json was made: run plan again")


def _model_id(qdir: str) -> dict:
    """A 4-bit model dir: its metadata's content and every file's size and mtime."""
    d = Path(qdir)
    meta = hashlib.sha256(b"".join((d / f).read_bytes() for f in ("blammoe-quant.json", "config.json"))).hexdigest()
    return {"dir": str(d), "meta": meta, "files": [_file_id(f) for f in sorted(d.iterdir()) if f.is_file()]}


def _tokenizer_id(tok) -> str:
    return hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()


def _stamp(cfg, spec, P: dict, role: str, tok) -> dict:
    """What a feature cache was made from: the plan (hash of its samples and data files), the model and
    tokenizer contents, and the collection settings."""
    key = spec.donor if role == "donor" else spec.reader
    s = {"plan_hash": P["hash"], "role": role, "model": _model_id(cfg.models[key]), "tokenizer": _tokenizer_id(tok)}
    if role == "donor":
        s["depth"] = spec.depth
    return s


def _batch_check(stack, rows: list[list[int]], pos: list[list[int]], layer, pad: int) -> dict:
    """Rows run as one right-padded batch vs each alone, at the model's own precision: max relative
    difference of the resid (and slots) at ``pos``, and the fraction of positions whose routed experts
    differ."""
    batched = probe.stack_states(stack, rows, pos, layer, pad)
    alone = [probe.stack_states(stack, [r], [p], layer, pad) for r, p in zip(rows, pos)]
    cat = {k: torch.cat([a[k] for a in alone]) for k in batched}
    rel = lambda a, b: ((a.double() - b.double()).flatten(1).norm(dim=1)  # noqa: E731
                        / b.double().flatten(1).norm(dim=1).clamp_min(1e-30))
    r = rel(batched["resid"], cat["resid"])
    out = {"lengths": [len(r) for r in rows], "resid_rel": float(r.max()), "resid_rel_median": float(r.median())}
    if "slots" in batched:
        # slots matched by expert id (top-k order is not meaningful: the adapter attends over a set);
        # positions whose routed set differs are counted, not compared
        bi, ci = batched["idx"].sort(-1), cat["idx"].sort(-1)
        same = (bi.values == ci.values).all(-1)
        g = lambda s, o: s.gather(1, o.indices[..., None].expand(-1, -1, s.shape[-1]))  # noqa: E731
        sr = rel(g(batched["slots"], bi)[same], g(cat["slots"], ci)[same])
        out["slots_rel"] = float(sr.max()) if len(sr) else None
        out["idx_differs"] = float((~same).double().mean())
    return out


def _spread(items: list, n: int, key) -> list:
    """n items spread over the range of ``key`` (quantiles), so a check batch needs real padding."""
    srt = sorted(items, key=key)
    return [srt[round(q * (len(srt) - 1) / max(1, n - 1))] for q in range(n)] if srt else []


def _store(t: torch.Tensor) -> torch.Tensor:
    """Donor features on the CPU in the model's own precision (bf16 on the real models, ~1 GB per
    few thousand samples of Qwen slots; float64 in the tests)."""
    return t.cpu()


def _cat(parts: list[dict]) -> dict:
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def collect(cfg, spec, role: str, out: Path, check_only: bool = False) -> None:
    from blammoe.models.loader import load_quantized
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = spec.donor if role == "donor" else spec.reader
    t0 = time.time()
    stack = HFStack(load_quantized(cfg.models[key], dev))
    tok = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[key]))
    pad = pad_id(tok)
    layer = nearest_moe_block(stack, spec.depth) if role == "donor" else None
    print(f"{role} {key} loaded in {time.time() - t0:.0f}s" + (f", slots from MoE block {layer}" if layer is not None else ""), flush=True)
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)
    res: dict = {"stamp": _stamp(cfg, spec, P, role, tok)}
    if role == "donor":
        res |= {"layer": layer, "n_experts": stack.n_experts, "d": stack.d_model}
    B = spec.run_batch
    # first: does right-padding a batch change anything at this precision? (prefixes / windows of
    # deliberately unequal lengths, from the train split)
    jl, _, texts, _ = splits(cfg, spec)["train"]
    views = load_views(views_path(jl, key))
    if role == "donor":
        cand = [(r["window"], x) for r in P["train"] for x in r["samples"]]
        pick = _spread(cand, B, key=lambda c: c[1][1])
        rows = [probe.prefix_ids(tok, texts[w], x[1]) for w, x in pick]
        res["batch_check"] = _batch_check(stack, rows, [[len(r) - 1] for r in rows], layer, pad)
    else:
        pick = _spread([r for r in P["train"] if r["samples"]], B, key=lambda r: len(views[r["window"]].ids))
        res["batch_check"] = _batch_check(stack, [views[r["window"]].ids for r in pick],
                                          [[x[0] for x in r["samples"]] for r in pick], None, pad)
    print(f"batch vs alone: {res['batch_check']}", flush=True)
    if check_only:
        return
    for k, (jl, _, texts, _) in splits(cfg, spec).items():
        views = load_views(views_path(jl, key))
        wins = [r for r in P[k] if r["samples"]]
        if role == "reader":
            parts = []
            for s in range(0, len(wins), B):
                chunk = wins[s:s + B]
                pos = [[x[0] for x in r["samples"]] for r in chunk]
                st = probe.stack_states(stack, [views[r["window"]].ids for r in chunk], pos, None, pad)
                tgt = torch.tensor([views[r["window"]].ids[t + 1] for r, ps in zip(chunk, pos) for t in ps])
                nats = torch.nn.functional.cross_entropy(stack.head(st["resid"]).double(), tgt.to(dev), reduction="none")
                x = stack.final_norm(st["resid"])
                parts.append({"x": x.cpu() if x.dtype == torch.float64 else x.float().cpu(),
                              "target": tgt, "solo_nats": nats.cpu()})
            res[k] = _cat(parts)
        else:
            stale, fresh = [], []
            for s in range(0, len(wins), B):
                chunk = wins[s:s + B]
                st = probe.stack_states(
                    stack, [views[r["window"]].ids for r in chunk], [[x[2] for x in r["samples"]] for r in chunk], layer, pad)
                st["resid_norm"] = stack.final_norm(st["resid"])
                stale.append({n: _store(v) for n, v in st.items()})
            pre = [probe.prefix_ids(tok, texts[r["window"]], x[1]) for r in wins for x in r["samples"]]
            order = sorted(range(len(pre)), key=lambda i: len(pre[i]))  # similar lengths share a batch
            got: dict[int, dict] = {}
            for s in range(0, len(order), B):
                ix = order[s:s + B]
                st = probe.stack_states(stack, [pre[i] for i in ix], [[len(pre[i]) - 1] for i in ix], layer, pad)
                st["resid_norm"] = stack.final_norm(st["resid"])
                for j, i in enumerate(ix):
                    got[i] = {n: _store(v[j:j + 1]) for n, v in st.items()}
            fresh = [got[i] for i in range(len(pre))]
            res[k] = {"stale": _cat(stale), "fresh": _cat(fresh)}
        print(f"{role} {k}: {sum(len(r['samples']) for r in wins)} samples, {time.time() - t0:.0f}s", flush=True)
    torch.save(res, out / f"{role}.pt")
    if role == "reader":
        lm_head = stack.lm.lm_head
        torch.save({"w": lm_head.weight.detach().cpu(), "b": None if lm_head.bias is None else lm_head.bias.detach().cpu(),
                    "stamp": res["stamp"]}, out / "head.pt")
    if dev.type == "cuda":
        print(f"peak {torch.cuda.max_memory_allocated(dev) / 1e9:.1f} GB", flush=True)


def _check_stamps(cfg, spec, P: dict, D: dict, R: dict, H: dict) -> None:
    """Every cache must come from the current plan, data, models, tokenizers and settings."""
    _check_data(cfg, spec, P)
    for name, c, role in (("donor.pt", D, "donor"), ("reader.pt", R, "reader"), ("head.pt", H, "reader")):
        key = spec.donor if role == "donor" else spec.reader
        want = _stamp(cfg, spec, P, role, AutoTokenizer.from_pretrained(hf_id_of(cfg.models[key])))
        if c.get("stamp") != want:
            got = c.get("stamp") or {}
            diff = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
            raise SystemExit(f"{name} does not match the current plan / model / settings (differs in {diff}): recollect it")


def _rows(P: dict, split: str) -> list[dict]:
    return [r for r in P[split] if r["samples"]]


def _donor_final_norm(qdir: str, dev: torch.device):
    """Load the donor's final RMSNorm weight + eps from ``dense.pt`` when legacy ``donor.pt`` caches
    lack ``resid_norm``."""
    p = Path(qdir)
    dense_p = p / "dense.pt"
    if not dense_p.exists():
        return None
    mcfg = json.loads((p / "config.json").read_text())
    eps = mcfg.get("rms_norm_eps", mcfg.get("layer_norm_epsilon", 1e-6))
    dense = torch.load(dense_p, map_location="cpu", weights_only=True)
    key = next((k for k in dense if k.endswith(("model.norm.weight", "norm_f.weight"))), None)
    if key is None:
        return None
    nw = dense[key].float().to(dev)
    return lambda h: h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * nw


def fit(cfg, spec, out: Path) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    P = json.loads((out / "plan.json").read_text())
    D, R, H = (torch.load(out / f, weights_only=False) for f in ("donor.pt", "reader.pt", "head.pt"))
    _check_stamps(cfg, spec, P, D, R, H)
    w = H["w"].float().to(dev)
    b = None if H["b"] is None else H["b"].float().to(dev)
    donor_norm = None if "resid_norm" in D["train"]["fresh"] else _donor_final_norm(cfg.models[spec.donor], dev)
    t0 = time.time()
    data = {}
    for k in ("train", "eval"):
        x, tgt = R[k]["x"].float().to(dev), R[k]["target"].to(dev)
        car = {}
        for state in ("stale", "fresh"):
            d = D[k][state]
            car[f"{state}_slots"] = (d["slots"].float().to(dev), d["idx"].to(dev))
            r_h = d["resid_norm"].float().to(dev) if "resid_norm" in d else d["resid"].float().to(dev)
            if "resid_norm" not in d and donor_norm is not None:
                r_h = donor_norm(r_h)
            car[f"{state}_resid"] = (r_h[:, None], torch.full((len(x), 1), -1, device=dev))
        car["receiver"] = (torch.zeros(len(x), 1, D["d"], device=dev), torch.full((len(x), 1), -1, device=dev))
        data[k] = (x, tgt, car)

    # train / validation split by source (epoch selection); a fixed train subset to track and to overfit
    tr_rows = _rows(P, "train")
    tr_src = [r["source"] for r in tr_rows for _ in r["samples"]]
    srcs = list(dict.fromkeys(tr_src))
    g = torch.Generator().manual_seed(spec.seed)
    val_src = {srcs[i] for i in torch.randperm(len(srcs), generator=g)[:max(1, round(spec.val_frac * len(srcs)))].tolist()}
    tr_i = torch.tensor([i for i, s in enumerate(tr_src) if s not in val_src], device=dev)
    va_i = torch.tensor([i for i, s in enumerate(tr_src) if s in val_src], device=dev)
    sub_i = tr_i[torch.randperm(len(tr_i), generator=g)[:spec.overfit_n].to(dev)]

    def part(name: str, ix):
        x, t, car = data["train"]
        s, i = car[name]
        return x[ix], s[ix], i[ix], t[ix]

    xe, te, ce = data["eval"]
    base = probe.adapter_nats(None, xe, None, None, te, w, b)
    solo = R["eval"]["solo_nats"].double()
    gap = (base - solo).abs()
    res = {"probe": vars(spec), "layer": D["layer"], "n_train": len(tr_i), "n_val": len(va_i), "n_eval": len(xe),
           "n_val_sources": len(val_src), "batch_check": {"donor": D.get("batch_check"), "reader": R.get("batch_check")},
           "base_vs_native_solo": {"mean": float((base - solo).mean()), "max_abs": float(gap.max()),
                                   "p99_abs": float(gap.quantile(0.99))},
           "fit": {}, "overfit": {}}
    ev_rows = _rows(P, "eval")
    windows = [r["window"] for r in ev_rows for _ in r["samples"]]
    sources = [r["source"] for r in ev_rows for _ in r["samples"]]
    ages = [s[3] for r in ev_rows for s in r["samples"]]
    a0 = torch.tensor([a == 0 for a in ages])
    if a0.any():  # at age 0 the stale and fresh runs see the same tokens: only batching numerics differ
        fs, ss = D["eval"]["fresh"], D["eval"]["stale"]
        rel = ((fs["resid"][a0].double() - ss["resid"][a0].double()).norm(dim=-1) / ss["resid"][a0].double().norm(dim=-1))
        res["age0_fresh_vs_stale"] = {"n": int(a0.sum()), "resid_rel_max": float(rel.max()),
                                      "idx_differs": float((fs["idx"][a0].sort(-1).values != ss["idx"][a0].sort(-1).values)
                                                           .any(-1).double().mean())}
    nats = {"base": base, "native_solo": solo}
    pairings = {sd: probe.pair_partner(windows, {r["window"]: r["source"] for r in ev_rows}, sd) for sd in spec.pair_seeds}
    def make(sd: int, name: str):
        torch.manual_seed(sd)  # same init for every adapter of a seed
        donor_mlp = spec.d_mlp if spec.donor_d_mlp < 0 else spec.donor_d_mlp
        d_mlp = spec.d_mlp if name == "receiver" else donor_mlp
        ad = probe.ProbeAdapter(xe.shape[-1], D["d"], D["n_experts"], spec.d, spec.heads, d_mlp, spec.dropout).to(dev)
        x_tr, s_tr, _, _ = part(name, tr_i)
        ad.set_input_stats(x_tr, s_tr)
        return ad

    seed_nats: dict[int, dict] = {sd: {} for sd in spec.fit_seeds}
    for name in ("receiver", "stale_slots", "fresh_slots", "stale_resid", "fresh_resid"):
        s, i = ce[name]
        res["fit"][name] = []
        for sd in spec.fit_seeds:
            ad = make(sd, name)
            res["fit"][name].append(probe.fit_adapter(
                ad, part(name, tr_i), w, b, steps=spec.steps, lr=spec.lr, batch=spec.batch, seed=sd,
                track=part(name, sub_i), val=part(name, va_i), weight_decay=spec.weight_decay,
                val_every=spec.val_every, patience=spec.patience, warmup=spec.warmup))
            seed_nats[sd][name] = probe.adapter_nats(ad, xe, s, i, te, w, b)
            for pd, (wrong, _) in pairings.items():
                if name != "receiver":
                    wt = torch.tensor(wrong, device=dev)
                    seed_nats[sd][f"{name}_wrong" + ("" if pd == spec.pair_seeds[0] else f"@{pd}")] = \
                        probe.adapter_nats(ad, xe, s[wt], i[wt], te, w, b)
        for k in seed_nats[spec.fit_seeds[0]]:
            if k.split("_wrong")[0] == name:
                nats[k] = torch.stack([seed_nats[sd][k] for sd in spec.fit_seeds]).mean(0)
        h = probe.fit_adapter(make(spec.fit_seeds[0], name), part(name, sub_i), w, b, steps=spec.overfit_steps, lr=spec.lr,
                              batch=spec.batch, seed=spec.fit_seeds[0], track=part(name, sub_i),
                              weight_decay=spec.weight_decay, val_every=spec.overfit_steps, warmup=spec.warmup)
        res["overfit"][name] = {"start": h["track"][0], "end": h["track"][-1]}
        fs = res["fit"][name]
        val = lambda f, k: f["val"][f["steps"].index(k)]  # noqa: E731
        print(f"{name}: val nats {fs[0]['val'][0]:.4f} -> " + ", ".join(f"{val(f, f['best_step']):.4f}" for f in fs)
              + f" (best step {[f['best_step'] for f in fs]}, stopped {[f['stopped'] for f in fs]}), "
              f"overfit {spec.overfit_n}: {h['track'][0]:.4f} -> {h['track'][-1]:.4f}, eval bits "
              f"{float(nats[name].mean()) / 0.6931471805599453:.4f} ({time.time() - t0:.0f}s)", flush=True)
    keys = [(f"{st}_{car}", other) for car in ("slots", "resid") for st in ("fresh", "stale")
            for other in ("receiver", f"{st}_{car}_wrong")] + [(f"fresh_{car}", f"stale_{car}") for car in ("slots", "resid")]
    keys.append(("receiver", "base"))
    stale_i = torch.tensor([a > 0 for a in ages])
    res["seed_diffs"] = {f"{x}-{y}": {split: [float(((seed_nats[sd][x] - seed_nats[sd].get(y, base))[m]).mean()) / 0.6931471805599453
                                              for sd in spec.fit_seeds]
                                      for split, m in (("all", torch.ones_like(stale_i)), ("stale", stale_i)) if m.any()}
                         for x, y in keys}
    main_nats = {k: v for k, v in nats.items() if "@" not in k}
    res["summary"] = probe.summarize(main_nats, sources, ages, pairings[spec.pair_seeds[0]][1])
    # WP4 vector-supervised full-rank ridge alignment (h_donor -> x_reader) + anchored CE refinement:
    # avoids sparse-CE overfitting on 2048->2688 cross-model alignment without using any vocab dictionary.
    wrong0, cl0 = pairings[spec.pair_seeds[0]]
    wt0 = torch.tensor(wrong0, device=dev)
    xt_all, tt_all, car_tr = data["train"]
    res["ridge"] = {}
    for st in ("fresh", "stale"):
        h_tr_s, h_va_s = car_tr[f"{st}_resid"][0][tr_i, 0], car_tr[f"{st}_resid"][0][va_i, 0]
        h_ev_s = ce[f"{st}_resid"][0][:, 0]
        al, rinfo = probe.fit_ridge_probe(h_tr_s, xt_all[tr_i], h_va_s, xt_all[va_i], tt_all[va_i], w, b)
        with torch.no_grad():
            ok_r = probe._linear_nats(al(xe, h_ev_s), te, w, b)
            wr_r = probe._linear_nats(al(xe, h_ev_s[wt0]), te, w, b)
        entry = {"fit": rinfo,
                 "ok-base": probe.seed_doc_bootstrap(ok_r[None], base[None], sources),
                 "ok-wrong": probe.seed_doc_bootstrap(ok_r[None], wr_r[None], cl0)}
        if st == "fresh":
            with torch.no_grad():
                st_r = probe._linear_nats(al(xe, ce["stale_resid"][0][:, 0]), te, w, b)
            entry["fresh-stale"] = probe.seed_doc_bootstrap(ok_r[None], st_r[None], sources)
            ref_info = probe.refine_ridge_ce(
                al, h_tr_s, xt_all[tr_i], tt_all[tr_i], h_va_s, xt_all[va_i], tt_all[va_i], w, b,
                steps=min(600, spec.steps), batch=spec.batch, val_every=spec.val_every,
                patience=spec.patience, seed=spec.fit_seeds[0])
            with torch.no_grad():
                ok_c = probe._linear_nats(al(xe, h_ev_s), te, w, b)
                wr_c = probe._linear_nats(al(xe, h_ev_s[wt0]), te, w, b)
                st_c = probe._linear_nats(al(xe, ce["stale_resid"][0][:, 0]), te, w, b)
            entry["ce_refine"] = {"fit": ref_info,
                                  "ok-base": probe.seed_doc_bootstrap(ok_c[None], base[None], sources),
                                  "ok-wrong": probe.seed_doc_bootstrap(ok_c[None], wr_c[None], cl0),
                                  "fresh-stale": probe.seed_doc_bootstrap(ok_c[None], st_c[None], sources)}
            print(f"ridge {st}: lam={rinfo['lambda']:.0f} R2={rinfo['val_r2']:.3f} a={rinfo['alpha']:.2f} | "
                  f"ok-base {entry['ok-base']['diff']:+.4f} ok-wrong {entry['ok-wrong']['diff']:+.4f} "
                  f"fresh-stale {entry['fresh-stale']['diff']:+.4f} | +CE ok-base {entry['ce_refine']['ok-base']['diff']:+.4f}",
                  flush=True)
        res["ridge"][st] = entry
    res["pairing_sensitivity"] = {}
    for sd in spec.pair_seeds[1:]:
        alt = {k: v for k, v in main_nats.items() if not k.endswith("_wrong")}
        alt |= {k.split("@")[0]: v for k, v in nats.items() if k.endswith(f"@{sd}")}
        sm = probe.summarize(alt, sources, ages, pairings[sd][1])
        res["pairing_sensitivity"][sd] = {split: {k: v for k, v in r["diffs"].items() if "_wrong" in k} if r else None
                                          for split, r in sm.items()}
    (out / "probe.json").write_text(json.dumps(res))
    torch.save({"nats": nats, "seed_nats": seed_nats, "sources": sources, "ages": ages, "windows": windows}, out / "probe_nats.pt")
    for split, r in res["summary"].items():
        if r is None:
            continue
        f = lambda k: f"{r['diffs'][k]['diff']:+.4f} [{r['diffs'][k]['lo']:+.4f},{r['diffs'][k]['hi']:+.4f}]"  # noqa: E731
        print(f"{split:6s} n={r['n']:5d} base {r['bits']['base']:.4f} | recv-base {f('receiver-base')} | "
              f"fresh_slots -recv {f('fresh_slots-receiver')} -stale {f('fresh_slots-stale_slots')} "
              f"-wrong {f('fresh_slots-fresh_slots_wrong')} | fresh_resid -recv {f('fresh_resid-receiver')} "
              f"-stale {f('fresh_resid-stale_resid')} -wrong {f('fresh_resid-fresh_resid_wrong')}", flush=True)
    for k in ("fresh_slots-stale_slots", "fresh_resid-stale_resid", "fresh_slots-fresh_slots_wrong", "fresh_resid-fresh_resid_wrong"):
        print(f"per fit seed, bits {k}: " + "; ".join(f"{split} " + " ".join(f"{v:+.4f}" for v in vs)
                                                      for split, vs in res["seed_diffs"][k].items()), flush=True)
    print(f"base vs native solo: {res['base_vs_native_solo']}; age-0 fresh vs stale: {res.get('age0_fresh_vs_stale')}", flush=True)
    print(f"PROBE-DONE {spec.name} {time.time() - t0:.0f}s", flush=True)


def main() -> int:
    cfg = PilotConfig.from_yaml(sys.argv[1])
    spec = cfg.probe(sys.argv[2])
    out = Path(cfg.out_dir) / spec.name
    out.mkdir(parents=True, exist_ok=True)
    stage = sys.argv[3]
    if stage == "plan":
        plan(cfg, spec, out)
    elif stage == "collect":
        collect(cfg, spec, sys.argv[4], out, check_only="--check" in sys.argv[5:])
    elif stage == "fit":
        fit(cfg, spec, out)
    else:
        raise SystemExit(f"unknown stage {stage!r}: plan | collect donor|reader | fit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
