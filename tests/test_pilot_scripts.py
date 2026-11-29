"""Pilot P5 wiring end to end on CPU: the real scripts (tokenize -> train + eval -> float64 leak
audit) as subprocesses, on tiny random Qwen3-MoE / Nemotron-H models saved in our 4-bit format
with the real tokenizers' vocabularies (skipped if the tokenizers aren't in the local HF cache).
Also: configs/pilot_qn.yaml parses and names known models."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from blammoe.models.loader import quantize_and_save
from blammoe.pilot.config import PilotConfig, views_path
from test_closed_ends import real_tokenizer
from tiny_hf import build

ROOT = Path(__file__).resolve().parents[1]
QWEN, NEMO = "Qwen/Qwen3-30B-A3B-Base", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"
HF_HOME = os.environ.get("HF_HOME", "/media/boz/Data/blammoe/hf_cache")
TEXTS = [
    "The quick brown fox  jumps over the lazy dog.\n\n  Then it ran   away, fast!  ",
    "def area(r):\n    return 3.14159 * r ** 2  # circle\n\nprint(area(2))\n",
    "Die Größe beträgt 12,5 cm  und  das Gewicht 3 kg.  Fertig?  Ja.   ",
    "数学是研究数量、结构以及空间等概念的学科。  它很重要，   也很有趣。",
    "In 2026, models   got bigger; tokens got   cheaper. That's   all, folks!",
    "x = [i * i for i in range(10)]\nassert sum(x) == 285, 'oops'\n\t# tab  here",
]


def test_pilot_config_parses():
    cfg = PilotConfig.from_yaml(ROOT / "configs/pilot_qn.yaml")
    assert {u.name for u in cfg.units} >= {"qn_mid", "qn_all", "qq_mid", "nn_mid"}
    assert cfg.unit("qq_mid").a == cfg.unit("qq_mid").b == "q"
    assert views_path("/x/train.jsonl", "q") == Path("/x/train.q.pt")


def run(args, env):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_scripts_end_to_end(tmp_path):
    ta, tb = real_tokenizer(QWEN), real_tokenizer(NEMO)
    qdirs = {}
    for key, kind, hf_id, vocab, hidden, seed in (("q", "qwen3_moe", QWEN, len(ta), 32, 0),
                                                   ("n", "nemotron_h", NEMO, len(tb), 48, 1)):
        m = build(kind, hidden=hidden, seed=seed, vocab=vocab)
        m.config._name_or_path = hf_id
        qdirs[key] = str(quantize_and_save(m, tmp_path / f"quant_{key}", group=16))
    train_dir, eval_dir = tmp_path / "train", tmp_path / "eval"
    train_dir.mkdir()
    eval_dir.mkdir()
    with open(train_dir / "train.jsonl", "w") as f:
        for t in TEXTS:
            f.write(json.dumps({"domain": "mix", "text": t}, ensure_ascii=False) + "\n")
    for d, rows in (("dx", TEXTS[:4]), ("dy", TEXTS[2:])):
        with open(eval_dir / f"{d}.jsonl", "w") as f:
            for i, t in enumerate(rows):  # two windows per source doc, side by side as in the real eval sets
                f.write(json.dumps({"domain": d, "source": f"s{i // 2}", "text": t}, ensure_ascii=False) + "\n")
    cfg = tmp_path / "pilot.yaml"
    cfg.write_text(json.dumps({
        "out_dir": str(tmp_path / "out"), "models": qdirs, "train_dir": str(train_dir), "eval_dir": str(eval_dir),
        "eval_domains": ["dx", "dy"], "eval_n": 4, "eval_batch": 2, "skip_chars": 8, "steps": 3, "batch_size": 2,
        "lr": 1e-2, "warmup": 1, "d_bus": 16, "n_heads": 4, "log_every": 1,
        "units": [{"name": "tiny_qn", "a": "q", "b": "n", "depths": [0.5, 1.0], "rel_ends": "token",
                   "freeze_gates": True}],
    }))
    env = {**os.environ, "HF_HOME": HF_HOME, "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)}
    for key, hf_id in (("q", QWEN), ("n", NEMO)):
        for jl in [train_dir / "train.jsonl", eval_dir / "dx.jsonl", eval_dir / "dy.jsonl"]:
            assert "TOKENIZE-DONE" in run(["scripts/pilot_tokenize.py", str(jl), key, hf_id, "2"], env)
    out = run(["scripts/pilot_train.py", str(cfg), "tiny_qn"], env)
    assert "PILOT-DONE tiny_qn" in out
    res = json.loads((tmp_path / "out/tiny_qn/eval.json").read_text())
    assert res["links"] == [[0, 1], [1, 3]]
    import torch
    assert torch.load(tmp_path / "out/tiny_qn/translator.pt", weights_only=False)["rel_ends"] == "token"
    hist = json.loads((tmp_path / "out/tiny_qn/history.json").read_text())
    assert all(g == hist[0]["gates"][0] for r in hist for g in r["gates"])  # frozen at the start value
    for d in ("dx", "dy"):
        s = res["domains"][d]["summary"]
        assert set(s["a"]["minus_solo"]) == {"fused", "fused_oneway", "wrong", "drop0", "drop1"}
        assert "fused_oneway_minus_wrong" in s["a"]
        assert s["a"]["attraction"]["positions"] > 0
        assert res["domains"][d]["raw"]["sources"] == ["s0", "s1", "s0", "s1"]  # wrong partner = other doc
        assert s["a"]["minus_solo"]["fused"]["n_docs"] == 2  # bootstrap over documents
        assert "fused_minus_wrong" in s["b"] and set(s["b"]["by_age"]) == {"0", "1-2", "3-7", "8+"}
    out = run(["scripts/pilot_audit.py", str(cfg), "tiny_qn", "2", "60"], env)
    assert "AUDIT-PASS tiny_qn" in out
    out = run(["scripts/pilot_headroom.py", str(cfg), "tiny_qn"], env)
    assert "HEADROOM-DONE tiny_qn" in out
    hr = json.loads((tmp_path / "out/tiny_qn/headroom.json").read_text())
    for d in ("dx", "dy"):
        r = hr["domains"][d]
        assert r["n_windows"] == 4 and r["n_docs"] == 2 and 0 < r["coverage"] <= 1
        for i, (a, b) in enumerate(zip(r["rows"]["solo_a"], r["rows"]["solo_b"])):
            assert a[1] == b[1] > 0  # same chars for every method
            for w in hr["weights"]:  # -log of a mixture <= the mixture of -logs (per segment, so per window)
                assert r["rows"][f"mix{w}"][i][0] <= w * a[0] + (1 - w) * b[0] + 1e-9
            assert r["rows"]["oracle"][i][0] <= min(a[0], b[0]) + 1e-9
            assert min(a[0], b[0]) - 1e-9 <= r["rows"]["bma"][i][0] <= min(a[0], b[0]) + 1 + 1e-9
        assert set(r["diffs"]) >= {"mix0.5-solo_a", "mix0.5-solo_b", "oracle-solo_a", "legal-solo_a", "legal-solo_b"}
        assert all(0 <= r["fresh_share"][x] <= 1 for x in "ab")
        for x in "ab":
            if r["fresh_share"][x] == 0:  # nothing fresh to mix in: the legal mix is the model alone
                assert r["rows"][f"legal_{x}0.5"] == r["rows"][f"solo_{x}"]


def test_headroom_legal_rows_mix_only_the_fresh_segments():
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("pilot_headroom", ROOT / "scripts/pilot_headroom.py")
    hr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hr)
    la, lb = torch.log(torch.tensor([0.5, 0.1, 0.9], dtype=torch.float64)), torch.log(torch.tensor([0.2, 0.8, 0.3], dtype=torch.float64))
    none, every = torch.zeros(3, dtype=torch.bool), torch.ones(3, dtype=torch.bool)
    r0, r1 = hr.window_rows(la, lb, 7, none, none), hr.window_rows(la, lb, 7, every, every)
    for w in hr.WS:
        assert r0[f"legal_a{w}"] == r0["solo_a"] and r0[f"legal_b{w}"] == r0["solo_b"]
        assert r1[f"legal_a{w}"] == pytest.approx(r1[f"mix{w}"]) and r1[f"legal_b{w}"] == pytest.approx(r1[f"mix{w}"])
    one = torch.tensor([False, True, False])
    want = -(la[0] + torch.logaddexp(la[1] + math.log(0.3), lb[1] + math.log(0.7)) + la[2]) / math.log(2)
    assert hr.window_rows(la, lb, 7, one, none)["legal_a0.3"][0] == pytest.approx(float(want))
    # fresh: the partner token ending at the cut must be closed there, and the segment one partner token
    from blammoe.pilot.data import TokView
    v = TokView([0, 1, 2, 3], [(0, 0), (0, 3), (3, 5), (5, 6)], [0, 4, 5, 10**9], 6)
    assert hr.fresh(v, [2], 3) is False  # token (0, 3) closes at 4 > 3
    assert hr.fresh(v, [3], 5) is True  # token (3, 5) closes at 5
    assert hr.fresh(v, [2, 3], 3) is False


ZH_TEXTS = [
    "数学是研究数量、结构以及空间等概念的学科。它很重要。",
    "湘潭县东邻醴陵市，南界攸县和衡东县。全区总面积很大。",
    "物理学研究物质、能量以及它们之间的相互作用。",
    "化学是研究物质的组成、结构、性质以及变化规律的科学。",
    "生物学研究生命的结构、功能、发生和发展的规律。",
    "地理学研究地球表面的自然现象和人文现象。Ⅰ Ⅱ",
]


def test_probe_script_end_to_end(tmp_path):
    """plan -> collect donor -> collect reader -> fit on tiny float64 models: held-out sources, the head
    reproduces the reader's own solo nats, every condition is scored on the same samples, and fit
    refuses caches from another plan."""
    ta, tb = real_tokenizer(QWEN), real_tokenizer(NEMO)
    qdirs = {}
    for key, kind, hf_id, vocab, hidden, seed in (("q", "qwen3_moe", QWEN, len(ta), 32, 0),
                                                   ("n", "nemotron_h", NEMO, len(tb), 48, 1)):
        m = build(kind, hidden=hidden, seed=seed, vocab=vocab)
        m.config._name_or_path = hf_id
        qdirs[key] = str(quantize_and_save(m, tmp_path / f"quant_{key}", group=16))
    train_dir, eval_dir = tmp_path / "train", tmp_path / "eval"
    train_dir.mkdir()
    eval_dir.mkdir()
    with open(train_dir / "train.jsonl", "w") as f:
        for i, t in enumerate(ZH_TEXTS[:4] + TEXTS[:1]):  # the probe takes only its domain's windows
            f.write(json.dumps({"domain": "zh" if i < 4 else "en", "source": f"tr{i % 2}", "text": t},
                               ensure_ascii=False) + "\n")
    with open(eval_dir / "zh.jsonl", "w") as f:
        for i, t in enumerate(ZH_TEXTS[4:] * 2):
            f.write(json.dumps({"domain": "zh", "source": f"ev{i % 2}", "text": t}, ensure_ascii=False) + "\n")
    cfg = tmp_path / "pilot.yaml"
    cfg.write_text(json.dumps({
        "out_dir": str(tmp_path / "out"), "models": qdirs, "train_dir": str(train_dir), "eval_dir": str(eval_dir),
        "eval_domains": ["zh"], "skip_chars": 8,
        "probes": [{"name": "tiny_probe", "reader": "n", "donor": "q", "depth": 0.5, "train_windows": 4,
                    "train_per_window": 5, "eval_windows": 4, "eval_per_window": 4, "d": 16, "heads": 2,
                    "d_mlp": 4, "dropout": 0.0, "steps": 6, "val_every": 2, "patience": 2, "warmup": 2, "fit_seeds": [0, 1],
                    "overfit_steps": 4, "known_alphas": [0.0, 3.0], "known_d": [16, 8], "lr": 1e-3, "batch": 8, "run_batch": 3}],
    }))
    env = {**os.environ, "HF_HOME": HF_HOME, "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT)}
    for key, hf_id in (("q", QWEN), ("n", NEMO)):
        for jl in [train_dir / "train.jsonl", eval_dir / "zh.jsonl"]:
            run(["scripts/pilot_tokenize.py", str(jl), key, hf_id, "2"], env)
    base = ["scripts/pilot_probe.py", str(cfg), "tiny_probe"]
    run(base + ["plan"], env)
    out = run(base + ["collect", "donor", "--check"], env)  # the batching check alone, nothing cached
    assert "batch vs alone" in out and not (tmp_path / "out/tiny_probe/donor.pt").exists()
    run(base + ["collect", "donor"], env)
    run(base + ["collect", "reader"], env)
    out = run(base + ["fit"], env)
    assert "PROBE-DONE tiny_probe" in out
    od = tmp_path / "out/tiny_probe"
    plan = json.loads((od / "plan.json").read_text())
    assert [r["window"] for r in plan["train"]] == [0, 1, 2, 3]  # the en row is not taken
    assert {r["source"] for r in plan["eval"]} == {"ev0", "ev1"}
    n_eval = sum(len(r["samples"]) for r in plan["eval"])
    res = json.loads((od / "probe.json").read_text())
    assert res["n_eval"] == n_eval > 0
    assert "fresh" in res["ridge"] and "ce_refine" in res["ridge"]["fresh"]
    assert res["base_vs_native_solo"]["max_abs"] < 1e-6  # float64 here; bf16 on the real model
    for role in ("donor", "reader"):
        bc = res["batch_check"][role]
        assert bc["resid_rel"] < 1e-10 and len(set(bc["lengths"])) > 1  # unequal lengths: real padding
    assert res["batch_check"]["donor"]["idx_differs"] == 0
    s = res["summary"]["all"]
    assert s["n"] == n_eval
    assert set(s["bits"]) == {"base", "native_solo", "receiver", "stale_slots", "fresh_slots", "stale_resid", "fresh_resid",
                              "stale_slots_wrong", "fresh_slots_wrong", "stale_resid_wrong", "fresh_resid_wrong"}
    assert {"fresh_slots-stale_slots", "fresh_slots-fresh_slots_wrong", "fresh_resid-receiver"} <= set(s["diffs"])
    assert set(res["pairing_sensitivity"]) == {"1", "2"}
    assert len(res["seed_diffs"]["fresh_slots-stale_slots"]["all"]) == 2
    assert res["n_train"] + res["n_val"] == sum(len(r["samples"]) for r in plan["train"]) and res["n_val"] > 0
    for name, fs in res["fit"].items():
        assert len(fs) == 2  # one fit per fit seed
        for f in fs:
            assert f["steps"][0] == 0 and f["best_step"] in f["steps"] and f["stopped"] <= 6 and len(f["val"]) == len(f["steps"])
        assert res["overfit"][name]["end"] <= res["overfit"][name]["start"]
    import torch
    donor = torch.load(od / "donor.pt", weights_only=False)
    assert donor["eval"]["fresh"]["slots"].shape[0] == n_eval and donor["eval"]["stale"]["idx"].shape[0] == n_eval
    assert donor["stamp"]["plan_hash"] == plan["hash"]
    # the known-answer check and the vocabulary-space bridge run on the same caches
    out = run(["scripts/pilot_probe_known.py", str(cfg), "tiny_probe"], env)
    assert "KNOWN-DONE tiny_probe" in out
    known = json.loads((od / "known.json").read_text())
    assert len(known["runs"]) == 2 * 2 * 2  # known_d x known_alphas x fit seeds
    out = run(["scripts/pilot_probe_bridge.py", str(cfg), "tiny_probe"], env)
    assert "BRIDGE-DONE tiny_probe" in out
    br = json.loads((od / "bridge.json").read_text())
    assert br["n_eval"] == n_eval and {"all", "stale"} <= set(br["splits"]) and set(br["gates"]) == {"stale", "fresh"}
    bn = torch.load(od / "bridge_nats.pt", weights_only=False)
    assert {"base", "stale", "fresh", "stale_wrong", "fresh_wrong", "stale_fg", "inject_fresh", "inject_stale_wrong"} <= set(bn["nats"])
    assert bn["nats"]["inject_fresh"].shape == (2, n_eval)  # per fit seed
    assert "fresh-fresh_wrong" in br["inject"]["splits"]["all"] and len(br["inject"]["fit"]["fresh"]) == 2
    assert "fresh-base" in br["inject_scalar"]["splits"]["all"] and "fresh" in br["inject_scalar"]["fit"]
    assert max(bn["known_len"]["fresh"]) <= 3  # a fresh state lacks at most the bytes of one unfinished char
    # the caches no longer match: another donor depth, then a new plan (another sampling seed)
    c = json.loads(cfg.read_text())

    def refused(**change) -> str:
        c["probes"][0].update(change)
        cfg.write_text(json.dumps(c))
        r = subprocess.run([sys.executable, *base, "fit"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        assert r.returncode != 0, r.stdout[-2000:]
        return r.stderr + r.stdout

    assert "depth" in refused(depth=1.0)
    c["probes"][0]["depth"] = 0.5
    cfg.write_text(json.dumps(c))
    c["probes"][0]["seed"] = 1
    cfg.write_text(json.dumps(c))
    run(base + ["plan"], env)
    assert "plan_hash" in refused()


def test_probe_batch_check_matches_slots_by_expert_id(monkeypatch):
    """Top-k order is not meaningful (the adapter reads a set): a batch that returns the same experts
    in another order is no difference; a position routed to another set is counted, not compared."""
    import importlib.util
    import torch
    spec = importlib.util.spec_from_file_location("pilot_probe", Path(__file__).parents[1] / "scripts/pilot_probe.py")
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    g = torch.Generator().manual_seed(0)
    slots = torch.randn(2, 3, 4, generator=g, dtype=torch.float64)
    resid = torch.randn(2, 5, generator=g, dtype=torch.float64)
    idx = torch.tensor([[4, 1, 7], [2, 3, 9]])
    perm = torch.tensor([2, 0, 1])

    def fake(stack, rows, pos, layer, pad):
        if len(rows) == 1:  # alone: experts in the stored order
            i = rows[0][0]
            return {"resid": resid[i:i + 1], "idx": idx[i:i + 1], "slots": slots[i:i + 1]}
        b_idx = torch.stack([idx[0][perm], torch.tensor([2, 3, 8])])  # row 1 routes to another set
        b_slots = torch.stack([slots[0][perm], slots[1] + 5])
        return {"resid": resid, "idx": b_idx, "slots": b_slots}

    monkeypatch.setattr(pp.probe, "stack_states", fake)
    out = pp._batch_check(None, [[0], [1, 1]], [[0], [1]], 0, 0)
    assert out["slots_rel"] < 1e-15 and out["idx_differs"] == 0.5 and out["resid_rel"] == 0
    assert out["lengths"] == [1, 2]
