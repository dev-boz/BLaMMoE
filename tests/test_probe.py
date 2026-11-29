"""Freshness probe (blammoe/pilot/probe.py): sample positions and stale states, prefix-honest fresh
prefixes, features equal to prefix runs, the adapter, the wrong partner and the summary."""
import math

import pytest
import torch

from blammoe.models.hf_pair import HFStack
from blammoe.pilot import data, probe
from test_closed_ends import real_tokenizer
from tiny_hf import build

QWEN, NEMO = "Qwen/Qwen3-30B-A3B-Base", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"
ZH = "数学是研究数量、结构以及空间等概念的学科。它很重要，也很有趣。A١٢٣ und Ⅰ Ⅱ."


def test_stale_index_is_the_freshest_closed_state():
    # donor tokens: BOS, "abc" closed at 4, "de" closed at 6, "f" (byte pieces of char 5 shared), last = target
    donor = data.TokView([0, 1, 2, 3, 4], [(0, 0), (0, 3), (3, 5), (5, 6), (6, 7)], [0, 4, 6, 6, 9], 7)
    assert probe.stale_index(donor, 3) is None  # BOS reads nothing; "abc" not closed until 4
    assert probe.stale_index(donor, 4) == (1, 1)  # "abc" (3 chars) at 4 chars read
    assert probe.stale_index(donor, 6) == (3, 0)  # both closed by 6; token 3 has read the most
    assert probe.stale_index(donor, 9) == (3, 3)  # token 4 is only a target


def test_sample_positions_use_whole_chars_read():
    reader = data.TokView(list(range(9)), [(0, 0)] + [(i, i + 1) for i in range(5)] + [(5, 6), (5, 6), (6, 7)],
                          [0, 1, 2, 3, 4, 5, 6, 6, 7], 7)
    donor = data.TokView([0, 1, 2, 3], [(0, 2), (2, 4), (4, 6), (6, 7)], [2, 4, 6, 7], 7)
    gen = torch.Generator().manual_seed(0)
    got = probe.sample_positions(reader, donor, 2, 100, gen)
    assert [s.t for s in got] == [2, 3, 4, 5, 6, 7]  # every position with >= 2 chars read
    by_t = {s.t: s for s in got}
    assert by_t[6].p == 5 and by_t[7].p == 6  # the first byte piece of char 5 has read 5 chars
    assert (by_t[6].stale, by_t[6].age) == (1, 1) and (by_t[7].stale, by_t[7].age) == (2, 0)
    assert len(probe.sample_positions(reader, donor, 2, 3, torch.Generator().manual_seed(0))) == 3


@pytest.mark.parametrize("hf_id", [QWEN, NEMO])
def test_prefix_ids_spell_exactly_the_prefix(hf_id):
    tk = real_tokenizer(hf_id)
    v = data.tokenize(tk, ZH)
    for p in sorted(set(data.reader_ends(v.offsets)))[1:]:
        ids = probe.prefix_ids(tk, ZH, p)
        assert tk.decode(ids, skip_special_tokens=True) == ZH[:p]


def test_stale_and_fresh_states_equal_runs_on_the_prefix():
    """The stale state from the full window equals the same token's state in a run on text[:p] (it is
    closed, so prefix-honest; CLAUDE.md rule 7), and the fresh state is that run's last token."""
    tk = real_tokenizer(QWEN)
    stack = HFStack(build("qwen3_moe", hidden=32, seed=0, vocab=len(tk)))
    layer = 1
    rv, dv = data.tokenize(real_tokenizer(NEMO), ZH), data.tokenize(tk, ZH)
    samples = probe.sample_positions(rv, dv, 8, 6, torch.Generator().manual_seed(1))
    assert len(samples) == 6 and any(s.age > 0 for s in samples)
    full = probe.stack_states(stack, [dv.ids], [[s.stale for s in samples]], layer, 0)
    for j, s in enumerate(samples):
        pre = probe.prefix_ids(tk, ZH, s.p)
        assert pre[:s.stale + 1] == dv.ids[:s.stale + 1]
        run = probe.stack_states(stack, [pre], [[s.stale, len(pre) - 1]], layer, 0)
        for k in ("resid", "slots"):
            assert torch.allclose(run[k][0], full[k][j], atol=1e-10, rtol=0)
        assert torch.equal(run["idx"][0], full["idx"][j])
        if s.age == 0 and len(pre) - 1 == s.stale:
            assert torch.allclose(run["resid"][1], full["resid"][j], atol=1e-10, rtol=0)
    batched = probe.stack_states(stack, [probe.prefix_ids(tk, ZH, s.p) for s in samples],
                                 [[len(probe.prefix_ids(tk, ZH, s.p)) - 1] for s in samples], layer, 0)
    for j, s in enumerate(samples):  # right-padding a batch of prefixes changes nothing
        pre = probe.prefix_ids(tk, ZH, s.p)
        alone = probe.stack_states(stack, [pre], [[len(pre) - 1]], layer, 0)
        assert torch.allclose(batched["resid"][j], alone["resid"][0], atol=1e-10, rtol=0)


def test_adapter_starts_as_the_reader_alone():
    torch.manual_seed(0)
    ad = probe.ProbeAdapter(6, 5, 4, d=8, heads=2).double()
    x, slots = torch.randn(3, 6, dtype=torch.float64), torch.randn(3, 2, 5, dtype=torch.float64)
    assert torch.equal(ad(x, slots, torch.tensor([[0, 3], [1, -1], [2, 2]])), x)


def _synthetic(n, gen, code, d_r=8):
    """Targets set by a class the fresh donor carries (as ``code[class]``); the stale donor and the
    reader carry noise."""
    vocab, d_d = code.shape
    c = torch.randint(0, vocab, (n,), generator=gen)
    fresh = code[c][:, None] + 0.3 * torch.randn(n, 1, d_d, generator=gen)
    stale = torch.randn(n, 1, d_d, generator=gen)
    return torch.randn(n, d_r, generator=gen), c, fresh, stale


def test_fit_finds_a_fresh_signal_that_the_controls_lack():
    gen = torch.Generator().manual_seed(0)
    w = torch.randn(5, 8, generator=gen)
    code = torch.randn(5, 6, generator=gen) * 3
    (xt, ct, ft, st), (xv, cv, fv, sv), (xe, ce, fe, se) = (_synthetic(n, gen, code) for n in (600, 200, 300))
    idx = lambda n: torch.full((n, 1), -1)  # noqa: E731
    nats = {"base": probe.adapter_nats(None, xe, None, None, ce, w, None)}
    assert torch.allclose(nats["base"], probe.head_nats(xe, ce, w, None).double())
    for name, tr, va, ev in (("fresh", ft, fv, fe), ("stale", st, sv, se), ("receiver", ft * 0, fv * 0, fe * 0)):
        torch.manual_seed(0)
        ad = probe.ProbeAdapter(8, 6, 3, d=16, heads=2)
        h = probe.fit_adapter(ad, (xt, tr, idx(600), ct), w, None, steps=300, lr=1e-2, batch=64, seed=0,
                              track=(xt[:100], tr[:100], idx(100), ct[:100]), val=(xv, va, idx(200), cv), val_every=10)
        assert h["steps"] == list(range(0, 301, 10)) and len(h["track"]) == len(h["val"]) == 31
        assert h["track"][-1] < h["track"][0] and h["stopped"] == 300
        # the best-val step's weights are the ones kept
        assert float(probe.adapter_nats(ad, xv, va, idx(200), cv, w, None).mean()) == pytest.approx(
            h["val"][h["steps"].index(h["best_step"])])
        nats[name] = probe.adapter_nats(ad, xe, ev, idx(300), ce, w, None)
        if name == "fresh":
            nats["fresh_wrong"] = probe.adapter_nats(ad, xe, fe.roll(1, 0), idx(300), ce, w, None)
    m = {k: float(v.mean()) for k, v in nats.items()}
    assert m["fresh"] < 0.5 * m["receiver"] and m["fresh"] < 0.5 * m["stale"]
    assert m["fresh_wrong"] > m["receiver"]
    assert m["receiver"] <= m["base"] + 0.05


def test_pair_partner_swaps_within_disjoint_source_pairs():
    windows = [3, 3, 3, 5, 5, 7, 9, 9, 11]
    sources = {3: "a", 5: "a", 7: "b", 9: "c", 11: "d"}
    for seed in range(5):
        got, cl = probe.pair_partner(windows, sources, seed)
        src = [sources[w] for w in windows]
        for i, j in enumerate(got):
            assert src[j] != src[i] and cl[j] == cl[i]  # another source, of the same pair
        pairs = {}
        for s_, c in zip(src, cl):
            pairs.setdefault(c, set()).add(s_)
        assert sorted(len(v) for v in pairs.values()) == [2, 2]  # 4 sources -> 2 disjoint pairs
        links = {(src[i], src[j]) for i, j in enumerate(got)}
        assert links == {(y, x) for x, y in links} and len(links) == 4  # each pair swaps both ways
    _, cl = probe.pair_partner([1, 2, 3], {1: "a", 2: "b", 3: "c"}, 0)
    assert len(set(cl)) == 1  # an odd number of sources: one three-way cycle
    with pytest.raises(ValueError):
        probe.pair_partner([1, 2], {1: "a", 2: "a"}, 0)


def test_summarize_splits_by_age_and_clusters_wrong_donors():
    n = 6
    nats = {c: torch.full((n,), v, dtype=torch.float64) for c, v in
            (("base", 2.0), ("native_solo", 2.01), ("receiver", 1.9), ("fresh_slots", 1.0), ("stale_slots", 1.5),
             ("fresh_slots_wrong", 2.1), ("stale_slots_wrong", 1.6))}
    src = ["a", "a", "b", "b", "c", "c"]
    r = probe.summarize(nats, src, [0, 2, 0, 5, 1, 0], clusters=["p0", "p0", "p0", "p0", "p1", "p1"])
    assert r["all"]["n"] == 6 and r["age0"]["n"] == 3 and r["stale"]["n"] == 3
    assert r["all"]["bits"]["fresh_slots"] == pytest.approx(1.0 / math.log(2))
    d = r["all"]["diffs"]
    assert d["fresh_slots-stale_slots"]["diff"] == pytest.approx(-0.5 / math.log(2)) and d["fresh_slots-stale_slots"]["n_docs"] == 3
    assert d["fresh_slots-fresh_slots_wrong"]["n_docs"] == 2  # resampled by source pair
    assert d["base-native_solo"]["diff"] == pytest.approx(-0.01 / math.log(2))
    assert "fresh_resid-receiver" not in d



def test_fit_stops_early_and_restores_the_best_step():
    """Pure-noise targets on few samples: validation only gets worse, so the fit stops after ``patience``
    scorings and the kept adapter is the untrained one (the reader alone), in eval mode."""
    gen = torch.Generator().manual_seed(0)
    w = torch.randn(7, 8, generator=gen)
    x, xv = torch.randn(48, 8, generator=gen), torch.randn(400, 8, generator=gen)
    t, tv = torch.randint(0, 7, (48,), generator=gen), torch.randint(0, 7, (400,), generator=gen)
    s, sv = torch.randn(48, 1, 6, generator=gen), torch.randn(400, 1, 6, generator=gen)
    idx = lambda n: torch.full((n, 1), -1)  # noqa: E731
    torch.manual_seed(0)
    ad = probe.ProbeAdapter(8, 6, 3, d=16, heads=2, d_mlp=4, dropout=0.2)
    h = probe.fit_adapter(ad, (x, s, idx(48), t), w, None, steps=2000, lr=1e-2, batch=16, seed=0,
                          val=(xv, sv, idx(400), tv), val_every=5, patience=3, warmup=2)
    assert h["stopped"] < 2000 and h["stopped"] == h["steps"][-1]
    assert h["stopped"] - h["best_step"] == 3 * 5  # exactly ``patience`` scorings past the best
    assert not ad.training
    kept = float(probe.adapter_nats(ad, xv, sv, idx(400), tv, w, None).mean())
    assert kept == pytest.approx(h["val"][h["steps"].index(h["best_step"])]) and kept <= h["val"][0]
    # without validation, patience does nothing: all the steps run (Astra review 8)
    h = probe.fit_adapter(ad, (x, s, idx(48), t), w, None, steps=20, lr=1e-3, batch=16, seed=0, val_every=2, patience=1)
    assert h["stopped"] == h["best_step"] == 20 and h["steps"][-1] == 20
    ad.train()
    with pytest.raises(ValueError):
        probe.adapter_nats(ad, xv, sv, idx(400), tv, w, None)


def test_seed_doc_bootstrap_covers_the_trainer_noise():
    """Two fit seeds that disagree in sign on every document: a document-only bootstrap of their mean
    would be tight around 0.1 nats; resampling seeds as well gives an interval that spans both."""
    n, docs = 40, [f"d{i // 4}" for i in range(40)]
    y = torch.zeros(2, n, dtype=torch.float64)
    x = torch.stack([torch.full((n,), 1.1, dtype=torch.float64), torch.full((n,), -0.9, dtype=torch.float64)])
    r = probe.seed_doc_bootstrap(x, y, docs)
    L = math.log(2)
    assert r["diff"] == pytest.approx(0.1 / L) and r["per_seed"] == pytest.approx([1.1 / L, -0.9 / L])
    assert r["lo"] == pytest.approx(-0.9 / L) and r["hi"] == pytest.approx(1.1 / L)
    assert (r["n"], r["n_groups"], r["n_seeds"]) == (40, 10, 2)
    # one seed, an effect in half of the documents: only the documents vary; ``keep`` restricts the samples
    x1 = torch.tensor([[1.0] * 20 + [0.0] * 20], dtype=torch.float64)
    r = probe.seed_doc_bootstrap(x1, y[:1], docs)
    assert r["diff"] == pytest.approx(0.5 / L) and r["lo"] < r["diff"] < r["hi"] and r["lo"] > 0
    r = probe.seed_doc_bootstrap(x1, y[:1], docs, keep=list(range(20)))
    assert r["diff"] == r["lo"] == r["hi"] == pytest.approx(1.0 / L) and r["n_groups"] == 5


def test_planted_carrier_is_found_by_the_fit_and_scales_with_alpha():
    gen = torch.Generator().manual_seed(0)
    w = torch.randn(6, 8, generator=gen)
    t, tv = torch.randint(0, 6, (800,), generator=gen), torch.randint(0, 6, (300,), generator=gen)
    x, xv = torch.randn(800, 8, generator=gen), torch.randn(300, 8, generator=gen)
    idx = lambda n: torch.full((n, 1), -1)  # noqa: E731
    c0 = probe.planted_carrier(w, t, 12, 0.0, 5.0, seed=1)
    c3 = probe.planted_carrier(w, t, 12, 3.0, 5.0, seed=1)
    assert c0.shape == (800, 1, 12) and float(c0.norm(dim=-1).mean()) == pytest.approx(5.0, rel=0.1)
    same = t[:, None] == t[None]  # the planted part depends only on the target, with norm alpha * scale
    d = (c3 - c0)[:, 0]
    assert torch.allclose(d.norm(dim=-1), torch.full((800,), 15.0), rtol=1e-4)
    assert torch.allclose((d[:, None] - d[None]).norm(dim=-1)[same], torch.zeros(int(same.sum())), atol=1e-4)
    got = {}
    for alpha in (0.0, 3.0):
        torch.manual_seed(0)
        ad = probe.ProbeAdapter(8, 12, 3, d=16, heads=2)
        probe.fit_adapter(ad, (x, probe.planted_carrier(w, t, 12, alpha, 5.0, seed=1), idx(800), t), w, None,
                          steps=400, lr=1e-2, batch=64, seed=0)
        got[alpha] = float(probe.adapter_nats(ad, xv, probe.planted_carrier(w, tv, 12, alpha, 5.0, seed=2), idx(300), tv, w, None).mean())
    base = float(probe.adapter_nats(None, xv, None, None, tv, w, None).mean())
    # pure noise only lets the reader path learn the target prior; the planted answer is found
    assert got[3.0] < 0.05 * got[0.0] and 0.7 * base < got[0.0] <= base


def test_probe_adapter_handles_zero_d_mlp_outliers_and_multi_slot_experts():
    """Regression: d_mlp=0 disables the competing reader MLP; set_input_stats absorbs 100x pre-norm
    outlier channels; expert tags start small (0.02, zero for non-expert) and learn over k>1 slots."""
    gen = torch.Generator().manual_seed(7)
    w = torch.randn(6, 8, generator=gen)
    code = torch.randn(6, 6, generator=gen) * 2.0
    n_tr, n_va, n_ev = 500, 150, 200
    def make_multi(n):
        c = torch.randint(0, 6, (n,), generator=gen)
        # 4 routed slots; slot 1 carries the signal under expert id 2, plus a 100x outlier on channel 0
        slots = 0.2 * torch.randn(n, 4, 6, generator=gen)
        slots[:, 1] = code[c]
        slots[:, :, 0] += 100.0 * torch.randn(n, 4, generator=gen)
        idx = torch.tensor([0, 2, 1, 3]).expand(n, 4).clone()
        x = torch.randn(n, 8, generator=gen)
        x[:, 0] += 100.0 * torch.randn(n, generator=gen)
        return x, slots, idx, c

    tr, va, ev = make_multi(n_tr), make_multi(n_va), make_multi(n_ev)
    torch.manual_seed(0)
    ad = probe.ProbeAdapter(8, 6, 4, d=16, heads=2, d_mlp=0)
    assert ad.mlp is None
    assert float(ad.tag.weight[:4].detach().std()) < 0.1 and torch.all(ad.tag.weight[4] == 0)
    ad.set_input_stats(tr[0], tr[1])
    assert torch.equal(ad(ev[0], ev[1], ev[2]), ev[0])  # still exact identity at step 0
    probe.fit_adapter(ad, tr, w, None, steps=250, lr=1e-2, batch=64, seed=0, val=va, val_every=25)
    base = float(probe.adapter_nats(None, ev[0], None, None, ev[3], w, None).mean())
    ok = float(probe.adapter_nats(ad, ev[0], ev[1], ev[2], ev[3], w, None).mean())
    wr = float(probe.adapter_nats(ad, ev[0], ev[1].roll(1, 0), ev[2], ev[3], w, None).mean())
    assert ok < 0.5 * base and ok < 0.5 * wr


def test_wp4_ridge_probe_refine_and_scalar_inject_recover_signal_under_outliers():
    """WP4 RidgeAligner + CE refinement recovers rotated cross-model transfer under 100x outliers
    where pure-CE low-rank probes stall; fit_scalar_inject recovers direct head-space injection."""
    gen = torch.Generator().manual_seed(9)
    V, d_r, d_d = 32, 24, 20
    w = torch.randn(V, d_r, generator=gen)
    Q, _ = torch.linalg.qr(torch.randn(d_r, d_d, generator=gen))
    def make_split(n):
        z = torch.randn(n, d_r, generator=gen)
        # Reader sees weak noisy view of z; donor sees rotated stronger view + 100x outlier channel 0
        x = 0.4 * z + 0.5 * torch.randn(n, d_r, generator=gen)
        h = (1.5 * z) @ Q + 0.2 * torch.randn(n, d_d, generator=gen)
        h[:, 0] += 100.0 * torch.randn(n, generator=gen)
        probs = (2.5 * z @ w.T).softmax(-1)
        t = torch.multinomial(probs, 1, generator=gen)[:, 0]
        return x, h, t

    (xt, ht, tt), (xv, hv, tv), (xe, he, te) = make_split(800), make_split(250), make_split(400)
    base = float(probe._linear_nats(xe, te, w, None).mean())
    al, info = probe.fit_ridge_probe(ht, xt, hv, xv, tv, w, None)
    assert info["val_r2"] > 0.2 and info["alpha"] > 0
    ok = float(probe._linear_nats(al(xe, he), te, w, None).mean())
    wr = float(probe._linear_nats(al(xe, he.roll(1, 0)), te, w, None).mean())
    assert ok < base - 0.1 and ok < wr - 0.3
    ref = probe.refine_ridge_ce(al, ht, xt, tt, hv, xv, tv, w, None, steps=100, batch=64, val_every=25, patience=3)
    ok_ref = float(probe._linear_nats(al(xe, he), te, w, None).mean())
    assert ok_ref <= ok + 0.05 and ref["val"][1] <= ref["val"][0]
    # Direct 1-scalar hidden-state injection on an exact head-space carrier
    cv = w[tv] + 0.5 * torch.randn(len(tv), d_r, generator=gen)
    ce = w[te] + 0.5 * torch.randn(len(te), d_r, generator=gen)
    g, sc = probe.fit_scalar_inject(xv, cv, tv, w, None)
    assert g > 0 and sc["val_nats"] < sc["val_base"] - 0.5
    assert float(probe._linear_nats(xe + g * ce, te, w, None).mean()) < base - 0.5
    # Regression (Opus 5.5 catch): when ridge starts at a=0 and CE refine never improves on pure noise,
    # refine_ridge_ce must restore exact a=0 (not the nudged 0.05) matching val[0] == val[1].
    h_noise_t = torch.randn(len(xt), d_d, generator=gen)
    h_noise_v = torch.randn(len(xv), d_d, generator=gen)
    al0 = probe.RidgeAligner(d_d, d_r)
    with torch.no_grad():
        al0.alpha.zero_()
    r0 = probe.refine_ridge_ce(al0, h_noise_t, xt, tt, h_noise_v, xv, tv, w, None,
                               steps=40, batch=64, val_every=20, patience=2)
    if r0["best_step"] == 0:
        assert r0["alpha"] == 0.0 and r0["val"][1] == pytest.approx(r0["val"][0])
