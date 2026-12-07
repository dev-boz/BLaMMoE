"""Tests for the live NemoQwen / Qwenotron chat (blammoe/chat, scripts/nemoqwen_chat.py). CPU only.

1. ``ExpertTelemetryCollector`` records the router's exact top-k ids / weights for the newest token
   on tiny real ``qwen3_moe`` and ``nemotron_h`` stacks, changes nothing, and removes its hooks.
2. ``BridgeTelemetryCollector``'s slot weights and gate reconstruct the translator's own output.
3. ``DualModelChatEngine`` reproduces ``live_gen.generate_latent_live`` token for token in every
   mode; its events carry well-formed donor / receiver / bridge telemetry; the donor only ever sees
   the strict UTF-8 prefix (rule 7); EOS ids and stop strings end a reply cleanly.
4. ``MockChatEngine``: compare lanes, cancellation, busy lock, conversation reset.
5. Checkpoint loader on the saved 30B schemas (skipped if absent) and on a synthetic round trip.
6. HTTP server: ``/``, ``/api/info``, ``/api/chat/stream`` (SSE) end to end on an ephemeral port.

Bidirectional NemoQwen (nq, Q -> N) <-> Qwenotron (qn, N -> Q):

7. ``BridgeTelemetryCollector`` on slot routers (``VerticalGRURouter`` via ``step_layer_stateful`` and
   ``step_layer``, ``MultiLayerMidRouter``); ``Utf8Tail`` vs ``strict_utf8_prefix``; ``choose_speaker``.
8. ``qn`` (and ``nq`` on the two-bridge engine) token for token vs ``generate_latent_live``; router
   bridges vs ``generate_fused_greedy``; ``router_step_logits_by_pos``; qn event schema, rule 7, usage, EOS.
9. ``bi``: a forced speaker reproduces that 1-way lane; spies on every donor / fused pass prove rule 7
   on the shared text (strict prefix, half-character lock, no feature from beyond its position);
   confidence entropies and policy replay; threads == sequential; stop / clear / validation.
10. ``MockChatEngine`` in ``bi`` / ``qn`` with full-size payloads.
11. Checkpoints: donor-stats fallback + arm search, router round trip and the H_mean refusal, a loaded
    router bridge in the engine vs ``generate_fused_greedy``, the real qn LDT arms and 30B routers.
12. HTTP ``direction`` / ``bi_policy``, launcher flags, page controls and a structural + executed XSS check.
"""
from __future__ import annotations

import contextlib
import itertools
import json
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch

import tiny_hf
from blammoe.chat import engine as E
from blammoe.chat.server import ChatServer, parse_chat_request
from blammoe.chat.telemetry import BridgeTelemetryCollector, ExpertTelemetryCollector, ExpertUsage, bridge_kind
from blammoe.models.hf_pair import HFStack
from blammoe.pilot import latent_translator as lt
from blammoe.pilot import live_gen

CKPT_DIR = Path("/media/boz/Data/blammoe/results/pilot_qn/multidomain_v2_nq")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tiny_engine() -> E.DualModelChatEngine:
    return E.build_tiny_engine(seed=0)


def _tokens(events: list[dict], lane: str = "main") -> list[dict]:
    return [e for e in events if e["type"] == "token" and e["lane"] == lane]


# ------------------------------------------------------------------------------------------------
# 1. expert telemetry
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["qwen3_moe", "nemotron_h"])
def test_expert_collector_exact_last_token_routing_and_clean_hooks(kind):
    stack = HFStack(tiny_hf.build(kind, seed=3))
    ids = torch.randint(0, tiny_hf.VOCAB, (1, 7), generator=torch.Generator().manual_seed(4))
    gate_in: dict[int, torch.Tensor] = {}
    spies = [m.register_forward_hook(lambda mod, inp, out, li=li: gate_in.__setitem__(li, inp[0].detach()))
             for li, m in stack.moe.items()]

    def run() -> torch.Tensor:
        h, ctx = stack.start(ids)
        for i in range(stack.n_blocks):
            h = stack.block(i, h, ctx)
        return stack.head(h)

    with torch.no_grad():
        ref = run()
        with ExpertTelemetryCollector(stack) as col:
            assert all(len(m.gate._forward_hooks) == 1 for m in stack.moe.values())
            out = run()
            layers = col.layers(ndigits=12)
            summ = col.summary(layers)
            assert col.n_forwards == 1
    for s in spies:
        s.remove()
    assert all(len(m.gate._forward_hooks) == 0 for m in stack.moe.values()), "hooks left behind"
    assert torch.equal(ref, out), "telemetry changed the forward"
    assert sorted(layers) == sorted(stack.moe)
    for li, moe in stack.moe.items():
        x = gate_in[li]
        _, w, idx = moe.gate(x.reshape(-1, x.shape[-1]))  # the router on the same inputs, by hand
        w_last, i_last = w[-1].double(), idx[-1]
        order = torch.argsort(w_last, descending=True, stable=True)
        rec = layers[li]
        assert rec["ids"] == [int(i_last[j]) for j in order]
        assert len(rec["ids"]) == stack.top_k and len(set(rec["ids"])) == stack.top_k
        assert rec["raw_weights"] == pytest.approx([float(w_last[j]) for j in order], abs=1e-9)
        assert sum(rec["weights"]) == pytest.approx(1.0, abs=1e-9)
        if kind == "nemotron_h":  # normalized top-k sigmoid scores times routed_scaling_factor
            assert sum(rec["raw_weights"]) == pytest.approx(stack.lm.config.routed_scaling_factor, abs=1e-6)
    assert summ["n_active"] == len(stack.moe) * stack.top_k
    assert 1 <= summ["n_unique"] <= summ["n_active"]
    assert 0.0 < summ["router_entropy_bits"] <= torch.log2(torch.tensor(float(stack.n_experts))).item() + 1e-9


def test_expert_usage_counts():
    u = ExpertUsage([1, 3], 4)
    u.add({"1": {"ids": [0, 2]}, "3": {"ids": [2, 3]}})
    u.add({1: {"ids": [2, 1]}})
    assert u.counts == [[1, 1, 2, 0], [0, 0, 1, 1]] and u.n_tokens == 2
    assert u.per_expert() == [1, 1, 3, 1]
    assert u.top(2) == [[1, 2, 2], [1, 0, 1]]
    u.reset()
    assert u.per_expert() == [0, 0, 0, 0] and u.n_tokens == 0


# ------------------------------------------------------------------------------------------------
# 2. bridge telemetry
# ------------------------------------------------------------------------------------------------

def _tiny_ldt(**kw) -> tuple[lt.LatentDecisionTransformer, dict, dict]:
    torch.manual_seed(5)
    layers = [2, 5, 7]
    W = {l: torch.randn(3, 12, 16, dtype=torch.float64) * 0.3 for l in layers}
    b = {l: torch.randn(3, 16, dtype=torch.float64) * 0.1 for l in layers}
    tr = lt.LatentDecisionTransformer(layers, 16, 12, 3, W, b, d_lat=16, n_heads=2, n_enc=1, n_dec=1, d_ff=32,
                                      d_recv_proj=8, conf_dim=3, dropout=0.0, **kw).eval()
    return tr, W, b


@pytest.mark.parametrize("geom_only", [False, True])
def test_bridge_collector_slot_weights_reconstruct_translator_output(geom_only):
    tr, W, b = _tiny_ldt(geom_only=geom_only)
    g = torch.Generator().manual_seed(6)
    hd, conf = torch.randn(2, 3, 12, generator=g, dtype=torch.float64), torch.randn(2, 3, generator=g, dtype=torch.float64)
    xs = {l: torch.randn(2, 16, generator=g, dtype=torch.float64) for l in tr.layers}
    with torch.no_grad():
        st0 = tr.begin_pass(hd, conf)
        ref = {l: tr.step_layer(l, xs[l], st0) for l in tr.layers}
        st = tr.begin_pass(hd, conf)
        with BridgeTelemetryCollector(tr) as bc:
            got = {l: tr.step_layer(l, xs[l], st) for l in tr.layers}
    assert "step_layer" not in tr.__dict__, "instance wrapper left behind"
    assert not tr.slot_head._forward_hooks and not tr.slot_geom._forward_hooks
    for l in tr.layers:
        assert torch.equal(ref[l][0], got[l][0]) and torch.equal(ref[l][1], got[l][1])
        a = torch.tensor(bc.slots[l], dtype=torch.float64)
        assert a.sum().item() == pytest.approx(1.0, abs=1e-6) and a.shape == (3,)
        assert bc.gates[l] == pytest.approx(float(got[l][1][-1, 0]), abs=1e-12)
        preds = torch.einsum("kd,kdo->ko", hd[-1], W[l]) + b[l]  # the WP4-aligned slot predictions
        x = xs[l][-1]
        x_rec = x + bc.gates[l] * ((a[:, None] * preds).sum(0) - x)
        # float32 translator arithmetic on float64 states (as in the engine): agree to float32 precision
        assert torch.allclose(x_rec, got[l][0][-1], atol=1e-5), "slot weights do not reproduce the injection"


# ------------------------------------------------------------------------------------------------
# 3. the real (tiny) dual-model engine
# ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", list(E.MODES))
@pytest.mark.parametrize("temperature,seed", [(0.0, 0), (0.9, 3)])
def test_dual_engine_matches_generate_latent_live(tiny_engine, mode, temperature, seed):
    eng = tiny_engine
    eng.clear()
    eos, stops = eng.eos_ids, eng.stop_strings
    eng.eos_ids, eng.stop_strings = set(), ()
    try:
        prompt, _ = eng.build_prompt("Hello, what is a mixture of experts?")
        events = list(eng.stream("Hello, what is a mixture of experts?", mode=mode, temperature=temperature,
                                 top_p=0.9, max_new_tokens=7, seed=seed))
    finally:
        eng.eos_ids, eng.stop_strings = eos, stops
        eng.clear()
    st = eng.stats
    ref = live_gen.generate_latent_live(
        eng.receiver, eng.donor, prompt, eng.tok_r, eng.tok_d, eng.spell_r, max_new_tokens=7, mode=mode,
        translator=eng.translator, donor_layers=eng.donor_layers, h_mu=st.h_mu, h_rms=st.h_rms,
        conf_mu=st.conf_mu, conf_sd=st.conf_sd, H_const=st.H_const, H_const_raw=st.H_const_raw, C_const=st.C_const,
        temperature=temperature, top_p=0.9, seed=seed, eos_ids=set())
    toks = _tokens(events)
    assert [e["token_id"] for e in toks] == ref["gen_ids"]
    assert "".join(e["text"] for e in toks) == ref["continuation"]
    done = events[-1]
    assert done["type"] == "done" and done["lanes"]["main"]["reason"] == "length"
    assert done["lanes"]["main"]["text"] == ref["continuation"]
    if mode != "solo":
        assert done["mean_gate"] == pytest.approx(
            sum(e["bridge"]["mean_gate"] for e in toks) / len(toks), abs=1e-4)


def test_dual_engine_event_schema_gates_and_rule7_prefix(tiny_engine):
    eng = tiny_engine
    eng.clear()
    msg = "Tell me a story."
    prompt, _ = eng.build_prompt(msg)
    events = list(eng.stream(msg, mode="persistent", temperature=1.0, top_p=1.0, max_new_tokens=24, seed=11))
    eng.clear()
    json.dumps(events)  # every event is JSON-serializable
    assert events[0]["type"] == "start" and events[-1]["type"] == "done"
    toks = _tokens(events)
    info = eng.info()
    r_layers, d_layers = info["receiver"]["moe_layers"], info["donor"]["moe_layers"]
    prompt_ids = eng.tok_r.encode(prompt)
    buf = b"".join(eng.spell_r[t] for t in prompt_ids)
    prev_prefix = None
    n_partial = 0
    for i, ev in enumerate(toks):
        assert ev["step"] == i and ev["mode"] == "persistent" and ev["ms"] >= 0
        rec, don, br = ev["receiver"], ev["donor"], ev["bridge"]
        assert sorted(map(int, rec["layers"])) == r_layers
        for v in rec["layers"].values():
            assert len(v["ids"]) == info["receiver"]["top_k"] and sum(v["weights"]) == pytest.approx(1, abs=1e-3)
        assert sorted(map(int, don["layers"])) == d_layers and don["used"] is True
        assert sorted(map(int, br["gates_by_layer"])) == info["bridge"]["layers"]
        assert br["mean_gate"] == pytest.approx(sum(br["gates_by_layer"].values()) / len(br["gates_by_layer"]), abs=2e-4)
        for a in br["slot_weights_by_layer"].values():
            assert len(a) == len(eng.donor_layers) and sum(a) == pytest.approx(1, abs=1e-3)
        # rule 7: the donor read exactly the strict UTF-8 prefix of everything emitted so far
        prefix = live_gen.strict_utf8_prefix(buf)
        assert don["prefix_chars"] == len(prefix)
        assert don["prefix_changed"] == (prefix != prev_prefix and eng.tok_d.encode(prefix) != (
            eng.tok_d.encode(prev_prefix) if prev_prefix is not None else None))
        if don["prefix_changed"]:  # its routing is that of a fresh donor run on this prefix alone
            with ExpertTelemetryCollector(eng.donor) as col:
                live_gen.donor_live_features(eng.donor, eng.tok_d.encode(prefix), eng.donor_layers)
            fresh = col.layers()
            assert {int(k): v["ids"] for k, v in don["layers"].items()} == {k: v["ids"] for k, v in fresh.items()}
        prev_prefix = prefix
        n_partial += ev["text"] == ""
        buf += eng.spell_r[ev["token_id"]]
    assert n_partial >= 1, "this seed should emit at least one partial UTF-8 byte (rule-7 path untested)"
    # the step-0 gates are the ones live_gen reports for the same receiver call
    ev0 = toks[0]
    d0 = eng._donor_forward(eng.tok_d.encode(live_gen.strict_utf8_prefix(b"".join(eng.spell_r[t] for t in prompt_ids))))
    cur = len(prompt_ids) - 1
    _, gates = live_gen.receiver_step_latent_logits(eng.receiver, prompt_ids, translator=eng.translator,
                                                    donor_H_by_pos={cur: d0["H"]}, donor_H_raw_by_pos={cur: d0["Hr"]},
                                                    conf_by_pos={cur: d0["C"]})
    assert {int(k): v for k, v in ev0["bridge"]["gates_by_layer"].items()} == pytest.approx(gates, abs=1e-4)


def test_dual_engine_shadow_donor_and_solo_bridge(tiny_engine):
    eng = tiny_engine
    eng.clear()
    ev = _tokens(list(eng.stream("hi", mode="solo", temperature=0.0, max_new_tokens=2)))[0]
    assert ev["bridge"] is None and ev["donor"]["used"] is False and ev["donor"]["layers"]
    eng.shadow_donor = False
    try:
        ev = _tokens(list(eng.stream("hi", mode="mean", temperature=0.0, max_new_tokens=2)))[0]
    finally:
        eng.shadow_donor = True
        eng.clear()
    assert ev["donor"] is None and ev["bridge"]["source"] == "const"


def test_eos_ids_and_engine_eos_stop(tiny_engine):
    assert E.eos_ids_for(E.ByteTokenizer()) == {1, 2}  # </s> and <|im_end|> (= eos_token_id)
    eng = tiny_engine
    eng.clear()
    eos, stops = eng.eos_ids, eng.stop_strings
    eng.eos_ids, eng.stop_strings = set(), ()
    try:
        ids = [e["token_id"] for e in _tokens(list(eng.stream("Hi", mode="merged", temperature=0.0, max_new_tokens=5)))]
        eng.clear()
        stop_id = ids[3]
        eng.eos_ids = {stop_id}
        events = list(eng.stream("Hi", mode="merged", temperature=0.0, max_new_tokens=5))
    finally:
        eng.eos_ids, eng.stop_strings = eos, stops
        eng.clear()
    k = ids.index(stop_id)
    assert [e["token_id"] for e in _tokens(events)] == ids[:k]
    assert events[-1]["lanes"]["main"]["reason"] == "eos" and events[-1]["lanes"]["main"]["n_tokens"] == k


def test_real_nemotron_eos_set():
    from test_closed_ends import real_tokenizer
    tok = real_tokenizer("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16")
    ids = E.eos_ids_for(tok)
    assert tok.convert_tokens_to_ids("</s>") in ids and tok.eos_token_id in ids
    assert tok.unk_token_id not in ids  # a missing <|endoftext|> must not add the unk id


def test_stop_string_buffer_holds_back_and_cuts():
    def run(pieces, stops=E.DEFAULT_STOP_STRINGS):
        buf, out, hit = E.StopStringBuffer(stops), [], False
        for p in pieces:
            ready, hit = buf.push({"text": p})
            out += ready
            if hit:
                break
        if not hit:
            out += buf.flush()
        return [e["text"] for e in out], hit, buf.text

    assert run(["Hi", "\n", "Us", "er", ":", " x"]) == (["Hi"], True, "Hi")
    assert run(["a\n", "b"]) == (["a\n", "b"], False, "a\nb")
    assert run(["x</", "s> tail"]) == (["x"], True, "x")
    assert run(["ok.\nUser: no"]) == (["ok."], True, "ok.")
    b = E.StopStringBuffer(E.DEFAULT_STOP_STRINGS)
    assert b.push({"text": "Hello"}) == ([{"text": "Hello"}], False)
    assert b.push({"text": "\n"}) == ([], False)  # could be the start of "\nUser:": held
    assert b.push({"text": ""}) == ([], False)  # a partial byte after a held token stays in order
    assert [e["text"] for e in b.push({"text": "Yes"})[0]] == ["\n", "", "Yes"]


def test_format_prompt_and_history_trimming():
    p = E.format_prompt([("hi", " hello ")], "how?", "Sys.")
    assert p == "Sys.\n\nUser: hi\nAssistant: hello\nUser: how?\nAssistant:"
    eng = E.MockChatEngine(max_prompt_tokens=30, system_prompt="S.")
    eng.history = [("a" * 40, "b" * 40), ("c", "d")]
    prompt, dropped = eng.build_prompt("q")
    assert dropped == 1 and "a" * 40 not in prompt and "User: c" in prompt


# ------------------------------------------------------------------------------------------------
# 4. mock engine
# ------------------------------------------------------------------------------------------------

def test_mock_engine_compare_stop_strings_and_usage():
    eng = E.MockChatEngine()
    events = list(eng.stream("Should I drive or walk to the carwash?", mode="compare", compare_b="persistent"))
    a, b = _tokens(events, "a"), _tokens(events, "b")
    assert a and b and events[0]["lanes"] == {"a": "solo", "b": "persistent"}
    assert all(e["bridge"] is None for e in a) and all(e["bridge"]["source"] == "live_history" for e in b)
    ev = b[0]
    assert len(ev["donor"]["layers"]) == 48 and all(len(v["ids"]) == 8 for v in ev["donor"]["layers"].values())
    assert len(ev["receiver"]["layers"]) == 23 and all(len(v["ids"]) == 6 for v in ev["receiver"]["layers"].values())
    assert len(ev["bridge"]["slot_weights_by_layer"]["1"]) == 9
    done = events[-1]
    assert done["lanes"]["a"]["reason"] == done["lanes"]["b"]["reason"] == "eos"
    assert eng.history == [("Should I drive or walk to the carwash?", done["lanes"]["b"]["text"].strip())]
    assert eng.usage_r.n_tokens == len(a) + len(b)
    assert sum(eng.usage()["receiver"]["counts"][0]) == 6 * (len(a) + len(b))
    stopper = E.MockChatEngine(replies=("Sure thing.\nUser: leaked text",))
    ev2 = list(stopper.stream("hi", mode="merged"))
    assert ev2[-1]["lanes"]["main"] == {"mode": "merged", "text": " Sure thing.", "reason": "stop_string",
                                        "n_tokens": ev2[-1]["lanes"]["main"]["n_tokens"]}
    assert "".join(e["text"] for e in _tokens(ev2)) == " Sure thing."
    assert stopper.history == [("hi", "Sure thing.")]
    assert eng.clear() and eng.history == [] and eng.usage_r.n_tokens == 0


def test_mock_engine_cancel_busy_and_validation():
    eng = E.MockChatEngine(replies=(" ".join(["word"] * 300),))
    gen = eng.stream("go", mode="merged", max_new_tokens=500)
    got = [next(gen) for _ in range(4)]  # start + 3 tokens
    assert eng.busy
    with pytest.raises(E.EngineBusy):
        next(eng.stream("again"))
    eng.stop()
    rest = list(gen)
    assert rest[-1]["type"] == "done" and rest[-1]["lanes"]["main"]["reason"] == "stopped"
    assert len(_tokens(got + rest)) <= 4 and not eng.busy
    with pytest.raises(ValueError):
        next(eng.stream("x", mode="nope"))
    with pytest.raises(ValueError):
        next(eng.stream("   "))
    assert not eng.busy


# ------------------------------------------------------------------------------------------------
# 5. checkpoints
# ------------------------------------------------------------------------------------------------

def _save_synthetic_ckpts(d: Path, tr: lt.LatentDecisionTransformer) -> None:
    sd = {k: v.clone() for k, v in tr.state_dict().items() if not k.startswith(("W_", "b_"))}
    K, D_d = tr.n_slots, tr.d_donor
    base = {"reader": "n", "donor": "q", "reader_layers": tr.layers, "donor_layers": [0, 2, 4][:K], "d_reader": tr.d_reader,
            "d_donor": D_d, "n_slots": K, "d_lat": tr.d_lat, "d_recv_proj": 8, "conf_dim": 3,
            "h_mu": torch.zeros(1, K, D_d), "h_rms": torch.ones(1, K, 1), "conf_mu": torch.zeros(1, 3),
            "conf_sd": torch.ones(1, 3), "H_const_n1": torch.zeros(1, K, D_d, dtype=torch.bfloat16),
            "H_const_r1": torch.zeros(1, K, D_d, dtype=torch.bfloat16), "C_const_1": torch.zeros(1, 3),
            "ckpts_by_seed": {"0": {"latent_dt_4L": sd}}, "train_args": {}}
    torch.save(base, d / E.ALL_SEEDS_CKPT)
    torch.save({"tiers": ["XS"], "param_counts": {}, "ckpts_by_seed": {"0": {"XS": sd}}, "train_args": {}},
               d / E.ARM_FILES["XS"])


def test_checkpoint_loader_synthetic_round_trip(tmp_path):
    tr, W, b = _tiny_ldt()
    _save_synthetic_ckpts(tmp_path, tr)
    for arm in ("latent_dt_4L", "XS"):
        bundle = E.load_translator_bundle(tmp_path, arm, 0)
        assert bundle.spec["d_lat"] == 16 and bundle.spec["n_enc"] == bundle.spec["n_dec"] == 1
        assert bundle.spec["d_ff"] == 32 and bundle.spec["d_recv_proj"] == 8 and not bundle.spec["geom_only"]
        bundle.spec["n_heads"] = 2  # the one value shapes cannot show
        tr2, missing = E.build_translator(bundle, W, b)
        assert sorted(missing) == sorted([f"W_{l}" for l in tr.layers] + [f"b_{l}" for l in tr.layers])
        g = torch.Generator().manual_seed(9)
        hd, c = torch.randn(1, 3, 12, generator=g, dtype=torch.float64), torch.randn(1, 3, generator=g, dtype=torch.float64)
        x = torch.randn(1, 16, generator=g, dtype=torch.float64)
        with torch.no_grad():
            s1, s2 = tr.begin_pass(hd, c), tr2.begin_pass(hd, c)
            for l in tr.layers:
                assert torch.equal(tr.step_layer(l, x, s1)[0], tr2.step_layer(l, x, s2)[0])
    bundle = E.load_translator_bundle(tmp_path, "latent_dt_4L", "0")
    bundle.state_dict["bogus.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="unexpected"):
        E.build_translator(bundle)
    bundle = E.load_translator_bundle(tmp_path, "latent_dt_4L", "0")
    del bundle.state_dict["gate_bias"]
    with pytest.raises(RuntimeError, match="missing"):
        E.build_translator(bundle)
    with pytest.raises(ValueError, match="seed"):
        E.load_translator_bundle(tmp_path, "latent_dt_4L", "7")
    with pytest.raises(ValueError, match="unknown arm"):
        E.load_translator_bundle(tmp_path, "NO_SUCH_ARM", "0")
    sd = {k: v for k, v in tr.state_dict().items() if not k.startswith(("W_", "b_"))}
    torch.save({"ckpts_by_seed": {"0": {"CUSTOM_reset": sd}}}, tmp_path / "latent_dt_scale_new_ckpt.pt")
    bundle = E.load_translator_bundle(tmp_path, "CUSTOM_reset", "0", ckpt_file="latent_dt_scale_new_ckpt.pt")
    assert bundle.spec["reset_vertical"] and bundle.label == "CUSTOM_reset"


@pytest.mark.skipif(not (CKPT_DIR / E.ALL_SEEDS_CKPT).exists(), reason="30B checkpoints not on this machine")
@pytest.mark.parametrize("arm", ["XXS", "XXS_reset", "M_geom", "L_geom", "XS", "S", "M", "latent_dt_4L", "latent_dt_4L_reset"])
def test_checkpoint_loader_real_30b_schemas(arm, monkeypatch):
    if not (CKPT_DIR / E.ARM_FILES[arm]).exists():
        pytest.skip(f"{E.ARM_FILES[arm]} not present")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))  # the training script imports its siblings flat
    from scripts.pilot_latent_dt_scale import TIER_SPECS

    bundle = E.load_translator_bundle(CKPT_DIR, arm, "0")
    assert bundle.reader_layers == [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]
    assert bundle.donor_layers == [1, 7, 11, 17, 23, 29, 35, 41, 47]
    assert (bundle.d_reader, bundle.d_donor, bundle.n_slots, bundle.conf_dim) == (2688, 2048, 9, 3)
    assert bundle.stats.h_mu.shape == (1, 9, 2048) and bundle.stats.H_const_raw.shape == (1, 9, 2048)
    tr, missing = E.build_translator(bundle)  # meta-device ridges: schema check only
    assert sorted(missing) == sorted([f"W_{l}" for l in bundle.reader_layers] + [f"b_{l}" for l in bundle.reader_layers])
    n = sum(p.numel() for p in tr.parameters())
    if arm in TIER_SPECS:
        ts = TIER_SPECS[arm]
        assert {k: bundle.spec[k] for k in ("d_lat", "n_heads", "n_enc", "n_dec", "d_ff", "d_recv_proj", "geom_only")} == \
               {k: ts[k] for k in ("d_lat", "n_heads", "n_enc", "n_dec", "d_ff", "d_recv_proj", "geom_only")}
        saved = torch.load(CKPT_DIR / E.ARM_FILES[arm], map_location="cpu", weights_only=False)["param_counts"][arm]
        assert n == saved
    else:
        assert n == 430_280 and bundle.spec["reset_vertical"] == arm.endswith("_reset")
    if arm == "XXS":
        assert bundle.label == "XXS_geom" and bundle.spec["geom_only"] and n == 28_776
    assert all(p.device.type == "cpu" for p in tr.parameters())  # every trained weight was really loaded


# ------------------------------------------------------------------------------------------------
# 6. HTTP + SSE
# ------------------------------------------------------------------------------------------------

def _get(url: str) -> tuple[int, str, bytes]:
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.status, r.headers.get("Content-Type", ""), r.read()


def _post(url: str, body: dict) -> tuple[int, str, bytes]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.headers.get("Content-Type", ""), e.read()


def _sse(raw: bytes) -> list[dict]:
    frames = [f for f in raw.decode("utf-8").split("\n\n") if f.strip()]
    assert all(f.startswith("data: ") for f in frames)
    return [json.loads(f[len("data: "):]) for f in frames]


def test_parse_chat_request():
    r = parse_chat_request({"message": "hi", "temperature": 9, "top_p": "x", "max_new_tokens": 5000}, 256)
    assert r == {"message": "hi", "mode": "merged", "temperature": 2.0, "top_p": 0.9, "max_new_tokens": 256,
                 "seed": 0, "compare_b": "merged"}
    for bad in ({}, {"message": " "}, {"message": "a", "mode": "x"}, {"message": "a", "compare_b": "solo"}):
        with pytest.raises(ValueError):
            parse_chat_request(bad)


def test_server_endpoints_and_sse_stream_mock():
    eng = E.MockChatEngine()
    srv = ChatServer(eng, port=0).start()
    try:
        code, ctype, body = _get(srv.url + "/")
        assert code == 200 and ctype.startswith("text/html") and b"<canvas" in body and b"/api/chat/stream" in body
        code, _, body = _get(srv.url + "/api/info")
        info = json.loads(body)
        assert code == 200 and info["donor"]["n_experts"] == 128 and len(info["receiver"]["moe_layers"]) == 23
        assert info["bridge"]["donor_layers"] == E.MOCK_DONOR_LAYERS and info["busy"] is False
        code, ctype, body = _post(srv.url + "/api/chat/stream", {"message": "What is MoE?", "mode": "compare"})
        assert code == 200 and ctype.startswith("text/event-stream")
        evs = _sse(body)
        assert evs[0]["type"] == "start" and evs[-1]["type"] == "done"
        toks = [e for e in evs if e["type"] == "token"]
        assert {e["lane"] for e in toks} == {"a", "b"} and all(e["receiver"]["layers"] for e in toks)
        code, _, body = _get(srv.url + "/api/usage")
        assert json.loads(body)["receiver"]["n_tokens"] == len(toks)
        assert json.loads(_get(srv.url + "/api/history")[2])["turns"][0]["user"] == "What is MoE?"
        assert _post(srv.url + "/api/chat/stream", {"message": "x", "mode": "bogus"})[0] == 400
        assert _get(srv.url + "/api/health")[0] == 200
        with pytest.raises(urllib.error.HTTPError) as ei:
            _get(srv.url + "/nope")
        ei.value.close()
        held = eng.stream("hold the lock")
        next(held)
        try:
            assert _post(srv.url + "/api/chat/stream", {"message": "x"})[0] == 409
        finally:
            held.close()
        assert _post(srv.url + "/api/stop", {})[0] == 200
        assert json.loads(_post(srv.url + "/api/clear", {})[2]) == {"ok": True}
        assert eng.history == [] and eng.usage_r.n_tokens == 0
    finally:
        srv.shutdown()


def test_server_client_disconnect_stops_generation():
    eng = E.MockChatEngine(delay_s=0.01, replies=(" ".join(["tok"] * 600),))
    srv = ChatServer(eng, port=0).start()
    try:
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30)
        conn.request("POST", "/api/chat/stream", body=json.dumps({"message": "go", "max_new_tokens": 600}),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200 and resp.read(64).startswith(b"data: ")
        t0 = time.time()
        resp.close()
        conn.close()
        while eng.busy and time.time() - t0 < 5.0:  # a full reply would take > 6 s
            time.sleep(0.02)
        assert not eng.busy, "generation kept running after the client left"
    finally:
        srv.shutdown()


def test_server_sse_stream_tiny_real_engine(tiny_engine):
    tiny_engine.clear()
    srv = ChatServer(tiny_engine, port=0).start()
    try:
        code, ctype, body = _post(srv.url + "/api/chat/stream",
                                  {"message": "Hello!", "mode": "merged", "temperature": 0, "max_new_tokens": 4})
        assert code == 200 and ctype.startswith("text/event-stream")
        evs = _sse(body)
        toks = [e for e in evs if e["type"] == "token"]
        assert evs[-1]["type"] == "done" and 1 <= len(toks) <= 4
        for e in toks:
            assert len(e["donor"]["layers"]) == 6 and len(e["receiver"]["layers"]) == 4
            assert set(e["bridge"]["gates_by_layer"]) == {"1", "3", "5", "7"}
            assert all(0.0 < g < 1.0 for g in e["bridge"]["gates_by_layer"].values())
    finally:
        srv.shutdown()
        tiny_engine.clear()


# ------------------------------------------------------------------------------------------------
# the launcher
# ------------------------------------------------------------------------------------------------

def test_launcher_args_gpu_guard_and_engines():
    from scripts import nemoqwen_chat as nc

    a = nc.parse_args([])
    assert (a.gpu_q, a.gpu_n, a.arm, a.mock, a.tiny, a.allow_same_gpu) == (0, 1, "XXS", False, False, False)
    nc.check_gpus({0: "NVIDIA CMP 170HX", 1: "NVIDIA CMP 170HX"}, 0, 1)
    with pytest.raises(SystemExit, match="distinct"):
        nc.check_gpus({0: "NVIDIA CMP 170HX", 1: "NVIDIA CMP 170HX"}, 0, 0)
    nc.check_gpus({0: "NVIDIA CMP 170HX"}, 0, 0, allow_same_gpu=True)
    with pytest.raises(SystemExit, match="3060"):
        nc.check_gpus({0: "NVIDIA CMP 170HX", 2: "NVIDIA GeForce RTX 3060 Ti"}, 0, 2)
    with pytest.raises(SystemExit, match="no such"):
        nc.check_gpus({0: "NVIDIA CMP 170HX"}, 0, 1)
    assert isinstance(nc.build_engine(nc.parse_args(["--mock"])), E.MockChatEngine)
    if not torch.cuda.is_available():  # CPU box: live mode refuses instead of falling back
        with pytest.raises(SystemExit, match="--mock"):
            nc.build_engine(nc.parse_args([]))
    with pytest.raises(SystemExit):
        nc.parse_args(["--mock", "--tiny"])


def test_html_inspector_escapes_model_text_and_clear_blocks_concurrent_stream():
    html = (ROOT / "blammoe" / "chat" / "static" / "index.html").read_text(encoding="utf-8")
    assert "escapeHtml(JSON.stringify(ev.text))" in html
    assert "${ev ? JSON.stringify(ev.text)" not in html
    eng = E.MockChatEngine()
    eng._clearing.set()
    try:
        with pytest.raises(E.EngineBusy):
            next(eng.stream("hi"))
    finally:
        eng._clearing.clear()
    # B2 regression: if clear() fires right as stream() calls _cancel.clear(), the post-lock
    # _clearing check still catches it and raises EngineBusy without wiping clear()'s _cancel.
    orig_clear = eng._cancel.clear

    def inject_clear_after_cancel_clear():
        orig_clear()
        eng._clearing.set()
        eng._cancel.set()

    eng._cancel.clear = inject_clear_after_cancel_clear
    try:
        with pytest.raises(E.EngineBusy):
            next(eng.stream("hi"))
        assert eng._cancel.is_set() and not eng.busy
    finally:
        eng._cancel.clear = orig_clear
        eng._clearing.clear()
        eng._cancel.clear()
    assert eng.clear()


# ================================================================================================
# Bidirectional NemoQwen <-> Qwenotron: directions nq / qn / bi, router bridges, both checkpoints
# ================================================================================================

QN_DIR = Path("/media/boz/Data/blammoe/results/pilot_qn/multidomain_v2_qn")


@pytest.fixture(scope="module")
def tiny_bi() -> E.DualModelChatEngine:
    return E.build_tiny_engine(seed=0, direction="bi")


@pytest.fixture(scope="module")
def tiny_bi_rt() -> E.DualModelChatEngine:
    return E.build_tiny_engine(seed=0, direction="bi", nq_kind="router", qn_kind="router")


@contextlib.contextmanager
def _raw_stream(eng: E.DualModelChatEngine):
    """No EOS ids and no stop strings (fixed-length replies), fresh conversation before and after."""
    eos = {k: set(m.eos_ids) for k, m in eng.models.items()}
    stops = eng.stop_strings
    for m in eng.models.values():
        m.eos_ids = set()
    eng.stop_strings = ()
    eng.clear()
    try:
        yield
    finally:
        for k, m in eng.models.items():
            m.eos_ids = eos[k]
        eng.stop_strings = stops
        eng.clear()


def _pending(buf: bytes) -> bool:
    """Independent of ``Utf8Tail``: the buffer ends inside a character iff some continuation bytes
    make ``strict_utf8_prefix`` longer (a lone continuation byte after a complete text is skipped)."""
    p = live_gen.strict_utf8_prefix(buf)
    return any(live_gen.strict_utf8_prefix(buf + c * 3) != p for c in (b"\x80", b"\x90", b"\xa0"))


# -- 7. router bridge telemetry, UTF-8 tail, speaker policy ---------------------------------------

def _tiny_routers():
    from blammoe.pilot import latent_controller as lc
    from blammoe.pilot import midrouter

    torch.manual_seed(7)
    layers = [2, 5, 7]
    vg = lc.VerticalGRURouter(layers, 16, n_slots=3, d_proj=8, dropout=0.0, null_bias_init=1.0, extra_gate_dim=3,
                              d_ctrl=8, d_layer_emb=4).eval()
    with torch.no_grad():
        for lin in (vg.delta_slots, vg.delta_gate):
            lin.weight.normal_(0, 0.5)
            lin.bias.normal_(0, 0.2)
    ml = midrouter.MultiLayerMidRouter(layers, 16, 3, d_proj=8, dropout=0.0, null_bias_init=1.0,
                                       extra_gate_dim=3).eval()
    return vg, ml


@pytest.mark.parametrize("which,call", [("vgru", "stateful"), ("vgru", "step_layer"), ("mlmr", "step_layer")])
def test_bridge_collector_router_gate_and_slots_reconstruct_output(which, call):
    vg, ml = _tiny_routers()
    rtr = vg if which == "vgru" else ml
    assert bridge_kind(rtr) == "router" and bridge_kind(None) == "none" and bridge_kind(_tiny_ldt()[0]) == "latent"
    with pytest.raises(TypeError):
        bridge_kind(torch.nn.Linear(2, 2))
    g = torch.Generator().manual_seed(8)
    x = {l: torch.randn(2, 16, generator=g, dtype=torch.float64) for l in rtr.layers}
    preds = {l: torch.randn(2, 3, 16, generator=g, dtype=torch.float64) for l in rtr.layers}
    eg = torch.randn(2, 3, generator=g)

    def run() -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        out, vs = {}, (rtr.init_vertical_state(2, torch.device("cpu")) if call == "stateful" else None)
        for l in rtr.layers:
            if call == "stateful":
                xo, w, vs = rtr.step_layer_stateful(l, x[l], preds[l], extra_gate=eg, vstate=vs)
            else:
                xo, w = rtr.step_layer(l, x[l], preds[l], extra_gate=eg)
            out[l] = (xo, w)
        return out

    with torch.no_grad():
        ref = run()
        with BridgeTelemetryCollector(rtr) as bc:
            got = run()
    assert not {"step_layer", "step_layer_stateful"} & set(rtr.__dict__), "instance wrapper left behind"
    assert sorted(bc.gates) == sorted(bc.slots) == rtr.layers
    for l in rtr.layers:
        assert torch.equal(ref[l][0], got[l][0]) and torch.equal(ref[l][1], got[l][1]), "telemetry changed the router"
        w = got[l][1][-1].double()
        assert bc.gates[l] == pytest.approx(1.0 - float(w[0]), abs=1e-12)
        a = torch.tensor(bc.slots[l], dtype=torch.float64)
        assert a.shape == (3,) and a.sum().item() == pytest.approx(1.0, abs=1e-9)
        x_rec = x[l][-1] + bc.gates[l] * ((a[:, None] * preds[l][-1]).sum(0) - x[l][-1])
        assert torch.allclose(x_rec, got[l][0][-1], atol=1e-5), "gate and slot weights do not reproduce x_out"


def test_utf8_tail_matches_strict_prefix_holdback_and_word_starts():
    rng = random.Random(0)
    pool = [b"a", b" ", b",", "é".encode(), "€".encode(), "\U0001F600".encode(), b"\x80", b"\xff", b"\xe2",
            b"\xf0\x9f", b"\xed\x9f", b"\xc0"]
    n_pending = 0
    for _ in range(400):
        tail, buf = E.Utf8Tail(), b""
        for _ in range(rng.randint(1, 10)):
            piece = rng.choice(pool)
            piece = piece[:rng.randint(1, len(piece))] if rng.random() < 0.4 else piece
            tail.feed(piece)
            buf += piece
            assert tail.pending == _pending(buf), buf
            n_pending += tail.pending
    assert n_pending > 50
    assert E.starts_word(b" x") and E.starts_word(b",") and E.starts_word(b"\n")
    assert not E.starts_word(b"x") and not E.starts_word(b"") and not E.starts_word("é".encode())


def test_choose_speaker_policies():
    cs, both = E.choose_speaker, {"q", "n"}
    H = {"q": 1.0, "n": 2.0}
    assert cs("confidence", None, 0, H, both, True) == ("q", "start")
    assert cs("alternate", None, 0, {"q": 1.0, "n": 1.0}, both, True) == ("n", "start")  # a tie starts with n
    assert cs("confidence", "n", 3, H, {"n"}, True) == ("n", "locked")  # mid-character: only the writer
    assert cs("alternate", "q", 1, {"q": 3.0, "n": 0.1}, {"q"}, True) == ("q", "locked")
    assert cs("confidence", "n", 2, H, both, True) == ("q", "boundary")
    assert cs("confidence", "q", 2, {"q": 1.0, "n": 1.0}, both, True) == ("q", "boundary")  # ties keep the speaker
    assert cs("confidence", "n", 2, {"q": 1.6, "n": 2.0}, both, False) == ("n", "hold")  # within the margin
    assert cs("confidence", "n", 2, {"q": 1.4, "n": 2.0}, both, False) == ("q", "decisive")
    assert cs("alternate", "n", 1, H, both, True) == ("q", "boundary")
    assert cs("alternate", "q", 1, H, both, False) == ("q", "hold")
    assert cs("alternate", "q", E.BI_ALTERNATE_MAX_RUN, H, both, False) == ("n", "max_run")
    with pytest.raises(ValueError):
        cs("loudest", None, 0, H, both, True)


# -- 8. the qn direction and router bridges: token parity with live_gen ---------------------------

@pytest.mark.parametrize("direction", ["nq", "qn"])
@pytest.mark.parametrize("mode", list(E.MODES))
@pytest.mark.parametrize("temperature,seed", [(0.0, 0), (0.9, 3)])
def test_both_directions_match_generate_latent_live(tiny_bi, direction, mode, temperature, seed):
    eng = tiny_bi
    msg = "Hello, what is a mixture of experts?"
    with _raw_stream(eng):
        prompt, _ = eng.build_prompt(msg)
        events = list(eng.stream(msg, mode=mode, temperature=temperature, top_p=0.9, max_new_tokens=7, seed=seed,
                                 direction=direction))
    B, R, D = eng.bridges[direction], eng.models[direction[0]], eng.models[direction[1]]
    st = B.stats
    ref = live_gen.generate_latent_live(
        R.stack, D.stack, prompt, R.tok, D.tok, R.spell, max_new_tokens=7, mode=mode, translator=B.module,
        donor_layers=B.donor_layers, h_mu=st.h_mu, h_rms=st.h_rms, conf_mu=st.conf_mu, conf_sd=st.conf_sd,
        H_const=st.H_const, H_const_raw=st.H_const_raw, C_const=st.C_const, temperature=temperature, top_p=0.9,
        seed=seed, eos_ids=set())
    toks = _tokens(events)
    assert [e["token_id"] for e in toks] == ref["gen_ids"]
    assert "".join(e["text"] for e in toks) == ref["continuation"]
    other = E.other_direction(direction)
    assert all(e["direction"] == direction and e["speaker"] == direction[0] and e["bridge_" + other] is None
               for e in toks)
    done = events[-1]
    assert events[0]["direction"] == done["direction"] == direction and done["speakers"] == {"main": {direction[0]: 7}}
    assert done["mean_gate_by_direction"][other] is None
    if mode != "solo":
        assert done["mean_gate_by_direction"][direction] == done["mean_gate"] == pytest.approx(ref["mean_gate"], abs=1e-3)


@pytest.mark.parametrize("direction", ["nq", "qn"])
@pytest.mark.parametrize("mode", ["solo", "mean", "merged"])
def test_router_bridges_match_generate_fused_greedy(tiny_bi_rt, direction, mode):
    eng = tiny_bi_rt
    msg = "Route these tokens, please."
    with _raw_stream(eng):
        prompt, _ = eng.build_prompt(msg)
        events = list(eng.stream(msg, mode=mode, temperature=0.0, max_new_tokens=8, direction=direction))
    B, R, D = eng.bridges[direction], eng.models[direction[0]], eng.models[direction[1]]
    assert B.kind == "router" and B.use_conf and eng.info()["bridges"][direction]["translator"] == "VerticalGRURouter"
    st = B.stats
    ref = live_gen.generate_fused_greedy(
        R.stack, D.stack, prompt, R.tok, D.tok, R.spell, max_new_tokens=8, mode=mode, router=B.module,
        donor_layers=B.donor_layers, W_eff=B.W_eff, b_eff=B.b_eff, H_mean=st.H_const, conf_mu=st.conf_mu,
        conf_sd=st.conf_sd, conf_mean=st.C_const)
    toks = _tokens(events)
    assert [e["token_id"] for e in toks] == ref["gen_ids"]
    if mode == "solo":
        assert all(e["bridge"] is None for e in toks)
        return
    for e in toks:
        br = e["bridge"]
        assert br["kind"] == "router" and br["direction"] == direction and br is e["bridge_" + direction]
        assert sorted(map(int, br["gates_by_layer"])) == B.layers
        assert all(len(a) == len(B.donor_layers) and sum(a) == pytest.approx(1, abs=1e-3)
                   for a in br["slot_weights_by_layer"].values())
    # live_gen's per-step open-gate sums (1 - w_null at the last row), from the same router calls
    assert sum(sum(e["bridge"]["gates_by_layer"].values()) for e in toks) / len(toks) == \
        pytest.approx(ref["mean_open_sum"], abs=2e-3)


def test_router_step_logits_by_pos_single_and_multi_position(tiny_bi_rt):
    eng = tiny_bi_rt
    B, R, D = eng.bridges["nq"], eng.models["n"], eng.models["q"]
    ids = R.tok.encode("Hi there, router!")
    g = torch.Generator().manual_seed(0)
    last = len(ids) - 1
    H = {p: torch.randn(1, len(B.donor_layers), D.stack.d_model, generator=g, dtype=torch.float64) for p in (3, 9, last)}
    C = {p: torch.randn(1, 3, generator=g) for p in H}
    single = E.router_step_logits_by_pos(R.stack, ids, B.module, {last: H[last]}, {last: C[last]}, B.W_eff, B.b_eff)
    ref, _ = live_gen.receiver_step_logits(R.stack, ids, router=B.module, donor_H=H[last], W_eff=B.W_eff,
                                           b_eff=B.b_eff, extra_gate=C[last])
    assert torch.equal(single, ref)
    multi = E.router_step_logits_by_pos(R.stack, ids, B.module, H, C, B.W_eff, B.b_eff)
    with torch.no_grad():  # by hand: every position its own router row and its own vertical GRU state
        x = torch.tensor([ids])
        h, ctx = R.stack.start(x, torch.ones_like(x, dtype=torch.bool))
        vs = {p: B.module.init_vertical_state(1, h.device) for p in H}
        for li in range(R.stack.n_blocks):
            h = R.stack.block(li, h, ctx)
            if B.module.is_layer_active(li):
                h = h.clone()
                for p in sorted(H):
                    preds = torch.einsum("mkd,kdo->mko", H[p], B.W_eff[li].to(h.dtype)) + B.b_eff[li].to(h.dtype)[None]
                    xo, _, vs[p] = B.module.step_layer_stateful(li, h[0, p:p + 1], preds, extra_gate=C[p].float(),
                                                                vstate=vs[p])
                    h[0, p] = xo[0]
        hand = R.stack.head(h[0, -1]).float()
    assert torch.allclose(multi, hand, atol=1e-5)
    assert not torch.allclose(multi, single, atol=1e-4), "the earlier injected positions should matter"


def test_router_persistent_mode_runs_and_reads_history(tiny_bi_rt):
    eng = tiny_bi_rt
    with _raw_stream(eng):
        ev_m = _tokens(list(eng.stream("Persist.", mode="merged", temperature=0.0, max_new_tokens=6, direction="qn")))
        eng.clear()
        ev_p = _tokens(list(eng.stream("Persist.", mode="persistent", temperature=0.0, max_new_tokens=6,
                                       direction="qn")))
    assert len(ev_p) == 6 and all(e["bridge"]["source"] == "live_history" and e["bridge"]["kind"] == "router"
                                  for e in ev_p)
    assert ev_p[0]["token_id"] == ev_m[0]["token_id"]  # one generated position: persistent == merged
    assert ev_p[0]["bridge"]["gates_by_layer"] == ev_m[0]["bridge"]["gates_by_layer"]


def test_qn_event_schema_rule7_usage_and_speaker_eos(tiny_bi):
    eng = tiny_bi
    Q, N, B = eng.models["q"], eng.models["n"], eng.bridges["qn"]
    info = eng.info()
    assert info["directions"] == ["nq", "qn", "bi"] and info["default_direction"] == "bi"
    assert info["bi_policies"] == list(E.BI_POLICIES)
    assert info["qwen"]["moe_layers"] == list(range(6)) and info["qwen"]["top_k"] == 4
    assert info["nemotron"]["moe_layers"] == [1, 3, 5, 7] and info["nemotron"]["top_k"] == 3
    bq = info["bridges"]["qn"]
    assert bq["layers"] == list(range(6)) and bq["donor_layers"] == [1, 3, 7] and bq["n_slots"] == 3
    assert bq["kind"] == "latent" and bq["direction"] == "qn" and info["bridges"]["nq"]["direction"] == "nq"
    assert info["receiver"]["moe_layers"] == [1, 3, 5, 7]  # legacy fields: the primary (nq) direction
    msg = "Tell me a story."
    with _raw_stream(eng):
        prompt, _ = eng.build_prompt(msg)
        events = list(eng.stream(msg, mode="persistent", temperature=1.0, top_p=1.0, max_new_tokens=24, seed=11,
                                 direction="qn"))
        toks = _tokens(events)
        assert eng.usage_by["q"].n_tokens == len(toks)  # receiver: every token
        assert eng.usage_by["n"].n_tokens == sum(e["donor"]["prefix_changed"] for e in toks)  # donor: fresh only
        assert eng.usage()["qwen"]["n_tokens"] == len(toks)
    json.dumps(events)
    buf = b"".join(Q.spell[t] for t in Q.tok.encode(prompt))
    prev_prefix, n_partial = None, 0
    for i, ev in enumerate(toks):
        rec, don, br = ev["receiver"], ev["donor"], ev["bridge"]
        assert ev["direction"] == "qn" and ev["speaker"] == "q" and ev["bridge_nq"] is None
        assert rec == ev["qwen"] and don == ev["nemotron"] and br == ev["bridge_qn"]
        assert rec["role"] == "receiver" and rec["key"] == "q" and rec["speaker"] and rec["used"]
        assert sorted(map(int, rec["layers"])) == list(range(6)) and all(len(v["ids"]) == 4 for v in rec["layers"].values())
        assert don["role"] == "donor" and don["key"] == "n" and don["used"] and don["donor_layers"] == [1, 3, 7]
        assert sorted(map(int, don["layers"])) == [1, 3, 5, 7] and all(len(v["ids"]) == 3 for v in don["layers"].values())
        assert br["direction"] == "qn" and br["kind"] == "latent" and set(br["gates_by_layer"]) == {str(l) for l in range(6)}
        assert all(len(a) == 3 and sum(a) == pytest.approx(1, abs=1e-3) for a in br["slot_weights_by_layer"].values())
        prefix = live_gen.strict_utf8_prefix(buf)  # rule 7: Nemotron reads only Qwen's complete characters
        assert don["prefix_chars"] == len(prefix)
        assert don["prefix_changed"] == (prefix != prev_prefix)
        if don["prefix_changed"]:
            with ExpertTelemetryCollector(N.stack) as col:
                live_gen.donor_live_features(N.stack, N.tok.encode(prefix), B.donor_layers)
            assert {int(k): v["ids"] for k, v in don["layers"].items()} == {k: v["ids"] for k, v in col.layers().items()}
        prev_prefix = prefix
        n_partial += ev["text"] == ""
        buf += Q.spell[ev["token_id"]]
    assert n_partial >= 1, "this seed should emit at least one partial UTF-8 byte (rule-7 path untested)"
    # EOS: the speaker's (Qwen's) stop ids end a qn reply; Nemotron's do not
    with _raw_stream(eng):
        ids = [e["token_id"] for e in _tokens(list(eng.stream("Hi", mode="merged", temperature=0.0,
                                                               max_new_tokens=5, direction="qn")))]
        eng.clear()
        N.eos_ids = {ids[0]}
        assert len(_tokens(list(eng.stream("Hi", mode="merged", temperature=0.0, max_new_tokens=5, direction="qn")))) == 5
        eng.clear()
        Q.eos_ids = {ids[3]}
        ev2 = list(eng.stream("Hi", mode="merged", temperature=0.0, max_new_tokens=5, direction="qn"))
    k = ids.index(ids[3])
    assert [e["token_id"] for e in _tokens(ev2)] == ids[:k] and ev2[-1]["lanes"]["main"]["reason"] == "eos"


# -- 9. bi: both fused models on one shared text --------------------------------------------------

@pytest.mark.parametrize("mode", list(E.MODES))
@pytest.mark.parametrize("forced", ["n", "q"])
def test_bi_with_a_forced_speaker_is_that_one_way_lane(tiny_bi, monkeypatch, mode, forced):
    eng = tiny_bi
    one_way = forced + E.other_model(forced)
    msg = "Explain experts in one line."
    with _raw_stream(eng):
        one = list(eng.stream(msg, mode=mode, temperature=0.9, top_p=0.9, max_new_tokens=8, seed=3, direction=one_way))
        eng.clear()
        monkeypatch.setattr(E, "choose_speaker", lambda *a, **k: (forced, "forced"))
        bi = list(eng.stream(msg, mode=mode, temperature=0.9, top_p=0.9, max_new_tokens=8, seed=3, direction="bi"))
    t1, tb = _tokens(one), _tokens(bi)
    assert [e["token_id"] for e in t1] == [e["token_id"] for e in tb] and len(tb) == 8
    assert [e["text"] for e in t1] == [e["text"] for e in tb]
    for a, b in zip(t1, tb):
        assert b["speaker"] == forced and b["direction"] == "bi" and b["speaker_info"]["reason"] == "forced"
        assert a["receiver"]["layers"] == b["receiver"]["layers"]  # the speaker's fused pass is the same forward
        assert b["receiver"]["key"] == forced and b["bridge"] == b["bridge_" + one_way]
        if mode == "solo":
            assert b["bridge_nq"] is None and b["bridge_qn"] is None
        else:
            assert a["bridge"]["gates_by_layer"] == b["bridge"]["gates_by_layer"]
            assert b["bridge_" + E.other_direction(one_way)] is not None  # the listener is fused too
    assert bi[-1]["speakers"] == {"main": {forced: 8}}


def _audit_bi(eng: E.DualModelChatEngine, msg: str, **kw) -> tuple[str, list[dict], list[tuple[list, list]]]:
    """A ``bi`` stream with spies on every donor and fused receiver pass, grouped per emitted token:
    donor calls ``(model, ids)``, receiver calls ``(model, ids, {position: donor text bytes} | None)``."""
    calls: dict[str, list] = {"donor": [], "recv": []}
    src: dict[int, int] = {}
    orig_df, orig_rp = eng._donor_forward, eng._receiver_pass

    def df(q_ids, bridge=None, *, collect=True):
        d = orig_df(q_ids, bridge, collect=collect)
        k = bridge.direction[1]
        src[id(d["H"])] = len(b"".join(eng.models[k].spell[t] for t in q_ids))
        calls["donor"].append((k, list(q_ids)))
        return d

    def rp(R, ids, B, mode, feats):
        calls["recv"].append((R.key, list(ids), None if not feats else {p: src.get(id(f[0]), 0) for p, f in feats.items()}))
        return orig_rp(R, ids, B, mode, feats)

    eng._donor_forward, eng._receiver_pass = df, rp
    try:
        prompt, _ = eng.build_prompt(msg)
        events, steps = [], []
        for ev in eng.stream(msg, direction="bi", **kw):
            if ev["type"] == "token":
                steps.append((list(calls["donor"]), list(calls["recv"])))
                calls["donor"].clear()
                calls["recv"].clear()
            events.append(ev)
    finally:
        del eng.__dict__["_donor_forward"], eng.__dict__["_receiver_pass"]
    return prompt, events, steps


def _is_subsequence(a: bytes, b: bytes) -> bool:
    it = iter(b)
    return all(c in it for c in a)


@pytest.mark.parametrize("mode", ["merged", "persistent"])
def test_bi_alternate_rule7_lock_bridges_and_usage(tiny_bi, mode):
    """Rule 7 on the shared text: every donor pass reads exactly the strict UTF-8 prefix; the
    listener's fused pass reads the strict prefix; only the model that wrote a half character may
    continue it (``locked``); injected features at a position never come from more text than that
    position's own; both bridges run every step; usage counts each model once per token."""
    eng = tiny_bi
    M = eng.models
    n_locked = n_partial = 0
    for seed in range(40):
        with _raw_stream(eng):
            prompt, events, steps = _audit_bi(eng, "Write a haiku.", mode=mode, temperature=1.0, top_p=1.0,
                                              max_new_tokens=20, seed=seed, bi_policy="alternate")
            toks = _tokens(events)
            assert eng.usage_by["q"].n_tokens == eng.usage_by["n"].n_tokens == len(toks) == 20
        json.dumps(events)
        assert len(steps) == len(toks)
        buf = prompt.encode()
        view = {k: buf for k in E.MODEL_KEYS}  # each model's own spelling of the text it was fed
        last, run = None, 0
        for ev, (dcalls, rcalls) in zip(toks, steps):
            prefix = live_gen.strict_utf8_prefix(buf)
            pending = _pending(buf)
            assert sorted(k for k, _ in dcalls) == sorted(set(k for k, _ in dcalls))  # at most one pass each
            for k, q_ids in dcalls:
                assert q_ids == M[k].tok.encode(prefix), "a donor read more than the strict UTF-8 prefix"
            assert sorted(c[0] for c in rcalls) == ["n", "q"]
            used = {}
            for k, ids, feats in rcalls:
                spelled = b"".join(M[k].spell[t] for t in ids)
                expect = view[k] if k == last else prefix.encode()
                assert spelled == expect and _is_subsequence(spelled, buf)
                used[k] = spelled
                assert feats is not None
                offs = list(itertools.accumulate(len(M[k].spell[t]) for t in ids))
                for p, n_src in feats.items():
                    assert n_src <= offs[p], "features injected at a position read text beyond it"
                if mode == "merged":
                    assert list(feats) == [len(ids) - 1]
            si = ev["speaker_info"]
            assert si["eligible"] == [k for k in E.MODEL_KEYS if k == last or not pending]
            assert ev["qwen"]["synced"] == ("q" in si["eligible"]) and ev["nemotron"]["synced"] == ("n" in si["eligible"])
            if pending and last is not None:
                assert ev["speaker"] == last and si["reason"] == "locked"
                n_locked += 1
            assert (ev["speaker"], si["reason"]) == E.choose_speaker(
                "alternate", last, run, {"q": si["H_q"], "n": si["H_n"]}, set(si["eligible"]), si["boundary"])
            assert ev["bridge_nq"]["source"] == ev["bridge_qn"]["source"] == ("live" if mode == "merged" else "live_history")
            assert ev["bridge"] == ev["bridge_" + ev["speaker"] + E.other_model(ev["speaker"])]
            assert ev["receiver"]["key"] == ev["speaker"] and ev["receiver"]["speaker"]
            assert ev["donor"]["key"] == E.other_model(ev["speaker"]) and not ev["donor"]["speaker"]
            for k, f in E.MODEL_FIELDS.items():
                assert ev[f]["prefix_chars"] == len(prefix) and ev[f]["role"] == "receiver"
            piece = M[ev["speaker"]].spell[ev["token_id"]]
            n_partial += ev["text"] == ""
            run = run + 1 if ev["speaker"] == last else 1
            view[ev["speaker"]] = used[ev["speaker"]] + piece
            last = ev["speaker"]
            buf += piece
        assert {e["speaker"] for e in toks} == {"q", "n"}
        sp = events[-1]["speakers"]["main"]
        assert sp["q"] + sp["n"] == 20 and sp["q"] == sum(e["speaker"] == "q" for e in toks)
        assert events[-1]["mean_gate_by_direction"]["nq"] is not None and events[-1]["mean_gate_by_direction"]["qn"] is not None
        if n_locked >= 2:
            break
    assert n_partial >= 1 and n_locked >= 2, "no seed wrote a half character (lock path untested)"


def test_bi_confidence_entropies_and_policy_replay(tiny_bi):
    eng = tiny_bi
    msg = "Hi!"
    with _raw_stream(eng):
        prompt, _ = eng.build_prompt(msg)
        events = list(eng.stream(msg, mode="merged", temperature=0.8, top_p=0.95, max_new_tokens=16, seed=5,
                                 direction="bi", bi_policy="confidence"))
    assert events[0]["bi_policy"] == "confidence" and events[0]["direction"] == "bi"
    toks = _tokens(events)
    M = eng.models
    ref = {}
    for k in E.MODEL_KEYS:  # step 0, independently: each fused model on the prompt, the other one's features
        Bk, D = eng.bridges[k + E.other_model(k)], M[E.other_model(k)]
        r_ids, q_ids = M[k].tok.encode(prompt), D.tok.encode(prompt)
        H_raw, c_raw = live_gen.donor_live_features(D.stack, q_ids, Bk.donor_layers, family="moe_cum", return_conf=True)
        st, cur = Bk.stats, len(r_ids) - 1
        logits, _ = live_gen.receiver_step_latent_logits(
            M[k].stack, r_ids, translator=Bk.module, donor_H_by_pos={cur: (H_raw.float() - st.h_mu) / st.h_rms},
            donor_H_raw_by_pos={cur: H_raw.to(torch.bfloat16)}, conf_by_pos={cur: (c_raw - st.conf_mu) / st.conf_sd})
        p = torch.softmax(logits.double(), -1)
        ref[k] = float(-(p * p.clamp_min(1e-300).log2()).sum())
    si0 = toks[0]["speaker_info"]
    assert si0["H_q"] == pytest.approx(ref["q"], abs=1e-3) and si0["H_n"] == pytest.approx(ref["n"], abs=1e-3)
    assert si0["reason"] == "start" and toks[0]["speaker"] == min(ref, key=ref.get)
    last, run = None, 0
    for ev in toks:
        si = ev["speaker_info"]
        assert (ev["speaker"], si["reason"]) == E.choose_speaker(
            "confidence", last, run, {"q": si["H_q"], "n": si["H_n"]}, set(si["eligible"]), si["boundary"])
        assert ev["qwen"]["entropy_bits"] == si["H_q"] and ev["nemotron"]["entropy_bits"] == si["H_n"]
        assert si["switched"] == (last is not None and ev["speaker"] != last)
        assert ev["bridge_nq"] and ev["bridge_qn"]
        run = run + 1 if ev["speaker"] == last else 1
        last = ev["speaker"]
    assert sum(events[-1]["speakers"]["main"].values()) == len(toks) == 16


def test_bi_parallel_threads_match_sequential(tiny_bi):
    eng = tiny_bi
    assert eng.parallel is False  # CPU: auto-parallel only for two distinct CUDA devices

    def run() -> list:
        with _raw_stream(eng):
            evs = list(eng.stream("Why is the sky blue?", mode="persistent", temperature=0.9, max_new_tokens=10, seed=2,
                                  direction="bi", bi_policy="alternate"))
        return [(e["token_id"], e["speaker"], e["speaker_info"], e["bridge_nq"], e["bridge_qn"],
                 e["qwen"]["layers"], e["nemotron"]["layers"]) for e in _tokens(evs)]

    seq = run()
    eng.parallel = True
    try:
        par = run()
    finally:
        eng.parallel = False
    assert par == seq and len(seq) == 10


def test_bi_stop_clear_and_validation(tiny_bi):
    eng = tiny_bi
    with _raw_stream(eng):
        gen = eng.stream("Count to ten.", mode="merged", temperature=1.0, max_new_tokens=200, seed=1, direction="bi",
                         bi_policy="alternate")
        got = [next(gen) for _ in range(4)]
        assert eng.busy
        eng.stop()
        rest = list(gen)
        assert rest[-1]["type"] == "done" and rest[-1]["lanes"]["main"]["reason"] == "stopped"
        assert len(_tokens(got + rest)) <= 4 and not eng.busy and len(eng.history) == 1
        assert eng.clear() and eng.history == [] and eng.usage_by["q"].n_tokens == eng.usage_by["n"].n_tokens == 0
        with pytest.raises(ValueError, match="bi_policy"):
            next(eng.stream("x", direction="bi", bi_policy="loudest"))
        with pytest.raises(ValueError, match="direction"):
            next(eng.stream("x", direction="nn"))
        assert not eng.busy


def test_bi_refuses_a_tokenizer_that_cannot_spell_the_prompt(tiny_bi):
    eng = tiny_bi
    q = eng.models["q"]
    spell = q.spell
    q.spell = [b"?" * len(s) if s else s for s in spell]
    try:
        with pytest.raises(ValueError, match="byte for byte"):  # raised by the lane, after ``start``
            list(eng.stream("Hi", direction="bi", max_new_tokens=1))
        assert not eng.busy
    finally:
        q.spell = spell
        eng.clear()


# -- 10. mock engine: all three directions ---------------------------------------------------------

@pytest.mark.parametrize("policy", list(E.BI_POLICIES))
def test_mock_engine_bi_and_qn_payloads(policy):
    eng = E.MockChatEngine(direction="bi")
    assert eng.info()["default_direction"] == "bi" and eng.info()["directions"] == ["nq", "qn", "bi"]
    events = list(eng.stream("What is a mixture of experts?", mode="merged", bi_policy=policy))
    json.dumps(events)
    assert events[0]["direction"] == "bi" and events[0]["bi_policy"] == policy
    toks = _tokens(events)
    last, run = None, 0
    for ev in toks:
        q, n, spk = ev["qwen"], ev["nemotron"], ev["speaker"]
        assert len(q["layers"]) == 48 and all(len(v["ids"]) == 8 for v in q["layers"].values())
        assert len(n["layers"]) == 23 and all(len(v["ids"]) == 6 for v in n["layers"].values())
        bqn, bnq = ev["bridge_qn"], ev["bridge_nq"]
        assert set(bqn["gates_by_layer"]) == {str(l) for l in E.MOCK_QN_READER_LAYERS} and bqn["kind"] == "router"
        assert all(len(a) == 9 for a in bqn["slot_weights_by_layer"].values())
        assert len(bnq["gates_by_layer"]) == 23 and bnq["kind"] == "latent"
        assert ev["receiver"] is ev[E.MODEL_FIELDS[spk]] and ev["bridge"] is ev["bridge_" + spk + E.other_model(spk)]
        si = ev["speaker_info"]
        assert si["policy"] == policy and si["switched"] == (last is not None and spk != last)
        if policy == "alternate":
            assert (spk, si["reason"]) == E.choose_speaker(policy, last, run, {"q": si["H_q"], "n": si["H_n"]},
                                                           set(si["eligible"]), si["boundary"])
        run = run + 1 if spk == last else 1
        last = spk
    if policy == "alternate":
        assert {e["speaker"] for e in toks} == {"q", "n"}
    assert eng.usage_by["q"].n_tokens == eng.usage_by["n"].n_tokens == len(toks)
    u = eng.usage()
    assert u["qwen"]["n_tokens"] == u["nemotron"]["n_tokens"] == len(toks)
    assert sum(events[-1]["speakers"]["main"].values()) == len(toks)
    assert eng.clear()
    toks = _tokens(list(eng.stream("What is a mixture of experts?", mode="persistent", direction="qn")))
    for ev in toks:
        assert ev["speaker"] == "q" and ev["direction"] == "qn" and ev["bridge_nq"] is None
        assert ev["receiver"]["key"] == "q" and len(ev["receiver"]["layers"]) == 48 and ev["donor"]["key"] == "n"
        assert ev["donor"]["role"] == "donor" and len(ev["bridge_qn"]["gates_by_layer"]) == 24
        assert ev["bridge"]["source"] == "live_history" and "speaker_info" not in ev
    assert eng.usage_by["q"].n_tokens == len(toks)
    assert eng.usage_by["n"].n_tokens == sum(e["donor"]["prefix_changed"] for e in toks)
    with pytest.raises(ValueError):
        E.MockChatEngine(direction="sideways")


# -- 11. checkpoints: qn layout, routers, assembled bridges ---------------------------------------

def test_checkpoint_loader_donor_stats_fallback_and_arm_search(tmp_path, monkeypatch):
    tr, W, b = _tiny_ldt(geom_only=True)
    _save_synthetic_ckpts(tmp_path, tr)
    base = torch.load(tmp_path / E.ALL_SEEDS_CKPT, map_location="cpu", weights_only=False)
    (tmp_path / E.ALL_SEEDS_CKPT).unlink()
    (tmp_path / E.ARM_FILES["XS"]).unlink()
    base.pop("ckpts_by_seed")
    torch.save(base, tmp_path / E.DONOR_STATS)  # a direction trained without the 4L run (as multidomain_v2_qn)
    sd = {k: v.clone() for k, v in tr.state_dict().items() if not k.startswith(("W_", "b_"))}
    torch.save({"tiers": ["XXS", "M_geom"], "param_counts": {}, "ckpts_by_seed": {"0": {"XXS": sd, "M_geom": sd}}},
               tmp_path / "latent_dt_scale_geom_qn_ckpt.pt")
    for arm, label in (("M_geom", "M_geom"), ("XXS", "XXS_geom")):
        bundle = E.load_translator_bundle(tmp_path, arm, 0)
        assert {Path(f).name for f in bundle.files} == {E.DONOR_STATS, "latent_dt_scale_geom_qn_ckpt.pt"}
        assert bundle.label == label and bundle.spec["geom_only"] and bundle.stats.h_mu.shape == (1, 3, 12)
    with pytest.raises(ValueError, match="seed"):
        E.load_translator_bundle(tmp_path, "M_geom", 1)
    with pytest.raises(ValueError, match="unknown arm"):
        E.load_translator_bundle(tmp_path, "L_geom", 0)
    torch.save({"W_eff": W, "b_eff": b}, tmp_path / E.RIDGES)
    monkeypatch.setitem(E.ARM_HEADS, "M_geom", 2)  # the synthetic arm has 2 heads (shapes cannot show it)
    side = E.load_bridge_side("qn", tmp_path, "M_geom", 0)
    assert side.kind == "latent" and side.direction == "qn" and side.layers == tr.layers and side.arm == "M_geom"
    assert side.donor_layers == [0, 2, 4] and side.stats.H_const_raw is not None and side.needs_raw and side.use_conf
    got = side.module.state_dict()
    assert all(torch.equal(got[k], v) for k, v in sd.items())
    assert all(torch.equal(got[f"W_{l}"].double(), W[l].to(torch.bfloat16).double()) for l in tr.layers)
    with pytest.raises(ValueError, match="direction"):
        E.load_bridge_side("bi", tmp_path, "M_geom", 0)
    (tmp_path / E.DONOR_STATS).unlink()
    with pytest.raises(FileNotFoundError, match="donor statistics"):
        E.load_translator_bundle(tmp_path, "M_geom", 0)


_RTR_TRAIN_ARGS = {"d_proj": 8, "dropout": 0.0, "null_bias_init": 1.0, "d_ctrl": 8, "d_layer_emb": 4}


def _save_router_ckpts(d: Path, routers: dict[str, torch.nn.Module], r_layers: list[int], d_layers: list[int],
                       d_model: int, W: dict, b: dict, H_mean: torch.Tensor | None, *, single: bool = False,
                       conf_mu=None, conf_sd=None) -> None:
    specs = [("vgru_vertical", "moe_cum", 0, 0.0, "vgru_vertical"), ("vgru_reset", "moe_cum", 0, 0.0, "vgru_reset"),
             ("indep_conf_fixed", "moe_cum", 3, 0.0), ("geom_raw", "moe_raw", 0, 0.0, "indep")]  # 4-tuple = indep
    sds = {k: {n: t.clone() for n, t in m.state_dict().items()} for k, m in routers.items()}
    ck = {"variant_specs": specs, "reader_layers": r_layers, "donor_layers": d_layers, "d_model": d_model,
          "conf_mu": torch.zeros(3) if conf_mu is None else conf_mu,
          "conf_sd": torch.ones(3) if conf_sd is None else conf_sd, "train_args": dict(_RTR_TRAIN_ARGS)}
    ck |= {"routers": sds} if single else {"routers_by_seed": {"0": sds}}
    torch.save(ck, d / E.ROUTER_CKPT)
    rg = {"W_eff": W, "b_eff": b} | ({"H_mean": H_mean} if H_mean is not None else {})
    torch.save(rg, d / E.RIDGES)


def test_router_loader_synthetic_round_trip(tmp_path):
    from blammoe.pilot import latent_controller as lc
    from blammoe.pilot import midrouter

    r_layers, d_layers, K, Dd, Dr = [2, 5, 7], [0, 2, 4], 3, 12, 16
    torch.manual_seed(11)
    common = dict(d_proj=8, dropout=0.0, null_bias_init=1.0)
    routers = {
        "vgru_vertical": lc.VerticalGRURouter(r_layers, Dr, n_slots=K, d_ctrl=8, d_layer_emb=4, **common),
        "vgru_reset": lc.VerticalGRURouter(r_layers, Dr, n_slots=K, d_ctrl=8, d_layer_emb=4, reset_state=True, **common),
        "indep_conf_fixed": midrouter.MultiLayerMidRouter(r_layers, Dr, K, extra_gate_dim=3, **common),
        "geom_raw": midrouter.MultiLayerMidRouter(r_layers, Dr, K, **common),
    }
    with torch.no_grad():
        for m in routers.values():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.1)
    g = torch.Generator().manual_seed(12)
    W = {l: torch.randn(K, Dd, Dr, generator=g) for l in r_layers}
    b = {l: torch.randn(K, Dr, generator=g) for l in r_layers}
    H_mean = torch.randn(1, K, Dd, generator=g)
    _save_router_ckpts(tmp_path, routers, r_layers, d_layers, Dr, W, b, H_mean)
    x = torch.randn(2, Dr, generator=g)
    preds = torch.randn(2, K, Dr, generator=g)
    eg = torch.randn(2, 3, generator=g)
    for arm, arch, cls, eg_dim in (("vgru_vertical", "vgru_vertical", lc.VerticalGRURouter, 0),
                                   ("vgru_reset", "vgru_reset", lc.VerticalGRURouter, 0),
                                   ("indep_conf_fixed", "indep", midrouter.MultiLayerMidRouter, 3)):
        rb = E.load_router_bundle(tmp_path, arm, 0)
        assert (rb.arch, rb.extra_gate_dim, rb.family, rb.label) == (arch, eg_dim, "moe_cum", arm)
        assert rb.reader_layers == r_layers and rb.donor_layers == d_layers and (rb.d_reader, rb.d_donor) == (Dr, Dd)
        assert torch.equal(rb.stats.H_const, H_mean) and rb.stats.h_mu is None and rb.stats.H_const_raw is None
        assert (rb.stats.C_const is None) == (eg_dim == 0)
        if eg_dim:
            assert torch.equal(rb.stats.C_const, torch.zeros(1, 3))
        r = E.build_router(rb)
        assert type(r) is cls and not r.training
        with torch.no_grad():
            e = eg if eg_dim else None
            ref = routers[arm].eval().step_layer(5, x, preds, extra_gate=e)
            got = r.step_layer(5, x, preds, extra_gate=e)
        assert torch.equal(ref[0], got[0]) and torch.equal(ref[1], got[1])
        side = E.load_bridge_side("nq", tmp_path, arm, 0)
        assert side.kind == "router" and side.arm == arm and side.W_eff[2].dtype == torch.bfloat16
        assert torch.equal(side.W_eff[7], W[7].to(torch.bfloat16)) and side.use_conf == bool(eg_dim)
    with pytest.raises(ValueError, match="moe_cum"):
        E.load_router_bundle(tmp_path, "geom_raw", 0)
    with pytest.raises(ValueError, match="unknown router arm"):
        E.load_router_bundle(tmp_path, "nope", 0)
    with pytest.raises(ValueError, match="seed"):
        E.load_router_bundle(tmp_path, "vgru_vertical", 1)
    bad = dict(routers["vgru_vertical"].state_dict())
    rb = E.load_router_bundle(tmp_path, "vgru_vertical", 0)
    rb.state_dict = {k: v for k, v in bad.items() if k != "delta_gate.bias"}
    with pytest.raises(RuntimeError, match="Missing"):
        E.build_router(rb)
    rb.arch = "transformer"
    with pytest.raises(ValueError, match="architecture"):
        E.build_router(rb)
    # an unbalanced ridge file (no H_mean, as pilot_latent_dt_scale.py writes) is refused for routers
    torch.save({"W_eff": W, "b_eff": b}, tmp_path / "ridges_unbalanced.pt")
    with pytest.raises(ValueError, match="H_mean"):
        E.load_router_bundle(tmp_path, "vgru_vertical", 0, ridges_file="ridges_unbalanced.pt")
    with pytest.raises(ValueError, match="H_mean"):
        E.load_bridge_side("qn", tmp_path, "vgru_vertical", 0, ridges_file="ridges_unbalanced.pt")
    rb = E.load_router_bundle(tmp_path, "vgru_vertical", 0, ridges_file="ridges_unbalanced.pt", check_ridges=False)
    assert rb.stats.H_const is None and str(tmp_path / "ridges_unbalanced.pt") in rb.files
    torch.save({"W_eff": {l: W[l] for l in r_layers[:2]}, "b_eff": b, "H_mean": H_mean}, tmp_path / "ridges_short.pt")
    with pytest.raises(ValueError, match="cover layers"):
        E.load_router_bundle(tmp_path, "vgru_vertical", 0, ridges_file="ridges_short.pt")
    torch.save({"W_eff": {l: W[l][:2] for l in r_layers}, "b_eff": b, "H_mean": H_mean}, tmp_path / "ridges_k2.pt")
    with pytest.raises(ValueError, match="does not fit"):
        E.load_router_bundle(tmp_path, "vgru_vertical", 0, ridges_file="ridges_k2.pt")
    _save_router_ckpts(tmp_path, routers, r_layers, d_layers, Dr, W, b, H_mean, single=True)  # {"routers": ...}
    assert E.load_router_bundle(tmp_path, "vgru_reset", 0).arch == "vgru_reset"
    with pytest.raises(ValueError, match="W_eff"):
        E.BridgeSide("nq", routers["vgru_vertical"], d_layers, None, arm="x")
    with pytest.raises(ValueError, match="direction"):
        E.BridgeSide("bi", None, d_layers, None)


def test_loaded_router_bridge_in_engine_matches_generate_fused_greedy(tmp_path):
    from blammoe.pilot import latent_controller as lc

    nstack, qstack, tok_n, tok_q = E.tiny_stacks(seed=1)
    r_layers, d_layers = sorted(nstack.moe), [0, 2, 3, 5]
    torch.manual_seed(3)
    rtr = lc.VerticalGRURouter(r_layers, nstack.d_model, n_slots=4, extra_gate_dim=3, d_ctrl=8, d_layer_emb=4,
                               d_proj=8, dropout=0.0, null_bias_init=1.0)
    with torch.no_grad():
        for lin in (rtr.delta_slots, rtr.delta_gate):
            lin.weight.normal_(0, 0.5)
            lin.bias.normal_(0, 0.2)
    g = torch.Generator().manual_seed(4)
    W = {l: torch.randn(4, qstack.d_model, nstack.d_model, generator=g, dtype=torch.float64) * 0.2 for l in r_layers}
    b = {l: torch.randn(4, nstack.d_model, generator=g, dtype=torch.float64) * 0.05 for l in r_layers}
    cal = E.calibrate_donor_stats(qstack, tok_q, d_layers, E.TINY_CAL_TEXTS)
    ck = {"variant_specs": [("vgru_vertical", "moe_cum", 3, 0.0, "vgru_vertical")],
          "routers_by_seed": {"0": {"vgru_vertical": rtr.state_dict()}}, "reader_layers": r_layers,
          "donor_layers": d_layers, "d_model": nstack.d_model, "conf_mu": cal.conf_mu, "conf_sd": cal.conf_sd,
          "train_args": dict(_RTR_TRAIN_ARGS)}
    torch.save(ck, tmp_path / E.ROUTER_CKPT)
    torch.save({"W_eff": W, "b_eff": b, "H_mean": cal.H_const_raw.float()}, tmp_path / E.RIDGES)
    side = E.load_bridge_side("nq", tmp_path, "vgru_vertical", "0")
    eng = E.DualModelChatEngine.from_bridges({"q": qstack, "n": nstack}, {"q": tok_q, "n": tok_n},
                                             {"q": None, "n": tok_n.spell()}, {"nq": side}, system_prompt="A chat.")
    assert eng.directions == ["nq"] and eng.default_direction == "nq" and eng.info()["bridges"]["qn"] is None
    assert eng.info()["bridges"]["nq"]["translator"] == "VerticalGRURouter" and eng.arm == "vgru_vertical"
    nc = _launcher()
    nc.check_bridge_fits(side, nstack, qstack)
    with pytest.raises(SystemExit):
        nc.check_bridge_fits(side, qstack, nstack)
    eng.eos_ids, eng.stop_strings = set(), ()
    msg = "Hello router"
    prompt, _ = eng.build_prompt(msg)
    for mode in ("solo", "mean", "merged"):
        events = list(eng.stream(msg, mode=mode, temperature=0.0, max_new_tokens=6))
        eng.clear()
        ref = live_gen.generate_fused_greedy(
            nstack, qstack, prompt, tok_n, tok_q, tok_n.spell(), max_new_tokens=6, mode=mode, router=side.module,
            donor_layers=d_layers, W_eff=side.W_eff, b_eff=side.b_eff, H_mean=side.stats.H_const,
            conf_mu=side.stats.conf_mu, conf_sd=side.stats.conf_sd, conf_mean=side.stats.C_const)
        assert [e["token_id"] for e in _tokens(events)] == ref["gen_ids"], mode
    for d in ("qn", "bi"):
        with pytest.raises(ValueError, match="not loaded"):
            next(eng.stream("x", direction=d))


@pytest.mark.skipif(not (QN_DIR / E.DONOR_STATS).exists(), reason="30B qn checkpoints not on this machine")
@pytest.mark.parametrize("arm,n_params", [("XXS", 28_818), ("XXS_reset", 28_818), ("M_geom", 205_970),
                                          ("L_geom", 1_200_658)])
def test_checkpoint_loader_real_qn_ldt_arms(arm, n_params, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from scripts.pilot_latent_dt_scale import TIER_SPECS

    bundle = E.load_translator_bundle(QN_DIR, arm, "0")
    assert {Path(f).name for f in bundle.files} == {E.DONOR_STATS, "latent_dt_scale_geom_qn_ckpt.pt"}
    assert bundle.reader_layers == E.MOCK_QN_READER_LAYERS == list(range(1, 48, 2))  # Qwen3 reads at 24 layers
    assert bundle.donor_layers == E.MOCK_QN_DONOR_LAYERS  # Nemotron taps
    assert (bundle.d_reader, bundle.d_donor, bundle.n_slots, bundle.conf_dim) == (2048, 2688, 9, 3)
    assert bundle.stats.h_mu.shape == (1, 9, 2688) and bundle.stats.H_const_raw.shape == (1, 9, 2688)
    tr, missing = E.build_translator(bundle)
    assert sorted(missing) == sorted([f"W_{l}" for l in bundle.reader_layers] + [f"b_{l}" for l in bundle.reader_layers])
    n = sum(p.numel() for p in tr.parameters())
    saved = torch.load(QN_DIR / "latent_dt_scale_geom_qn_ckpt.pt", map_location="cpu", weights_only=False)["param_counts"]
    assert n == n_params == saved[arm]
    ts = TIER_SPECS[arm]
    keys = ("d_lat", "n_heads", "n_enc", "n_dec", "d_ff", "d_recv_proj", "geom_only")
    assert {k: bundle.spec[k] for k in keys} == {k: ts[k] for k in keys}
    assert bundle.spec["geom_only"] and bundle.spec["reset_vertical"] == arm.endswith("_reset")
    assert bundle.label == ("XXS_geom" if arm == "XXS" else arm)


@pytest.mark.skipif(not (CKPT_DIR / E.ROUTER_CKPT).exists(), reason="30B router checkpoints not on this machine")
@pytest.mark.parametrize("arm,arch,eg,n_nq,n_qn", [
    ("vgru_vertical", "vgru_vertical", 0, 2_245_380, 1_789_674), ("vgru_reset", "vgru_reset", 0, 2_245_380, 1_789_674),
    ("indep_conf_fixed", "indep", 3, 2_239_326, 1_783_728), ("indep_noconf", "indep", 0, 2_236_474, 1_780_752)])
def test_router_loader_real_30b(arm, arch, eg, n_nq, n_qn):
    rb = E.load_router_bundle(CKPT_DIR, arm, "0")  # nq: the balanced multidomain ridges (with H_mean)
    assert (rb.arch, rb.extra_gate_dim) == (arch, eg) and len(rb.reader_layers) == 23
    assert rb.reader_layers == E.MOCK_READER_LAYERS and rb.donor_layers == E.MOCK_DONOR_LAYERS
    assert (rb.d_reader, rb.d_donor) == (2688, 2048) and rb.stats.H_const.shape == (1, 9, 2048)
    r = E.build_router(rb)
    assert sum(p.numel() for p in r.parameters()) == n_nq
    if not (QN_DIR / E.ROUTER_CKPT).exists():
        return
    with pytest.raises(ValueError, match="H_mean"):  # the qn ridges on disk are not the ones it was trained on
        E.load_router_bundle(QN_DIR, arm, "0")
    rq = E.load_router_bundle(QN_DIR, arm, "0", check_ridges=False)
    assert rq.reader_layers == E.MOCK_QN_READER_LAYERS and rq.donor_layers == E.MOCK_QN_DONOR_LAYERS
    assert (rq.d_reader, rq.d_donor) == (2048, 2688) and rq.stats.H_const is None
    assert sum(p.numel() for p in E.build_router(rq).parameters()) == n_qn


# -- 12. HTTP, launcher, page ----------------------------------------------------------------------

def _launcher():
    from scripts import nemoqwen_chat as nc
    return nc


def test_parse_chat_request_direction_and_policy():
    r = parse_chat_request({"message": "hi", "direction": "bi", "bi_policy": "alternate"})
    assert r["direction"] == "bi" and r["bi_policy"] == "alternate"
    r = parse_chat_request({"message": "hi", "direction": None, "bi_policy": None})
    assert "direction" not in r and "bi_policy" not in r
    for bad in ({"message": "a", "direction": "nn"}, {"message": "a", "direction": 1},
                {"message": "a", "bi_policy": "loudest"}):
        with pytest.raises(ValueError):
            parse_chat_request(bad)


def test_server_bidirectional_mock_info_streams_and_errors(tiny_engine):
    eng = E.MockChatEngine(direction="bi")
    srv = ChatServer(eng, port=0).start()
    try:
        info = json.loads(_get(srv.url + "/api/info")[2])
        assert info["directions"] == ["nq", "qn", "bi"] and info["default_direction"] == "bi"
        assert info["bi_policies"] == ["confidence", "alternate"]
        assert len(info["qwen"]["moe_layers"]) == 48 and len(info["nemotron"]["moe_layers"]) == 23
        assert info["bridges"]["nq"]["kind"] == "latent" and info["bridges"]["qn"]["kind"] == "router"
        assert info["bridges"]["qn"]["n_params"] == 1_789_674 and len(info["bridges"]["qn"]["layers"]) == 24
        assert len(info["receiver"]["moe_layers"]) == 23 and info["bridge"]["arm"] == "mock_XXS_geom"  # legacy = nq
        code, ctype, body = _post(srv.url + "/api/chat/stream", {"message": "What is MoE?", "direction": "qn"})
        evs = _sse(body)
        assert code == 200 and evs[0]["direction"] == "qn" and evs[0]["bi_policy"] is None
        toks = [e for e in evs if e["type"] == "token"]
        assert toks and all(e["speaker"] == "q" and e["bridge_nq"] is None and e["bridge_qn"] for e in toks)
        assert _post(srv.url + "/api/clear", {})[0] == 200
        code, _, body = _post(srv.url + "/api/chat/stream", {"message": "What is MoE?", "bi_policy": "alternate"})
        evs = _sse(body)
        assert code == 200 and evs[0]["direction"] == "bi" and evs[0]["bi_policy"] == "alternate"
        toks = [e for e in evs if e["type"] == "token"]
        assert {e["speaker"] for e in toks} == {"q", "n"} and evs[-1]["direction"] == "bi"
        assert sum(evs[-1]["speakers"]["main"].values()) == len(toks)
        u = json.loads(_get(srv.url + "/api/usage")[2])
        assert u["qwen"]["n_tokens"] == u["nemotron"]["n_tokens"] == len(toks)
        for bad in ({"message": "x", "direction": "sideways"}, {"message": "x", "bi_policy": "loudest"}):
            code, _, body = _post(srv.url + "/api/chat/stream", bad)
            assert code == 400 and "error" in json.loads(body)
        assert not eng.busy
    finally:
        srv.shutdown()
    tiny_engine.clear()
    srv = ChatServer(tiny_engine, port=0).start()  # an nq-only engine
    try:
        info = json.loads(_get(srv.url + "/api/info")[2])
        assert info["directions"] == ["nq"] and info["bridges"]["qn"] is None
        code, _, body = _post(srv.url + "/api/chat/stream", {"message": "x", "direction": "bi"})
        assert code == 400 and "not loaded" in json.loads(body)["error"] and not tiny_engine.busy
    finally:
        srv.shutdown()


def test_launcher_direction_args_and_bridge_fit(tiny_bi, tiny_bi_rt):
    nc = _launcher()
    a = nc.parse_args([])
    assert (a.direction, a.arm_qn, a.ckpt_file_qn, a.seed_qn, a.ridges_qn, a.ridges, a.sequential) == \
        ("nq", "M_geom", None, "0", None, None, False)
    assert a.ckpt_dir_qn.endswith("multidomain_v2_qn")
    eng = nc.build_engine(nc.parse_args(["--mock", "--direction", "bi"]))
    assert isinstance(eng, E.MockChatEngine) and eng.default_direction == "bi"
    with pytest.raises(SystemExit):
        nc.parse_args(["--direction", "sideways"])
    eng = nc.build_engine(nc.parse_args(["--tiny", "--direction", "qn"]))
    assert eng.directions == ["qn"] and eng.default_direction == "qn" and eng.info()["bridges"]["nq"] is None
    for e in (tiny_bi, tiny_bi_rt):
        nq, qn = e.bridges["nq"], e.bridges["qn"]
        Q, N = e.models["q"].stack, e.models["n"].stack
        nc.check_bridge_fits(nq, N, Q)
        nc.check_bridge_fits(qn, Q, N)
        with pytest.raises(SystemExit):
            nc.check_bridge_fits(nq, Q, N)
    # Real 30B qn checkpoints inject into Qwen3's 24 odd MoE layers (subset of all 48 MoE layers).
    from types import SimpleNamespace
    fake_q30 = SimpleNamespace(moe={i: None for i in range(48)}, d_model=2048)
    fake_n30 = SimpleNamespace(moe={i: None for i in E.MOCK_READER_LAYERS}, d_model=2688)
    fake_qn = E.BridgeSide(direction="qn", arm="M_geom",
                           module=SimpleNamespace(layers=list(range(1, 48, 2)), d_reader=2048, d_donor=2688, begin_pass=None),
                           donor_layers=[1, 6, 13, 20, 27, 34, 40, 45, 51], stats=None)
    nc.check_bridge_fits(fake_qn, fake_q30, fake_n30)
    bad_qn = E.BridgeSide(direction="qn", arm="M_geom",
                          module=SimpleNamespace(layers=[1, 99], d_reader=2048, d_donor=2688, begin_pass=None),
                          donor_layers=[1, 6], stats=None)
    with pytest.raises(SystemExit):
        nc.check_bridge_fits(bad_qn, fake_q30, fake_n30)


def test_html_direction_controls_and_structural_xss(tmp_path):
    html = (ROOT / "blammoe" / "chat" / "static" / "index.html").read_text(encoding="utf-8")
    for v in ("nq", "qn", "bi"):
        assert f'<option value="{v}"' in html
    for i in ('id="direction"', 'id="biPolicy"', 'id="spkPill"', 'id="stripQ"', 'id="stripN"'):
        assert i in html
    script = html[html.index("<script>") + len("<script>"):html.rindex("</script>")]
    code = "\n".join(ln for ln in script.splitlines() if not ln.strip().startswith("//"))
    # every innerHTML write is built by the auto-escaping h`` tag (or is empty / an h``-built variable)
    for rhs in re.findall(r"\.innerHTML\s*=\s*([^;]+);", code):
        assert rhs.startswith(('h`', '""', "html", "logo[", "bs.length ? h`")), rhs
    for rhs in re.findall(r"\bhtml\s*\+?=\s*([^\n]+)", code):
        assert rhs.startswith(("h`", "bars(")), rhs
    # raw() only wraps markup h`` produced or text escapeHtml already escaped
    for arg in re.findall(r"\braw\(([^\n]+)", code):
        assert "h`" in arg or arg.startswith(("escapeHtml(", "ev ? escapeHtml(", "sm(", "role(", "bs.join(",
                                              "items.map(")), arg
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed: JS syntax and escaping not executed")
    (tmp_path / "page.js").write_text(script, encoding="utf-8")
    r = subprocess.run([node, "--check", str(tmp_path / "page.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    helpers = script[script.index("class Raw"):script.index("const fx")]
    probe = helpers + r"""
const evil = `<img src=x onerror=alert(1)>"'&`;
console.log(JSON.stringify([h`<b>${evil}</b>`, h`${raw(h`<i>${evil}</i>`)}`, escapeHtml(JSON.stringify(evil))]));
"""
    (tmp_path / "probe.js").write_text(probe, encoding="utf-8")
    r = subprocess.run([node, str(tmp_path / "probe.js")], capture_output=True, text=True, timeout=60)
    out = json.loads(r.stdout)
    assert r.returncode == 0 and all("<img" not in o and "&lt;img" in o for o in out)
    assert out[0] == "<b>&lt;img src=x onerror=alert(1)&gt;&quot;&#39;&amp;</b>"


def test_from_bridges_preserves_moe_band_family():
    """Regression: DualModelChatEngine.from_bridges must keep family='moe_band' on both primary & reverse bridges."""
    base = E.build_tiny_engine(direction="bi", seed=7)
    b_nq0, b_qn0 = base.bridges["nq"], base.bridges["qn"]
    b_nq = E.BridgeSide("nq", b_nq0.module, b_nq0.donor_layers, b_nq0.stats, arm="L_geom", family="moe_band")
    b_qn = E.BridgeSide("qn", b_qn0.module, b_qn0.donor_layers, b_qn0.stats, arm="L_geom", family="moe_band")
    eng = E.DualModelChatEngine.from_bridges(
        {"n": base.models["n"].stack, "q": base.models["q"].stack},
        {"n": base.models["n"].tok, "q": base.models["q"].tok},
        {"n": base.models["n"].spell, "q": base.models["q"].spell},
        {"nq": b_nq, "qn": b_qn}, default_direction="bi",
    )
    assert eng.bridges["nq"].family == "moe_band"
    assert eng.bridges["qn"].family == "moe_band"
    info = eng.info()
    assert info["bridges"]["nq"]["family"] == "moe_band"
    assert info["bridges"]["qn"]["family"] == "moe_band"


def test_load_ridges_rejects_family_mismatch(tmp_path):
    torch.save({"family": "moe_cum", "W_eff": {1: torch.zeros(2, 4, 4)}, "b_eff": {1: torch.zeros(2, 4)}},
               tmp_path / "ridges_moe_cum.pt")
    W, b = E.load_ridges(tmp_path, [1], expected_family="moe_cum")
    assert 1 in W and 1 in b
    with pytest.raises(ValueError, match="ridge family"):
        E.load_ridges(tmp_path, [1], expected_family="moe_band")


def test_multimode_all_seven_directions_engine_mock_and_html():
    """Verify ONE DualModelChatEngine loads all 7 dropdown modes (nq, qn, bi, arbiter, coupled, coupled23, freeform)
    and streams valid telemetry for arbiter, coupled23, and freeform."""
    from blammoe.pilot import arbiter_lam_30b as arb, coupled23_lam_30b as c23, coupled_lam_30b as cl
    import scripts.nemoqwen_chat as nc

    base = E.build_tiny_engine(direction="bi", seed=3)
    sq, sn = base.models["q"].stack, base.models["n"].stack
    b_nq, b_qn = base.bridges["nq"], base.bridges["qn"]

    arb_lam = arb.ArbiterBiLaM30B(
        len(b_nq.donor_layers), len(b_qn.donor_layers),
        len(b_nq.layers), len(b_qn.layers),
        n_depth=6, d_lat=16, n_heads=2, n_core_layers=1, dropout=0.0,
    ).eval()
    c_lam = cl.CoupledStageLaM30B(sq.d_model, sn.d_model, stages=((1, 1), (5, 7)), d_lat=16, n_heads=2, dropout=0.0).eval()
    c23_lam = c23.Coupled23FreeformLaM30B(
        sq.d_model, sn.d_model,
        q_band_ends=(1, 3, 5), n_band_ends=(1, 5, 7),
        q_inj_layers=(1, 3, 5), n_inj_layers=(1, 3, 5, 7),
        d_lat=16, dropout=0.0,
    ).eval()
    c23_lam.load_band_ridges(
        {li: torch.randn(3, sq.d_model, sn.d_model) * 0.1 for li in (1, 3, 5, 7)},
        {li: torch.zeros(3, sn.d_model) for li in (1, 3, 5, 7)},
        {li: torch.randn(3, sn.d_model, sq.d_model) * 0.1 for li in (1, 3, 5)},
        {li: torch.zeros(3, sq.d_model) for li in (1, 3, 5)},
    )

    eng = E.DualModelChatEngine.from_bridges(
        {"q": sq, "n": sn},
        {"q": base.models["q"].tok, "n": base.models["n"].tok},
        {"q": base.models["q"].spell, "n": base.models["n"].spell},
        {"nq": b_nq, "qn": b_qn},
        default_direction="arbiter",
        coupled_lam=c_lam,
        arbiter_lam=arb_lam,
        coupled23_lam=c23_lam,
    )
    assert eng.directions == ["nq", "qn", "bi", "arbiter", "coupled", "coupled23", "freeform"]
    assert eng.default_direction == "arbiter"

    for d_mode in ("arbiter", "coupled23", "freeform"):
        evs = list(eng.stream("Hello", mode="merged", temperature=0.0, max_new_tokens=3, direction=d_mode))
        toks = _tokens(evs)
        assert len(toks) >= 1 and evs[-1]["type"] == "done"
        json.dumps(evs)
        if d_mode == "arbiter":
            ai = toks[0]["arbiter_info"]
            assert ai["mean_p_qn"] + ai["mean_p_nq"] + ai["mean_p_off"] == pytest.approx(1.0, abs=1e-2)
        else:
            ci = toks[0]["conductor_info"]
            assert len(ci["schedule"]) == 6 and ci["schedule"].count("Q") == 3 and ci["schedule"].count("N") == 3
            assert toks[0]["bridge_nq"]["family"] == "moe_band"
        eng.clear()

    # Mock engine + CLI parser + HTML dropdown options
    for md_dir in ("arbiter", "coupled23", "freeform"):
        mk = E.MockChatEngine(direction=md_dir)
        assert mk.directions == list(E.VALID_DIRECTIONS)
        mevs = list(mk.stream("Hi", mode="merged", max_new_tokens=3, direction=md_dir))
        assert _tokens(mevs) and mevs[-1]["type"] == "done"
    args = nc.parse_args(["--direction", "freeform", "--arbiter-ckpt", "a.pt", "--coupled23-ckpt", "c23.pt",
                          "--ridges-band", "rb_nq.pt", "--ridges-band-qn", "rb_qn.pt"])
    assert (args.direction == "freeform" and args.arbiter_ckpt == "a.pt" and args.coupled23_ckpt == "c23.pt"
            and args.ridges_band == "rb_nq.pt" and args.ridges_band_qn == "rb_qn.pt")
    html = (ROOT / "blammoe" / "chat" / "static" / "index.html").read_text(encoding="utf-8")
    for v in E.VALID_DIRECTIONS:
        assert f'<option value="{v}"' in html

    # Rule-7 regression (Codex R9): when emitting a partial UTF-8 byte (pending=True), cross-model
    # injection is suppressed (`bridge_nq` and `bridge_qn` are None) on arbiter / coupled / coupled23!
    for d_mode in ("arbiter", "coupled", "coupled23", "freeform"):
        evs_utf = list(eng.stream("Hello", mode="merged", temperature=1.0, top_p=1.0, max_new_tokens=16, seed=11, direction=d_mode))
        toks_utf = _tokens(evs_utf)
        # Check every step where `synced` had a False side (half-char lock) had zero cross-model injection!
        for t_ev in toks_utf:
            if not (t_ev["qwen"]["synced"] and t_ev["nemotron"]["synced"]):
                assert t_ev["bridge_nq"] is None and t_ev["bridge_qn"] is None
        eng.clear()

    # Gauntlet fixes: mode="mean" rejected cleanly on arbiter/coupled/coupled23/freeform
    for d_mode in ("arbiter", "coupled", "coupled23", "freeform"):
        with pytest.raises(ValueError, match="mean"):
            next(eng.stream("Hello", mode="mean", direction=d_mode))

    # CLI guard: --tiny rejects unsupported directions cleanly via parser.error (SystemExit(2))
    with pytest.raises(SystemExit) as exc_info:
        nc.parse_args(["--tiny", "--direction", "arbiter"])
    assert exc_info.value.code == 2

    # Server CSRF guard: foreign Origin -> 403, non-JSON Content-Type -> 415, localhost JSON -> 200
    srv = ChatServer(E.MockChatEngine(delay_s=0.0, direction="bi")).start()
    try:
        req_evil = urllib.request.Request(
            srv.url + "/api/clear", data=b"{}", method="POST",
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
        )
        with pytest.raises(urllib.error.HTTPError) as e_evil:
            urllib.request.urlopen(req_evil, timeout=10)
        assert e_evil.value.code == 403

        req_plain = urllib.request.Request(
            srv.url + "/api/clear", data=b"{}", method="POST",
            headers={"Content-Type": "text/plain"},
        )
        with pytest.raises(urllib.error.HTTPError) as e_plain:
            urllib.request.urlopen(req_plain, timeout=10)
        assert e_plain.value.code == 415

        req_ok = urllib.request.Request(
            srv.url + "/api/clear", data=b"{}", method="POST",
            headers={"Content-Type": "application/json", "Origin": f"http://localhost:{srv.port}"},
        )
        with urllib.request.urlopen(req_ok, timeout=10) as r_ok:
            assert r_ok.status == 200
    finally:
        srv.shutdown()

