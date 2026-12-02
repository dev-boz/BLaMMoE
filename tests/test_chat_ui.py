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
"""
from __future__ import annotations

import json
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
from blammoe.chat.telemetry import BridgeTelemetryCollector, ExpertTelemetryCollector, ExpertUsage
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
