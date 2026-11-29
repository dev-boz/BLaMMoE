"""One-way toy fusion with stale or fresh partner states (blammoe/toy/fresh.py)."""
import torch

from blammoe.toy.batching import make_batch
from blammoe.toy.corpus import Sample
from blammoe.toy.fresh import _recorded, partner_states, read_forward
from blammoe.toy.fused import NEVER, FusedPair, run_pair
from test_toy import setup_pair

TEXTS = ["the quick brown fox jumps over 12 lazy dogs, twice.", "def f(x):\n    return x + 1  # add one to x"]


def pair_and_samples(gate: float = 0.9):
    _, ta, tb, A, B = setup_pair()
    pair = FusedPair(A, B, [0, 1], d_bus=8, n_heads=2, signal="experts", rel_pos=True, safe_mask=True).double()
    pair.start_gates(gate, 0.0)  # A's readers open, B's shut: B's states are those of B alone
    torch.manual_seed(0)
    for lk in pair.links.values():  # zero-initialised by design; give the readers something to add
        torch.nn.init.normal_(lk.rx_a.out.weight, std=0.5)
        torch.nn.init.normal_(lk.rx_a.rel.weight, std=0.5)
    return pair, ta, tb, [Sample(text=t, blind=t, kind="prose") for t in TEXTS]


def test_stale_states_reproduce_the_fused_pair_one_way():
    pair, ta, tb, samples = pair_and_samples()
    ba, bb = make_batch(samples, ta, 128), make_batch(samples, tb, 128)
    with torch.no_grad():
        want, _ = run_pair(pair, ba, bb)
        st = partner_states(pair.B, tb, samples, [0, 1], 128, "stale", "cpu")
        got = read_forward(pair, ba, st)
        solo = read_forward(pair, ba, st, disabled=frozenset({0, 1}))
    assert torch.allclose(got, want, atol=1e-10)
    assert torch.allclose(solo, pair.A(ba.ids), atol=1e-10) and not torch.allclose(got, solo, atol=1e-3)


def test_fresh_states_are_the_partner_run_on_each_prefix():
    pair, ta, tb, samples = pair_and_samples()
    st = partner_states(pair.B, tb, samples, [0, 1], 128, "fresh", "cpu", chunk=7)
    assert st.ends.shape == (2, len(TEXTS[0]))
    for n, text in enumerate(TEXTS):
        assert st.ends[n, :len(text)].tolist() == list(range(1, len(text) + 1))
        assert (st.ends[n, len(text):] == NEVER).all()
        for p in (1, 2, 9, len(text) // 2, len(text)):
            ids = torch.tensor([tb.encode(text[:p])[0]])
            with torch.no_grad():
                rec = _recorded(pair.B, ids, [0, 1])
            for l in (0, 1):
                assert torch.allclose(st.slots[l][n, p - 1], rec[l][0][0, -1], atol=1e-12)
                assert torch.equal(st.idx[l][n, p - 1], rec[l][1][0, -1])


def test_reader_logits_do_not_depend_on_unread_text():
    """CLAUDE.md rule 7 for both modes, in float64: changing the text after char q leaves A's logits at
    every position that has read at most q chars unchanged (A is char-level: position i has read i + 1)."""
    pair, ta, tb, _ = pair_and_samples()
    base = "the fox said: abcdefg hijk 12345 and then some more text here"
    for q in (5, 14, 15, 22, 30):
        other = base[:q] + "XY zebra-9 qq" + base[q + 13:]
        pair_s = [Sample(text=t, blind=t, kind="prose") for t in (base, other)]
        ba = make_batch(pair_s, ta, 128)
        for mode in ("stale", "fresh"):
            with torch.no_grad():
                out = read_forward(pair, ba, partner_states(pair.B, tb, pair_s, [0, 1], 128, mode, "cpu"))
            assert torch.allclose(out[0, :q], out[1, :q], atol=1e-10), (mode, q)
            assert not torch.allclose(out[0, q:], out[1, q:], atol=1e-6)


def test_fresh_reader_sees_more_than_stale():
    """The freshest readable entry: under fresh every position can read a state that has read all its
    chars; under stale a letter run stays unreadable until the char after it."""
    pair, ta, tb, samples = pair_and_samples()
    ba = make_batch(samples, ta, 128)
    reader = torch.tensor([[e for _, e in off] for off in [ba.offsets[0]]])
    fresh = partner_states(pair.B, tb, samples, [0, 1], 128, "fresh", "cpu").ends[:1]
    stale = partner_states(pair.B, tb, samples, [0, 1], 128, "stale", "cpu").ends[:1]
    newest = lambda w: torch.where(w[:, None, :] <= reader[:, :, None], w[:, None, :], torch.zeros(())).max(-1).values  # noqa: E731
    lag_f, lag_s = reader - newest(fresh.double()), reader - newest(stale.double())
    assert (lag_f == 0).all() and (lag_s >= 0).all() and lag_s.max() >= 3


def test_stale_mode_tracks_true_token_ends_for_rel_pos():
    """Regression (Gemini #10): stale PartnerStates records both closed ends (for causality mask) and
    true token ends (for char_distance_buckets when rel_ends=='token'), matching FusedPair, while
    preserving legacy default rel_ends=='closed'."""
    _, ta, tb, A, B = setup_pair()
    samples = [Sample(text=t, blind=t, kind="prose") for t in TEXTS]
    ba, bb = make_batch(samples, ta, 128), make_batch(samples, tb, 128)
    for rel_ends in ("closed", "token"):
        pair = FusedPair(A, B, [0, 1], d_bus=8, n_heads=2, signal="experts", rel_pos=True,
                         safe_mask=True, rel_ends=rel_ends).double()
        pair.start_gates(0.9, 0.0)
        torch.manual_seed(0)
        for lk in pair.links.values():
            torch.nn.init.normal_(lk.rx_a.out.weight, std=0.5)
            torch.nn.init.normal_(lk.rx_a.rel.weight, std=0.5)
        st = partner_states(pair.B, tb, samples, [0, 1], 128, "stale", "cpu")
        assert st.token_ends is not None and not torch.equal(st.token_ends, st.ends)
        with torch.no_grad():
            want, _ = run_pair(pair, ba, bb)
            got = read_forward(pair, ba, st)
        assert torch.allclose(got, want, atol=1e-10)
