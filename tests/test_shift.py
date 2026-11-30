"""Unit tests for blammoe/pilot/shift.py (definitive cross-tokenizer partner-shift evaluation).

Verifies on synthetic cross-tokenizer vocabularies (multi-byte UTF-8 + partial bytes):
1. Identity (no change) -> DEFINITIVE_PARTNER_SHIFT is False.
2. Random noise perturbation (changes output, not toward partner) -> output_changed True,
   pulled_toward_partner False, DEFINITIVE_PARTNER_SHIFT False.
3. Constant domain bias (merged == mean) -> partner_specific False, DEFINITIVE_PARTNER_SHIFT False.
4. Genuine partner-directed merge -> output_changed, partner_specific, pulled_toward_partner, and
   DEFINITIVE_PARTNER_SHIFT are all True with streaming mini-batch parity < 1e-12.
"""
import torch

from blammoe.pilot import shift
from blammoe.pilot import vocab_bridge as vb


def _setup_synthetic(seed: int = 0):
    # Reader vocab (10 tokens, including multi-byte Chinese & ASCII prefixes) and different Donor vocab (8 tokens)
    spell_r = [b"", b"a", b"ab", b"b", b"c", b"\xe4\xb8\xad", b"\xe4\xb8\xad\xe5\x9b\xbd", b"\xe5\x9b\xbd", b"\xe4\xb8", b"d"]
    spell_d = [b"", b"ab", b"bc", b"cd", b"\xe4\xb8\xad\xe5\x9b\xbd", b"\xe5\x9b\xbd\xe5\xae\xb6", b"a", b"d"]
    N = 64
    sources = [f"doc{i // 4}" for i in range(N)]
    clusters = [f"pair{i // 8}" for i in range(N)]
    known = [b"" if i % 5 != 0 else b"\xe4\xb8" for i in range(N)]  # 80% byte-aligned, 20% partial UTF-8

    g = torch.Generator().manual_seed(seed)
    # Build sharp donor predictions rotating over distinct informative tokens
    donor_probs = torch.full((N, len(spell_d)), 0.01)
    partner_choice = [1 + (i % (len(spell_d) - 1)) for i in range(N)]
    for i, c in enumerate(partner_choice):
        if known[i] == b"\xe4\xb8":
            c = 4  # b"\xe4\xb8\xad\xe5\x9b\xbd" starts with b"\xe4\xb8"
            partner_choice[i] = c
        donor_probs[i, c] = 0.85
    donor_probs = donor_probs / donor_probs.sum(-1, keepdim=True)
    top_p, top_i = donor_probs.topk(len(spell_d), dim=-1)

    trie = vb.ByteTrie(spell_r)
    items = []
    for i in range(N):
        dlist = [(spell_d[int(top_i[i, k])], float(top_p[i, k])) for k in range(top_i.shape[1])]
        items.append(vb.compatible_mass(trie, dlist, known[i]))
    table = vb.MassTable(trie, items)

    bid_d, has_d = shift.first_byte_index(spell_d)
    p_byte = shift.project_first_byte(donor_probs, bid_d, has_d)

    # Solo reader logits prefer a DIFFERENT token than the partner on most positions
    l_solo = torch.randn(N, len(spell_r), generator=g) * 0.5
    for i in range(N):
        l_solo[i, 3 if (i % 2 == 0) else 9] += 2.5
    return spell_r, spell_d, known, top_i, top_p, p_byte, table, l_solo, sources, clusters


def _run_acc(args, l_solo, l_merged, l_mean, l_wrong, batch: int = 64, targets: list[int] | None = None):
    spell_r, spell_d, known, top_i, top_p, p_byte, table, _, sources, clusters = args
    acc = shift.ShiftAccumulator(spell_r, spell_d, known, top_i, top_p, p_byte, table)
    for s in range(0, len(l_solo), batch):
        acc.update(l_solo[s:s + batch], l_merged[s:s + batch], l_mean[s:s + batch], l_wrong[s:s + batch])
    return acc.finalize(sources, clusters, targets=targets)


def test_shift_controls_reject_identity_noise_and_constant_bias():
    args = _setup_synthetic(0)
    l_solo = args[7]
    g = torch.Generator().manual_seed(1)

    # 1) Identity: nothing changed
    s_id, _ = _run_acc(args, l_solo, l_solo, l_solo, l_solo)
    assert s_id["token_space"]["js_shift"]["diff"] == 0.0
    assert s_id["verdict"]["output_changed"] is False
    assert s_id["verdict"]["DEFINITIVE_PARTNER_SHIFT"] is False

    # 2) Random noise: changes output, does NOT move toward partner
    l_noise = l_solo + torch.randn(l_solo.shape, generator=g) * 2.0
    l_wr = l_solo + torch.randn(l_solo.shape, generator=g) * 2.0
    s_no, _ = _run_acc(args, l_solo, l_noise, l_solo, l_wr)
    assert s_no["verdict"]["output_changed"] is True
    assert s_no["verdict"]["pulled_toward_partner"] is False
    assert s_no["verdict"]["DEFINITIVE_PARTNER_SHIFT"] is False

    # 3) Constant domain shift (merged == mean): changes output, NOT partner-specific
    bias = torch.zeros(1, l_solo.shape[-1])
    bias[0, 5] = 4.0
    s_bi, _ = _run_acc(args, l_solo, l_solo + bias, l_solo + bias, l_solo + bias)
    assert s_bi["verdict"]["output_changed"] is True
    assert s_bi["verdict"]["partner_specific"] is False
    assert s_bi["verdict"]["DEFINITIVE_PARTNER_SHIFT"] is False


def test_shift_detects_true_partner_pull_and_matches_streaming_batches():
    args = _setup_synthetic(2)
    table, l_solo = args[6], args[7]
    m_all = table.dense(0, len(l_solo))
    # True partner-directed shift: nudge logits toward partner-compatible tokens
    l_merged = l_solo + 3.0 * torch.log(m_all + 0.05)
    # Constant mean-donor bias
    l_mean = l_solo + 0.5 * torch.log(m_all.mean(0, keepdim=True) + 0.05)
    # Wrong-document partner shift
    l_wrong = l_solo + 3.0 * torch.log(m_all.roll(16, dims=0) + 0.05)

    # Pick targets that disagree with the partner on most positions so adopt_on_partner_wrong is exercised
    targets = [3 if (i % 2 == 0) else 9 for i in range(len(l_solo))]
    s_full, raw_full = _run_acc(args, l_solo, l_merged, l_mean, l_wrong, batch=64, targets=targets)
    s_mini, raw_mini = _run_acc(args, l_solo, l_merged, l_mean, l_wrong, batch=13, targets=targets)

    for k in raw_full:
        assert torch.allclose(raw_full[k].double(), raw_mini[k].double(), atol=1e-12), k
    assert s_full["verdict"]["output_changed"] is True
    assert s_full["verdict"]["partner_specific"] is True
    assert s_full["verdict"]["pulled_toward_partner"] is True
    assert s_full["verdict"]["DEFINITIVE_PARTNER_SHIFT"] is True
    assert s_full["byte_space"]["attraction"]["lo"] > 0.05
    assert s_full["byte_space"]["net_attraction_vs_mean"]["lo"] > 0.05
    assert s_full["continuation_compat"]["top1_adopt_on_disagree_merged"] > 0.5
    assert s_full["continuation_compat"]["top1_adopt_on_disagree_merged"] > s_full["continuation_compat"]["top1_adopt_on_disagree_mean"] + 0.4
    assert s_full["continuation_compat"]["n_partner_wrong_disagree"] > 20
    assert s_full["continuation_compat"]["adopt_on_partner_wrong_diff_vs_mean"]["lo"] > 0.3
