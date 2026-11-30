"""Definitive partner-shift evaluation for 30B cross-tokenizer expert merging.

Answers "does merging the partner's experts genuinely change the reader's output toward the partner?"
independently of whether next-token CE improves (generalizing ``scripts/toy_partner_shift.py`` to
byte-level BPE 30B models with mean-donor and wrong-donor controls).

Measures three exact, complementary spaces in a streaming GPU-friendly pass (zero ``[N, V]`` storage):
1. **Native reader token space (131k vocab, zero bridge):**
   - ``js_shift`` = JS(merged, solo), ``js_mean_shift`` = JS(mean, solo), ``js_wrong_shift`` = JS(wrong, solo)
   - ``js_specificity`` = JS(merged, mean), ``js_dependence`` = JS(merged, wrong)
   - ``tv_shift`` = 0.5 * ||p_merged - p_solo||_1, ``top1_flip`` = P(argmax merged != argmax solo)
2. **Exact common next-byte space (256 bytes, on exact byte-aligned boundaries ``known == b""``):**
   - ``byte_attraction`` = JS(solo_b, partner_b) - JS(merged_b, partner_b)  (> 0: moved toward partner)
   - ``byte_mean_pull``  = JS(solo_b, partner_b) - JS(mean_b, partner_b)
   - ``byte_repulsion``  = JS(wrong_b, partner_b) - JS(solo_b, partner_b)
   - ``byte_toward``     = JS(wrong_b, partner_b) - JS(merged_b, partner_b) (= attraction + repulsion)
   - ``byte_net_attraction`` = byte_attraction - byte_mean_pull (donor-specific pull toward partner)
3. **Full multi-byte continuation compatibility (via ``vocab_bridge.MassTable``):**
   - ``compat(p) = sum_v p(v) * m_partner(v)``: probability a sampled reader token is byte-compatible
     with the partner's next token (even across multi-char BPE boundaries & partial UTF-8 bytes)
   - ``top1_compat``: whether reader's greedy top-1 token is byte-compatible with partner's top-1 token
   - ``top1_adopt_disagree``: on positions where solo top-1 disagrees with partner top-1, how often
     merging flips greedy top-1 to agree with partner top-1 (vs mean_donor and wrong_donor controls).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from blammoe.pilot import probe
from blammoe.pilot import vocab_bridge as vb

LN2 = math.log(2.0)


def js_bits(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Jensen-Shannon divergence in bits (``in [0, 1]``) along the last dimension."""
    pf = p.double().clamp_min(0.0)
    qf = q.double().clamp_min(0.0)
    m = 0.5 * (pf + qf)
    kl_pm = (pf * (torch.log(pf.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum(dim=-1)
    kl_qm = (qf * (torch.log(qf.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum(dim=-1)
    return (0.5 * (kl_pm + kl_qm) / LN2).clamp_min(0.0)


def first_byte_index(spell: list[bytes]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(byte_id [V], has_byte [V])`` mapping each non-empty token to its first byte 0..255."""
    bid = torch.zeros(len(spell), dtype=torch.long)
    has = torch.zeros(len(spell), dtype=torch.bool)
    for i, b in enumerate(spell):
        if b:
            bid[i] = b[0]
            has[i] = True
    return bid, has


def project_first_byte(probs: torch.Tensor, byte_id: torch.Tensor, has_byte: torch.Tensor) -> torch.Tensor:
    """Project token probabilities ``[B, V]`` onto exact 256-way next-byte probabilities ``[B, 256]``
    (renormalized over tokens that spell at least one byte)."""
    B = probs.shape[0]
    p_valid = probs.double() * has_byte.to(probs.device, dtype=torch.float64)[None, :]
    out = torch.zeros(B, 256, dtype=torch.float64, device=probs.device)
    idx = byte_id.to(probs.device)[None, :].expand(B, -1)
    out.scatter_add_(1, idx, p_valid)
    return out / out.sum(dim=-1, keepdim=True).clamp_min(1e-30)


def tokens_compatible(reader_bytes: bytes, known: bytes, donor_bytes: bytes) -> bool:
    """True when ``reader_bytes`` is byte-compatible with ``donor_bytes`` given ``known`` bytes
    already consumed by the reader beyond the donor state (non-empty continuation agreement)."""
    if not reader_bytes or not donor_bytes:
        return False
    if not donor_bytes.startswith(known):
        return False
    rem = donor_bytes[len(known):]
    if not rem:
        return False
    return reader_bytes.startswith(rem) or rem.startswith(reader_bytes)


class ShiftAccumulator:
    """Streaming accumulator computing native token-space, next-byte, and multi-byte compatibility
    shift metrics batch-by-batch without keeping ``[N, V]`` logits in memory."""

    def __init__(
        self,
        spell_r: list[bytes],
        spell_d: list[bytes],
        known: list[bytes],
        donor_top_ids: torch.Tensor,
        donor_top_probs: torch.Tensor,
        partner_byte_probs: torch.Tensor,
        mass_table: vb.MassTable,
    ):
        self.spell_r = spell_r
        self.spell_d = spell_d
        self.known = known
        self.donor_top1 = donor_top_ids[:, 0].tolist()
        self.partner_byte = partner_byte_probs.double()  # [N, 256]
        self.mass_table = mass_table
        self.byte_id_r, self.has_byte_r = first_byte_index(spell_r)
        self.aligned = [len(k) == 0 for k in known]
        self.offset = 0
        self.buf: dict[str, list[torch.Tensor]] = {
            k: [] for k in (
                "js_shift", "js_mean_shift", "js_wrong_shift",
                "js_specificity", "js_dependence", "tv_shift", "tv_mean_shift", "tv_wrong_shift",
                "top1_flip", "top1_diff_mean", "top1_diff_wrong",
                "byte_shift", "byte_solo_to_p", "byte_merged_to_p", "byte_mean_to_p", "byte_wrong_to_p",
                "byte_top1_solo_eq_p", "byte_top1_merged_eq_p", "byte_top1_mean_eq_p", "byte_top1_wrong_eq_p",
                "compat_solo", "compat_merged", "compat_mean", "compat_wrong",
                "top1_solo", "top1_merged", "top1_mean", "top1_wrong",
            )
        }

    @torch.no_grad()
    def update(
        self,
        logits_solo: torch.Tensor,
        logits_merged: torch.Tensor,
        logits_mean: torch.Tensor,
        logits_wrong: torch.Tensor,
    ) -> None:
        s0 = self.offset
        B = logits_solo.shape[0]
        s1 = s0 + B
        dev = logits_solo.device

        ps = F.softmax(logits_solo.float(), dim=-1)
        pm = F.softmax(logits_merged.float(), dim=-1)
        p0 = F.softmax(logits_mean.float(), dim=-1)
        pw = F.softmax(logits_wrong.float(), dim=-1)

        # 1) Native 131k-vocab token-space shifts
        self.buf["js_shift"].append(js_bits(pm, ps).cpu())
        self.buf["js_mean_shift"].append(js_bits(p0, ps).cpu())
        self.buf["js_wrong_shift"].append(js_bits(pw, ps).cpu())
        self.buf["js_specificity"].append(js_bits(pm, p0).cpu())
        self.buf["js_dependence"].append(js_bits(pm, pw).cpu())
        self.buf["tv_shift"].append((0.5 * (pm.double() - ps.double()).abs().sum(dim=-1)).cpu())
        self.buf["tv_mean_shift"].append((0.5 * (p0.double() - ps.double()).abs().sum(dim=-1)).cpu())
        self.buf["tv_wrong_shift"].append((0.5 * (pw.double() - ps.double()).abs().sum(dim=-1)).cpu())

        t_s = logits_solo.argmax(dim=-1).cpu()
        t_m = logits_merged.argmax(dim=-1).cpu()
        t_0 = logits_mean.argmax(dim=-1).cpu()
        t_w = logits_wrong.argmax(dim=-1).cpu()
        self.buf["top1_solo"].append(t_s)
        self.buf["top1_merged"].append(t_m)
        self.buf["top1_mean"].append(t_0)
        self.buf["top1_wrong"].append(t_w)
        self.buf["top1_flip"].append((t_m != t_s).double())
        self.buf["top1_diff_mean"].append((t_m != t_0).double())
        self.buf["top1_diff_wrong"].append((t_m != t_w).double())

        # 2) Exact 256-way common next-byte space
        bs = project_first_byte(ps, self.byte_id_r, self.has_byte_r)
        bm = project_first_byte(pm, self.byte_id_r, self.has_byte_r)
        b0 = project_first_byte(p0, self.byte_id_r, self.has_byte_r)
        bw = project_first_byte(pw, self.byte_id_r, self.has_byte_r)
        bp = self.partner_byte[s0:s1].to(dev)
        self.buf["byte_shift"].append(js_bits(bm, bs).cpu())
        self.buf["byte_solo_to_p"].append(js_bits(bs, bp).cpu())
        self.buf["byte_merged_to_p"].append(js_bits(bm, bp).cpu())
        self.buf["byte_mean_to_p"].append(js_bits(b0, bp).cpu())
        self.buf["byte_wrong_to_p"].append(js_bits(bw, bp).cpu())

        p_btop = bp.argmax(dim=-1)
        self.buf["byte_top1_solo_eq_p"].append((bs.argmax(dim=-1) == p_btop).double().cpu())
        self.buf["byte_top1_merged_eq_p"].append((bm.argmax(dim=-1) == p_btop).double().cpu())
        self.buf["byte_top1_mean_eq_p"].append((b0.argmax(dim=-1) == p_btop).double().cpu())
        self.buf["byte_top1_wrong_eq_p"].append((bw.argmax(dim=-1) == p_btop).double().cpu())

        # 3) Multi-byte continuation compatibility against Qwen's top-K via MassTable
        m_dense = self.mass_table.dense(s0, s1, device=dev).double()
        self.buf["compat_solo"].append((ps.double() * m_dense).sum(dim=-1).cpu())
        self.buf["compat_merged"].append((pm.double() * m_dense).sum(dim=-1).cpu())
        self.buf["compat_mean"].append((p0.double() * m_dense).sum(dim=-1).cpu())
        self.buf["compat_wrong"].append((pw.double() * m_dense).sum(dim=-1).cpu())

        self.offset = s1

    def finalize(
        self, sources: list[str], clusters: list[str], *, targets: list[int] | None = None
    ) -> tuple[dict, dict[str, torch.Tensor]]:
        """Compute pooled means, paired document-bootstrap CIs, top-1 partner adoption (including
        ``adopt_on_partner_wrong`` when ``targets`` are provided), and verdict."""
        raw = {k: torch.cat(v) for k, v in self.buf.items()}
        N = len(raw["js_shift"])
        assert N == len(sources) == len(clusters) == len(self.known)
        if targets is not None:
            assert len(targets) == N

        # Paired bootstrap helper (values are ALREADY in final units, NOT nats, so multiply by LN2 for seed_doc_bootstrap)
        def _bci(x: torch.Tensor, y: torch.Tensor, grp: list[str], keep: list[int] | None = None) -> dict:
            return probe.seed_doc_bootstrap((x * LN2)[None], (y * LN2)[None], grp, keep=keep)

        zeros = torch.zeros(N, dtype=torch.float64)
        aligned_idx = [i for i, a in enumerate(self.aligned) if a]

        # Top-1 byte-compatibility against Qwen's top-1 token
        ts_l, tm_l, t0_l, tw_l = (raw[k].tolist() for k in ("top1_solo", "top1_merged", "top1_mean", "top1_wrong"))
        c_solo = torch.tensor([float(tokens_compatible(self.spell_r[ts_l[i]], self.known[i], self.spell_d[self.donor_top1[i]])) for i in range(N)], dtype=torch.float64)
        c_merg = torch.tensor([float(tokens_compatible(self.spell_r[tm_l[i]], self.known[i], self.spell_d[self.donor_top1[i]])) for i in range(N)], dtype=torch.float64)
        c_mean = torch.tensor([float(tokens_compatible(self.spell_r[t0_l[i]], self.known[i], self.spell_d[self.donor_top1[i]])) for i in range(N)], dtype=torch.float64)
        c_wrng = torch.tensor([float(tokens_compatible(self.spell_r[tw_l[i]], self.known[i], self.spell_d[self.donor_top1[i]])) for i in range(N)], dtype=torch.float64)

        # Positions where donor top-1 is informative (compatible with known with non-empty remainder) AND solo disagrees
        informative = [
            i for i in range(N)
            if self.spell_d[self.donor_top1[i]].startswith(self.known[i])
            and len(self.spell_d[self.donor_top1[i]]) > len(self.known[i])
        ]
        disagree_idx = [i for i in informative if c_solo[i] == 0.0]
        # Disentangle "pulled toward partner" from "pulled toward truth": subset of disagree_idx
        # where the partner's top-1 prediction is WRONG relative to ground truth!
        pwrong_idx: list[int] = []
        if targets is not None:
            pwrong_idx = [
                i for i in disagree_idx
                if not tokens_compatible(self.spell_r[targets[i]], self.known[i], self.spell_d[self.donor_top1[i]])
            ]

        # Byte-space directional quantities on exact byte-aligned boundaries
        b_attr = raw["byte_solo_to_p"] - raw["byte_merged_to_p"]
        b_mpull = raw["byte_solo_to_p"] - raw["byte_mean_to_p"]
        b_repul = raw["byte_wrong_to_p"] - raw["byte_solo_to_p"]
        b_tow = raw["byte_wrong_to_p"] - raw["byte_merged_to_p"]

        byte_disagree = [i for i in aligned_idx if raw["byte_top1_solo_eq_p"][i] == 0.0]

        summary = {
            "n": N,
            "n_sources": len(set(sources)),
            "n_byte_aligned": len(aligned_idx),
            "n_informative_top1": len(informative),
            "n_disagree_top1": len(disagree_idx),
            "token_space": {
                "js_shift": _bci(raw["js_shift"], zeros, sources),
                "js_mean_shift": _bci(raw["js_mean_shift"], zeros, sources),
                "js_wrong_shift": _bci(raw["js_wrong_shift"], zeros, clusters),
                "js_specificity_vs_mean": _bci(raw["js_specificity"], zeros, sources),
                "js_dependence_vs_wrong": _bci(raw["js_dependence"], zeros, clusters),
                "tv_shift": _bci(raw["tv_shift"], zeros, sources),
                "top1_flip": _bci(raw["top1_flip"], zeros, sources),
                "top1_diff_mean": _bci(raw["top1_diff_mean"], zeros, sources),
                "top1_diff_wrong": _bci(raw["top1_diff_wrong"], zeros, clusters),
            },
            "byte_space": {
                "byte_shift": _bci(raw["byte_shift"], zeros, sources, keep=aligned_idx),
                "attraction": _bci(b_attr, zeros, sources, keep=aligned_idx),
                "mean_pull": _bci(b_mpull, zeros, sources, keep=aligned_idx),
                "net_attraction_vs_mean": _bci(b_attr, b_mpull, sources, keep=aligned_idx),
                "repulsion": _bci(b_repul, zeros, clusters, keep=aligned_idx),
                "toward_vs_wrong": _bci(b_tow, zeros, clusters, keep=aligned_idx),
                "top1_byte_agree_solo": float(raw["byte_top1_solo_eq_p"][aligned_idx].mean()) if aligned_idx else None,
                "top1_byte_agree_merged": float(raw["byte_top1_merged_eq_p"][aligned_idx].mean()) if aligned_idx else None,
                "top1_byte_adopt_on_disagree": _bci(raw["byte_top1_merged_eq_p"], raw["byte_top1_mean_eq_p"], sources, keep=byte_disagree) if byte_disagree else None,
            },
            "continuation_compat": {
                "compat_solo": float(raw["compat_solo"].mean()),
                "compat_merged": float(raw["compat_merged"].mean()),
                "compat_mean": float(raw["compat_mean"].mean()),
                "compat_wrong": float(raw["compat_wrong"].mean()),
                "gain_vs_solo": _bci(raw["compat_merged"], raw["compat_solo"], sources),
                "gain_vs_mean": _bci(raw["compat_merged"], raw["compat_mean"], sources),
                "gain_vs_wrong": _bci(raw["compat_merged"], raw["compat_wrong"], clusters),
                "top1_compat_solo": float(c_solo[informative].mean()) if informative else None,
                "top1_compat_merged": float(c_merg[informative].mean()) if informative else None,
                "top1_compat_mean": float(c_mean[informative].mean()) if informative else None,
                "top1_compat_wrong": float(c_wrng[informative].mean()) if informative else None,
                "top1_compat_gain_vs_solo": _bci(c_merg, c_solo, sources, keep=informative) if informative else None,
                "top1_compat_gain_vs_mean": _bci(c_merg, c_mean, sources, keep=informative) if informative else None,
                "top1_adopt_on_disagree_merged": float(c_merg[disagree_idx].mean()) if disagree_idx else None,
                "top1_adopt_on_disagree_mean": float(c_mean[disagree_idx].mean()) if disagree_idx else None,
                "top1_adopt_on_disagree_wrong": float(c_wrng[disagree_idx].mean()) if disagree_idx else None,
                "top1_adopt_diff_vs_mean": _bci(c_merg, c_mean, sources, keep=disagree_idx) if disagree_idx else None,
                "top1_adopt_diff_vs_wrong": _bci(c_merg, c_wrng, clusters, keep=disagree_idx) if disagree_idx else None,
                "n_partner_wrong_disagree": len(pwrong_idx) if targets is not None else None,
                "adopt_on_partner_wrong_merged": float(c_merg[pwrong_idx].mean()) if pwrong_idx else None,
                "adopt_on_partner_wrong_mean": float(c_mean[pwrong_idx].mean()) if pwrong_idx else None,
                "adopt_on_partner_wrong_wrong": float(c_wrng[pwrong_idx].mean()) if pwrong_idx else None,
                "adopt_on_partner_wrong_diff_vs_mean": _bci(c_merg, c_mean, sources, keep=pwrong_idx) if pwrong_idx else None,
                "adopt_on_partner_wrong_diff_vs_wrong": _bci(c_merg, c_wrng, clusters, keep=pwrong_idx) if pwrong_idx else None,
            },
        }
        # Objective pass/fail verdict (strict 95% CI > 0 on all 3 independent criteria):
        # Note: raw sum_v p(v)*m(v) vs solo can dip when merging sharpens mass away from generic
        # 1-byte UTF-8 prefix tokens (whose m(v) sums over thousands of 3-byte chars) toward
        # specific multi-byte words; so directional pull uses unbiased 256-byte JS attraction
        # (both raw and net of mean_donor), discrete top-1 continuation compatibility gain vs solo,
        # top-1 partner adoption on solo-disagreement tokens vs mean_donor, and MassTable gain vs mean.
        v_changed = summary["token_space"]["js_shift"]["lo"] > 0 and summary["token_space"]["top1_flip"]["lo"] > 0
        v_specific = (
            summary["token_space"]["js_specificity_vs_mean"]["lo"] > 0
            and summary["continuation_compat"]["gain_vs_mean"]["lo"] > 0
        )
        v_toward = (
            summary["byte_space"]["attraction"]["lo"] > 0
            and summary["byte_space"]["net_attraction_vs_mean"]["lo"] > 0
            and (summary["continuation_compat"]["top1_compat_gain_vs_solo"] is not None
                 and summary["continuation_compat"]["top1_compat_gain_vs_solo"]["lo"] > 0)
            and (summary["continuation_compat"]["top1_adopt_diff_vs_mean"] is not None
                 and summary["continuation_compat"]["top1_adopt_diff_vs_mean"]["lo"] > 0)
        )
        summary["verdict"] = {
            "output_changed": v_changed,
            "partner_specific": v_specific,
            "pulled_toward_partner": v_toward,
            "DEFINITIVE_PARTNER_SHIFT": bool(v_changed and v_specific and v_toward),
        }
        return summary, raw
