from __future__ import annotations

import math
from typing import Any, Literal

from gene_editing.fetch_variant_sequence import (
    AA_3LETTER,
    reverse_complement,
    translate_codon,
)

# Sugimoto et al. (1995) RNA/DNA nearest-neighbor thermodynamic parameters.
# Keys are 5'->3' RNA dinucleotides paired with their complementary 3'->5' DNA.
# Values are (dH kcal/mol, dS cal/(mol*K)).
_SUGIMOTO_RNA_DNA_NN: dict[str, tuple[float, float]] = {
    "AA": (-7.8, -21.9),
    "AC": (-5.9, -12.3),
    "AG": (-9.1, -23.5),
    "AU": (-8.3, -23.9),
    "CA": (-9.0, -26.1),
    "CC": (-9.3, -23.2),
    "CG": (-16.3, -47.1),
    "CU": (-7.0, -19.7),
    "GA": (-5.5, -13.5),
    "GC": (-8.0, -17.1),
    "GG": (-12.8, -31.9),
    "GU": (-7.8, -21.6),
    "UA": (-7.8, -23.2),
    "UC": (-8.6, -22.9),
    "UG": (-10.4, -28.4),
    "UU": (-11.5, -36.4),
}
_SUGIMOTO_INIT_DH = 1.9
_SUGIMOTO_INIT_DS = -3.9
_GAS_CONSTANT_CAL = 1.98720425864083

# Hsu et al. (Nat Biotechnol 2013) exact 20-position MIT mismatch weights
# ordered PAM-distal (index 0, pos 1) -> PAM-proximal (index 19, pos 20).
_MIT_WEIGHTS: tuple[float, ...] = (
    0.0,
    0.0,
    0.014,
    0.0,
    0.0,
    0.395,
    0.317,
    0.0,
    0.389,
    0.079,
    0.445,
    0.508,
    0.613,
    0.851,
    0.732,
    0.828,
    0.615,
    0.804,
    0.685,
    0.583,
)

# Doench et al. (Nat Biotechnol 2016) exact SpCas9 PAM weights (positions 2-3 of NGG).
SPCAS9_CFD_PAM_WEIGHTS: dict[str, float] = {
    "GG": 1.0,
    "AG": 0.259259259,
    "CG": 0.107142857,
    "GA": 0.069444444,
    "TG": 0.038961039,
    "GC": 0.022222222,
    "GT": 0.016129032,
}


# Walton et al. (Science 2020) SpRY relative PAM activity tier weights.
def spry_pam_weight(pam_3nt: str) -> float:
    pam = pam_3nt.upper()
    if len(pam) != 3:
        return 0.0
    p2, p3 = pam[1], pam[2]
    if p2 == "G":
        return 1.0 if p3 == "G" else 0.85
    if p2 == "A":
        return 0.72
    return 0.35


# Approximate position-specific CFD mismatch weights calibrated to Doench 2016 trends:
# PAM-distal (1-8) more tolerant; PAM-proximal seed (11-20) stricter; rG:dT & rU:dG
# wobble pairs retain highest cleavage activity.
_CFD_POS_RETENTION: tuple[float, ...] = (
    0.86,
    0.84,
    0.82,
    0.80,
    0.78,
    0.75,
    0.72,
    0.70,
    0.68,
    0.65,
    0.58,
    0.52,
    0.48,
    0.45,
    0.42,
    0.38,
    0.35,
    0.32,
    0.30,
    0.28,
)
_CFD_MISMATCH_PAIR_FACTOR: dict[str, float] = {
    "rG:dT": 1.00,
    "rU:dG": 0.82,
    "rA:dC": 0.65,
    "rC:dA": 0.55,
    "rG:dA": 0.60,
    "rA:dG": 0.45,
    "rU:dC": 0.50,
    "rC:dT": 0.45,
    "rA:dA": 0.35,
    "rG:dG": 0.30,
    "rU:dT": 0.40,
    "rC:dC": 0.25,
}
_DNA_COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}

# Richter et al. (Nat Biotechnol 2020) ABE8e editing-window relative activity weights.
_ABE8E_WINDOW_WEIGHTS: dict[int, float] = {
    3: 0.35,
    4: 0.72,
    5: 0.95,
    6: 1.00,
    7: 0.92,
    8: 0.78,
    9: 0.45,
    10: 0.20,
}

# Standard tevopreQ1 3' structural motif (Nelson et al., Nat Biotechnol 2022)
# and a clean 8-nt non-complementary linker for epegRNA stability.
TEVOPREQ1_MOTIF = "CGCGGTTCTATCTAGTTACGCGTTAAACCAACTAGAA"
EPEGRNA_DEFAULT_LINKER = "CTAGATCA"


def gc_fraction(seq: str) -> float:
    upper = seq.upper()
    if not upper:
        return 0.0
    gc = sum(1 for base in upper if base in {"G", "C"})
    return gc / len(upper)


def max_homopolymer_run(seq: str) -> int:
    upper = seq.upper()
    if not upper:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(upper)):
        if upper[i] == upper[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def has_u6_terminator(seq: str) -> bool:
    return "TTTT" in seq.upper()


def max_self_complementarity(seq1: str, seq2: str | None = None) -> int:
    """Return the length of the longest contiguous Watson-Crick stem."""
    a = seq1.upper()
    b_rc = reverse_complement(seq1.upper() if seq2 is None else seq2.upper())
    best = 0
    for i in range(len(a)):
        for j in range(len(b_rc)):
            k = 0
            while i + k < len(a) and j + k < len(b_rc) and a[i + k] == b_rc[j + k]:
                k += 1
            if k > best:
                best = k
    return best


def calc_pbs_tm_celsius(
    pbs_rna_5to3_dna_alpha: str,
    na_molar: float = 0.15,
    oligo_molar: float = 2.5e-7,
) -> float:
    """Calculate RNA:DNA PBS melting temperature (C) via Sugimoto (1995) NN params."""
    rna = pbs_rna_5to3_dna_alpha.upper().replace("T", "U")
    if len(rna) < 2:
        raise ValueError(
            f"PBS sequence too short for NN Tm: {pbs_rna_5to3_dna_alpha!r}"
        )
    dh = _SUGIMOTO_INIT_DH
    ds = _SUGIMOTO_INIT_DS
    for i in range(len(rna) - 1):
        dinuc = rna[i : i + 2]
        if dinuc not in _SUGIMOTO_RNA_DNA_NN:
            raise ValueError(f"Invalid RNA dinucleotide {dinuc!r} in PBS {rna!r}")
        step_dh, step_ds = _SUGIMOTO_RNA_DNA_NN[dinuc]
        dh += step_dh
        ds += step_ds
    ds_salt = ds + 0.368 * (len(rna) - 1) * math.log(na_molar)
    tm_k = (dh * 1000.0) / (ds_salt + _GAS_CONSTANT_CAL * math.log(oligo_molar / 4.0))
    return tm_k - 273.15


def mit_site_score(spacer_20nt: str, target_20nt: str) -> float:
    """Exact Hsu et al. (2013) MIT off-target site score in [0, 1]."""
    sp = spacer_20nt.upper()
    tg = target_20nt.upper()
    if len(sp) != 20 or len(tg) != 20:
        raise ValueError(
            f"MIT score requires 20-nt inputs, got {len(sp)} and {len(tg)}"
        )
    mm_positions = [i for i in range(20) if sp[i] != tg[i]]
    if not mm_positions:
        return 1.0
    n_mm = len(mm_positions)
    term1 = 1.0
    for idx in mm_positions:
        term1 *= 1.0 - _MIT_WEIGHTS[idx]
    if n_mm == 1:
        term2 = 1.0
    else:
        mean_dist = (mm_positions[-1] - mm_positions[0]) / (n_mm - 1)
        term2 = 1.0 / ((((19.0 - mean_dist) / 19.0) * 4.0) + 1.0)
    term3 = 1.0 / (n_mm * n_mm)
    return term1 * term2 * term3


def cfd_site_score(
    spacer_20nt: str,
    target_20nt: str,
    pam_3nt: str,
    editor: Literal["spcas9", "spry"],
) -> float:
    """CFD-style off-target site score in [0, 1] using published PAM weights."""
    sp = spacer_20nt.upper()
    tg = target_20nt.upper()
    pam = pam_3nt.upper()
    if len(sp) != 20 or len(tg) != 20 or len(pam) != 3:
        raise ValueError("CFD score requires 20-nt spacer/target and 3-nt PAM")
    if editor == "spcas9":
        score = SPCAS9_CFD_PAM_WEIGHTS.get(pam[1:], 0.0)
    else:
        score = spry_pam_weight(pam)
    if score == 0.0:
        return 0.0

    for i in range(20):
        if sp[i] == tg[i]:
            continue
        rna_base = "U" if sp[i] == "T" else sp[i]
        dna_comp = _DNA_COMP.get(tg[i], "")
        pair_key = f"r{rna_base}:d{dna_comp}"
        pair_factor = _CFD_MISMATCH_PAIR_FACTOR.get(pair_key, 0.35)
        score *= min(1.0, _CFD_POS_RETENTION[i] * pair_factor / 0.55)
    return score


def aggregate_specificity_score(site_scores_0_to_1: list[float]) -> float:
    """CRISPOR/Benchling 0-100 specificity score: 100 / (1 + sum(site_scores))."""
    return 100.0 / (1.0 + sum(site_scores_0_to_1))


def has_abe_window_adenine(
    target_20nt: str,
    window_start_1based: int = 4,
    window_end_1based: int = 9,
) -> bool:
    tg = target_20nt.upper()
    return "A" in tg[window_start_1based - 1 : window_end_1based]


def score_abe_guide(guide: dict[str, Any]) -> dict[str, Any]:
    """Compute transparent 0-100 ABE8e efficiency + biophysics score for a guide."""
    spacer = str(guide["spacer_20nt"]).upper()
    pam = str(guide["pam"]).upper()
    target_pos = int(guide["target_pos_in_spacer"])

    win_weight = _ABE8E_WINDOW_WEIGHTS.get(target_pos, 0.1)
    pam_weight = spry_pam_weight(pam)

    # TadA-8e prefers a 5' pyrimidine (C/T) immediately before the target A.
    flank_5p = spacer[target_pos - 2] if target_pos >= 2 else ""
    motif_factor = 1.0 if flank_5p in {"C", "T"} else 0.90

    gc = gc_fraction(spacer)
    if 0.40 <= gc <= 0.60:
        gc_factor = 1.0
    elif 0.30 <= gc <= 0.70:
        gc_factor = 0.85
    else:
        gc_factor = 0.65

    max_run = max_homopolymer_run(spacer)
    if max_run >= 6:
        homopoly_factor = 0.72
    elif max_run == 5:
        homopoly_factor = 0.82
    elif max_run == 4:
        homopoly_factor = 0.92
    else:
        homopoly_factor = 1.0

    bystanders = guide.get("bystanders_3_10", [])
    bystander_penalty = 1.0
    splice_warning = False
    for b in bystanders:
        conseq = str(b.get("consequence", ""))
        bpos = int(b["protospacer_pos"])
        dist = b.get("dist_to_exon_bp")
        if bpos <= 8 and conseq in {"missense", "nonsense", "stop_loss"}:
            bystander_penalty *= 0.40
        elif conseq == "splice_region" or (dist is not None and int(dist) <= 2):
            bystander_penalty *= 0.25
            splice_warning = True
        elif conseq == "intronic" and dist is not None and int(dist) <= 4:
            # Polypyrimidine tract (-3/-4 bp upstream of Exon 7 AG acceptor)
            bystander_penalty *= 0.92

    u6_term = has_u6_terminator(spacer)
    u6_factor = 0.60 if u6_term else 1.0

    raw_lnp_score = (
        100.0
        * win_weight
        * pam_weight
        * motif_factor
        * gc_factor
        * homopoly_factor
        * bystander_penalty
    )
    raw_u6_score = raw_lnp_score * u6_factor

    return {
        "spacer_20nt": spacer,
        "pam": pam,
        "pam_class": guide["pam_class"],
        "target_pos_in_spacer": target_pos,
        "flank_5p_base": flank_5p,
        "gc_content": round(gc, 4),
        "max_homopolymer_run": max_run,
        "u6_safe": not u6_term,
        "splice_acceptor_warning": splice_warning,
        "bystander_count_3_10": len(bystanders),
        "predicted_efficiency_lnp": round(raw_lnp_score, 2),
        "predicted_efficiency_u6": round(raw_u6_score, 2),
        "score_breakdown": {
            "window_weight": round(win_weight, 3),
            "pam_weight": round(pam_weight, 3),
            "motif_factor": round(motif_factor, 3),
            "gc_factor": round(gc_factor, 3),
            "homopolymer_factor": round(homopoly_factor, 3),
            "bystander_penalty": round(bystander_penalty, 3),
            "u6_factor": round(u6_factor, 3),
        },
    }


def _score_pe_candidate(
    spacer: str,
    pbs: str,
    rtt: str,
    edit_offset_nt: int,
    pam_disrupted: bool,
    silent_pam_edit: bool,
) -> tuple[float, float, dict[str, Any]]:
    tm = calc_pbs_tm_celsius(pbs)
    pbs_gc = gc_fraction(pbs)
    rtt_len = len(rtt)
    post_edit_homology = rtt_len - edit_offset_nt
    rtt_first_is_c = rtt[0] == "C"
    u6_safe = not has_u6_terminator(spacer + rtt + pbs)
    spacer_ext_comp = max_self_complementarity(spacer, rtt + pbs)
    ext_homopoly = max_homopolymer_run(rtt + pbs)

    # PBS Tm optimum for PEmax: 37-45 C
    if 37.0 <= tm <= 45.0:
        tm_factor = 1.0
    else:
        dist = min(abs(tm - 37.0), abs(tm - 45.0))
        tm_factor = max(0.55, 1.0 - 0.03 * dist)

    # PBS GC optimum: 40-60%
    if 0.40 <= pbs_gc <= 0.60:
        pbs_gc_factor = 1.0
    else:
        dist_gc = min(abs(pbs_gc - 0.40), abs(pbs_gc - 0.60))
        pbs_gc_factor = max(0.65, 1.0 - 1.5 * dist_gc)

    # Post-edit homology arm >= 6 nt strongly preferred (ideal 7-11 nt)
    if 7 <= post_edit_homology <= 11:
        hom_factor = 1.0
    elif post_edit_homology == 6:
        hom_factor = 0.90
    elif post_edit_homology > 11:
        hom_factor = 0.94
    else:
        hom_factor = 0.65

    # Anzalone/DeepPrime rule: avoid 5'-C on RTT (scaffold G pairing inhibits RT)
    rtt_5p_factor = 0.62 if rtt_first_is_c else 1.0

    # Silent PAM disruption prevents Cas9 re-nicking & dramatically boosts PE yields
    pam_bonus = 1.18 if pam_disrupted else 0.92
    # Slight caution discount for editing c.942 at +2 of Exon 7 splice acceptor
    splice_factor = 0.93 if silent_pam_edit else 1.0

    # Penalize strong spacer <-> extension annealing
    if spacer_ext_comp >= 8:
        comp_factor = 0.72
    elif spacer_ext_comp >= 6:
        comp_factor = 0.88
    else:
        comp_factor = 1.0

    homopoly_factor = 0.88 if ext_homopoly >= 5 else 1.0

    # Baseline calibrated to PEmax + epegRNA (tevopreQ1) typical peak (~65) vs ABE8e
    lnp_score = min(
        100.0,
        72.0
        * tm_factor
        * pbs_gc_factor
        * hom_factor
        * rtt_5p_factor
        * pam_bonus
        * splice_factor
        * comp_factor
        * homopoly_factor,
    )
    u6_score = lnp_score * (1.0 if u6_safe else 0.45)

    meta = {
        "pbs_tm_celsius": round(tm, 2),
        "pbs_gc": round(pbs_gc, 4),
        "post_edit_homology_nt": post_edit_homology,
        "rtt_starts_with_c": rtt_first_is_c,
        "u6_safe": u6_safe,
        "max_spacer_extension_comp_nt": spacer_ext_comp,
        "max_extension_homopolymer": ext_homopoly,
        "factors": {
            "tm_factor": round(tm_factor, 3),
            "pbs_gc_factor": round(pbs_gc_factor, 3),
            "homology_factor": round(hom_factor, 3),
            "rtt_5p_factor": round(rtt_5p_factor, 3),
            "pam_bonus": round(pam_bonus, 3),
            "splice_factor": round(splice_factor, 3),
            "comp_factor": round(comp_factor, 3),
            "homopoly_factor": round(homopoly_factor, 3),
        },
    }
    return round(lnp_score, 2), round(u6_score, 2), meta


def _find_pe3_nick_guides(
    coding_strand_mut: str,
    primary_nick_coding_idx: int,
    exon_start_idx: int,
    exon_end_idx: int,
) -> list[dict[str, Any]]:
    """Find SpCas9 NGG secondary nicking guides on coding strand for PE3."""
    guides: list[dict[str, Any]] = []
    # Scan coding_strand_mut for 20-nt spacers with NGG PAM
    for s in range(0, len(coding_strand_mut) - 22):
        pam = coding_strand_mut[s + 20 : s + 23]
        if pam[1:] != "GG":
            continue
        nick_idx = s + 17  # Cas9 nicks between s+16 and s+17
        distance = nick_idx - primary_nick_coding_idx
        if not (40 <= abs(distance) <= 100):
            continue
        spacer = coding_strand_mut[s : s + 20]
        gc = gc_fraction(spacer)
        u6_safe = not has_u6_terminator(spacer)
        in_exon = exon_start_idx <= nick_idx <= exon_end_idx
        ideal_dist = 40 <= distance <= 90
        score = 100.0
        if not ideal_dist:
            score -= 20.0
        if not in_exon:
            score -= 10.0
        if not (0.40 <= gc <= 0.60):
            score -= 15.0
        if not u6_safe:
            score -= 35.0
        guides.append(
            {
                "strand": "coding_sense",
                "spacer_20nt": spacer,
                "pam": pam,
                "nick_distance_from_primary_nt": distance,
                "in_exon": in_exon,
                "ideal_pe3_distance_40_90": ideal_dist,
                "gc_content": round(gc, 4),
                "u6_safe": u6_safe,
                "pe3_design_score": round(score, 2),
            }
        )
    guides.sort(
        key=lambda g: (
            -g["pe3_design_score"],
            not g["ideal_pe3_distance_40_90"],
            abs(g["nick_distance_from_primary_nt"] - 65),
        )
    )
    return guides


def _find_pe3b_guides(
    coding_strand_wt: str,
    coding_strand_mut: str,
    variant_idx: int,
) -> list[dict[str, Any]]:
    """Find SpCas9 NGG nicking guides specific to the edited WT allele (PE3b)."""
    guides: list[dict[str, Any]] = []
    for s in range(0, len(coding_strand_wt) - 22):
        pam = coding_strand_wt[s + 20 : s + 23]
        if pam[1:] != "GG":
            continue
        # PE3b requires the edit site to fall inside the spacer or GG PAM
        if not (s <= variant_idx < s + 23):
            continue
        if s <= variant_idx < s + 20:
            mut_mismatch = (
                coding_strand_wt[variant_idx] != coding_strand_mut[variant_idx]
            )
            role = f"spacer_pos_{variant_idx - s + 1}"
        else:
            mut_mismatch = (
                coding_strand_wt[variant_idx] != coding_strand_mut[variant_idx]
            )
            role = f"pam_pos_{variant_idx - (s + 20) + 1}"
        if not mut_mismatch:
            continue
        guides.append(
            {
                "strand": "coding_sense",
                "spacer_20nt": coding_strand_wt[s : s + 20],
                "pam": pam,
                "edit_position_role": role,
                "u6_safe": not has_u6_terminator(coding_strand_wt[s : s + 20]),
            }
        )
    return guides


def design_pe_constructs(target_data: dict[str, Any]) -> dict[str, Any]:
    """Design and score PEmax + epegRNA (pure WT & silent PAM) + PE3/PE3b guides."""
    locus = target_data["locus"]
    tx = target_data["transcript"]
    seqs = target_data["sequences"]
    coding_wt = str(seqs["coding_strand_wt"]).upper()
    coding_mut = str(seqs["coding_strand_mut"]).upper()
    antisense_mut = str(seqs["antisense_mut"]).upper()
    var_idx = int(locus["variant_index_0based"])

    # Primary canonical SpCas9 (NGG) PE site from fetch_variant_sequence
    pe_sites = [
        s for s in target_data["prime_editing_nick_sites"] if s["ideal_pe_window_1_15"]
    ]
    if not pe_sites:
        raise RuntimeError(
            "No ideal canonical SpCas9 (NGG) PE site found in target data"
        )
    primary = pe_sites[0]
    spacer = str(primary["spacer_20nt"]).upper()
    pam = str(primary["pam"]).upper()
    nick_right_antisense = int(primary["nick_between_idx"][1])  # 147
    edit_offset_nt = int(primary["nick_to_edit_nt"])  # +4

    # Verify spacer + PAM position on antisense_mut
    spacer_start = nick_right_antisense - 17
    assert antisense_mut[spacer_start : spacer_start + 20] == spacer
    assert antisense_mut[spacer_start + 20 : spacer_start + 23] == pam

    # Verify silent synonymous PAM disruption: c.942C>A (coding_wt[149]: C -> A)
    # Codon 314 spans c.940 (G, exon 6 3' end), c.941 (C, index 148), c.942 (C, index 149).
    assert coding_wt[var_idx] == "C" and coding_mut[var_idx] == "T"
    assert coding_wt[var_idx - 1] == "C"  # c.942C
    assert coding_wt[var_idx - 2] == "C"  # c.941C
    # Codon 314: GCC -> GCA (Ala -> Ala); Codon 315: TCA -> CCA (Ser -> Pro)
    assert translate_codon("G" + coding_wt[var_idx - 2 : var_idx]) == "A"
    assert translate_codon("G" + coding_wt[var_idx - 2] + "A") == "A"
    assert translate_codon(coding_wt[var_idx : var_idx + 3]) == "P"
    assert translate_codon(coding_mut[var_idx : var_idx + 3]) == "S"

    coding_silent = coding_wt[: var_idx - 1] + "A" + coding_wt[var_idx:]
    antisense_wt = reverse_complement(coding_wt)
    antisense_silent = reverse_complement(coding_silent)
    # Verify middle base of antisense PAM is disrupted (AGG -> GTG after c.943T>C + c.942C>A)
    assert antisense_mut[spacer_start + 20 : spacer_start + 23] == "AGG"
    assert antisense_silent[spacer_start + 20 : spacer_start + 23] == "GTG"

    pure_wt_candidates: list[dict[str, Any]] = []
    silent_pam_candidates: list[dict[str, Any]] = []

    for mode, desired_anti, is_silent_pam in (
        ("pure_wt", antisense_wt, False),
        ("silent_pam_c942CA", antisense_silent, True),
    ):
        for pbs_len in range(10, 16):
            pbs = reverse_complement(
                antisense_mut[nick_right_antisense - pbs_len : nick_right_antisense]
            )
            for rtt_len in range(10, 17):
                rtt = reverse_complement(
                    desired_anti[nick_right_antisense : nick_right_antisense + rtt_len]
                )
                # Strict orientation & sequence assertion for pure WT reversion
                if not is_silent_pam:
                    expected_coding_slice = coding_wt[
                        (len(coding_wt) - nick_right_antisense - rtt_len) : (
                            len(coding_wt) - nick_right_antisense + pbs_len
                        )
                    ]
                    assert rtt + pbs == expected_coding_slice, (
                        f"RTT+PBS mismatch for PBS={pbs_len}, RTT={rtt_len}"
                    )
                lnp_score, u6_score, meta = _score_pe_candidate(
                    spacer=spacer,
                    pbs=pbs,
                    rtt=rtt,
                    edit_offset_nt=edit_offset_nt,
                    pam_disrupted=is_silent_pam,
                    silent_pam_edit=is_silent_pam,
                )
                entry = {
                    "mode": mode,
                    "spacer_20nt": spacer,
                    "pam": pam,
                    "pbs_len": pbs_len,
                    "rtt_len": rtt_len,
                    "pbs_5to3": pbs,
                    "rtt_5to3": rtt,
                    "extension_rtt_pbs_5to3": rtt + pbs,
                    "epeg_linker_5to3": EPEGRNA_DEFAULT_LINKER,
                    "tevopreQ1_5to3": TEVOPREQ1_MOTIF,
                    "epeg_3p_extension_5to3": rtt
                    + pbs
                    + EPEGRNA_DEFAULT_LINKER
                    + TEVOPREQ1_MOTIF,
                    "edit_description": (
                        "c.943T>C (p.Ser315Pro)"
                        if not is_silent_pam
                        else "c.943T>C (p.Ser315Pro) + c.942C>A (p.Ala314=, PAM AGG->GTG)"
                    ),
                    "pam_disrupted": is_silent_pam,
                    "splice_acceptor_plus2_caveat": is_silent_pam,
                    "predicted_efficiency_lnp": lnp_score,
                    "predicted_efficiency_u6": u6_score,
                    **meta,
                }
                if is_silent_pam:
                    silent_pam_candidates.append(entry)
                else:
                    pure_wt_candidates.append(entry)

    pure_wt_candidates.sort(
        key=lambda c: (-c["predicted_efficiency_lnp"], -c["predicted_efficiency_u6"])
    )
    silent_pam_candidates.sort(
        key=lambda c: (-c["predicted_efficiency_lnp"], -c["predicted_efficiency_u6"])
    )

    primary_nick_coding_idx = len(coding_mut) - nick_right_antisense
    exon_start_idx = int(tx["exon_start"]) - int(locus["window_start_1based"])
    exon_end_idx = int(tx["exon_end"]) - int(locus["window_start_1based"])

    pe3_guides = _find_pe3_nick_guides(
        coding_strand_mut=coding_mut,
        primary_nick_coding_idx=primary_nick_coding_idx,
        exon_start_idx=exon_start_idx,
        exon_end_idx=exon_end_idx,
    )
    pe3b_guides = _find_pe3b_guides(
        coding_strand_wt=coding_wt,
        coding_strand_mut=coding_mut,
        variant_idx=var_idx,
    )

    return {
        "primary_spacer": spacer,
        "primary_pam": pam,
        "nick_to_edit_nt": edit_offset_nt,
        "silent_pam_verification": {
            "codon_314_wt": "GCC",
            "codon_314_silent": "GCA",
            "aa_314": AA_3LETTER["A"],
            "antisense_pam_mut": "AGG",
            "antisense_pam_disrupted": "GTG",
            "splice_acceptor_plus2_caveat": True,
        },
        "total_enumerated_pure_wt": len(pure_wt_candidates),
        "total_enumerated_silent_pam": len(silent_pam_candidates),
        "top_pure_wt_lnp": pure_wt_candidates[:5],
        "top_pure_wt_u6": sorted(
            [c for c in pure_wt_candidates if c["u6_safe"]],
            key=lambda c: -c["predicted_efficiency_u6"],
        )[:5],
        "top_silent_pam_lnp": silent_pam_candidates[:5],
        "top_silent_pam_u6": sorted(
            [c for c in silent_pam_candidates if c["u6_safe"]],
            key=lambda c: -c["predicted_efficiency_u6"],
        )[:5],
        "pe3_nick_guides": pe3_guides[:8],
        "pe3b_guides": pe3b_guides,
    }
