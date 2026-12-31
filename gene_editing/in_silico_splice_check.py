from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from rich.console import Console
from rich.table import Table

from gene_editing.crispr_scoring import SPCAS9_CFD_PAM_WEIGHTS
from gene_editing.fetch_variant_sequence import (
    DEFAULT_OUTPUT_DIR,
    translate_codon,
)
from gene_editing.head_to_head import (
    ENSEMBL_REST,
    HTTP_HEADERS,
    annotate_offtargets_ensembl,
    query_gggenome_offtargets,
)

SPLICEAI_API = "https://spliceai-38-xwkwwwxdwq-uc.a.run.app/spliceai/"
PANGOLIN_API = "https://pangolin-38-xwkwwwxdwq-uc.a.run.app/pangolin/"
TARGET_REFSEQ = "NM_000382.3"
TARGET_ENST_PREFIX = "ENST00000176643"
TARGET_GENE = "ALDH3A2"


@dataclass(frozen=True)
class SpliceVariantSpec:
    label: str
    hgvsc_short: str
    chrom: str
    pos: int
    ref: str
    alt: str
    role: str
    pam_after_revert: str | None
    pam_cfd_weight: float | None


SPLICE_VARIANTS: tuple[SpliceVariantSpec, ...] = (
    SpliceVariantSpec(
        label="c.943C>T (pathogenic)",
        hgvsc_short="c.943C>T",
        chrom="17",
        pos=19663335,
        ref="C",
        alt="T",
        role="disease_control",
        pam_after_revert="AGG",
        pam_cfd_weight=1.0,
    ),
    SpliceVariantSpec(
        label="c.942C>A (p.Ala314=)",
        hgvsc_short="c.942C>A",
        chrom="17",
        pos=19663334,
        ref="C",
        alt="A",
        role="silent_pam",
        pam_after_revert="GTG",
        pam_cfd_weight=SPCAS9_CFD_PAM_WEIGHTS["TG"],
    ),
    SpliceVariantSpec(
        label="c.942C>G (p.Ala314=)",
        hgvsc_short="c.942C>G",
        chrom="17",
        pos=19663334,
        ref="C",
        alt="G",
        role="silent_pam",
        pam_after_revert="GCG",
        pam_cfd_weight=SPCAS9_CFD_PAM_WEIGHTS["CG"],
    ),
    SpliceVariantSpec(
        label="c.942C>T (p.Ala314=)",
        hgvsc_short="c.942C>T",
        chrom="17",
        pos=19663334,
        ref="C",
        alt="T",
        role="silent_pam",
        pam_after_revert="GAG",
        pam_cfd_weight=SPCAS9_CFD_PAM_WEIGHTS["AG"],
    ),
)


def _cached_get_json(
    url: str,
    cache_file: Path,
    params: dict[str, str] | None = None,
    delay_s: float = 1.0,
    timeout: int = 35,
    retries: int = 4,
) -> tuple[Any, str]:
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8")), "cache"

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            time.sleep(delay_s)
            resp = requests.get(
                url,
                params=params,
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            if resp.status_code in {429, 500, 502, 503, 504}:
                last_err = RuntimeError(f"HTTP {resp.status_code} for {url}")
                time.sleep(2.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return data, "live"
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} attempts for {url}: {last_err}")


def _select_aldh3a2_score(scores: list[dict[str, Any]]) -> dict[str, Any]:
    for entry in scores:
        if entry.get("t_priority") == "MS" and entry.get("g_name") == TARGET_GENE:
            return entry
    for entry in scores:
        if str(entry.get("t_id", "")).startswith(TARGET_ENST_PREFIX):
            return entry
    for entry in scores:
        if entry.get("g_name") == TARGET_GENE:
            return entry
    raise RuntimeError(
        f"No {TARGET_GENE} / {TARGET_ENST_PREFIX} score entry found in: {scores}"
    )


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _evaluate_local_acceptor_23mer(
    coding_wt: str,
    var_idx_c943: int,
    spec: SpliceVariantSpec,
) -> dict[str, Any]:
    # Exon 7 starts at index 148 (chr17:19663333); 23-mer = 20 nt intron [128:148] + 3 nt exon [148:151]
    exon_start_idx = var_idx_c943 - 2  # 148
    wt_23 = coding_wt[exon_start_idx - 20 : exon_start_idx + 3]
    offset_in_wt = spec.pos - 19663335
    mut_coding_idx = var_idx_c943 + offset_in_wt
    assert coding_wt[mut_coding_idx] == spec.ref, (
        f"Ref base mismatch for {spec.hgvsc_short}: "
        f"expected {spec.ref}, got {coding_wt[mut_coding_idx]}"
    )
    rel_idx = mut_coding_idx - (exon_start_idx - 20)
    mut_23 = wt_23[:rel_idx] + spec.alt + wt_23[rel_idx + 1 :]

    # Verify canonical intronic 'AG' at positions 18-19 (0-based) is intact
    canonical_ag_intact = mut_23[18:20] == "AG"
    # Check whether the exonic +1..+3 edge (mut_23[20:23]) creates a cryptic 'AG'
    wt_exon_edge = wt_23[20:23]
    mut_exon_edge = mut_23[20:23]
    cryptic_ag_in_exon_edge = ("AG" in mut_exon_edge) and ("AG" not in wt_exon_edge)

    if spec.pos == 19663334:
        # Codon 314 spans G (exon 6 3' end) + c.941C + c.942C
        wt_codon = "G" + coding_wt[exon_start_idx] + coding_wt[exon_start_idx + 1]
        mut_codon = "G" + coding_wt[exon_start_idx] + spec.alt
    else:
        wt_codon = coding_wt[var_idx_c943 : var_idx_c943 + 3]
        mut_codon = spec.alt + coding_wt[var_idx_c943 + 1 : var_idx_c943 + 3]

    return {
        "wt_23mer_intron20_exon3": wt_23,
        "mut_23mer_intron20_exon3": mut_23,
        "canonical_ag_intact": canonical_ag_intact,
        "cryptic_ag_in_exon_edge": cryptic_ag_in_exon_edge,
        "wt_codon": wt_codon,
        "mut_codon": mut_codon,
        "wt_aa": translate_codon(wt_codon),
        "mut_aa": translate_codon(mut_codon),
        "is_synonymous": translate_codon(wt_codon) == translate_codon(mut_codon),
    }


def _classify_splice_verdict(
    spliceai_max_delta: float,
    pangolin_max_abs: float,
    maxentscan_delta_alt_minus_ref: float,
    cryptic_ag: bool,
) -> str:
    if (
        spliceai_max_delta >= 0.20
        or pangolin_max_abs >= 0.20
        or maxentscan_delta_alt_minus_ref <= -2.0
    ):
        return "FAIL"
    if (
        spliceai_max_delta < 0.10
        and pangolin_max_abs < 0.10
        and abs(maxentscan_delta_alt_minus_ref) < 1.0
        and not cryptic_ag
    ):
        return "PASS"
    return "CAUTION"


def evaluate_splice_variants(
    target_data: dict[str, Any],
    cache_dir: Path,
) -> list[dict[str, Any]]:
    coding_wt = str(target_data["sequences"]["coding_strand_wt"]).upper()
    var_idx_c943 = int(target_data["locus"]["variant_index_0based"])
    results: list[dict[str, Any]] = []

    for spec in SPLICE_VARIANTS:
        tag = f"chr{spec.chrom}_{spec.pos}_{spec.ref}_{spec.alt}"
        # 1. Ensembl VEP MaxEntScan + SpliceAI
        vep_url = (
            f"{ENSEMBL_REST}/vep/human/region/"
            f"{spec.chrom}:{spec.pos}:{spec.pos}:1/{spec.alt}"
            "?MaxEntScan=1;SpliceAI=1;hgvs=1;refseq=1"
        )
        vep_raw, vep_src = _cached_get_json(
            vep_url, cache_dir / f"vep_{tag}.json", delay_s=0.3
        )
        tx_cons = vep_raw[0].get("transcript_consequences", [])
        vep_tx = next(
            (c for c in tx_cons if c.get("transcript_id") == TARGET_REFSEQ),
            None,
        )
        if vep_tx is None:
            raise RuntimeError(f"VEP missing {TARGET_REFSEQ} for {spec.hgvsc_short}")
        mes_ref = _float_or_none(vep_tx.get("maxentscan_ref"))
        mes_alt = _float_or_none(vep_tx.get("maxentscan_alt"))
        mes_diff_vep = _float_or_none(vep_tx.get("maxentscan_diff"))
        if mes_ref is None or mes_alt is None:
            raise RuntimeError(
                f"VEP missing MaxEntScan scores for {spec.hgvsc_short}: {vep_tx}"
            )
        # Note: Ensembl VEP defines maxentscan_diff = ref - alt.
        mes_delta_alt_minus_ref = mes_alt - mes_ref

        # 2. Broad SpliceAI (hg38, distance=50, mask=0)
        sai_raw, sai_src = _cached_get_json(
            SPLICEAI_API,
            cache_dir / f"spliceai_{tag}.json",
            params={
                "hg": "38",
                "distance": "50",
                "mask": "0",
                "variant": f"chr{spec.chrom}-{spec.pos}-{spec.ref}-{spec.alt}",
            },
            delay_s=1.0,
        )
        sai_entry = _select_aldh3a2_score(sai_raw.get("scores", []))
        ds_ag = float(sai_entry["DS_AG"])
        ds_al = float(sai_entry["DS_AL"])
        ds_dg = float(sai_entry["DS_DG"])
        ds_dl = float(sai_entry["DS_DL"])
        sai_max = max(ds_ag, ds_al, ds_dg, ds_dl)

        # 3. Broad Pangolin (hg38, distance=50, mask=0)
        pan_raw, pan_src = _cached_get_json(
            PANGOLIN_API,
            cache_dir / f"pangolin_{tag}.json",
            params={
                "hg": "38",
                "distance": "50",
                "mask": "0",
                "variant": f"chr{spec.chrom}-{spec.pos}-{spec.ref}-{spec.alt}",
            },
            delay_s=1.0,
        )
        pan_entry = _select_aldh3a2_score(pan_raw.get("scores", []))
        pan_sg = float(pan_entry.get("DS_SG", pan_entry.get("SG", 0.0)))
        pan_sl = float(pan_entry.get("DS_SL", pan_entry.get("SL", 0.0)))
        pan_max_abs = max(abs(pan_sg), abs(pan_sl))

        # 4. Local 23-mer acceptor motif & codon check
        local = _evaluate_local_acceptor_23mer(coding_wt, var_idx_c943, spec)
        verdict = _classify_splice_verdict(
            spliceai_max_delta=sai_max,
            pangolin_max_abs=pan_max_abs,
            maxentscan_delta_alt_minus_ref=mes_delta_alt_minus_ref,
            cryptic_ag=local["cryptic_ag_in_exon_edge"],
        )

        print(
            f"  [{spec.hgvsc_short}] VEP={vep_src} SAI={sai_src} PAN={pan_src} | "
            f"SAI_max={sai_max:.3f} PAN_max={pan_max_abs:.3f} "
            f"MES={mes_ref:.3f}->{mes_alt:.3f} ({mes_delta_alt_minus_ref:+.3f}) => {verdict}",
            flush=True,
        )
        results.append(
            {
                "spec": asdict(spec),
                "vep": {
                    "hgvsc": vep_tx.get("hgvsc"),
                    "hgvsp": vep_tx.get("hgvsp"),
                    "consequence_terms": vep_tx.get("consequence_terms", []),
                    "maxentscan_ref": round(mes_ref, 4),
                    "maxentscan_alt": round(mes_alt, 4),
                    "maxentscan_diff_vep_ref_minus_alt": round(mes_diff_vep, 4)
                    if mes_diff_vep is not None
                    else None,
                    "maxentscan_delta_alt_minus_ref": round(mes_delta_alt_minus_ref, 4),
                    "vep_spliceai": vep_tx.get("spliceai"),
                },
                "broad_spliceai": {
                    "transcript_id": sai_entry.get("t_id"),
                    "DS_AG": ds_ag,
                    "DS_AL": ds_al,
                    "DS_DG": ds_dg,
                    "DS_DL": ds_dl,
                    "DS_AG_REF": _float_or_none(sai_entry.get("DS_AG_REF")),
                    "DS_AG_ALT": _float_or_none(sai_entry.get("DS_AG_ALT")),
                    "DS_AL_REF": _float_or_none(sai_entry.get("DS_AL_REF")),
                    "DS_AL_ALT": _float_or_none(sai_entry.get("DS_AL_ALT")),
                    "DP_AG": sai_entry.get("DP_AG"),
                    "DP_AL": sai_entry.get("DP_AL"),
                    "DP_DG": sai_entry.get("DP_DG"),
                    "DP_DL": sai_entry.get("DP_DL"),
                    "max_delta": round(sai_max, 4),
                },
                "broad_pangolin": {
                    "transcript_id": pan_entry.get("t_id"),
                    "DS_SG": pan_sg,
                    "DS_SL": pan_sl,
                    "SG_REF": _float_or_none(pan_entry.get("SG_REF")),
                    "SG_ALT": _float_or_none(pan_entry.get("SG_ALT")),
                    "SL_REF": _float_or_none(pan_entry.get("SL_REF")),
                    "SL_ALT": _float_or_none(pan_entry.get("SL_ALT")),
                    "DP_SG": pan_entry.get("DP_SG"),
                    "DP_SL": pan_entry.get("DP_SL"),
                    "max_abs_delta": round(pan_max_abs, 4),
                },
                "local_acceptor_check": local,
                "verdict": verdict,
            }
        )
    return results


def _print_summary(payload: dict[str, Any]) -> None:
    console = Console()
    tbl = Table(title="ALDH3A2 Exon 7 In-Silico Splice-Site Safety Check (GRCh38)")
    tbl.add_column("Variant", style="cyan")
    tbl.add_column("PAM (CFD)", justify="center")
    tbl.add_column("SpliceAI max Δ", justify="right")
    tbl.add_column("Pangolin max |Δ|", justify="right")
    tbl.add_column("MaxEntScan (Δ)", justify="right")
    tbl.add_column("Cryptic AG", justify="center")
    tbl.add_column("Verdict", justify="center")

    for row in payload["splice_variants"]:
        spec = row["spec"]
        sai = row["broad_spliceai"]
        pan = row["broad_pangolin"]
        vep = row["vep"]
        loc = row["local_acceptor_check"]
        verdict = row["verdict"]
        v_style = {
            "PASS": "[green]PASS[/green]",
            "CAUTION": "[yellow]CAUTION[/yellow]",
            "FAIL": "[red]FAIL[/red]",
        }[verdict]
        pam_str = (
            f"{spec['pam_after_revert']} ({spec['pam_cfd_weight']:.3f})"
            if spec["pam_after_revert"]
            else "—"
        )
        tbl.add_row(
            spec["label"],
            pam_str,
            f"{sai['max_delta']:.3f}",
            f"{pan['max_abs_delta']:.3f}",
            f"{vep['maxentscan_ref']:.2f}→{vep['maxentscan_alt']:.2f} "
            f"({vep['maxentscan_delta_alt_minus_ref']:+.2f})",
            "YES" if loc["cryptic_ag_in_exon_edge"] else "no",
            v_style,
        )
    console.print(tbl)

    pe3 = payload["pe3_alt_minus98_screen"]
    if pe3 is not None:
        mm = pe3["active_counts_by_mismatch"]
        pe3_tbl = Table(title="\nAlternative -98 nt PE3 Secondary Nicking Guide Screen")
        pe3_tbl.add_column("Spacer (20 nt)")
        pe3_tbl.add_column("CFD Spec", justify="right")
        pe3_tbl.add_column("MIT Spec", justify="right")
        pe3_tbl.add_column("OT (0/1/2/3)", justify="center")
        pe3_tbl.add_column("Coding OT", justify="right")
        pe3_tbl.add_column("Cap?", justify="center")
        pe3_tbl.add_row(
            pe3["spacer_20nt"],
            f"{pe3['cfd_specificity_score']:.1f}",
            f"{pe3['mit_specificity_score']:.1f}",
            f"{mm['0']}/{mm['1']}/{mm['2']}/{mm['3']}",
            str(pe3["annotation_summary"]["exonic_coding"]),
            "[red]YES[/red]" if pe3["any_query_capped"] else "no",
        )
        console.print(pe3_tbl)

    dec = payload["final_lock"]
    console.print("\n[bold green]=== FINAL TRACK 1 LOCK ===[/bold green]")
    console.print(f"[bold]Locked System[/bold]: {dec['locked_system']}")
    console.print(f"[bold]Locked Construct[/bold]: {dec['locked_construct_label']}")
    console.print(f"[bold]PE3 Decision[/bold]: {dec['pe3_decision']}")
    console.print(f"[bold]Rationale[/bold]: {dec['rationale']}")


def run_in_silico_splice_check(
    target_json_path: Path = DEFAULT_OUTPUT_DIR / "aldh3a2_c943ct_target.json",
    head_to_head_path: Path = DEFAULT_OUTPUT_DIR / "head_to_head_results.json",
    output_path: Path = DEFAULT_OUTPUT_DIR / "in_silico_splice_check.json",
) -> dict[str, Any]:
    target_data = json.loads(target_json_path.read_text(encoding="utf-8"))
    hth_data = json.loads(head_to_head_path.read_text(encoding="utf-8"))
    splice_cache = output_path.parent / "splice_cache"
    gggenome_cache = output_path.parent / "gggenome_cache"

    print(
        "Running multi-method splice-site check (VEP MaxEntScan, SpliceAI, Pangolin)...",
        flush=True,
    )
    splice_results = evaluate_splice_variants(target_data, cache_dir=splice_cache)

    # Screen alternative -98 nt PE3 secondary nicking guide
    pe3_guides = hth_data["arm2_prime_editing"]["design"]["pe3_nick_guides"]
    alt_pe3 = next(
        (g for g in pe3_guides if int(g["nick_distance_from_primary_nt"]) == -98),
        None,
    )
    pe3_alt_screen: dict[str, Any] | None = None
    pe3_alt_meta: dict[str, Any] | None = None
    if alt_pe3 is not None:
        print(
            f"Screening alternative -98 nt PE3 guide ({alt_pe3['spacer_20nt']}) on hg38...",
            flush=True,
        )
        pe3_alt_meta = alt_pe3
        target_chrom = str(target_data["locus"]["chrom"])
        target_pos = int(target_data["locus"]["pos"])
        pe3_alt_screen = query_gggenome_offtargets(
            spacer_20nt=alt_pe3["spacer_20nt"],
            editor="spcas9",
            target_chrom=target_chrom,
            target_pos_1based=target_pos - 98,
            expect_on_target_at_pos=True,
            cache_dir=gggenome_cache,
            use_fallback_k2_k3=True,
        )
        annotate_offtargets_ensembl([pe3_alt_screen])

    # Determine final locked construct
    by_hgvs = {r["spec"]["hgvsc_short"]: r for r in splice_results}
    c942ca = by_hgvs["c.942C>A"]
    pe_design = hth_data["arm2_prime_editing"]["design"]
    best_silent = pe_design["top_silent_pam_lnp"][0]
    best_pure = pe_design["top_pure_wt_lnp"][0]

    pe3_passes = (
        pe3_alt_screen is not None
        and pe3_alt_screen["cfd_specificity_score"] >= 70.0
        and pe3_alt_screen["annotation_summary"]["exonic_coding"] == 0
        and not pe3_alt_screen["any_query_capped"]
    )
    locked_system = (
        "PE3max (primary epegRNA + -98 nt PE3 nicking sgRNA)"
        if pe3_passes
        else "PE2max (single epegRNA, no secondary nicking sgRNA)"
    )
    pe3_decision = (
        f"ACCEPT -98 nt PE3 ({alt_pe3['spacer_20nt']}): "
        f"CFD={pe3_alt_screen['cfd_specificity_score']:.1f}, 0 coding OTs."
        if pe3_passes and alt_pe3 is not None and pe3_alt_screen is not None
        else (
            f"REJECT -98 nt PE3 ({alt_pe3['spacer_20nt']}): "
            f"CFD={pe3_alt_screen['cfd_specificity_score']:.1f}, "
            f"coding_OT={pe3_alt_screen['annotation_summary']['exonic_coding']}, "
            f"capped={pe3_alt_screen['any_query_capped']}. Stay with PE2max."
            if alt_pe3 is not None and pe3_alt_screen is not None
            else "No -98 nt PE3 candidate found; stay with PE2max."
        )
    )

    if c942ca["verdict"] == "PASS":
        locked_label = "Silent PAM c.942C>A (p.Ala314=, PAM AGG->GTG)"
        locked_construct = best_silent
        fallback_construct = best_pure
        rationale = (
            f"c.942C>A passed all 3 splice predictors cleanly "
            f"(SpliceAI max delta {c942ca['broad_spliceai']['max_delta']:.3f}, "
            f"Pangolin max |delta| {c942ca['broad_pangolin']['max_abs_delta']:.3f}, "
            f"MaxEntScan {c942ca['vep']['maxentscan_ref']:.2f}->"
            f"{c942ca['vep']['maxentscan_alt']:.2f}, "
            f"delta {c942ca['vep']['maxentscan_delta_alt_minus_ref']:+.2f}), "
            f"disrupts the AGG PAM to GTG (CFD 0.039) for +9.2 predicted efficiency "
            f"({best_silent['predicted_efficiency_lnp']:.1f} vs "
            f"{best_pure['predicted_efficiency_lnp']:.1f}), and keeps Pure WT as "
            "a zero-extra-edit backup."
        )
    else:
        locked_label = "Pure WT (c.943T>C only)"
        locked_construct = best_pure
        fallback_construct = best_silent
        rationale = (
            f"c.942C>A returned verdict {c942ca['verdict']} "
            f"(SpliceAI max delta {c942ca['broad_spliceai']['max_delta']:.3f}, "
            f"Pangolin max |delta| {c942ca['broad_pangolin']['max_abs_delta']:.3f}, "
            f"MaxEntScan delta {c942ca['vep']['maxentscan_delta_alt_minus_ref']:+.2f}), "
            "so Pure WT remains the locked construct."
        )

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_gene": TARGET_GENE,
        "target_transcript": TARGET_REFSEQ,
        "target_exon": "Exon 7/10 (chr17:19663333-19663499)",
        "splice_variants": splice_results,
        "pe3_alt_minus98_meta": pe3_alt_meta,
        "pe3_alt_minus98_screen": pe3_alt_screen,
        "final_lock": {
            "locked_system": locked_system,
            "locked_construct_label": locked_label,
            "locked_construct": locked_construct,
            "backup_construct": fallback_construct,
            "pe3_passes_criteria": pe3_passes,
            "pe3_decision": pe3_decision,
            "rationale": rationale,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _print_summary(payload)
    print(f"\nSaved in-silico splice check: {output_path}")
    return payload


def main() -> None:
    run_in_silico_splice_check()


if __name__ == "__main__":
    main()
