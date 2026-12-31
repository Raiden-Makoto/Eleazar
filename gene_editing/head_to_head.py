from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import requests
from rich.console import Console
from rich.table import Table

from gene_editing.crispr_scoring import (
    aggregate_specificity_score,
    cfd_site_score,
    design_pe_constructs,
    has_abe_window_adenine,
    mit_site_score,
    score_abe_guide,
)
from gene_editing.fetch_variant_sequence import DEFAULT_OUTPUT_DIR, reverse_complement

GGGENOME_BASE = "https://GGGenome.dbcls.jp/hg38"
ENSEMBL_REST = "https://rest.ensembl.org"
HTTP_HEADERS = {
    "User-Agent": "Eleazar-GeneEditing/1.0",
    "Accept": "application/json",
}
STANDARD_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}


def _http_get_json_retry(
    url: str,
    timeout: int = 35,
    retries: int = 3,
    delay_s: float = 0.25,
) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            time.sleep(delay_s)
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
            if resp.status_code in {429, 500, 502, 503, 504}:
                last_err = RuntimeError(f"HTTP {resp.status_code} for {url}")
                time.sleep(1.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} attempts for {url}: {last_err}")


def _http_post_json_retry(
    url: str,
    payload: dict[str, Any],
    timeout: int = 40,
    retries: int = 3,
    delay_s: float = 0.25,
) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            time.sleep(delay_s)
            resp = requests.post(
                url,
                headers={**HTTP_HEADERS, "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
            if resp.status_code in {429, 500, 502, 503, 504}:
                last_err = RuntimeError(f"HTTP {resp.status_code} for {url}")
                time.sleep(1.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"POST failed after {retries} attempts for {url}: {last_err}")


def _query_gggenome_single(
    query_23nt: str,
    max_mismatches: int,
    cache_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], bool, str]:
    cache_file = (
        cache_dir / f"hg38_k{max_mismatches}_nogap_{query_23nt}.json"
        if cache_dir is not None
        else None
    )
    if cache_file is not None and cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        source = "cache"
    else:
        url = f"{GGGENOME_BASE}/{max_mismatches}/nogap/{query_23nt}.json"
        data = _http_get_json_retry(url, timeout=60)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(data), encoding="utf-8")
        source = "live"
    err = str(data.get("error", "none"))
    results = data.get("results", []) or []
    capped = err.lower() not in {"none", ""} or len(results) >= 1000
    print(
        f"  [GGGenome {source}] k={max_mismatches} {query_23nt}: "
        f"{len(results)} raw hits (capped={capped}, error={err})",
        flush=True,
    )
    return results, capped, err


def query_gggenome_offtargets(
    spacer_20nt: str,
    editor: Literal["spcas9", "spry"],
    target_chrom: str,
    target_pos_1based: int,
    expect_on_target_at_pos: bool = True,
    cache_dir: Path | None = None,
    use_fallback_k2_k3: bool = False,
) -> dict[str, Any]:
    """Query GGGenome hg38 genome-wide off-targets and compute MIT/CFD specificity."""
    spacer = spacer_20nt.upper()
    target_chr_norm = (
        target_chrom if target_chrom.startswith("chr") else f"chr{target_chrom}"
    )

    query_plan: list[tuple[str, int, str]]
    if editor == "spry":
        query_plan = [
            (spacer + "NNN", 2, "k2_nnn"),
            (spacer + "NRN", 3, "k3_nrn"),
            (spacer + "NNN", 3, "k3_nnn"),
        ]
    elif use_fallback_k2_k3:
        query_plan = [
            (spacer + "NNN", 2, "k2_nnn"),
            (spacer + "NGG", 3, "k3_ngg"),
            (spacer + "NNN", 3, "k3_nnn"),
        ]
    else:
        query_plan = [
            (spacer + "NNN", 3, "k3_nnn"),
        ]

    dedup: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    alt_contig_hits: set[tuple[str, int, int, str]] = set()
    query_meta: dict[str, Any] = {}
    on_target_hit: dict[str, Any] | None = None

    for q_seq, k_mm, label in query_plan:
        raw_hits, capped, err_str = _query_gggenome_single(
            q_seq, k_mm, cache_dir=cache_dir
        )
        query_meta[label] = {
            "query": q_seq,
            "k": k_mm,
            "raw_count": len(raw_hits),
            "capped": capped,
            "error": err_str,
        }
        for hit in raw_hits:
            chrom = str(hit.get("name", ""))
            start = int(hit["position"])
            end = int(hit["position_end"])
            strand = str(hit.get("strand", "+"))
            key = (chrom, start, end, strand)
            if chrom not in STANDARD_CHROMS:
                alt_contig_hits.add(key)
                continue
            sbjct = str(hit.get("sbjct", "")).upper()
            if len(sbjct) != 23 or "-" in sbjct or "N" in sbjct:
                continue
            oriented = sbjct if strand == "+" else reverse_complement(sbjct)
            ot_spacer = oriented[:20]
            ot_pam = oriented[20:23]
            spacer_mm = sum(1 for a, b in zip(spacer, ot_spacer) if a != b)
            is_on_target = (
                expect_on_target_at_pos
                and chrom == target_chr_norm
                and (start - 20) <= target_pos_1based <= (end + 20)
            )
            if is_on_target:
                on_target_hit = {
                    "chrom": chrom,
                    "start": start,
                    "end": end,
                    "strand": strand,
                    "matched_protospacer": ot_spacer,
                    "matched_pam": ot_pam,
                    "spacer_mismatches": spacer_mm,
                }
                continue

            if key in dedup:
                continue
            cfd = cfd_site_score(spacer, ot_spacer, ot_pam, editor=editor)
            mit = mit_site_score(spacer, ot_spacer)
            if editor == "spcas9" and cfd == 0.0:
                # Track inactive non-NGG/NAG/etc. PAMs separately if desired; drop from active count
                continue
            deaminatable = (
                has_abe_window_adenine(ot_spacer, 4, 9) if editor == "spry" else None
            )
            dedup[key] = {
                "chrom": chrom,
                "start": start,
                "end": end,
                "strand": strand,
                "matched_protospacer": ot_spacer,
                "matched_pam": ot_pam,
                "spacer_mismatches": spacer_mm,
                "cfd_site_score": round(cfd, 5),
                "mit_site_score": round(mit, 5),
                "has_abe_window_a_4_9": deaminatable,
                "annotation": "unannotated",
                "overlapping_genes": [],
            }

    hits = sorted(
        dedup.values(),
        key=lambda h: (
            -h["cfd_site_score"],
            h["spacer_mismatches"],
            h["chrom"],
            h["start"],
        ),
    )

    counts_by_mm = {str(m): 0 for m in range(4)}
    ngg_counts_by_mm = {str(m): 0 for m in range(4)}
    deaminatable_count = 0
    for h in hits:
        mm_key = str(min(3, h["spacer_mismatches"]))
        counts_by_mm[mm_key] += 1
        if h["matched_pam"][1:] == "GG":
            ngg_counts_by_mm[mm_key] += 1
        if h["has_abe_window_a_4_9"]:
            deaminatable_count += 1

    cfd_scores = [h["cfd_site_score"] for h in hits]
    mit_scores = [h["mit_site_score"] for h in hits]

    return {
        "spacer_20nt": spacer,
        "editor": editor,
        "on_target_found": on_target_hit is not None,
        "on_target_hit": on_target_hit,
        "query_meta": query_meta,
        "any_query_capped": any(m["capped"] for m in query_meta.values()),
        "alt_contig_hits_excluded": len(alt_contig_hits),
        "total_active_offtargets": len(hits),
        "active_counts_by_mismatch": counts_by_mm,
        "ngg_counts_by_mismatch": ngg_counts_by_mm,
        "abe_deaminatable_offtargets": deaminatable_count if editor == "spry" else None,
        "cfd_specificity_score": round(aggregate_specificity_score(cfd_scores), 2),
        "mit_specificity_score": round(aggregate_specificity_score(mit_scores), 2),
        "sum_cfd_risk": round(sum(cfd_scores), 4),
        "sum_mit_risk": round(sum(mit_scores), 4),
        "offtargets": hits,
    }


def _select_loci_for_annotation(
    screen_results: list[dict[str, Any]],
    top_n_per_guide: int = 12,
    max_total_loci: int = 120,
) -> list[dict[str, Any]]:
    chosen: dict[tuple[str, int, int], dict[str, Any]] = {}
    # First pass: ALL SpCas9 (PEmax/PE3) active off-targets (usually tiny & critical)
    for res in screen_results:
        if res["editor"] != "spcas9":
            continue
        for ot in res["offtargets"]:
            key = (ot["chrom"], ot["start"], ot["end"])
            if key not in chosen and len(chosen) < max_total_loci:
                chosen[key] = ot
    # Second pass: all <=1 mm active ABE off-targets
    for res in screen_results:
        for ot in res["offtargets"]:
            if ot["spacer_mismatches"] <= 1:
                key = (ot["chrom"], ot["start"], ot["end"])
                if key not in chosen and len(chosen) < max_total_loci:
                    chosen[key] = ot
    # Third pass: top highest-CFD off-targets per guide
    for res in screen_results:
        for ot in res["offtargets"][:top_n_per_guide]:
            key = (ot["chrom"], ot["start"], ot["end"])
            if key not in chosen and len(chosen) < max_total_loci:
                chosen[key] = ot
    return list(chosen.values())


def _merge_loci_intervals(
    loci: list[dict[str, Any]], gap_bp: int = 10
) -> list[tuple[str, int, int]]:
    by_chrom: dict[str, list[tuple[int, int]]] = {}
    for ot in loci:
        chrom_no_chr = ot["chrom"].removeprefix("chr")
        by_chrom.setdefault(chrom_no_chr, []).append((ot["start"], ot["end"]))
    merged: list[tuple[str, int, int]] = []
    for chrom_no_chr, intervals in sorted(by_chrom.items()):
        intervals.sort()
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e + gap_bp:
                cur_e = max(cur_e, e)
            else:
                merged.append((chrom_no_chr, cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((chrom_no_chr, cur_s, cur_e))
    return merged


def annotate_offtargets_ensembl(
    screen_results: list[dict[str, Any]],
    batch_size: int = 50,
) -> dict[str, Any]:
    """Annotate off-target loci via Ensembl GRCh38 GET /overlap/region/human."""
    del batch_size  # Ensembl REST overlap/region is GET-only; kept for API compat.
    to_annotate = _select_loci_for_annotation(screen_results)
    if not to_annotate:
        return {"annotated_loci_count": 0, "coding_exon_loci": []}

    region_map: dict[tuple[str, int, int], dict[str, Any]] = {}
    by_chrom: dict[str, list[tuple[int, int]]] = {}
    for ot in to_annotate:
        chrom_no_chr = ot["chrom"].removeprefix("chr")
        key = (chrom_no_chr, ot["start"], ot["end"])
        region_map[key] = {"genes": {}, "exons": []}
        by_chrom.setdefault(chrom_no_chr, []).append((ot["start"], ot["end"]))

    merged_regions = _merge_loci_intervals(to_annotate, gap_bp=10)
    print(
        f"  Querying Ensembl GET overlap for {len(merged_regions)} merged regions "
        f"({len(region_map)} unique off-target loci)...",
        flush=True,
    )
    for idx, (chrom_no_chr, m_start, m_end) in enumerate(merged_regions, start=1):
        url = (
            f"{ENSEMBL_REST}/overlap/region/human/"
            f"{chrom_no_chr}:{m_start}-{m_end}?feature=gene;feature=exon"
        )
        resp = _http_get_json_retry(url, timeout=30, retries=3, delay_s=0.12)
        features = (
            [f for f in resp if isinstance(f, dict)] if isinstance(resp, list) else []
        )
        for feat in features:
            f_chrom = str(feat.get("seq_region_name", chrom_no_chr))
            f_start = int(feat.get("start", 0))
            f_end = int(feat.get("end", -1))
            f_type = str(feat.get("feature_type", ""))
            for q_start, q_end in by_chrom.get(f_chrom, []):
                if f_start <= q_end and f_end >= q_start:
                    bucket = region_map[(f_chrom, q_start, q_end)]
                    if f_type == "gene":
                        gid = str(feat.get("id", ""))
                        gname = str(feat.get("external_name") or gid)
                        biotype = str(feat.get("biotype", ""))
                        bucket["genes"][gid] = {"symbol": gname, "biotype": biotype}
                    elif f_type == "exon":
                        bucket["exons"].append(
                            {
                                "exon_id": str(feat.get("id", "")),
                                "parent": str(feat.get("Parent", "")),
                                "rank": feat.get("rank"),
                            }
                        )
        if idx % 20 == 0 or idx == len(merged_regions):
            print(
                f"    Ensembl annotated {idx}/{len(merged_regions)} regions", flush=True
            )

    # Apply annotations back to every matching off-target entry
    coding_exon_loci: list[dict[str, Any]] = []
    for key, bucket in region_map.items():
        genes = list(bucket["genes"].values())
        has_coding_gene = any(g["biotype"] == "protein_coding" for g in genes)
        has_exon = len(bucket["exons"]) > 0
        if has_exon and has_coding_gene:
            ann = "exonic_coding"
        elif has_exon:
            ann = "exonic_noncoding"
        elif genes:
            ann = "intronic"
        else:
            ann = "intergenic"
        symbols = sorted({g["symbol"] for g in genes if g["symbol"]})
        bucket["annotation"] = ann
        bucket["symbols"] = symbols
        if ann == "exonic_coding":
            coding_exon_loci.append(
                {
                    "chrom": f"chr{key[0]}",
                    "start": key[1],
                    "end": key[2],
                    "genes": symbols,
                }
            )

    for res in screen_results:
        ann_counts = {
            "exonic_coding": 0,
            "exonic_noncoding": 0,
            "intronic": 0,
            "intergenic": 0,
            "unannotated": 0,
        }
        coding_genes: set[str] = set()
        for ot in res["offtargets"]:
            key = (ot["chrom"].removeprefix("chr"), ot["start"], ot["end"])
            if key in region_map:
                ot["annotation"] = region_map[key]["annotation"]
                ot["overlapping_genes"] = region_map[key]["symbols"]
                if ot["annotation"] == "exonic_coding":
                    coding_genes.update(region_map[key]["symbols"])
            ann_counts[ot["annotation"]] += 1
        res["annotation_summary"] = ann_counts
        res["coding_offtarget_genes"] = sorted(coding_genes)

    return {
        "annotated_loci_count": len(region_map),
        "coding_exon_loci": coding_exon_loci,
    }


def _select_winner(
    best_abe: dict[str, Any],
    best_abe_screen: dict[str, Any],
    pe_design: dict[str, Any],
    pe_screen: dict[str, Any],
    pe3_screen: dict[str, Any] | None,
) -> dict[str, Any]:
    best_pe_pure_lnp = pe_design["top_pure_wt_lnp"][0]
    best_pe_silent_lnp = pe_design["top_silent_pam_lnp"][0]
    best_pe_pure_u6 = (
        pe_design["top_pure_wt_u6"][0] if pe_design["top_pure_wt_u6"] else None
    )

    abe_cfd = best_abe_screen["cfd_specificity_score"]
    pe_cfd = pe_screen["cfd_specificity_score"]
    abe_coding = best_abe_screen["annotation_summary"]["exonic_coding"]
    pe_coding = pe_screen["annotation_summary"]["exonic_coding"]
    abe_mm_le2 = sum(
        best_abe_screen["active_counts_by_mismatch"][m] for m in ("0", "1", "2")
    )
    pe_mm_le2 = sum(pe_screen["active_counts_by_mismatch"][m] for m in ("0", "1", "2"))

    # Data-driven composite safety-first decision logic
    red_flags_abe: list[str] = []
    if abe_cfd < 50.0:
        red_flags_abe.append(f"low CFD specificity ({abe_cfd})")
    if best_abe_screen["any_query_capped"]:
        red_flags_abe.append("GGGenome k=3 hit cap reached (repeat-rich poly-A spacer)")
    if abe_coding > 0:
        red_flags_abe.append(f"{abe_coding} coding-exon off-target(s)")
    if best_abe["max_homopolymer_run"] >= 5:
        red_flags_abe.append(f"{best_abe['max_homopolymer_run']}-nt homopolymer run")

    red_flags_pe: list[str] = []
    if pe_cfd < 50.0:
        red_flags_pe.append(f"low CFD specificity ({pe_cfd})")
    if pe_coding > 0:
        red_flags_pe.append(f"{pe_coding} coding-exon off-target(s)")
    if not best_pe_pure_lnp["u6_safe"]:
        red_flags_pe.append(
            "top LNP epegRNA contains TTTT (use synthetic RNA or RTT<=11)"
        )

    # Weighted decision score (40% specificity, 25% coding/<=2mm safety, 25% efficiency, 10% delivery)
    abe_safety = (
        0.40 * abe_cfd
        + 25.0 * max(0.0, 1.0 - 0.15 * abe_coding - 0.05 * abe_mm_le2)
        - (8.0 if best_abe_screen["any_query_capped"] else 0.0)
    )
    pe_safety = 0.40 * pe_cfd + 25.0 * max(
        0.0, 1.0 - 0.15 * pe_coding - 0.05 * pe_mm_le2
    )
    abe_total = (
        abe_safety
        + 0.25 * best_abe["predicted_efficiency_lnp"]
        + 10.0  # simpler ABE+sgRNA LNP
    )
    pe_total = (
        pe_safety
        + 0.25 * best_pe_pure_lnp["predicted_efficiency_lnp"]
        + 6.0  # larger PEmax+epegRNA
    )

    if pe_total >= abe_total:
        winner = "Prime Editing (PEmax + epegRNA, canonical SpCas9 NGG)"
        runner_up = "Base Editing (SpRY-ABE8e)"
        rationale = (
            f"Prime Editing leads on safety-adjusted score ({pe_total:.1f} vs {abe_total:.1f}): "
            f"CFD specificity {pe_cfd:.1f} vs {abe_cfd:.1f}, "
            f"{pe_mm_le2} vs {abe_mm_le2} active <=2 mm off-targets, "
            f"{pe_coding} vs {abe_coding} annotated coding-exon off-targets, and zero bystander risk."
        )
    else:
        winner = "Base Editing (SpRY-ABE8e)"
        runner_up = "Prime Editing (PEmax + epegRNA, canonical SpCas9 NGG)"
        rationale = (
            f"SpRY-ABE8e leads on safety-adjusted score ({abe_total:.1f} vs {pe_total:.1f}): "
            f"predicted LNP efficiency {best_abe['predicted_efficiency_lnp']:.1f} vs "
            f"{best_pe_pure_lnp['predicted_efficiency_lnp']:.1f}, CFD specificity "
            f"{abe_cfd:.1f} vs {pe_cfd:.1f}, and simpler mRNA+sgRNA LNP payload."
        )

    return {
        "winner": winner,
        "runner_up": runner_up,
        "composite_scores": {
            "abe_spry_total": round(abe_total, 2),
            "pe_max_pure_wt_total": round(pe_total, 2),
            "abe_safety_component": round(abe_safety, 2),
            "pe_safety_component": round(pe_safety, 2),
        },
        "red_flags": {
            "abe_spry": red_flags_abe,
            "pe_max": red_flags_pe,
        },
        "recommended_abe_construct": best_abe,
        "recommended_pe_pure_wt_lnp": best_pe_pure_lnp,
        "recommended_pe_pure_wt_u6": best_pe_pure_u6,
        "recommended_pe_silent_pam_lnp": best_pe_silent_lnp,
        "pe3_nick_specificity": (
            {
                "spacer_20nt": pe3_screen["spacer_20nt"],
                "cfd_specificity_score": pe3_screen["cfd_specificity_score"],
                "active_counts_by_mismatch": pe3_screen["active_counts_by_mismatch"],
                "coding_offtarget_genes": pe3_screen["coding_offtarget_genes"],
            }
            if pe3_screen is not None
            else None
        ),
        "rationale": rationale,
    }


def _print_dashboard(payload: dict[str, Any]) -> None:
    console = Console()
    abe_table = Table(title="Arm 1: SpRY-ABE8e Candidate Screening (hg38 GGGenome)")
    abe_table.add_column("Spacer (20 nt)")
    abe_table.add_column("PAM", style="magenta")
    abe_table.add_column("Pos", justify="center")
    abe_table.add_column("LNP Eff", justify="right")
    abe_table.add_column("CFD Spec", justify="right")
    abe_table.add_column("MIT Spec", justify="right")
    abe_table.add_column("OT (0/1/2/3)", justify="center")
    abe_table.add_column("Coding OT", justify="right")
    abe_table.add_column("Cap?", justify="center")

    for row in payload["arm1_abe_spry"]:
        sc = row["offtarget_screen"]
        mm = sc["active_counts_by_mismatch"]
        coding_n = sc["annotation_summary"]["exonic_coding"]
        abe_table.add_row(
            row["scoring"]["spacer_20nt"],
            row["scoring"]["pam"],
            f"A{row['scoring']['target_pos_in_spacer']}",
            f"{row['scoring']['predicted_efficiency_lnp']:.1f}",
            f"{sc['cfd_specificity_score']:.1f}",
            f"{sc['mit_specificity_score']:.1f}",
            f"{mm['0']}/{mm['1']}/{mm['2']}/{mm['3']}",
            str(coding_n),
            "[red]YES[/red]" if sc["any_query_capped"] else "no",
        )
    console.print(abe_table)

    pe_sc = payload["arm2_prime_editing"]["primary_offtarget_screen"]
    pe_mm = pe_sc["active_counts_by_mismatch"]
    pe_design = payload["arm2_prime_editing"]["design"]
    pe_best_pure = pe_design["top_pure_wt_lnp"][0]
    pe_best_silent = pe_design["top_silent_pam_lnp"][0]
    pe_best_u6 = pe_design["top_pure_wt_u6"][0] if pe_design["top_pure_wt_u6"] else None

    pe_table = Table(
        title="\nArm 2: Prime Editing (PEmax + epegRNA, canonical SpCas9 NGG)"
    )
    pe_table.add_column("Variant Mode", style="cyan")
    pe_table.add_column("PBS/RTT")
    pe_table.add_column("PBS Tm", justify="right")
    pe_table.add_column("LNP Eff", justify="right")
    pe_table.add_column("U6 Safe?", justify="center")
    pe_table.add_column("CFD Spec", justify="right")
    pe_table.add_column("OT (0/1/2/3)", justify="center")
    pe_table.add_column("Coding OT", justify="right")

    for label, cand in (
        ("Pure WT (top LNP)", pe_best_pure),
        ("Pure WT (top U6)", pe_best_u6),
        ("Silent PAM c.942C>A (LNP)", pe_best_silent),
    ):
        if cand is None:
            continue
        pe_table.add_row(
            label,
            f"{cand['pbs_len']}/{cand['rtt_len']} nt",
            f"{cand['pbs_tm_celsius']:.1f}°C",
            f"{cand['predicted_efficiency_lnp']:.1f}",
            "[green]Y[/green]" if cand["u6_safe"] else "[yellow]N[/yellow]",
            f"{pe_sc['cfd_specificity_score']:.1f}",
            f"{pe_mm['0']}/{pe_mm['1']}/{pe_mm['2']}/{pe_mm['3']}",
            str(pe_sc["annotation_summary"]["exonic_coding"]),
        )
    console.print(pe_table)

    verdict = payload["verdict"]
    comp = verdict["composite_scores"]
    console.print("\n[bold green]=== HEAD-TO-HEAD VERDICT ===[/bold green]")
    console.print(f"[bold]Winner[/bold]: {verdict['winner']}")
    console.print(
        f"[bold]Composite Score[/bold]: PEmax {comp['pe_max_pure_wt_total']:.2f} vs "
        f"SpRY-ABE8e {comp['abe_spry_total']:.2f}"
    )
    console.print(f"[bold]Why[/bold]: {verdict['rationale']}")
    if verdict["red_flags"]["abe_spry"]:
        console.print(
            f"[yellow]ABE Red Flags[/yellow]: {', '.join(verdict['red_flags']['abe_spry'])}"
        )
    if verdict["red_flags"]["pe_max"]:
        console.print(
            f"[yellow]PE Red Flags[/yellow]: {', '.join(verdict['red_flags']['pe_max'])}"
        )


def run_head_to_head(
    target_json_path: Path = DEFAULT_OUTPUT_DIR / "aldh3a2_c943ct_target.json",
    output_path: Path = DEFAULT_OUTPUT_DIR / "head_to_head_results.json",
) -> dict[str, Any]:
    target_data = json.loads(target_json_path.read_text(encoding="utf-8"))
    target_chrom = str(target_data["locus"]["chrom"])
    target_pos = int(target_data["locus"]["pos"])
    cache_dir = output_path.parent / "gggenome_cache"

    # 1. Design PEmax + epegRNA + PE3/PE3b constructs FIRST (fast local assertions).
    print("Designing PEmax + epegRNA + PE3/PE3b constructs...", flush=True)
    pe_design = design_pe_constructs(target_data)

    # 2. Score all 4 SpRY-ABE8e guides & screen live on GGGenome hg38
    arm1_rows: list[dict[str, Any]] = []
    all_screens: list[dict[str, Any]] = []

    print("Screening SpRY-ABE8e guides on GGGenome hg38...", flush=True)
    for guide in target_data["abe_guides"]:
        scored = score_abe_guide(guide)
        screen = query_gggenome_offtargets(
            spacer_20nt=scored["spacer_20nt"],
            editor="spry",
            target_chrom=target_chrom,
            target_pos_1based=target_pos,
            expect_on_target_at_pos=True,
            cache_dir=cache_dir,
        )
        all_screens.append(screen)
        arm1_rows.append({"scoring": scored, "offtarget_screen": screen})

    # 3. Screen primary PEmax SpCas9 spacer & top PE3 secondary nicking guide
    print("Screening PEmax + PE3 SpCas9 guides on GGGenome hg38...", flush=True)
    pe_primary_screen = query_gggenome_offtargets(
        spacer_20nt=pe_design["primary_spacer"],
        editor="spcas9",
        target_chrom=target_chrom,
        target_pos_1based=target_pos,
        expect_on_target_at_pos=True,
        cache_dir=cache_dir,
    )
    all_screens.append(pe_primary_screen)

    pe3_screen: dict[str, Any] | None = None
    if pe_design["pe3_nick_guides"]:
        top_pe3 = pe_design["pe3_nick_guides"][0]
        # PE3 nick site is offset from c.943 by ~40-90 bp on chr17
        pe3_approx_pos = target_pos + int(top_pe3["nick_distance_from_primary_nt"])
        pe3_screen = query_gggenome_offtargets(
            spacer_20nt=top_pe3["spacer_20nt"],
            editor="spcas9",
            target_chrom=target_chrom,
            target_pos_1based=pe3_approx_pos,
            expect_on_target_at_pos=True,
            cache_dir=cache_dir,
            use_fallback_k2_k3=True,
        )
        all_screens.append(pe3_screen)

    # 4. Live Ensembl GRCh38 gene/exon overlap annotation across all top off-targets
    print("Annotating top off-targets via Ensembl GRCh38...", flush=True)
    annotation_meta = annotate_offtargets_ensembl(all_screens)

    # 4. Select best SpRY-ABE8e guide by safety-adjusted score
    arm1_rows.sort(
        key=lambda r: (
            -(
                0.55 * r["offtarget_screen"]["cfd_specificity_score"]
                + 0.45 * r["scoring"]["predicted_efficiency_lnp"]
                - 10.0 * r["offtarget_screen"]["annotation_summary"]["exonic_coding"]
            )
        )
    )
    best_abe_row = arm1_rows[0]

    # 5. Quantitative head-to-head verdict
    verdict = _select_winner(
        best_abe=best_abe_row["scoring"],
        best_abe_screen=best_abe_row["offtarget_screen"],
        pe_design=pe_design,
        pe_screen=pe_primary_screen,
        pe3_screen=pe3_screen,
    )

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_locus": target_data["locus"],
        "target_protein": target_data["protein"],
        "ensembl_annotation_meta": annotation_meta,
        "arm1_abe_spry": arm1_rows,
        "arm2_prime_editing": {
            "design": pe_design,
            "primary_offtarget_screen": pe_primary_screen,
            "top_pe3_offtarget_screen": pe3_screen,
        },
        "verdict": verdict,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _print_dashboard(payload)
    print(f"\nSaved head-to-head results: {output_path}")
    return payload


def main() -> None:
    run_head_to_head()


if __name__ == "__main__":
    main()
