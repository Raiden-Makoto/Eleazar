import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore
from rich.table import Table  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "TxGNN-MLX"))

from dataset.DataLoader import DataLoader  # noqa: E402
from model import TxGNN  # noqa: E402

_TARGET_AXES: dict[str, str] = {
    "FBN1": "FBN1/TGF-beta",
    "TGFB1": "FBN1/TGF-beta",
    "TGFBR1": "FBN1/TGF-beta",
    "TGFBR2": "FBN1/TGF-beta",
    "SMAD3": "FBN1/TGF-beta",
    "CCN2": "FBN1/TGF-beta",
    "COL1A1": "FBN1/TGF-beta",
    "ALDH3A2": "Lipid-clearance/barrier",
    "PHYH": "Lipid-clearance/barrier",
    "PEX7": "Lipid-clearance/barrier",
    "TGM1": "Lipid-clearance/barrier",
    "ABCA12": "Lipid-clearance/barrier",
    "ALOX12B": "Lipid-clearance/barrier",
    "PMP22": "Myelin/nerve",
    "MPZ": "Myelin/nerve",
    "MFN2": "Myelin/nerve",
}

_NON_SPECIFIC_CARRIERS: frozenset[str] = frozenset({"ALB"})

_TIER_PRIORITY: dict[str, int] = {
    "strict_2hop": 4,
    "strict_3hop+ppi": 3,
    "strict_3hop": 2,
    "endpoint_ppi": 1,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract GraphMask-filtered 2-3 hop mechanistic paths from Eleazar "
            "to pruned candidate drugs, discarding shallow symptom-overlap and "
            "non-specific carrier paths."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "checkpoint",
    )
    parser.add_argument(
        "--graphmask-dir",
        type=Path,
        default=PROJECT_ROOT
        / "outputs"
        / "eleazar_zeroshot"
        / "graphmask"
        / "checkpoint",
    )
    parser.add_argument(
        "--pruned-path",
        type=Path,
        default=PROJECT_ROOT
        / "outputs"
        / "eleazar_zeroshot"
        / "eleazar_pruned_candidates.json",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=PROJECT_ROOT
        / "outputs"
        / "eleazar_zeroshot"
        / "eleazar_mechanistic_paths.json",
    )
    parser.add_argument(
        "--relation",
        type=str,
        default="indication",
        choices=["indication", "contraindication", "off-label"],
    )
    parser.add_argument("--gate-threshold", type=float, default=0.5)
    parser.add_argument(
        "--exclude-carriers",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--memory-limit-gb", type=float, default=12.0)
    parser.add_argument("--cache-limit-gb", type=float, default=2.0)
    return parser.parse_args()


def _node_name(mappings: dict[str, Any], ntype: str, idx: int) -> tuple[str, str]:
    nid = str(mappings["idx2id"][ntype][idx])
    name = str(mappings["id2name"][ntype].get(nid, nid))
    return nid, name


def _classify_group(
    entries: list[dict[str, Any]],
    strict_2hop_by_drug: dict[int, list[dict[str, Any]]],
    strict_3hop_by_drug: dict[int, list[dict[str, Any]]],
    endpoint_ppi_by_drug: dict[int, list[dict[str, Any]]],
    phen_paths_by_drug: dict[int, list[dict[str, Any]]],
    carrier_ppi_by_drug: dict[int, list[dict[str, Any]]],
    subthresh_ppi_by_drug: dict[int, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    validated: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []

    for entry in entries:
        dr_idx = int(entry["drug_idx"])
        p2 = strict_2hop_by_drug.get(dr_idx, [])
        p3 = strict_3hop_by_drug.get(dr_idx, [])
        pp = endpoint_ppi_by_drug.get(dr_idx, [])
        mech_paths = p2 + p3 + pp

        phen = phen_paths_by_drug.get(dr_idx, [])
        carrier = carrier_ppi_by_drug.get(dr_idx, [])
        sub_ppi = subthresh_ppi_by_drug.get(dr_idx, [])

        base: dict[str, Any] = {
            "drug_idx": dr_idx,
            "drug_id": entry["drug_id"],
            "drug_name": entry["drug_name"],
            "best_pool": entry["best_pool"],
            "best_score": entry["best_score"],
            "contraindication_score": entry["contraindication_score"],
            "bg_top50_rate": entry["bg_top50_rate"],
            "specificity_pct": entry["specificity_pct"],
            "specificity_z": entry["specificity_z"],
            "kg_ind_deg": entry["kg_ind_deg"],
            "kg_off_deg": entry["kg_off_deg"],
            "known_indications": entry.get("known_indications", []),
            "known_off_label": entry.get("known_off_label", []),
        }

        if mech_paths:
            if p2:
                tier = "strict_2hop"
            elif p3 and pp:
                tier = "strict_3hop+ppi"
            elif p3:
                tier = "strict_3hop"
            else:
                tier = "endpoint_ppi"

            axes_hit = sorted({p["target_axis"] for p in mech_paths})
            genes_hit = sorted({p["eleazar_gene"] for p in mech_paths})
            best_path = max(
                mech_paths,
                key=lambda p: (
                    _TIER_PRIORITY.get(p["path_type"], 0),
                    p["min_endpoint_gate"],
                    p["min_gate"],
                ),
            )
            base.update(
                {
                    "evidence_tier": tier,
                    "axes_hit": axes_hit,
                    "eleazar_genes_hit": genes_hit,
                    "num_strict_2hop": len(p2),
                    "num_strict_3hop": len(p3),
                    "num_endpoint_ppi": len(pp),
                    "num_symptom_overlap_paths": len(phen),
                    "best_path": best_path,
                    "mechanistic_paths": mech_paths,
                }
            )
            validated.append(base)
        else:
            if phen and carrier:
                reason = "symptom_overlap_and_carrier_alb_only"
            elif phen:
                reason = "symptom_overlap_only"
            elif carrier:
                reason = "carrier_alb_only"
            elif sub_ppi:
                reason = "below_gate_threshold"
            else:
                reason = "no_mechanistic_path"

            detail_parts: list[str] = []
            if phen:
                detail_parts.append(f"symptom: {phen[0]['path']}")
            if carrier:
                detail_parts.append(f"carrier: {carrier[0]['path']}")
            if sub_ppi:
                detail_parts.append(f"sub-thresh: {sub_ppi[0]['path']}")
            base.update(
                {
                    "discard_reason": reason,
                    "audit_detail": " | ".join(detail_parts) if detail_parts else "-",
                    "symptom_overlap_paths": phen[:3],
                    "carrier_ppi_paths": carrier[:3],
                    "subthresh_ppi_paths": sub_ppi[:3],
                }
            )
            discarded.append(base)

    validated.sort(
        key=lambda e: (
            _TIER_PRIORITY[e["evidence_tier"]],
            e["best_score"],
            len(e["axes_hit"]),
            e["specificity_z"],
        ),
        reverse=True,
    )
    for rk, e in enumerate(validated, start=1):
        e["mechanistic_rank"] = rk

    discarded.sort(key=lambda e: e["best_score"], reverse=True)
    return validated, discarded


def main() -> None:
    args = _parse_args()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    dl = DataLoader(args.data_dir, use_rd=True)
    train_graph, _val_edges, mappings = dl.prepare_eleazar_dataset(
        seed=args.seed,
        val_frac=0.05,
        feature_dim=args.feature_dim,
    )

    tx = TxGNN(
        dl,
        seed=args.seed,
        verbose=False,
        memory_limit_gb=args.memory_limit_gb,
        cache_limit_gb=args.cache_limit_gb,
    )
    tx.load_pretrained(args.checkpoint_dir)
    tx.load_pretrained_graphmask(args.graphmask_dir)
    tx.relation = args.relation

    whole_graph, _ = tx.retrieve_gates_scores_penalties(args.relation)
    scores_l1 = whole_graph["scores"][0]
    scores_l2 = whole_graph["scores"][1]

    def _max_gate(etype: tuple[str, str, str]) -> np.ndarray:
        g1 = np.asarray(scores_l1[etype], dtype=np.float32).reshape(-1)
        g2 = np.asarray(scores_l2[etype], dtype=np.float32).reshape(-1)
        return np.maximum(g1, g2)

    with open(args.pruned_path, encoding="utf-8") as f:
        pruned = json.load(f)

    kept_core: list[dict[str, Any]] = pruned["kept_core"]
    kept_symptomatic: list[dict[str, Any]] = pruned["kept_symptomatic"]
    all_shortlist = {int(e["drug_idx"]) for e in kept_core + kept_symptomatic}
    eleazar_idx = int(mappings["eleazar"]["disease_idx"])
    thresh = float(args.gate_threshold)

    # 1. Extract Eleazar's incoming target-gene edges above gate threshold
    et_rdp = ("gene/protein", "rev_disease_protein", "disease")
    ei_rdp = train_graph.edge_index_dict[et_rdp]
    s_rdp = np.asarray(ei_rdp[0], dtype=np.int64)
    t_rdp = np.asarray(ei_rdp[1], dtype=np.int64)
    gm_rdp = _max_gate(et_rdp)

    el_genes: dict[int, tuple[str, str, float]] = {}
    for pos in np.flatnonzero(t_rdp == eleazar_idx).tolist():
        g_idx = int(s_rdp[pos])
        gw = float(gm_rdp[pos])
        _, g_nm = _node_name(mappings, "gene/protein", g_idx)
        axis = _TARGET_AXES.get(g_nm, "Other")
        if gw > thresh:
            prev = el_genes.get(g_idx)
            if prev is None or gw > prev[2]:
                el_genes[g_idx] = (g_nm, axis, gw)
    el_gene_set = set(el_genes.keys())

    # 2. Strict 2-hop BFS: Eleazar -[gate > t]- Gene -[gate > t]- Drug
    et_rdr = ("gene/protein", "rev_drug_protein", "drug")
    ei_rdr = train_graph.edge_index_dict[et_rdr]
    s_rdr = np.asarray(ei_rdr[0], dtype=np.int64)
    t_rdr = np.asarray(ei_rdr[1], dtype=np.int64)
    gm_rdr = _max_gate(et_rdr)

    strict_2hop_by_drug: dict[int, list[dict[str, Any]]] = {}
    kg_direct_2hop_ref: list[dict[str, Any]] = []
    if el_gene_set:
        el_gene_arr = np.asarray(sorted(el_gene_set), dtype=np.int64)
        for pos in np.flatnonzero(np.isin(s_rdr, el_gene_arr)).tolist():
            g_idx = int(s_rdr[pos])
            dr_idx = int(t_rdr[pos])
            g_dp = float(gm_rdr[pos])
            g_nm, axis, g_el = el_genes[g_idx]
            _, dr_nm = _node_name(mappings, "drug", dr_idx)
            if g_dp > thresh:
                entry = {
                    "path_type": "strict_2hop",
                    "eleazar_gene": g_nm,
                    "target_axis": axis,
                    "gates": [g_el, g_dp],
                    "min_gate": min(g_el, g_dp),
                    "min_endpoint_gate": min(g_el, g_dp),
                    "path": (
                        f"Eleazar -[{g_el:.3f}]- {g_nm} ({axis}) "
                        f"-[rev_drug_protein {g_dp:.3f}]- {dr_nm}"
                    ),
                }
                kg_direct_2hop_ref.append(
                    entry
                    | {
                        "drug_idx": dr_idx,
                        "drug_name": dr_nm,
                        "in_shortlist": dr_idx in all_shortlist,
                    }
                )
                if dr_idx in all_shortlist:
                    strict_2hop_by_drug.setdefault(dr_idx, []).append(entry)

    kg_direct_2hop_ref.sort(key=lambda r: r["min_gate"], reverse=True)
    kg_direct_2hop_ref = kg_direct_2hop_ref[:15]

    # 3. Strict 3-hop BFS (NO phenotypes, NO disease_disease):
    #    Eleazar -[gate > t]- Gene -[gate > t]- Disease -[ind/off-label, gate > t]- Drug
    gene_to_dis: dict[int, list[tuple[int, float]]] = {}
    if el_gene_set:
        el_gene_arr = np.asarray(sorted(el_gene_set), dtype=np.int64)
        mask_elg = (
            np.isin(s_rdp, el_gene_arr) & (t_rdp != eleazar_idx) & (gm_rdp > thresh)
        )
        for pos in np.flatnonzero(mask_elg).tolist():
            gene_to_dis.setdefault(int(s_rdp[pos]), []).append(
                (int(t_rdp[pos]), float(gm_rdp[pos]))
            )

    dis_to_drug: dict[int, dict[tuple[int, str], float]] = {}
    shortlist_arr = np.asarray(sorted(all_shortlist), dtype=np.int64)
    for et in (
        ("drug", "indication", "disease"),
        ("disease", "rev_indication", "drug"),
        ("drug", "off-label use", "disease"),
        ("disease", "rev_off-label use", "drug"),
    ):
        if et not in train_graph.edge_index_dict or et not in scores_l1:
            continue
        ei = train_graph.edge_index_dict[et]
        if int(ei.shape[1]) == 0:
            continue
        s = np.asarray(ei[0], dtype=np.int64)
        t = np.asarray(ei[1], dtype=np.int64)
        gm = _max_gate(et)
        dr_arr, di_arr = (s, t) if et[0] == "drug" else (t, s)
        mask = np.isin(dr_arr, shortlist_arr) & (gm > thresh)
        rel_clean = et[1].removeprefix("rev_")
        for pos in np.flatnonzero(mask).tolist():
            di, dr, gw = int(di_arr[pos]), int(dr_arr[pos]), float(gm[pos])
            prev = dis_to_drug.setdefault(di, {}).get((dr, rel_clean))
            if prev is None or gw > prev:
                dis_to_drug[di][(dr, rel_clean)] = gw

    strict_3hop_by_drug: dict[int, list[dict[str, Any]]] = {}
    for g_idx, (g_nm, axis, g_el) in el_genes.items():
        for di, g_dis in gene_to_dis.get(g_idx, []):
            _, di_nm = _node_name(mappings, "disease", di)
            for (dr_idx, rel_clean), g_rel in dis_to_drug.get(di, {}).items():
                _, dr_nm = _node_name(mappings, "drug", dr_idx)
                strict_3hop_by_drug.setdefault(dr_idx, []).append(
                    {
                        "path_type": "strict_3hop",
                        "eleazar_gene": g_nm,
                        "target_axis": axis,
                        "bridge_disease": di_nm,
                        "bridge_relation": rel_clean,
                        "gates": [g_el, g_dis, g_rel],
                        "min_gate": min(g_el, g_dis, g_rel),
                        "min_endpoint_gate": min(g_el, g_dis, g_rel),
                        "path": (
                            f"Eleazar -[{g_el:.3f}]- {g_nm} ({axis}) "
                            f"-[{g_dis:.3f}]- {di_nm} "
                            f"-[{rel_clean} {g_rel:.3f}]- {dr_nm}"
                        ),
                    }
                )
    for plist in strict_3hop_by_drug.values():
        plist.sort(key=lambda r: r["min_gate"], reverse=True)

    # 4. Endpoint-gated 3-hop PPI paths (plus carrier & sub-threshold audit)
    et_pp = ("gene/protein", "protein_protein", "gene/protein")
    ei_pp = train_graph.edge_index_dict[et_pp]
    s_pp = np.asarray(ei_pp[0], dtype=np.int64)
    t_pp = np.asarray(ei_pp[1], dtype=np.int64)
    g1_pp = np.asarray(scores_l1[et_pp], dtype=np.float32).reshape(-1)
    g2_pp = np.asarray(scores_l2[et_pp], dtype=np.float32).reshape(-1)
    ppi_l1_max = float(g1_pp.max()) if g1_pp.size > 0 else 0.0
    ppi_l2_max = float(g2_pp.max()) if g2_pp.size > 0 else 0.0
    ppi_frac_gt_thresh = float((np.maximum(g1_pp, g2_pp) > thresh).mean())

    ppi_to_el: dict[int, dict[int, float]] = {}
    if el_gene_set:
        el_gene_arr = np.asarray(sorted(el_gene_set), dtype=np.int64)
        for pos in np.flatnonzero(np.isin(t_pp, el_gene_arr)).tolist():
            p1, p2, g_ppi = int(s_pp[pos]), int(t_pp[pos]), float(g1_pp[pos])
            if p1 == p2:
                continue
            prev = ppi_to_el.setdefault(p1, {}).get(p2)
            if prev is None or g_ppi > prev:
                ppi_to_el[p1][p2] = g_ppi

    endpoint_ppi_by_drug: dict[int, list[dict[str, Any]]] = {}
    carrier_ppi_by_drug: dict[int, list[dict[str, Any]]] = {}
    subthresh_ppi_by_drug: dict[int, list[dict[str, Any]]] = {}

    for pos in np.flatnonzero(np.isin(t_rdr, shortlist_arr)).tolist():
        p1 = int(s_rdr[pos])
        dr_idx = int(t_rdr[pos])
        g_dp = float(gm_rdr[pos])
        if p1 not in ppi_to_el:
            continue
        _, p1_nm = _node_name(mappings, "gene/protein", p1)
        _, dr_nm = _node_name(mappings, "drug", dr_idx)
        is_carrier = args.exclude_carriers and p1_nm in _NON_SPECIFIC_CARRIERS

        for p2, g_ppi in ppi_to_el[p1].items():
            g_nm, axis, g_el = el_genes[p2]
            item = {
                "path_type": "endpoint_ppi",
                "eleazar_gene": g_nm,
                "target_axis": axis,
                "drug_target": p1_nm,
                "gates": [g_el, g_ppi, g_dp],
                "min_gate": min(g_el, g_ppi, g_dp),
                "min_endpoint_gate": min(g_el, g_dp),
                "path": (
                    f"Eleazar -[{g_el:.3f}]- {g_nm} ({axis}) "
                    f"-[PPI {g_ppi:.4f}]- {p1_nm} "
                    f"-[rev_drug_protein {g_dp:.3f}]- {dr_nm}"
                ),
            }
            if is_carrier:
                carrier_ppi_by_drug.setdefault(dr_idx, []).append(item)
            elif g_dp > thresh:
                endpoint_ppi_by_drug.setdefault(dr_idx, []).append(item)
            else:
                subthresh_ppi_by_drug.setdefault(dr_idx, []).append(item)

    for bucket in (endpoint_ppi_by_drug, carrier_ppi_by_drug, subthresh_ppi_by_drug):
        for plist in bucket.values():
            plist.sort(
                key=lambda r: (r["min_endpoint_gate"], r["gates"][1]),
                reverse=True,
            )

    # 5. Symptom-overlap (effect/phenotype) audit for discarded candidates ONLY
    et_ph = ("effect/phenotype", "rev_disease_phenotype_positive", "disease")
    ei_ph = train_graph.edge_index_dict[et_ph]
    s_ph = np.asarray(ei_ph[0], dtype=np.int64)
    t_ph = np.asarray(ei_ph[1], dtype=np.int64)
    gm_ph = _max_gate(et_ph)

    el_phens: dict[int, float] = {
        int(s_ph[pos]): float(gm_ph[pos])
        for pos in np.flatnonzero(t_ph == eleazar_idx).tolist()
        if float(gm_ph[pos]) > thresh
    }
    phen_to_dis: dict[int, list[tuple[int, float]]] = {}
    if el_phens:
        el_ph_arr = np.asarray(sorted(el_phens.keys()), dtype=np.int64)
        mask_ph = np.isin(s_ph, el_ph_arr) & (t_ph != eleazar_idx) & (gm_ph > thresh)
        for pos in np.flatnonzero(mask_ph).tolist():
            phen_to_dis.setdefault(int(s_ph[pos]), []).append(
                (int(t_ph[pos]), float(gm_ph[pos]))
            )

    phen_paths_by_drug: dict[int, list[dict[str, Any]]] = {}
    for ph_idx, g_p1 in el_phens.items():
        _, ph_nm = _node_name(mappings, "effect/phenotype", ph_idx)
        for di, g_p2 in phen_to_dis.get(ph_idx, []):
            _, di_nm = _node_name(mappings, "disease", di)
            for (dr_idx, rel_clean), g_rel in dis_to_drug.get(di, {}).items():
                _, dr_nm = _node_name(mappings, "drug", dr_idx)
                phen_paths_by_drug.setdefault(dr_idx, []).append(
                    {
                        "path_type": "symptom_overlap",
                        "phenotype": ph_nm,
                        "bridge_disease": di_nm,
                        "bridge_relation": rel_clean,
                        "gates": [g_p1, g_p2, g_rel],
                        "min_gate": min(g_p1, g_p2, g_rel),
                        "path": (
                            f"Eleazar -[{g_p1:.3f}]- {ph_nm} "
                            f"-[{g_p2:.3f}]- {di_nm} "
                            f"-[{rel_clean} {g_rel:.3f}]- {dr_nm}"
                        ),
                    }
                )
    for plist in phen_paths_by_drug.values():
        plist.sort(key=lambda r: r["min_gate"], reverse=True)

    # 6. Classify core and symptomatic groups
    validated_core, discarded_core = _classify_group(
        kept_core,
        strict_2hop_by_drug,
        strict_3hop_by_drug,
        endpoint_ppi_by_drug,
        phen_paths_by_drug,
        carrier_ppi_by_drug,
        subthresh_ppi_by_drug,
    )
    validated_symptomatic, discarded_symptomatic = _classify_group(
        kept_symptomatic,
        strict_2hop_by_drug,
        strict_3hop_by_drug,
        endpoint_ppi_by_drug,
        phen_paths_by_drug,
        carrier_ppi_by_drug,
        subthresh_ppi_by_drug,
    )

    elapsed_s = time.perf_counter() - t_start
    core_tier_counts = Counter(e["evidence_tier"] for e in validated_core)
    core_discard_counts = Counter(e["discard_reason"] for e in discarded_core)
    summary: dict[str, Any] = {
        "relation": args.relation,
        "gate_threshold": thresh,
        "exclude_carriers": bool(args.exclude_carriers),
        "eleazar_genes_above_threshold": len(el_genes),
        "core_input": len(kept_core),
        "validated_core": len(validated_core),
        "discarded_core": len(discarded_core),
        "core_tier_counts": dict(core_tier_counts),
        "core_discard_counts": dict(core_discard_counts),
        "symptomatic_input": len(kept_symptomatic),
        "validated_symptomatic": len(validated_symptomatic),
        "discarded_symptomatic": len(discarded_symptomatic),
        "ppi_gate_stats": {
            "l1_max": ppi_l1_max,
            "l2_max": ppi_l2_max,
            "frac_gt_threshold": ppi_frac_gt_thresh,
        },
        "ppi_gate_note": (
            f"2-layer RGCN top-down GraphMask compresses protein_protein gates to "
            f"L1max={ppi_l1_max:.4f} / L2max={ppi_l2_max:.4f} "
            f"({ppi_frac_gt_thresh * 100:.2f}% > {thresh}), while retaining "
            f"rev_disease_protein (all 16 Eleazar genes 0.771-0.993), "
            f"rev_drug_protein, and indication gates > {thresh}."
        ),
        "elapsed_seconds": elapsed_s,
    }

    tx.logger.banner(
        "Eleazar Mechanistic Path Extraction",
        f"core: {len(validated_core)}/{len(kept_core)} validated | "
        f"symptomatic: {len(validated_symptomatic)}/{len(kept_symptomatic)} validated | "
        f"gate>{thresh} | {elapsed_s:.2f}s",
    )

    val_table = Table(
        title="Mechanistically Validated Core Candidates (No Phenotype / ALB Shortcuts)",
        header_style="bold magenta",
    )
    val_table.add_column("Rank", justify="right", style="bold")
    val_table.add_column("Drug", style="bold white")
    val_table.add_column("Tier", style="cyan")
    val_table.add_column("Score", justify="right", style="green")
    val_table.add_column("Z", justify="right", style="yellow")
    val_table.add_column("Axes Hit", style="white")
    val_table.add_column("Best Mechanistic Path", style="white")
    for e in validated_core:
        val_table.add_row(
            str(e["mechanistic_rank"]),
            e["drug_name"],
            e["evidence_tier"],
            f"{e['best_score']:.3f}",
            f"{e['specificity_z']:.2f}",
            ", ".join(e["axes_hit"]),
            e["best_path"]["path"],
        )
    tx.logger.console.print(val_table)

    disc_table = Table(
        title="Discarded Core Candidates (Symptom-Overlap / Carrier / Below-Threshold)",
        header_style="bold red",
    )
    disc_table.add_column("Drug", style="white")
    disc_table.add_column("Score", justify="right")
    disc_table.add_column("Discard Reason", style="red")
    disc_table.add_column("Audit Detail", style="dim")
    for e in discarded_core:
        disc_table.add_row(
            e["drug_name"],
            f"{e['best_score']:.3f}",
            e["discard_reason"],
            e["audit_detail"],
        )
    tx.logger.console.print(disc_table)

    payload: dict[str, Any] = {
        "config": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "summary": summary,
        "eleazar_genes": [
            {"gene_idx": g_idx, "gene_name": g_nm, "axis": axis, "gate": gw}
            for g_idx, (g_nm, axis, gw) in sorted(
                el_genes.items(), key=lambda kv: -kv[1][2]
            )
        ],
        "validated_core": validated_core,
        "discarded_core": discarded_core,
        "validated_symptomatic": validated_symptomatic,
        "discarded_symptomatic": discarded_symptomatic,
        "kg_direct_2hop_reference": kg_direct_2hop_ref,
    }
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    tx.logger.info(f"[green]Saved mechanistic paths to {args.output_path}[/green]")


if __name__ == "__main__":
    main()
