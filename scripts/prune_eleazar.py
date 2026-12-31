import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import mlx.core as mx  # type: ignore
import numpy as np  # type: ignore
from mlx_graphs.data import HeteroGraphData  # type: ignore
from rich.table import Table  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "TxGNN-MLX"))

from dataset.DataLoader import DataLoader  # noqa: E402
from model import TxGNN  # noqa: E402

_BROAD_IMMUNOSUPPRESSANTS_AND_STEROIDS: frozenset[str] = frozenset(
    {
        "cyclosporine",
        "azathioprine",
        "methotrexate",
        "mercaptopurine",
        "everolimus",
        "sirolimus",
        "tacrolimus",
        "mycophenolic acid",
        "cyclophosphamide",
        "thalidomide",
        "prednisone",
        "prednisolone",
        "methylprednisolone",
        "dexamethasone",
        "betamethasone",
        "hydrocortisone",
        "hydrocortisone acetate",
        "triamcinolone",
        "cortisone acetate",
        "isoflupredone acetate",
        "etanercept",
        "infliximab",
        "adalimumab",
    }
)

_SYMPTOMATIC_NSAIDS_STIMULANTS_EXCIPIENTS: frozenset[str] = frozenset(
    {
        "naproxen",
        "indomethacin",
        "diclofenac",
        "fenoprofen",
        "piroxicam",
        "tenoxicam",
        "diflunisal",
        "etodolac",
        "ketorolac",
        "flurbiprofen",
        "celecoxib",
        "nabumetone",
        "sulindac",
        "dexibuprofen",
        "proglumetacin",
        "salicylamide",
        "amphetamine",
        "dextroamphetamine",
        "lisdexamfetamine",
        "modafinil",
        "armodafinil",
        "povidone",
    }
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prune top net_score and off-label use candidates for Eleazar by "
            "removing high-contraindication hits, promiscuous hub drugs, and "
            "broad corticosteroids/immunosuppressants."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "checkpoint",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=PROJECT_ROOT
        / "outputs"
        / "eleazar_zeroshot"
        / "eleazar_pruned_candidates.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--bg-diseases", type=int, default=500)
    parser.add_argument("--max-contra", type=float, default=0.15)
    parser.add_argument("--max-bg-top50-rate", type=float, default=0.10)
    parser.add_argument("--max-bg-ge05-rate", type=float, default=0.10)
    parser.add_argument("--min-specificity-pct", type=float, default=0.95)
    parser.add_argument("--min-specificity-z", type=float, default=2.5)
    parser.add_argument("--max-pos-dd-degree", type=int, default=12)
    parser.add_argument(
        "--require-pos-support",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--strip-broad-immunosuppressants",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--memory-limit-gb", type=float, default=12.0)
    parser.add_argument("--cache-limit-gb", type=float, default=2.0)
    return parser.parse_args()


def _node_name(mappings: dict[str, Any], ntype: str, idx: int) -> tuple[str, str]:
    nid = str(mappings["idx2id"][ntype][idx])
    name = str(mappings["id2name"][ntype].get(nid, nid))
    return nid, name


def _score_batch(
    model: Any,
    train_graph: HeteroGraphData,
    h: dict[str, mx.array],
    disease_ids: np.ndarray,
    rev_rel: str,
    drug_ids: np.ndarray,
) -> np.ndarray:
    d_arr = np.asarray(disease_ids, dtype=np.int32)
    dr_arr = np.asarray(drug_ids, dtype=np.int32)
    src = mx.array(np.repeat(d_arr, len(dr_arr)), dtype=mx.int32)
    dst = mx.array(np.tile(dr_arr, len(d_arr)), dtype=mx.int32)
    et = ("disease", rev_rel, "drug")
    g_eval = HeteroGraphData(
        edge_index_dict={et: mx.stack([src, dst], axis=0)},
        num_nodes_dict=dict(train_graph.num_nodes),
    )
    pred_rel, _ = model.pred(g_eval, train_graph, h, pretrain_mode=False)
    probs = mx.sigmoid(pred_rel[et].reshape(len(d_arr), len(dr_arr)))
    mx.eval(probs)
    return np.asarray(probs, dtype=np.float32)


def _compute_bg_stats(
    bg_mat: np.ndarray,
    el_vec: np.ndarray,
) -> dict[str, np.ndarray]:
    mean = bg_mat.mean(axis=0)
    std = bg_mat.std(axis=0)
    k_eff = min(50, bg_mat.shape[1] - 1)
    top50_mask = np.zeros_like(bg_mat, dtype=np.bool_)
    top50_idx = np.argpartition(-bg_mat, k_eff, axis=1)[:, :k_eff]
    np.put_along_axis(top50_mask, top50_idx, True, axis=1)
    return {
        "bg_mean": mean,
        "bg_std": std,
        "bg_top50_rate": top50_mask.mean(axis=0),
        "bg_ge05_rate": (bg_mat >= 0.5).mean(axis=0),
        "specificity_pct": (bg_mat < el_vec[None, :]).mean(axis=0),
        "specificity_z": (el_vec - mean) / (std + 1e-6),
    }


def _evaluate_pool_rules(
    *,
    pool_name: str,
    contra_score: float,
    deg_ind: int,
    deg_off: int,
    bg_top50_rate: float,
    bg_ge05_rate: float,
    specificity_pct: float,
    specificity_z: float,
    drug_name_lower: str,
    args: argparse.Namespace,
) -> list[str]:
    reasons: list[str] = []
    if contra_score > args.max_contra:
        reasons.append("high_contra")
    if args.require_pos_support:
        if pool_name == "net_score" and deg_ind < 1:
            reasons.append("zero_pos_support")
        elif pool_name == "off-label use" and (deg_ind + deg_off) < 1:
            reasons.append("zero_pos_support")
    if bg_top50_rate > args.max_bg_top50_rate:
        reasons.append("promiscuous_bg_top50")
    if bg_ge05_rate > args.max_bg_ge05_rate:
        reasons.append("promiscuous_bg_ge05")
    if specificity_pct < args.min_specificity_pct:
        reasons.append("low_specificity_pct")
    if specificity_z < args.min_specificity_z:
        reasons.append("low_specificity_z")
    if (deg_ind + deg_off) >= args.max_pos_dd_degree:
        reasons.append("high_dd_hub")
    if (
        args.strip_broad_immunosuppressants
        and drug_name_lower in _BROAD_IMMUNOSUPPRESSANTS_AND_STEROIDS
    ):
        reasons.append("broad_immunosuppressant_or_steroid")
    return reasons


def _format_context(entry: dict[str, Any]) -> str:
    parts: list[str] = []
    if entry["direct_eleazar_targets"]:
        parts.append("Direct: " + ", ".join(entry["direct_eleazar_targets"][:3]))
    if entry["ppi_links_to_eleazar"]:
        parts.append("PPI: " + ", ".join(entry["ppi_links_to_eleazar"][:2]))
    known = entry["known_indications"] or entry["known_off_label"]
    if known:
        parts.append("Known: " + ", ".join(known[:2]))
    return " | ".join(parts) if parts else "-"


def main() -> None:
    args = _parse_args()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    dl = DataLoader(args.data_dir, use_rd=True)
    train_graph, val_edges, mappings = dl.prepare_eleazar_dataset(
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
    model = tx.best_model
    assert model is not None
    model.eval()

    num_drugs = train_graph.num_nodes["drug"]
    num_diseases = train_graph.num_nodes["disease"]
    eleazar_idx = int(mappings["eleazar"]["disease_idx"])

    # Collect clinical drugs, KG degrees, and known disease links (train + val)
    deg_ind = np.zeros(num_drugs, dtype=np.int64)
    deg_off = np.zeros(num_drugs, dtype=np.int64)
    deg_con = np.zeros(num_drugs, dtype=np.int64)
    drug_ind_diseases: dict[int, set[str]] = {}
    drug_off_diseases: dict[int, set[str]] = {}
    clinical_set: set[int] = set()

    for src_dict in (train_graph.edge_index_dict, val_edges):
        for rel, deg_arr, dmap in (
            ("indication", deg_ind, drug_ind_diseases),
            ("off-label use", deg_off, drug_off_diseases),
            ("contraindication", deg_con, None),
        ):
            et = ("drug", rel, "disease")
            if et in src_dict and int(src_dict[et].shape[1]) > 0:
                u = np.asarray(src_dict[et][0], dtype=np.int64)
                v = np.asarray(src_dict[et][1], dtype=np.int64)
                clinical_set.update(u.tolist())
                np.add.at(deg_arr, u, 1)
                if dmap is not None:
                    for dr, dis in zip(u.tolist(), v.tolist()):
                        _, d_nm = _node_name(mappings, "disease", dis)
                        dmap.setdefault(dr, set()).add(d_nm)

    clinical_idx = np.asarray(sorted(clinical_set), dtype=np.int64)

    # Collect drug targets, Eleazar genes, and 1-hop Eleazar PPI neighbors
    drug_genes: dict[int, set[int]] = {}
    et_dp = ("drug", "drug_protein", "gene/protein")
    if et_dp in train_graph.edge_index_dict:
        ei_dp = train_graph.edge_index_dict[et_dp]
        if int(ei_dp.shape[1]) > 0:
            u = np.asarray(ei_dp[0], dtype=np.int64)
            v = np.asarray(ei_dp[1], dtype=np.int64)
            for dr, g in zip(u.tolist(), v.tolist()):
                drug_genes.setdefault(dr, set()).add(g)

    eleazar_genes: set[int] = set()
    et_ep = ("disease", "disease_protein", "gene/protein")
    if et_ep in train_graph.edge_index_dict:
        ei_ep = train_graph.edge_index_dict[et_ep]
        if int(ei_ep.shape[1]) > 0:
            u = np.asarray(ei_ep[0], dtype=np.int64)
            v = np.asarray(ei_ep[1], dtype=np.int64)
            eleazar_genes.update(v[u == eleazar_idx].tolist())

    ppi_1hop: dict[int, set[int]] = {}
    et_pp = ("gene/protein", "protein_protein", "gene/protein")
    if et_pp in train_graph.edge_index_dict and eleazar_genes:
        ei_pp = train_graph.edge_index_dict[et_pp]
        if int(ei_pp.shape[1]) > 0:
            u = np.asarray(ei_pp[0], dtype=np.int64)
            v = np.asarray(ei_pp[1], dtype=np.int64)
            mask = np.isin(v, list(eleazar_genes))
            for g_src, g_el in zip(u[mask].tolist(), v[mask].tolist()):
                ppi_1hop.setdefault(g_src, set()).add(g_el)

    # Deterministic background disease panel (>= 3 gene/phenotype edges)
    bio_deg = np.zeros(num_diseases, dtype=np.int64)
    for et in (
        ("disease", "disease_protein", "gene/protein"),
        ("disease", "disease_phenotype_positive", "effect/phenotype"),
    ):
        if et in train_graph.edge_index_dict:
            ei = train_graph.edge_index_dict[et]
            if int(ei.shape[1]) > 0:
                u = np.asarray(ei[0], dtype=np.int64)
                np.add.at(bio_deg, u, 1)

    eligible = np.flatnonzero((bio_deg >= 3) & (np.arange(num_diseases) != eleazar_idx))
    rng = np.random.default_rng(args.seed)
    n_bg = min(args.bg_diseases, len(eligible))
    bg_diseases = rng.choice(eligible, size=n_bg, replace=False)
    all_queries = np.concatenate([[eleazar_idx], bg_diseases])

    # Compute node embeddings once and run batched scoring for all 3 relations
    h = model(train_graph, return_h=True)
    mx.eval(*h.values())

    ind_mat = _score_batch(
        model, train_graph, h, all_queries, "rev_indication", clinical_idx
    )
    off_mat = _score_batch(
        model, train_graph, h, all_queries, "rev_off-label use", clinical_idx
    )
    con_mat = _score_batch(
        model, train_graph, h, all_queries, "rev_contraindication", clinical_idx
    )
    net_mat = ind_mat * (1.0 - con_mat)
    off_net_mat = off_mat * (1.0 - con_mat)

    el_ind, bg_ind = ind_mat[0], ind_mat[1:]
    el_off, bg_off = off_mat[0], off_mat[1:]
    el_con = con_mat[0]
    el_net, bg_net = net_mat[0], net_mat[1:]
    el_off_net, bg_off_net = off_net_mat[0], off_net_mat[1:]
    del bg_ind, bg_off

    stats_by_pool = {
        "net_score": _compute_bg_stats(bg_net, el_net),
        "off-label use": _compute_bg_stats(bg_off_net, el_off_net),
    }

    top_net_pos = np.argsort(-el_net, kind="mergesort")[: args.top_k].tolist()
    top_off_pos = np.argsort(-el_off, kind="mergesort")[: args.top_k].tolist()

    source_ranks: dict[int, dict[str, int]] = {}
    for rk, pos in enumerate(top_net_pos, start=1):
        source_ranks.setdefault(pos, {})["net_score"] = rk
    for rk, pos in enumerate(top_off_pos, start=1):
        source_ranks.setdefault(pos, {})["off-label use"] = rk

    kept_all: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    drop_reason_counts: Counter[str] = Counter()

    for pos, pool_rank_map in source_ranks.items():
        dr_idx = int(clinical_idx[pos])
        dr_id, dr_nm = _node_name(mappings, "drug", dr_idx)
        dr_lower = dr_nm.lower()

        pool_scores = {
            "net_score": float(el_net[pos]),
            "off-label use": float(el_off_net[pos]),
        }

        passed_pools: list[str] = []
        pool_eval: dict[str, dict[str, Any]] = {}
        for pool_name in ("net_score", "off-label use"):
            if pool_name not in pool_rank_map:
                continue
            st = stats_by_pool[pool_name]
            reasons = _evaluate_pool_rules(
                pool_name=pool_name,
                contra_score=float(el_con[pos]),
                deg_ind=int(deg_ind[dr_idx]),
                deg_off=int(deg_off[dr_idx]),
                bg_top50_rate=float(st["bg_top50_rate"][pos]),
                bg_ge05_rate=float(st["bg_ge05_rate"][pos]),
                specificity_pct=float(st["specificity_pct"][pos]),
                specificity_z=float(st["specificity_z"][pos]),
                drug_name_lower=dr_lower,
                args=args,
            )
            pool_eval[pool_name] = {
                "source_rank": pool_rank_map[pool_name],
                "pool_score": pool_scores[pool_name],
                "bg_mean": float(st["bg_mean"][pos]),
                "bg_std": float(st["bg_std"][pos]),
                "bg_top50_rate": float(st["bg_top50_rate"][pos]),
                "bg_ge05_rate": float(st["bg_ge05_rate"][pos]),
                "specificity_pct": float(st["specificity_pct"][pos]),
                "specificity_z": float(st["specificity_z"][pos]),
                "passed": len(reasons) == 0,
                "drop_reasons": reasons,
            }
            if not reasons:
                passed_pools.append(pool_name)

        targets = drug_genes.get(dr_idx, set())
        direct_el = sorted(
            _node_name(mappings, "gene/protein", g)[1]
            for g in (targets & eleazar_genes)
        )
        ppi_links = sorted(
            {
                f"{_node_name(mappings, 'gene/protein', g)[1]}->{_node_name(mappings, 'gene/protein', eg)[1]}"
                for g in targets
                if g in ppi_1hop
                for eg in ppi_1hop[g]
            }
        )[:6]

        base_entry: dict[str, Any] = {
            "drug_idx": dr_idx,
            "drug_id": dr_id,
            "drug_name": dr_nm,
            "net_score": float(el_net[pos]),
            "indication_score": float(el_ind[pos]),
            "off_label_score": float(el_off[pos]),
            "off_label_net_score": float(el_off_net[pos]),
            "contraindication_score": float(el_con[pos]),
            "kg_ind_deg": int(deg_ind[dr_idx]),
            "kg_off_deg": int(deg_off[dr_idx]),
            "kg_con_deg": int(deg_con[dr_idx]),
            "source_ranks": pool_rank_map,
            "pool_eval": pool_eval,
            "direct_eleazar_targets": direct_el,
            "ppi_links_to_eleazar": ppi_links,
            "known_indications": sorted(drug_ind_diseases.get(dr_idx, set()))[:5],
            "known_off_label": sorted(drug_off_diseases.get(dr_idx, set()))[:5],
        }

        if passed_pools:
            best_pool = max(
                passed_pools,
                key=lambda p: (
                    pool_eval[p]["pool_score"],
                    pool_eval[p]["specificity_z"],
                ),
            )
            best_metrics = pool_eval[best_pool]
            base_entry.update(
                {
                    "passed_pools": passed_pools,
                    "best_pool": best_pool,
                    "best_score": best_metrics["pool_score"],
                    "bg_top50_rate": best_metrics["bg_top50_rate"],
                    "bg_ge05_rate": best_metrics["bg_ge05_rate"],
                    "specificity_pct": best_metrics["specificity_pct"],
                    "specificity_z": best_metrics["specificity_z"],
                    "category": (
                        "symptomatic_nsaid_stimulant_excipient"
                        if dr_lower in _SYMPTOMATIC_NSAIDS_STIMULANTS_EXCIPIENTS
                        else "core"
                    ),
                }
            )
            kept_all.append(base_entry)
        else:
            all_reasons = sorted(
                {r for ev in pool_eval.values() for r in ev["drop_reasons"]}
            )
            for r in all_reasons:
                drop_reason_counts[r] += 1
            worst_pool = max(pool_eval.keys(), key=lambda p: pool_eval[p]["pool_score"])
            w_metrics = pool_eval[worst_pool]
            base_entry.update(
                {
                    "passed_pools": [],
                    "best_pool": worst_pool,
                    "best_score": w_metrics["pool_score"],
                    "bg_top50_rate": w_metrics["bg_top50_rate"],
                    "bg_ge05_rate": w_metrics["bg_ge05_rate"],
                    "specificity_pct": w_metrics["specificity_pct"],
                    "specificity_z": w_metrics["specificity_z"],
                    "drop_reasons": all_reasons,
                }
            )
            dropped.append(base_entry)

    def _sort_key(entry: dict[str, Any]) -> tuple[float, float]:
        return (entry["best_score"], entry["specificity_z"])

    kept_all.sort(key=_sort_key, reverse=True)
    kept_core = [e for e in kept_all if e["category"] == "core"]
    kept_symptomatic = [e for e in kept_all if e["category"] != "core"]
    dropped.sort(key=_sort_key, reverse=True)

    for grp in (kept_all, kept_core, kept_symptomatic):
        for rk, entry in enumerate(grp, start=1):
            if grp is kept_all:
                entry["pruned_rank_all"] = rk
            elif grp is kept_core:
                entry["pruned_rank_core"] = rk
            else:
                entry["pruned_rank_symptomatic"] = rk

    elapsed_s = time.perf_counter() - t_start
    summary: dict[str, Any] = {
        "clinical_drug_pool": int(len(clinical_idx)),
        "bg_diseases": int(n_bg),
        "top_k_per_pool": int(args.top_k),
        "union_candidates": int(len(source_ranks)),
        "kept_all": int(len(kept_all)),
        "kept_core": int(len(kept_core)),
        "kept_symptomatic": int(len(kept_symptomatic)),
        "dropped": int(len(dropped)),
        "drop_reason_counts": dict(drop_reason_counts.most_common()),
        "elapsed_seconds": elapsed_s,
    }

    tx.logger.banner(
        "Eleazar Candidate Pruning",
        f"union={summary['union_candidates']} (top {args.top_k} net_score + top {args.top_k} off-label) | "
        f"kept_core={summary['kept_core']} | kept_symptomatic={summary['kept_symptomatic']} | "
        f"dropped={summary['dropped']} | bg={n_bg} diseases | {elapsed_s:.2f}s",
    )

    core_table = Table(
        title="Pruned Eleazar Core Candidates (Disease-Modifying / Mechanistic / Metabolic)",
        header_style="bold magenta",
    )
    core_table.add_column("Rank", justify="right", style="bold")
    core_table.add_column("Drug", style="bold white")
    core_table.add_column("Pool", style="cyan")
    core_table.add_column("Score", justify="right", style="green")
    core_table.add_column("Contra", justify="right")
    core_table.add_column("bgT50%", justify="right")
    core_table.add_column("Pct", justify="right")
    core_table.add_column("Z", justify="right", style="yellow")
    core_table.add_column("dI/dO", justify="right", style="dim")
    core_table.add_column("Context (PPI / Known)", style="white")
    for e in kept_core:
        core_table.add_row(
            str(e["pruned_rank_core"]),
            e["drug_name"],
            e["best_pool"],
            f"{e['best_score']:.3f}",
            f"{e['contraindication_score']:.3f}",
            f"{e['bg_top50_rate'] * 100:.1f}%",
            f"{e['specificity_pct'] * 100:.1f}%",
            f"{e['specificity_z']:.2f}",
            f"{e['kg_ind_deg']}/{e['kg_off_deg']}",
            _format_context(e),
        )
    tx.logger.console.print(core_table)

    symp_table = Table(
        title="Pruned Symptomatic / NSAID / Stimulant Candidates",
        header_style="bold blue",
    )
    symp_table.add_column("Rank", justify="right", style="bold")
    symp_table.add_column("Drug", style="white")
    symp_table.add_column("Pool", style="cyan")
    symp_table.add_column("Score", justify="right", style="green")
    symp_table.add_column("Contra", justify="right")
    symp_table.add_column("bgT50%", justify="right")
    symp_table.add_column("Z", justify="right", style="yellow")
    symp_table.add_column("dI/dO", justify="right", style="dim")
    for e in kept_symptomatic:
        symp_table.add_row(
            str(e["pruned_rank_symptomatic"]),
            e["drug_name"],
            e["best_pool"],
            f"{e['best_score']:.3f}",
            f"{e['contraindication_score']:.3f}",
            f"{e['bg_top50_rate'] * 100:.1f}%",
            f"{e['specificity_z']:.2f}",
            f"{e['kg_ind_deg']}/{e['kg_off_deg']}",
        )
    tx.logger.console.print(symp_table)

    drop_table = Table(
        title="Top Dropped Candidates & Reasons (up to 25)",
        header_style="bold red",
    )
    drop_table.add_column("Drug", style="white")
    drop_table.add_column("Pool", style="cyan")
    drop_table.add_column("Score", justify="right")
    drop_table.add_column("Contra", justify="right")
    drop_table.add_column("bgT50%", justify="right")
    drop_table.add_column("bg>=.5", justify="right")
    drop_table.add_column("Z", justify="right")
    drop_table.add_column("dI/dO", justify="right", style="dim")
    drop_table.add_column("Drop Reasons", style="red")
    for e in dropped[:25]:
        drop_table.add_row(
            e["drug_name"],
            e["best_pool"],
            f"{e['best_score']:.3f}",
            f"{e['contraindication_score']:.3f}",
            f"{e['bg_top50_rate'] * 100:.1f}%",
            f"{e['bg_ge05_rate'] * 100:.1f}%",
            f"{e['specificity_z']:.2f}",
            f"{e['kg_ind_deg']}/{e['kg_off_deg']}",
            ", ".join(e["drop_reasons"]),
        )
    tx.logger.console.print(drop_table)

    payload: dict[str, Any] = {
        "config": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "summary": summary,
        "kept_core": kept_core,
        "kept_symptomatic": kept_symptomatic,
        "kept_all": kept_all,
        "dropped": dropped,
    }
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    tx.logger.info(f"[green]Saved pruned candidates to {args.output_path}[/green]")


if __name__ == "__main__":
    main()
