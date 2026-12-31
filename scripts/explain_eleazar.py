import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx  # type: ignore
import numpy as np  # type: ignore
from rich.table import Table  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "TxGNN-MLX"))

from dataset.DataLoader import DataLoader  # noqa: E402
from model import TxGNN  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Re-rank Eleazar candidates by net_score and run GraphMask "
            "to extract mechanistic gene/phenotype explanations."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "graphmask",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument(
        "--relation",
        type=str,
        default="indication",
        choices=["indication", "contraindication", "off-label"],
    )
    parser.add_argument("--epochs-per-layer", type=int, default=40)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--allowance", type=float, default=0.005)
    parser.add_argument("--penalty-scaling", type=float, default=1.0)
    parser.add_argument("--valid-per-n", type=int, default=10)
    parser.add_argument("--gate-hidden-size", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--explain-top-n", type=int, default=10)
    parser.add_argument("--memory-limit-gb", type=float, default=12.0)
    parser.add_argument("--cache-limit-gb", type=float, default=2.0)
    parser.add_argument("--skip-train", action="store_true")
    return parser.parse_args()


def _node_name(mappings: dict[str, Any], ntype: str, idx: int) -> tuple[str, str]:
    nid = str(mappings["idx2id"][ntype][idx])
    name = str(mappings["id2name"][ntype].get(nid, nid))
    return nid, name


def _build_edge_score_lookup(
    edge_index: mx.array,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    src = np.asarray(edge_index[0], dtype=np.int64)
    dst = np.asarray(edge_index[1], dtype=np.int64)
    return src, dst, scores.reshape(-1)


def _extract_explanations(
    G: Any,
    mappings: dict[str, Any],
    eleazar_idx: int,
    scores_l1: dict[tuple[str, str, str], mx.array],
    scores_l2: dict[tuple[str, str, str], mx.array],
    candidate_drugs: list[dict[str, Any]],
    similar_diseases: list[tuple[int, float]],
    relation: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def _gate_arr(
        layer_scores: dict[tuple[str, str, str], mx.array],
        etype: tuple[str, str, str],
    ) -> np.ndarray | None:
        if etype not in layer_scores:
            return None
        return np.asarray(layer_scores[etype], dtype=np.float32).reshape(-1)

    # 1. Direct incoming edges to Eleazar (gene/protein & effect/phenotype)
    direct_mechanisms: list[dict[str, Any]] = []
    eleazar_genes: dict[int, float] = {}
    eleazar_phenotypes: dict[int, float] = {}

    for etype, target_map in (
        (("gene/protein", "rev_disease_protein", "disease"), eleazar_genes),
        (
            ("effect/phenotype", "rev_disease_phenotype_positive", "disease"),
            eleazar_phenotypes,
        ),
    ):
        if etype not in G.edge_index_dict:
            continue
        src_t, rel, _ = etype
        src_np, dst_np, _ = _build_edge_score_lookup(
            G.edge_index_dict[etype],
            np.zeros(int(G.edge_index_dict[etype].shape[1]), dtype=np.float32),
        )
        g2 = _gate_arr(scores_l2, etype)
        g1 = _gate_arr(scores_l1, etype)
        hits = np.flatnonzero(dst_np == eleazar_idx)
        for pos in hits.tolist():
            node_idx = int(src_np[pos])
            nid, name = _node_name(mappings, src_t, node_idx)
            s2 = float(g2[pos]) if g2 is not None else 0.0
            s1 = float(g1[pos]) if g1 is not None else 0.0
            target_map[node_idx] = s2
            direct_mechanisms.append(
                {
                    "node_type": src_t,
                    "node_idx": node_idx,
                    "node_id": nid,
                    "node_name": name,
                    "relation": rel,
                    "layer1_gate": s1,
                    "layer2_gate": s2,
                }
            )
    direct_mechanisms.sort(key=lambda r: r["layer2_gate"], reverse=True)

    # 2. Index drug -> protein, drug -> phenotype, protein -> protein, drug -> disease
    drug_to_prot: dict[int, list[tuple[int, float]]] = {}
    dp_et = ("drug", "drug_protein", "gene/protein")
    if dp_et in G.edge_index_dict:
        src_np = np.asarray(G.edge_index_dict[dp_et][0], dtype=np.int64)
        dst_np = np.asarray(G.edge_index_dict[dp_et][1], dtype=np.int64)
        g1_dp = _gate_arr(scores_l1, dp_et)
        for i in range(src_np.size):
            sc = float(g1_dp[i]) if g1_dp is not None else 0.0
            drug_to_prot.setdefault(int(src_np[i]), []).append((int(dst_np[i]), sc))

    drug_to_phen: dict[int, list[tuple[int, float]]] = {}
    de_et = ("drug", "drug_effect", "effect/phenotype")
    if de_et in G.edge_index_dict:
        src_np = np.asarray(G.edge_index_dict[de_et][0], dtype=np.int64)
        dst_np = np.asarray(G.edge_index_dict[de_et][1], dtype=np.int64)
        g1_de = _gate_arr(scores_l1, de_et)
        for i in range(src_np.size):
            sc = float(g1_de[i]) if g1_de is not None else 0.0
            drug_to_phen.setdefault(int(src_np[i]), []).append((int(dst_np[i]), sc))

    # Only keep PPI edges whose destination is an Eleazar gene for speed
    ppi_to_eleazar: dict[int, list[tuple[int, float]]] = {}
    ppi_et = ("gene/protein", "protein_protein", "gene/protein")
    if ppi_et in G.edge_index_dict and eleazar_genes:
        el_gene_arr = np.asarray(list(eleazar_genes.keys()), dtype=np.int64)
        src_np = np.asarray(G.edge_index_dict[ppi_et][0], dtype=np.int64)
        dst_np = np.asarray(G.edge_index_dict[ppi_et][1], dtype=np.int64)
        mask = np.isin(dst_np, el_gene_arr)
        g1_ppi = _gate_arr(scores_l1, ppi_et)
        for pos in np.flatnonzero(mask).tolist():
            p1 = int(src_np[pos])
            p2 = int(dst_np[pos])
            if p1 == p2:
                continue
            sc = float(g1_ppi[pos]) if g1_ppi is not None else 0.0
            ppi_to_eleazar.setdefault(p1, []).append((p2, sc))

    # Map similar diseases -> drugs that treat them (indication / off-label use)
    sim_dis_map = dict(similar_diseases)
    drug_to_sim_dis: dict[int, list[tuple[int, str, float, float]]] = {}
    for rel_name in ("indication", "off-label use"):
        et = ("drug", rel_name, "disease")
        if et not in G.edge_index_dict or not sim_dis_map:
            continue
        src_np = np.asarray(G.edge_index_dict[et][0], dtype=np.int64)
        dst_np = np.asarray(G.edge_index_dict[et][1], dtype=np.int64)
        sim_arr = np.asarray(list(sim_dis_map.keys()), dtype=np.int64)
        mask = np.isin(dst_np, sim_arr)
        g2_rel = _gate_arr(scores_l2, et)
        for pos in np.flatnonzero(mask).tolist():
            dr = int(src_np[pos])
            di = int(dst_np[pos])
            gate_sc = float(g2_rel[pos]) if g2_rel is not None else 0.0
            drug_to_sim_dis.setdefault(dr, []).append(
                (di, rel_name, sim_dis_map[di], gate_sc)
            )

    # Precompute shared genes/phenotypes between similar diseases and Eleazar
    dis_shared: dict[int, list[str]] = {di: [] for di, _ in similar_diseases}
    if sim_dis_map:
        sim_arr = np.asarray(list(sim_dis_map.keys()), dtype=np.int64)
        for etype, el_set, ntype in (
            (
                ("disease", "disease_protein", "gene/protein"),
                eleazar_genes,
                "gene/protein",
            ),
            (
                ("disease", "disease_phenotype_positive", "effect/phenotype"),
                eleazar_phenotypes,
                "effect/phenotype",
            ),
        ):
            if etype not in G.edge_index_dict or not el_set:
                continue
            src_np = np.asarray(G.edge_index_dict[etype][0], dtype=np.int64)
            dst_np = np.asarray(G.edge_index_dict[etype][1], dtype=np.int64)
            el_arr = np.asarray(list(el_set.keys()), dtype=np.int64)
            mask = np.isin(src_np, sim_arr) & np.isin(dst_np, el_arr)
            for pos in np.flatnonzero(mask).tolist():
                di = int(src_np[pos])
                _, name = _node_name(mappings, ntype, int(dst_np[pos]))
                if name not in dis_shared[di]:
                    dis_shared[di].append(name)

    # 3. Assemble top paths for each candidate drug
    drug_explanations: list[dict[str, Any]] = []
    for cand in candidate_drugs:
        d_idx = int(cand["drug_idx"])
        d_name = str(cand["drug_name"])
        paths: list[dict[str, Any]] = []

        # Direct 2-hop via gene/protein
        for p_idx, g_dp in drug_to_prot.get(d_idx, []):
            if p_idx in eleazar_genes:
                _, p_name = _node_name(mappings, "gene/protein", p_idx)
                g_l2 = eleazar_genes[p_idx]
                paths.append(
                    {
                        "type": "2-hop_gene",
                        "score": g_dp * g_l2,
                        "gates": [g_dp, g_l2],
                        "path": f"{d_name} -[drug_protein]-> {p_name} -[rev_disease_protein]-> Eleazar",
                    }
                )

        # Direct 2-hop via phenotype/effect
        for ph_idx, g_de in drug_to_phen.get(d_idx, []):
            if ph_idx in eleazar_phenotypes:
                _, ph_name = _node_name(mappings, "effect/phenotype", ph_idx)
                g_l2 = eleazar_phenotypes[ph_idx]
                paths.append(
                    {
                        "type": "2-hop_phenotype",
                        "score": g_de * g_l2,
                        "gates": [g_de, g_l2],
                        "path": f"{d_name} -[drug_effect]-> {ph_name} -[rev_disease_phenotype_positive]-> Eleazar",
                    }
                )

        # 3-hop via PPI bridge to an Eleazar gene
        ppi_paths: list[dict[str, Any]] = []
        for p1_idx, g_dp in drug_to_prot.get(d_idx, []):
            for p2_idx, g_ppi in ppi_to_eleazar.get(p1_idx, []):
                g_l2 = eleazar_genes[p2_idx]
                _, p1_name = _node_name(mappings, "gene/protein", p1_idx)
                _, p2_name = _node_name(mappings, "gene/protein", p2_idx)
                ppi_paths.append(
                    {
                        "type": "3-hop_ppi",
                        "score": g_dp * g_ppi * g_l2,
                        "gates": [g_dp, g_ppi, g_l2],
                        "path": (
                            f"{d_name} -[drug_protein]-> {p1_name} "
                            f"-[protein_protein]-> {p2_name} "
                            "-[rev_disease_protein]-> Eleazar"
                        ),
                    }
                )
        ppi_paths.sort(key=lambda r: r["score"], reverse=True)
        paths.extend(ppi_paths[:5])

        # Similar-disease prototype bridge
        proto_paths: list[dict[str, Any]] = []
        for di, rel_name, cos_sim, g_rel in drug_to_sim_dis.get(d_idx, []):
            _, di_name = _node_name(mappings, "disease", di)
            shared = dis_shared.get(di, [])
            shared_str = ", ".join(shared[:4]) if shared else "profile"
            proto_paths.append(
                {
                    "type": "proto_disease",
                    "score": cos_sim * g_rel,
                    "gates": [g_rel],
                    "cosine_sim": cos_sim,
                    "shared_mechanisms": shared,
                    "path": (
                        f"{d_name} -[{rel_name}]-> {di_name} "
                        f"(sim={cos_sim:.3f}, shared: {shared_str}) ~> Eleazar"
                    ),
                }
            )
        proto_paths.sort(key=lambda r: r["score"], reverse=True)
        paths.extend(proto_paths[:5])

        paths.sort(key=lambda r: r["score"], reverse=True)
        drug_explanations.append(
            {
                "drug_idx": d_idx,
                "drug_id": cand["drug_id"],
                "drug_name": d_name,
                "relation": relation,
                "net_score": cand["net_score"],
                "indication_score": cand["indication_score"],
                "contraindication_score": cand["contraindication_score"],
                "margin_logit": cand["margin_logit"],
                "num_paths": len(paths),
                "top_paths": paths[:8],
            }
        )

    return direct_mechanisms, drug_explanations


def main() -> None:
    args = _parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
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
        log_path=output_dir / "graphmask_log.jsonl",
        verbose=True,
        memory_limit_gb=args.memory_limit_gb,
        cache_limit_gb=args.cache_limit_gb,
    )
    tx.load_pretrained(args.checkpoint_dir)
    tx.logger.banner(
        "Eleazar GraphMask & net_score Ranking",
        f"checkpoint={args.checkpoint_dir} | relation={args.relation} | "
        f"epochs/layer={args.epochs_per_layer} | mem_cap={mx.get_memory_limit() / (1024**3):.1f} GB",
    )

    eleazar_idx = int(mappings["eleazar"]["disease_idx"])
    ev = tx.evaluator()

    # 1. Re-rank Eleazar clinical candidates by net_score = P(ind) * (1 - P(contra))
    net_clinical = ev.rank_drugs_margin(
        eleazar_idx,
        top_k=args.top_k,
        clinical_only=True,
        sort_by="net_score",
    )
    net_all = ev.rank_drugs_margin(
        eleazar_idx,
        top_k=args.top_k,
        clinical_only=False,
        sort_by="net_score",
    )
    tx.logger.log_margin_ranking_table(
        f"Eleazar Top {args.top_k} Clinical Candidates (sorted by net_score)",
        net_clinical,
    )
    with open(
        output_dir / "eleazar_net_score_ranking.json", "w", encoding="utf-8"
    ) as f:
        json.dump(
            {"clinical": net_clinical, "all": net_all},
            f,
            indent=2,
        )

    # 2. Retrieve Eleazar's top-5 similar prototype diseases
    sim_raw = tx.retrieve_sim_diseases(args.relation, k=5, disease_idxs=[eleazar_idx])
    similar_diseases = sim_raw.get(eleazar_idx, [])

    # 3. Train or reload GraphMask on the saved checkpoint
    gm_ckpt_dir = output_dir / "checkpoint"
    if args.skip_train and (gm_ckpt_dir / "graphmask_model.safetensors").exists():
        tx.load_pretrained_graphmask(gm_ckpt_dir)
        tx.relation = args.relation
        tx.logger.info(f"[green]Loaded GraphMask checkpoint from {gm_ckpt_dir}[/green]")
        gm_metrics: dict[str, float] = {}
    else:
        gm_metrics = tx.train_graphmask(
            relation=args.relation,
            learning_rate=args.lr,
            allowance=args.allowance,
            epochs_per_layer=args.epochs_per_layer,
            penalty_scaling=args.penalty_scaling,
            moving_average_window_size=min(20, args.epochs_per_layer),
            valid_per_n=args.valid_per_n,
            gate_hidden_size=args.gate_hidden_size,
        )
        gm_ckpt_dir = tx.save_graphmask_model(gm_ckpt_dir)
        tx.logger.info(f"[green]Saved GraphMask checkpoint to {gm_ckpt_dir}[/green]")

    # 4. Retrieve learned gate scores and extract mechanistic paths
    whole_graph, _ = tx.retrieve_gates_scores_penalties(args.relation)
    scores_l1: dict[tuple[str, str, str], mx.array] = whole_graph["scores"][0]
    scores_l2: dict[tuple[str, str, str], mx.array] = whole_graph["scores"][1]

    direct_mechanisms, drug_explanations = _extract_explanations(
        train_graph,
        mappings,
        eleazar_idx,
        scores_l1,
        scores_l2,
        net_clinical[: args.explain_top_n],
        similar_diseases,
        args.relation,
    )

    mech_table = Table(
        title="Eleazar Direct Incoming Edges Ranked by GraphMask Layer-2 Gate",
        header_style="bold magenta",
    )
    mech_table.add_column("Rank", justify="right", style="bold")
    mech_table.add_column("Type", style="dim")
    mech_table.add_column("Name", style="white")
    mech_table.add_column("L1 Gate", justify="right", style="cyan")
    mech_table.add_column("L2 Gate", justify="right", style="green")
    for rank, row in enumerate(direct_mechanisms[:15], start=1):
        mech_table.add_row(
            str(rank),
            row["node_type"],
            row["node_name"],
            f"{row['layer1_gate']:.4f}",
            f"{row['layer2_gate']:.4f}",
        )
    tx.logger.console.print(mech_table)

    path_table = Table(
        title=f"Top Mechanistic Paths for Eleazar Top {args.explain_top_n} net_score Candidates",
        header_style="bold magenta",
    )
    path_table.add_column("Drug", style="bold white")
    path_table.add_column("Net Score", justify="right", style="green")
    path_table.add_column("Type", style="cyan")
    path_table.add_column("Gate Score", justify="right", style="yellow")
    path_table.add_column("Path", style="white")
    for entry in drug_explanations:
        top_p = entry["top_paths"][:2]
        if not top_p:
            path_table.add_row(
                entry["drug_name"],
                f"{entry['net_score']:.4f}",
                "-",
                "-",
                "(no 2/3-hop or prototype path found)",
            )
            continue
        for idx, p in enumerate(top_p):
            path_table.add_row(
                entry["drug_name"] if idx == 0 else "",
                f"{entry['net_score']:.4f}" if idx == 0 else "",
                p["type"],
                f"{p['score']:.4f}",
                p["path"],
            )
    tx.logger.console.print(path_table)

    elapsed_s = time.perf_counter() - t_start
    peak_mem_gb = mx.get_peak_memory() / 1e9

    payload: dict[str, Any] = {
        "config": vars(args)
        | {
            "data_dir": str(args.data_dir),
            "checkpoint_dir": str(args.checkpoint_dir),
            "output_dir": str(output_dir),
        },
        "graphmask_metrics": gm_metrics,
        "elapsed_seconds": elapsed_s,
        "peak_memory_gb": peak_mem_gb,
        "num_masked_whole_graph": whole_graph["num_masked"],
        "eleazar_direct_mechanisms": direct_mechanisms,
        "drug_explanations": drug_explanations,
    }
    out_json = output_dir / "eleazar_graphmask_explanations.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    tx.logger.banner(
        "Done",
        f"elapsed={elapsed_s:.1f}s | peak_mem={peak_mem_gb:.2f} GB | "
        f"test_auroc_orig={gm_metrics.get('test auroc original', float('nan')):.4f} | "
        f"test_auroc_upd={gm_metrics.get('test auroc update', float('nan')):.4f} | "
        f"saved={out_json}",
    )


if __name__ == "__main__":
    main()
