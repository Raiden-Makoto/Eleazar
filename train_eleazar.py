import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx  # type: ignore
from rich.table import Table  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "TxGNN-MLX"))

from dataset.DataLoader import DataLoader  # noqa: E402
from model import TxGNN  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot TxGNN-MLX training and drug ranking for Eleazar."
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "eleazar_zeroshot",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-dim", type=int, default=100)
    parser.add_argument("--n-hid", type=int, default=128)
    parser.add_argument("--n-out", type=int, default=128)
    parser.add_argument("--proto-num", type=int, default=5)
    parser.add_argument(
        "--sim-measure",
        type=str,
        default="all_nodes_profile_more",
        choices=[
            "all_nodes_profile",
            "all_nodes_profile_more",
            "protein_profile",
            "protein_random_walk",
            "embedding",
        ],
    )
    parser.add_argument(
        "--agg-measure",
        type=str,
        default="rarity",
        choices=["learn", "heuristics-0.8", "avg", "rarity", "100proto"],
    )
    parser.add_argument("--exp-lambda", type=float, default=0.7)
    parser.add_argument("--pretrain-epochs", type=int, default=3)
    parser.add_argument("--pretrain-batch-size", type=int, default=30000)
    parser.add_argument("--pretrain-steps", type=int, default=10)
    parser.add_argument("--pretrain-lr", type=float, default=1e-3)
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--finetune-epochs", type=int, default=150)
    parser.add_argument("--finetune-lr", type=float, default=1e-3)
    parser.add_argument("--train-print-per-n", type=int, default=25)
    parser.add_argument("--valid-per-n", type=int, default=25)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--memory-limit-gb", type=float, default=12.0)
    parser.add_argument("--cache-limit-gb", type=float, default=2.0)
    return parser.parse_args()


def _serialize_summary(summary: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in summary.items():
        if isinstance(v, dict):
            out[k] = {
                "__".join(et) if isinstance(et, tuple) else str(et): val
                for et, val in v.items()
            }
        else:
            out[k] = v
    return out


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
        log_path=output_dir / "train_log.jsonl",
        verbose=True,
        memory_limit_gb=args.memory_limit_gb,
        cache_limit_gb=args.cache_limit_gb,
    )
    tx.logger.banner(
        "Eleazar Zero-Shot TxGNN-MLX",
        f"nodes={sum(train_graph.num_nodes.values()):,} | "
        f"train_edges={sum(train_graph.num_edges.values()):,} | "
        f"sim={args.sim_measure} | agg={args.agg_measure} | "
        f"mem_cap={mx.get_memory_limit() / (1024**3):.1f} GB",
    )

    tx.model_initialize(
        n_inp=args.feature_dim,
        n_hid=args.n_hid,
        n_out=args.n_out,
        proto=True,
        proto_num=args.proto_num,
        sim_measure=args.sim_measure,
        agg_measure=args.agg_measure,
        exp_lambda=args.exp_lambda,
    )

    if not args.skip_pretrain:
        tx.pretrain(
            n_epoch=args.pretrain_epochs,
            learning_rate=args.pretrain_lr,
            batch_size=args.pretrain_batch_size,
            max_steps_per_epoch=args.pretrain_steps,
            train_print_per_n=5,
        )

    ft_summary = tx.finetune(
        n_epoch=args.finetune_epochs,
        learning_rate=args.finetune_lr,
        train_print_per_n=args.train_print_per_n,
        valid_per_n=args.valid_per_n,
        save_name=output_dir / "val_metrics.json",
    )

    ckpt_dir = tx.save_model(output_dir / "checkpoint")
    tx.logger.info(f"[green]Saved checkpoint to {ckpt_dir}[/green]")

    eleazar_idx = int(mappings["eleazar"]["disease_idx"])
    idx2id_disease: list[str] = mappings["idx2id"]["disease"]
    id2name_disease: dict[str, str] = mappings["id2name"]["disease"]

    sim_raw = tx.retrieve_sim_diseases(
        "indication",
        k=10,
        disease_idxs=[eleazar_idx],
        path=output_dir,
    )
    sim_neighbors: list[dict[str, Any]] = []
    sim_table = Table(
        title="Eleazar Closest Diseases (Indication Profile Similarity)",
        header_style="bold magenta",
    )
    sim_table.add_column("Rank", justify="right", style="bold")
    sim_table.add_column("Disease ID", style="dim")
    sim_table.add_column("Disease Name", style="white")
    sim_table.add_column("Cosine Sim", justify="right", style="green")

    for rank, (d_idx, score) in enumerate(sim_raw.get(eleazar_idx, []), start=1):
        d_id = str(idx2id_disease[d_idx])
        d_name = str(id2name_disease.get(d_id, d_id))
        sim_neighbors.append(
            {
                "rank": rank,
                "disease_idx": d_idx,
                "disease_id": d_id,
                "disease_name": d_name,
                "similarity": score,
            }
        )
        sim_table.add_row(str(rank), d_id, d_name, f"{score:.4f}")
    tx.logger.console.print(sim_table)

    with open(output_dir / "eleazar_similar_diseases.json", "w", encoding="utf-8") as f:
        json.dump(sim_neighbors, f, indent=2)

    ev = tx.evaluator()
    rankings: dict[str, list[dict[str, Any]]] = {}
    for rel in ("indication", "contraindication", "off-label use"):
        top_rows = ev.rank_drugs_for_disease(
            eleazar_idx,
            relation=rel,
            top_k=args.top_k,
        )
        rankings[rel] = top_rows
        tx.logger.log_ranking_table(
            f"Eleazar Top {args.top_k} Drugs — {rel}",
            top_rows,
        )

    elapsed_s = time.perf_counter() - t_start
    peak_mem_gb = mx.get_peak_memory() / 1e9

    payload: dict[str, Any] = {
        "config": vars(args)
        | {"data_dir": str(args.data_dir), "output_dir": str(output_dir)},
        "eleazar": {
            "node_id": mappings["eleazar"]["node_id"],
            "disease_idx": eleazar_idx,
        },
        "metrics": _serialize_summary(ft_summary),
        "elapsed_seconds": elapsed_s,
        "peak_memory_gb": peak_mem_gb,
        "similar_diseases": sim_neighbors,
        "rankings": rankings,
    }
    pred_path = output_dir / "eleazar_predictions.json"
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    tx.logger.banner(
        "Done",
        f"elapsed={elapsed_s:.1f}s | peak_mem={peak_mem_gb:.2f} GB | "
        f"best_val_macro_auroc={ft_summary['best_val_macro_auroc']:.4f} | "
        f"saved={pred_path}",
    )


if __name__ == "__main__":
    main()
