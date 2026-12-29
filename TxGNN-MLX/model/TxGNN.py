import csv
import json
import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore
import mlx.optimizers as optim  # type: ignore
import numpy as np  # type: ignore
from dataset.DataLoader import DataLoader
from graph_mask_utils import LagrangianOptimization, MovingAverage
from layers import HeteroRGCN
from mlx.utils import tree_flatten, tree_unflatten  # type: ignore
from mlx_graphs.data import HeteroGraphData  # type: ignore
from utilities import (
    FullGraphNegativeSampler,
    MinibatchNegativeSampler,
    TrainLogger,
    convert2str,
    disable_all_gradients,
    evaluate_fb,
    evaluate_graph_construct,
    evaluate_graphmask,
    get_all_metrics_fb,
    initialize_node_embedding,
)

from .TxGNN_eval import TxGNN_Eval

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/TxGNN.py

EdgeType = tuple[str, str, str]
KGTable = dict[str, np.ndarray]

DISEASE_REL_TYPES: tuple[str, ...] = (
    "rev_contraindication",
    "rev_indication",
    "rev_off-label use",
)

DD_ETYPES: tuple[EdgeType, ...] = (
    ("drug", "contraindication", "disease"),
    ("drug", "indication", "disease"),
    ("drug", "off-label use", "disease"),
    ("disease", "rev_contraindication", "drug"),
    ("disease", "rev_indication", "drug"),
    ("disease", "rev_off-label use", "drug"),
)

_RELATION_ALIASES: dict[str, str] = {
    "indication": "indication",
    "contraindication": "contraindication",
    "off-label": "off-label",
    "off-label use": "off-label",
}

_RELATION_TO_ETYPES: dict[str, list[EdgeType]] = {
    "indication": [
        ("drug", "indication", "disease"),
        ("disease", "rev_indication", "drug"),
    ],
    "contraindication": [
        ("drug", "contraindication", "disease"),
        ("disease", "rev_contraindication", "drug"),
    ],
    "off-label": [
        ("drug", "off-label use", "disease"),
        ("disease", "rev_off-label use", "drug"),
    ],
}

_RELATION_TO_REV_ETYPE: dict[str, EdgeType] = {
    "indication": ("disease", "rev_indication", "drug"),
    "contraindication": ("disease", "rev_contraindication", "drug"),
    "off-label": ("disease", "rev_off-label use", "drug"),
}


def _normalize_relation(relation: str) -> str:
    norm = _RELATION_ALIASES.get(relation)
    if norm is None:
        raise ValueError(
            f"Unsupported relation '{relation}'. Expected one of "
            "'indication', 'contraindication', 'off-label', or 'off-label use'."
        )
    return norm


def _get_n_params(model: nn.Module) -> int:
    return int(sum(int(v.size) for _, v in tree_flatten(model.parameters())))


def _snapshot_weights(model: nn.Module) -> dict[str, mx.array]:
    snap = {k: mx.array(v) for k, v in tree_flatten(model.parameters())}
    if snap:
        mx.eval(*snap.values())
    return snap


def _load_weight_snapshot(model: nn.Module, snapshot: dict[str, mx.array]) -> None:
    model.load_weights(list(snapshot.items()), strict=True)
    mx.eval(model.parameters())


def _snapshot_gate_list(
    gate_list: list[dict[EdgeType, mx.array]],
) -> list[dict[EdgeType, mx.array]]:
    snaps = [{k: mx.array(v) for k, v in layer.items()} for layer in gate_list]
    arrays = [v for layer in snaps for v in layer.values()]
    if arrays:
        mx.eval(*arrays)
    return snaps


def _format_metrics_dict(
    auroc_rel: dict[EdgeType, float],
    auprc_rel: dict[EdgeType, float],
    micro_auroc: float,
    micro_auprc: float,
    macro_auroc: float,
    macro_auprc: float,
    mode: str,
) -> dict[str, float]:
    out: dict[str, float] = {
        f"{mode} Micro AUROC": micro_auroc,
        f"{mode} Micro AUPRC": micro_auprc,
        f"{mode} Macro AUROC": macro_auroc,
        f"{mode} Macro AUPRC": macro_auprc,
    }
    for etype, val in auroc_rel.items():
        out[f"{mode} AUROC {etype[1]}"] = val
    for etype, val in auprc_rel.items():
        out[f"{mode} AUPRC {etype[1]}"] = val
    return out


class _ReduceLROnPlateau:
    optimizer: optim.Optimizer
    factor: float
    patience: int
    threshold: float
    min_lr: float
    best: float | None
    num_bad_epochs: int

    def __init__(
        self,
        optimizer: optim.Optimizer,
        factor: float = 0.8,
        patience: int = 10,
        threshold: float = 1e-4,
        min_lr: float = 1e-7,
    ) -> None:
        self.optimizer = optimizer
        self.factor = factor
        self.patience = patience
        self.threshold = threshold
        self.min_lr = min_lr
        self.best = None
        self.num_bad_epochs = 0

    def _get_lr(self) -> float:
        lr = self.optimizer.learning_rate
        return float(lr.item()) if isinstance(lr, mx.array) else float(lr)

    def step(self, metric: float) -> float:
        cur_lr = self._get_lr()
        if self.best is None or metric < self.best - self.threshold:
            self.best = metric
            self.num_bad_epochs = 0
            return cur_lr

        self.num_bad_epochs += 1
        if self.num_bad_epochs > self.patience:
            new_lr = max(cur_lr * self.factor, self.min_lr)
            if new_lr < cur_lr:
                self.optimizer.learning_rate = new_lr
                cur_lr = new_lr
            self.num_bad_epochs = 0
        return cur_lr


def _active_dd_etypes(
    g_pos: HeteroGraphData,
    g_neg: HeteroGraphData,
    dd_etypes: Sequence[EdgeType],
) -> list[EdgeType]:
    active = [
        et
        for et in dd_etypes
        if et in g_pos.edge_index_dict
        and et in g_neg.edge_index_dict
        and int(g_pos.edge_index_dict[et].shape[1]) > 0
        and int(g_neg.edge_index_dict[et].shape[1]) > 0
    ]
    if not active:
        raise ValueError(
            "No active drug-disease edge types found in positive/negative graphs."
        )
    return active


def _get_lr_float(optimizer: optim.Optimizer) -> float:
    lr = optimizer.learning_rate
    return float(lr.item()) if isinstance(lr, mx.array) else float(lr)


_CROSS_NEG_MAP: dict[EdgeType, EdgeType] = {
    ("drug", "indication", "disease"): ("drug", "contraindication", "disease"),
    ("disease", "rev_indication", "drug"): ("disease", "rev_contraindication", "drug"),
    ("drug", "contraindication", "disease"): ("drug", "indication", "disease"),
    ("disease", "rev_contraindication", "drug"): ("disease", "rev_indication", "drug"),
}


def _sample_hybrid_dd_negatives(
    g_dd: HeteroGraphData,
    active_dd: Sequence[EdgeType],
    fix_sampler: FullGraphNegativeSampler,
    unif_sampler: FullGraphNegativeSampler,
    rng: np.random.Generator,
) -> HeteroGraphData:
    neg_fix = fix_sampler(g_dd)
    neg_unif = unif_sampler(g_dd)
    neg_edges: dict[EdgeType, mx.array] = {}
    for et in active_dd:
        parts: list[mx.array] = []
        if et in neg_fix.edge_index_dict:
            parts.append(neg_fix.edge_index_dict[et])
        if et in neg_unif.edge_index_dict:
            parts.append(neg_unif.edge_index_dict[et])
        cross_et = _CROSS_NEG_MAP.get(et)
        if cross_et is not None and cross_et in g_dd.edge_index_dict:
            cross_ei = g_dd.edge_index_dict[cross_et]
            n_pos = int(g_dd.edge_index_dict[et].shape[1])
            n_cross = int(cross_ei.shape[1])
            if n_cross > 0 and n_pos > 0:
                if n_cross > n_pos:
                    idx = rng.choice(n_cross, size=n_pos, replace=False)
                    parts.append(cross_ei[:, mx.array(idx, dtype=mx.int32)])
                else:
                    parts.append(cross_ei)
        if parts:
            neg_edges[et] = mx.concatenate(parts, axis=1)
    return HeteroGraphData(
        edge_index_dict=neg_edges, num_nodes_dict=dict(g_dd.num_nodes)
    )


class TxGNN:
    G: HeteroGraphData
    data_dir: Path
    data_folder: Path
    split: str
    no_kg: bool
    seed: int
    val_edges: dict[EdgeType, mx.array] | None
    mappings: dict[str, Any] | None
    df: KGTable | None
    df_train: KGTable | None
    df_valid: KGTable | None
    df_test: KGTable | None
    disease_rel_types: tuple[str, ...]
    dd_etypes: tuple[EdgeType, ...]
    logger: TrainLogger
    config: dict[str, Any] | None
    model: HeteroRGCN | None
    best_model: HeteroRGCN | None
    graphmask_model: HeteroRGCN | None
    best_graphmask_model: HeteroRGCN | None
    graphmask_config: dict[str, Any] | None
    relation: str | None
    g_valid_pos: HeteroGraphData | None
    g_valid_neg: HeteroGraphData | None
    g_test_pos: HeteroGraphData | None
    g_test_neg: HeteroGraphData | None

    def __init__(
        self,
        data: DataLoader,
        seed: int = 0,
        log_path: str | Path | None = None,
        verbose: bool = True,
        memory_limit_gb: float | None = 12.0,
        cache_limit_gb: float | None = 2.0,
    ) -> None:
        if data.G is None:
            raise ValueError(
                "data.G is None; call prepare_eleazar_dataset() or prepare_split() first."
            )
        if memory_limit_gb is not None and (
            isinstance(memory_limit_gb, bool) or memory_limit_gb <= 0.0
        ):
            raise ValueError(
                f"memory_limit_gb must be > 0 or None, got {memory_limit_gb}"
            )
        if cache_limit_gb is not None and (
            isinstance(cache_limit_gb, bool) or cache_limit_gb <= 0.0
        ):
            raise ValueError(
                f"cache_limit_gb must be > 0 or None, got {cache_limit_gb}"
            )

        if memory_limit_gb is not None:
            mx.set_memory_limit(int(memory_limit_gb * (1024**3)))
        if cache_limit_gb is not None:
            mx.set_cache_limit(int(cache_limit_gb * (1024**3)))

        mx.random.seed(seed)
        self.seed = seed
        self.G = data.G
        self.data_dir = Path(data.data_dir)
        self.data_folder = self.data_dir
        self.split = data.split or "full_graph"
        self.no_kg = bool(data.no_kg)
        self.val_edges = data.val_edges
        self.mappings = data.mappings
        self.df = data.df
        self.df_train = data.df_train
        self.df_valid = data.df_valid
        self.df_test = data.df_test

        self.disease_rel_types = DISEASE_REL_TYPES
        self.dd_etypes = DD_ETYPES
        self.logger = TrainLogger(log_path=log_path, enabled=verbose)

        self.config = None
        self.model = None
        self.best_model = None
        self.graphmask_model = None
        self.best_graphmask_model = None
        self.graphmask_config = None
        self.relation = None
        self.g_valid_pos = None
        self.g_valid_neg = None
        self.g_test_pos = None
        self.g_test_neg = None

    def _build_eval_graphs(self) -> None:
        if self.df_valid is not None:
            self.g_valid_pos, self.g_valid_neg = evaluate_graph_construct(
                self.df_valid, self.G, "fix_dst", 1
            )
        elif self.val_edges is not None:
            self.g_valid_pos = HeteroGraphData(
                edge_index_dict=self.val_edges,
                num_nodes_dict=dict(self.G.num_nodes),
            )
            self.g_valid_neg = FullGraphNegativeSampler(self.g_valid_pos, 1, "fix_dst")(
                self.g_valid_pos
            )
        else:
            self.g_valid_pos = None
            self.g_valid_neg = None

        if self.df_test is not None:
            self.g_test_pos, self.g_test_neg = evaluate_graph_construct(
                self.df_test, self.G, "fix_dst", 1
            )
        else:
            self.g_test_pos = self.g_valid_pos
            self.g_test_neg = self.g_valid_neg

    def _build_model(self, config: dict[str, Any]) -> HeteroRGCN:
        return HeteroRGCN(
            self.G,
            in_size=config["n_inp"],
            hidden_size=config["n_hid"],
            out_size=config["n_out"],
            attention=config["attention"],
            proto=config["proto"],
            proto_num=config["proto_num"],
            sim_measure=config["sim_measure"],
            agg_measure=config["agg_measure"],
            num_walks=config["num_walks"],
            walk_mode=config["walk_mode"],
            path_length=config["path_length"],
            exp_lambda=config["exp_lambda"],
            trainable_node_emb=config.get("trainable_node_emb", False),
            dropout=config.get("dropout", 0.0),
        )

    def _ensure_model(self) -> tuple[HeteroRGCN, dict[str, Any]]:
        if self.model is None or self.config is None:
            raise RuntimeError("Call model_initialize() before using the model.")
        return self.model, self.config

    def model_initialize(
        self,
        n_hid: int = 128,
        n_inp: int = 128,
        n_out: int = 128,
        proto: bool = True,
        proto_num: int = 5,
        attention: bool = False,
        sim_measure: str = "all_nodes_profile",
        agg_measure: str = "rarity",
        exp_lambda: float = 0.7,
        num_walks: int = 200,
        walk_mode: str = "bit",
        path_length: int = 2,
        trainable_node_emb: bool = False,
        dropout: float = 0.0,
    ) -> HeteroRGCN:
        if self.no_kg and proto:
            self.logger.info(
                "[yellow]Ablation study on No-KG. No proto learning is used...[/yellow]"
            )
            proto = False

        feat_dict = self.G.node_features_dict
        needs_init = feat_dict is None or any(
            feat.ndim != 2 or int(feat.shape[1]) != n_inp for feat in feat_dict.values()
        )
        if needs_init:
            initialize_node_embedding(self.G, n_inp)

        self._build_eval_graphs()

        self.config = {
            "n_hid": n_hid,
            "n_inp": n_inp,
            "n_out": n_out,
            "proto": proto,
            "proto_num": proto_num,
            "attention": attention,
            "sim_measure": sim_measure,
            "agg_measure": agg_measure,
            "exp_lambda": exp_lambda,
            "num_walks": num_walks,
            "walk_mode": walk_mode,
            "path_length": path_length,
            "trainable_node_emb": trainable_node_emb,
            "dropout": dropout,
        }
        self.model = self._build_model(self.config)
        self.best_model = self.model
        return self.model

    def pretrain(
        self,
        n_epoch: int = 1,
        learning_rate: float = 1e-3,
        batch_size: int | None = 1024,
        train_print_per_n: int = 20,
        max_steps_per_epoch: int | None = None,
        weight_decay: float = 1e-2,
    ) -> None:
        model, config = self._ensure_model()
        if self.no_kg:
            raise ValueError(
                "During No-KG ablation, pretraining is infeasible because it is the same as finetuning..."
            )
        if isinstance(n_epoch, bool) or n_epoch < 1:
            raise ValueError(f"n_epoch must be >= 1, got {n_epoch}")
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate}")
        if batch_size is not None and (isinstance(batch_size, bool) or batch_size < 1):
            raise ValueError(f"batch_size must be >= 1 or None, got {batch_size}")
        if max_steps_per_epoch is not None and (
            isinstance(max_steps_per_epoch, bool) or max_steps_per_epoch < 1
        ):
            raise ValueError(
                f"max_steps_per_epoch must be >= 1 or None, got {max_steps_per_epoch}"
            )

        edge_counts = {
            et: int(self.G.edge_index_dict[et].shape[1])
            for et in self.G.edge_types
            if int(self.G.edge_index_dict[et].shape[1]) > 0
        }
        if not edge_counts:
            raise ValueError("Graph G has no edges to pretrain on.")

        max_edges = max(edge_counts.values())
        use_full_graph = batch_size is None or batch_size >= max_edges
        mb_sampler = (
            None if use_full_graph else MinibatchNegativeSampler(self.G, 1, "fix_dst")
        )
        fg_sampler = (
            FullGraphNegativeSampler(self.G, 1, "fix_dst") if use_full_graph else None
        )

        optimizer = optim.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
        if use_full_graph:
            num_steps_per_epoch = 1
        else:
            assert batch_size is not None
            num_steps_per_epoch = (max_edges + batch_size - 1) // batch_size
            if max_steps_per_epoch is not None:
                num_steps_per_epoch = min(num_steps_per_epoch, max_steps_per_epoch)

        self.logger.banner(
            "Pretraining",
            f"{_get_n_params(model):,} params | {n_epoch} epoch(s) | "
            f"{num_steps_per_epoch} step(s)/epoch",
        )

        with self.logger.progress() as progress:
            task_id = progress.add_task(
                "Pretraining", total=n_epoch * num_steps_per_epoch
            )
            for epoch in range(n_epoch):
                if use_full_graph:
                    assert fg_sampler is not None
                    batches: list[tuple[HeteroGraphData, HeteroGraphData]] = [
                        (self.G, fg_sampler(self.G))
                    ]
                else:
                    assert batch_size is not None
                    assert mb_sampler is not None
                    rng = np.random.default_rng(self.seed + epoch)
                    perms = {
                        et: rng.permutation(cnt) for et, cnt in edge_counts.items()
                    }
                    batches = []
                    for s in range(num_steps_per_epoch):
                        start = s * batch_size
                        end = start + batch_size
                        eids_dict: dict[EdgeType, mx.array] = {}
                        pos_edges: dict[EdgeType, mx.array] = {}
                        for et, perm in perms.items():
                            cnt = perm.size
                            if start < cnt:
                                chunk = perm[start:end]
                            elif max_steps_per_epoch is not None:
                                wrapped = start % cnt
                                chunk = perm[wrapped : wrapped + min(cnt, batch_size)]
                            else:
                                continue
                            if chunk.size == 0:
                                continue
                            chunk_mx = mx.array(chunk, dtype=mx.int32)
                            eids_dict[et] = chunk_mx
                            pos_edges[et] = self.G.edge_index_dict[et][:, chunk_mx]
                        neg_edges = mb_sampler(self.G, eids_dict)
                        pos_g = HeteroGraphData(
                            edge_index_dict=pos_edges,
                            num_nodes_dict=dict(self.G.num_nodes),
                        )
                        neg_g = HeteroGraphData(
                            edge_index_dict=neg_edges,
                            num_nodes_dict=dict(self.G.num_nodes),
                        )
                        batches.append((pos_g, neg_g))

                for step, (pos_g, neg_g) in enumerate(batches):
                    model.train()

                    def loss_fn(
                        m: HeteroRGCN,
                        _pos_g: HeteroGraphData = pos_g,
                        _neg_g: HeteroGraphData = neg_g,
                    ) -> tuple[
                        mx.array,
                        dict[EdgeType, mx.array],
                        dict[EdgeType, mx.array],
                        mx.array,
                        mx.array,
                    ]:
                        pred_pos, pred_neg, pos_score, neg_score = m(
                            self.G,
                            _neg_g,
                            eval_pos_G=_pos_g,
                            pretrain_mode=True,
                            mode="train",
                        )
                        scores = mx.concatenate([pos_score, neg_score], axis=0)
                        labels = mx.concatenate(
                            [
                                mx.ones((int(pos_score.shape[0]),), dtype=mx.float32),
                                mx.zeros((int(neg_score.shape[0]),), dtype=mx.float32),
                            ],
                            axis=0,
                        )
                        loss = nn.losses.binary_cross_entropy(
                            mx.clip(scores, 1e-7, 1.0 - 1e-7),
                            labels,
                            with_logits=False,
                        )
                        return loss, pred_pos, pred_neg, scores, labels

                    (loss, pred_score_pos, pred_score_neg, scores, labels), grads = (
                        nn.value_and_grad(model, loss_fn)(model)
                    )
                    optimizer.update(model, grads)
                    mx.eval(model.parameters(), optimizer.state, loss, scores, labels)

                    loss_val = float(loss.item())
                    lr_val = _get_lr_float(optimizer)
                    progress.update(
                        task_id,
                        advance=1,
                        description=f"Pretrain ep {epoch} loss={loss_val:.4f}",
                    )

                    if step % train_print_per_n == 0:
                        (
                            _auroc_rel,
                            _auprc_rel,
                            micro_auroc,
                            micro_auprc,
                            macro_auroc,
                            macro_auprc,
                        ) = get_all_metrics_fb(
                            pred_score_pos,
                            pred_score_neg,
                            scores,
                            labels,
                            self.G,
                            full_mode=True,
                        )
                        self.logger.log_metrics(
                            "pretrain",
                            {
                                "lr": lr_val,
                                "loss": loss_val,
                                "micro_auroc": micro_auroc,
                                "micro_auprc": micro_auprc,
                                "macro_auroc": macro_auroc,
                                "macro_auprc": macro_auprc,
                            },
                            epoch=epoch,
                            step=step,
                            show=True,
                        )
                    else:
                        self.logger.log_metrics(
                            "pretrain",
                            {"lr": lr_val, "loss": loss_val},
                            epoch=epoch,
                            step=step,
                            show=False,
                        )

        best_clone = self._build_model(config)
        _load_weight_snapshot(best_clone, _snapshot_weights(model))
        self.best_model = best_clone
        mx.clear_cache()

    def finetune(
        self,
        n_epoch: int = 500,
        learning_rate: float = 1e-3,
        train_print_per_n: int = 5,
        valid_per_n: int = 25,
        save_name: str | Path | None = None,
        weight_decay: float = 1e-2,
        dd_mp_dropout: float = 0.0,
        neg_sampling_mode: str = "fix_dst",
    ) -> dict[str, Any]:
        model, config = self._ensure_model()
        if isinstance(n_epoch, bool) or n_epoch < 1:
            raise ValueError(f"n_epoch must be >= 1, got {n_epoch}")
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate}")
        if not (0.0 <= dd_mp_dropout < 1.0):
            raise ValueError(f"dd_mp_dropout must be in [0, 1), got {dd_mp_dropout}")
        if neg_sampling_mode not in ("fix_dst", "hybrid"):
            raise ValueError(
                f"neg_sampling_mode must be 'fix_dst' or 'hybrid', got {neg_sampling_mode!r}"
            )

        # Reinitialize decoder relation weights
        model.pred.W = nn.init.glorot_uniform(dtype=mx.float32)(model.pred.W)
        mx.eval(model.pred.W)

        dd_edges_only = {
            et: self.G.edge_index_dict[et]
            for et in self.dd_etypes
            if et in self.G.edge_index_dict
            and int(self.G.edge_index_dict[et].shape[1]) > 0
        }
        g_dd_only = HeteroGraphData(
            edge_index_dict=dd_edges_only,
            num_nodes_dict=dict(self.G.num_nodes),
        )
        fix_sampler = FullGraphNegativeSampler(g_dd_only, 1, "fix_dst")
        unif_sampler = (
            FullGraphNegativeSampler(g_dd_only, 1, "corrupt_dst")
            if neg_sampling_mode == "hybrid"
            else None
        )
        optimizer = optim.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
        scheduler = _ReduceLROnPlateau(optimizer, factor=0.8, patience=10)
        dd_set = set(self.dd_etypes)
        rng = np.random.default_rng(self.seed)

        best_val_acc = -1.0
        best_val_epoch = -1
        best_weights: dict[str, mx.array] | None = None
        loss_val = float("nan")

        self.logger.banner(
            "Finetuning",
            f"{_get_n_params(model):,} params | {n_epoch} epoch(s) | neg={neg_sampling_mode}",
        )

        with self.logger.progress() as progress:
            task_id = progress.add_task("Finetuning", total=n_epoch)
            for epoch in range(n_epoch):
                model.train()
                if neg_sampling_mode == "hybrid":
                    assert unif_sampler is not None
                    negative_graph = _sample_hybrid_dd_negatives(
                        g_dd_only,
                        list(dd_edges_only.keys()),
                        fix_sampler,
                        unif_sampler,
                        rng,
                    )
                else:
                    negative_graph = fix_sampler(g_dd_only)
                active_train_dd = _active_dd_etypes(
                    self.G, negative_graph, self.dd_etypes
                )

                if dd_mp_dropout > 0.0:
                    mp_edges: dict[EdgeType, mx.array] = {}
                    for et in self.G.edge_types:
                        ei = self.G.edge_index_dict[et]
                        if et in dd_set and int(ei.shape[1]) > 1:
                            n_e = int(ei.shape[1])
                            n_keep = max(1, int(round(n_e * (1.0 - dd_mp_dropout))))
                            keep_idx = rng.choice(n_e, size=n_keep, replace=False)
                            mp_edges[et] = ei[:, mx.array(keep_idx, dtype=mx.int32)]
                        else:
                            mp_edges[et] = ei
                    g_mp = HeteroGraphData(
                        edge_index_dict=mp_edges,
                        num_nodes_dict=dict(self.G.num_nodes),
                        node_features_dict=self.G.node_features_dict,
                    )
                else:
                    g_mp = self.G

                def loss_fn(
                    m: HeteroRGCN,
                    _g_mp: HeteroGraphData = g_mp,
                    _neg_g: HeteroGraphData = negative_graph,
                    _dd: list[EdgeType] = active_train_dd,
                ) -> tuple[
                    mx.array,
                    dict[EdgeType, mx.array],
                    dict[EdgeType, mx.array],
                    mx.array,
                    mx.array,
                ]:
                    pred_pos, pred_neg, _, _ = m(
                        _g_mp,
                        _neg_g,
                        eval_pos_G=self.G,
                        pretrain_mode=False,
                        mode="train",
                    )
                    pos_score = mx.concatenate(
                        [pred_pos[et].reshape(-1) for et in _dd], axis=0
                    )
                    neg_score = mx.concatenate(
                        [pred_neg[et].reshape(-1) for et in _dd], axis=0
                    )
                    logits = mx.concatenate([pos_score, neg_score], axis=0)
                    labels = mx.concatenate(
                        [
                            mx.ones((int(pos_score.shape[0]),), dtype=mx.float32),
                            mx.zeros((int(neg_score.shape[0]),), dtype=mx.float32),
                        ],
                        axis=0,
                    )
                    pos_loss = nn.losses.binary_cross_entropy(
                        pos_score, mx.ones_like(pos_score), with_logits=True
                    )
                    neg_loss = nn.losses.binary_cross_entropy(
                        neg_score, mx.zeros_like(neg_score), with_logits=True
                    )
                    loss = 0.5 * (pos_loss + neg_loss)
                    return loss, pred_pos, pred_neg, logits, labels

                (loss, pred_score_pos, pred_score_neg, logits, labels), grads = (
                    nn.value_and_grad(model, loss_fn)(model)
                )
                optimizer.update(model, grads)
                mx.eval(model.parameters(), optimizer.state, loss, logits, labels)

                loss_val = float(loss.item())
                lr_val = scheduler.step(loss_val)
                progress.update(
                    task_id,
                    advance=1,
                    description=f"Finetune ep {epoch} loss={loss_val:.4f}",
                )

                if epoch % train_print_per_n == 0:
                    scores = mx.sigmoid(logits)
                    mx.eval(scores)
                    (
                        auroc_rel,
                        auprc_rel,
                        micro_auroc,
                        micro_auprc,
                        macro_auroc,
                        macro_auprc,
                    ) = get_all_metrics_fb(
                        pred_score_pos,
                        pred_score_neg,
                        scores,
                        labels,
                        self.G,
                        full_mode=True,
                    )
                    self.logger.log_metrics(
                        "train",
                        {
                            "lr": lr_val,
                            "loss": loss_val,
                            "micro_auroc": micro_auroc,
                            "micro_auprc": micro_auprc,
                            "macro_auroc": macro_auroc,
                            "macro_auprc": macro_auprc,
                        },
                        epoch=epoch,
                        show=True,
                    )
                    self.logger.log_relation_table(
                        f"Train Relations (Epoch {epoch})",
                        auroc_rel,
                        auprc_rel,
                        dd_only=True,
                        dd_etypes=self.dd_etypes,
                    )
                else:
                    self.logger.log_metrics(
                        "train",
                        {"lr": lr_val, "loss": loss_val},
                        epoch=epoch,
                        show=False,
                    )

                if (
                    (epoch % valid_per_n == 0 or epoch == n_epoch - 1)
                    and self.g_valid_pos is not None
                    and self.g_valid_neg is not None
                ):
                    active_valid_dd = _active_dd_etypes(
                        self.g_valid_pos, self.g_valid_neg, self.dd_etypes
                    )
                    (
                        (
                            auroc_rel,
                            auprc_rel,
                            micro_auroc,
                            micro_auprc,
                            macro_auroc,
                            macro_auprc,
                        ),
                        val_loss,
                    ) = evaluate_fb(
                        model,
                        self.g_valid_pos,
                        self.g_valid_neg,
                        self.G,
                        active_valid_dd,
                        mode="valid",
                    )

                    if best_weights is None or macro_auroc > best_val_acc:
                        best_val_acc = macro_auroc
                        best_val_epoch = epoch
                        best_weights = _snapshot_weights(model)

                    self.logger.log_metrics(
                        "valid",
                        {
                            "lr": lr_val,
                            "loss": val_loss,
                            "micro_auroc": micro_auroc,
                            "micro_auprc": micro_auprc,
                            "macro_auroc": macro_auroc,
                            "macro_auprc": macro_auprc,
                            "best_macro_auroc": best_val_acc,
                        },
                        epoch=epoch,
                        show=True,
                    )
                    self.logger.log_relation_table(
                        f"Validation Relations (Epoch {epoch})",
                        auroc_rel,
                        auprc_rel,
                        dd_only=True,
                        dd_etypes=self.dd_etypes,
                    )

        final_weights = (
            best_weights if best_weights is not None else _snapshot_weights(model)
        )
        best_clone = self._build_model(config)
        _load_weight_snapshot(best_clone, final_weights)
        self.best_model = best_clone

        summary: dict[str, Any] = {
            "best_val_macro_auroc": best_val_acc,
            "best_val_epoch": best_val_epoch,
            "final_train_loss": loss_val,
        }

        if self.g_test_pos is not None and self.g_test_neg is not None:
            active_test_dd = _active_dd_etypes(
                self.g_test_pos, self.g_test_neg, self.dd_etypes
            )
            (
                (
                    auroc_rel,
                    auprc_rel,
                    micro_auroc,
                    micro_auprc,
                    macro_auroc,
                    macro_auprc,
                ),
                test_loss,
                _,
                _,
            ) = evaluate_fb(
                self.best_model,
                self.g_test_pos,
                self.g_test_neg,
                self.G,
                active_test_dd,
                return_embed=True,
                mode="test",
            )
            self.logger.log_metrics(
                "test",
                {
                    "loss": test_loss,
                    "micro_auroc": micro_auroc,
                    "micro_auprc": micro_auprc,
                    "macro_auroc": macro_auroc,
                    "macro_auprc": macro_auprc,
                },
                show=True,
            )
            self.logger.log_relation_table(
                "Test Relations",
                auroc_rel,
                auprc_rel,
                dd_only=False,
            )

            log_dict = _format_metrics_dict(
                auroc_rel,
                auprc_rel,
                micro_auroc,
                micro_auprc,
                macro_auroc,
                macro_auprc,
                "Testing",
            )
            summary.update(
                {
                    "test_loss": test_loss,
                    "test_micro_auroc": micro_auroc,
                    "test_micro_auprc": micro_auprc,
                    "test_macro_auroc": macro_auroc,
                    "test_macro_auprc": macro_auprc,
                    "test_auroc_rel": auroc_rel,
                    "test_auprc_rel": auprc_rel,
                }
            )

            if save_name is not None:
                save_path = Path(save_name)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                if save_path.suffix == ".json":
                    with open(save_path, "w", encoding="utf-8") as f:
                        json.dump(log_dict, f)
                else:
                    with open(save_path, "wb") as f:
                        pickle.dump(log_dict, f)

        mx.clear_cache()
        return summary

    def save_model(self, path: str | Path) -> Path:
        if self.config is None or self.best_model is None:
            raise ValueError("No model is initialized...")

        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)

        with open(out_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.config, f)

        self.best_model.save_weights(str(out_dir / "model.safetensors"))
        return out_dir

    def load_pretrained(self, path: str | Path) -> HeteroRGCN:
        in_dir = Path(path)
        with open(in_dir / "config.json", "r", encoding="utf-8") as f:
            config = json.load(f)

        self.model_initialize(**config)
        assert self.model is not None
        self.model.load_weights(str(in_dir / "model.safetensors"), strict=True)
        mx.eval(self.model.parameters())
        self.best_model = self.model
        return self.model

    def predict(
        self,
        edges_or_table: HeteroGraphData | dict[EdgeType, mx.array] | KGTable,
    ) -> dict[EdgeType, mx.array]:
        if self.best_model is None:
            raise RuntimeError("Call model_initialize() before predict().")

        if isinstance(edges_or_table, HeteroGraphData):
            g_eval = edges_or_table
        elif "relation" in edges_or_table and "x_idx" in edges_or_table:
            rels = edges_or_table["relation"]
            x_idx_all = edges_or_table["x_idx"]
            y_idx_all = edges_or_table["y_idx"]
            has_types = "x_type" in edges_or_table and "y_type" in edges_or_table
            out: dict[EdgeType, mx.array] = {}
            for etype in self.G.edge_types:
                x_t, rel, y_t = etype
                if has_types:
                    mask = (
                        (edges_or_table["x_type"] == x_t)
                        & (rels == rel)
                        & (edges_or_table["y_type"] == y_t)
                    )
                else:
                    mask = rels == rel
                if not np.any(mask):
                    continue
                src = mx.array(np.asarray(x_idx_all[mask], dtype=np.int32))
                dst = mx.array(np.asarray(y_idx_all[mask], dtype=np.int32))
                out[etype] = mx.stack([src, dst], axis=0)
            g_eval = HeteroGraphData(
                edge_index_dict=out, num_nodes_dict=dict(self.G.num_nodes)
            )
        else:
            edge_dict: dict[EdgeType, mx.array] = edges_or_table  # type: ignore[assignment]
            g_eval = HeteroGraphData(
                edge_index_dict=edge_dict, num_nodes_dict=dict(self.G.num_nodes)
            )

        self.best_model.eval()
        pred_score_pos, _, _, _ = self.best_model(
            self.G, g_eval, eval_pos_G=g_eval, pretrain_mode=False, mode="test"
        )
        if pred_score_pos:
            mx.eval(*pred_score_pos.values())
        return pred_score_pos

    def retrieve_embedding(self, path: str | Path | None = None) -> dict[str, mx.array]:
        if self.best_model is None:
            raise RuntimeError("Call model_initialize() before retrieve_embedding().")

        self.best_model.eval()
        h = self.best_model(self.G, return_h=True)
        mx.eval(*h.values())

        if path is not None:
            out_dir = Path(path)
            out_dir.mkdir(parents=True, exist_ok=True)
            mx.save_safetensors(str(out_dir / "node_emb.safetensors"), h)

        return h

    def retrieve_sim_diseases(
        self,
        relation: str,
        k: int = 5,
        disease_idxs: Sequence[int] | None = None,
        path: str | Path | None = None,
    ) -> dict[int, list[tuple[int, float]]]:
        if self.best_model is None:
            raise RuntimeError(
                "Call model_initialize() before retrieve_sim_diseases()."
            )

        norm_rel = _normalize_relation(relation)
        rev_etype = _RELATION_TO_REV_ETYPE[norm_rel]

        h_disease: mx.array | None = None
        if self.best_model.pred.sim_measure == "embedding":
            h_disease = self.retrieve_embedding()["disease"]

        similar_diseases = self.best_model.pred.get_similar_diseases(
            rev_etype,
            query_ids=disease_idxs,
            k=k,
            h_disease=h_disease,
        )

        if path is not None:
            out_dir = Path(path)
            out_dir.mkdir(parents=True, exist_ok=True)
            serializable = {str(d): pairs for d, pairs in similar_diseases.items()}
            with open(out_dir / "sim_diseases.json", "w", encoding="utf-8") as f:
                json.dump(serializable, f)

        return similar_diseases

    def _build_graphmask_model(
        self,
        base_weights: dict[str, mx.array],
        gm_config: dict[str, Any],
    ) -> HeteroRGCN:
        assert self.config is not None
        gm = self._build_model(self.config)
        _load_weight_snapshot(gm, base_weights)
        gm.add_graphmask_parameters(
            self.G,
            threshold=gm_config["threshold"],
            remove_key_parts=gm_config["remove_key_parts"],
            use_top_k=gm_config["use_top_k"],
            top_k=gm_config["top_k"],
            gate_hidden_size=gm_config["gate_hidden_size"],
        )
        return gm

    def train_graphmask(
        self,
        relation: str = "indication",
        learning_rate: float = 3e-4,
        allowance: float = 0.005,
        epochs_per_layer: int = 1000,
        penalty_scaling: float = 1.0,
        moving_average_window_size: int = 100,
        valid_per_n: int = 5,
        no_base: bool = False,
        gate_hidden_size: int = 32,
        threshold: float = 0.5,
        remove_key_parts: bool = False,
        use_top_k: bool = False,
        top_k: float = 0.05,
    ) -> dict[str, float]:
        if self.best_model is None or self.config is None:
            raise RuntimeError("Call model_initialize() before train_graphmask().")
        if isinstance(epochs_per_layer, bool) or epochs_per_layer < 1:
            raise ValueError(f"epochs_per_layer must be >= 1, got {epochs_per_layer}")
        if isinstance(valid_per_n, bool) or valid_per_n < 1:
            raise ValueError(f"valid_per_n must be >= 1, got {valid_per_n}")

        norm_rel = _normalize_relation(relation)
        self.relation = norm_rel
        etypes_train = _RELATION_TO_ETYPES[norm_rel]

        if self.graphmask_model is None:
            gm_config: dict[str, Any] = {
                "threshold": threshold,
                "remove_key_parts": remove_key_parts,
                "use_top_k": use_top_k,
                "top_k": top_k,
                "gate_hidden_size": gate_hidden_size,
            }
            self.graphmask_config = gm_config
            base_weights = _snapshot_weights(self.best_model)
            self.graphmask_model = self._build_graphmask_model(base_weights, gm_config)
        else:
            self.logger.info("Training from checkpoint/pretrained model...")
            assert self.graphmask_config is not None

        gm = self.graphmask_model
        gm.eval()
        disable_all_gradients(gm)

        optimizer = optim.Adam(learning_rate=learning_rate)
        lagrangian_optimization = LagrangianOptimization(
            optimizer, batch_size_multiplier=None
        )

        f_moving_average = MovingAverage(window_size=moving_average_window_size)
        g_moving_average = MovingAverage(window_size=moving_average_window_size)

        neg_sampler = FullGraphNegativeSampler(self.G, 1, "fix_dst")
        total_edges = sum(self.G.num_edges.values())
        best_loss_sum = float("inf")
        best_gm_weights: dict[str, mx.array] | None = None
        last_epoch = 0

        self.logger.banner(
            "GraphMask Training",
            f"relation={norm_rel} | {epochs_per_layer} epoch(s)/layer",
        )

        for layer in reversed(range(gm.count_layers())):
            gm.enable_layer(layer)
            optimizer.init(tree_unflatten(tree_flatten(gm.trainable_parameters())))

            with self.logger.progress() as progress:
                task_id = progress.add_task(
                    f"GraphMask layer {layer}", total=epochs_per_layer
                )
                for epoch in range(epochs_per_layer):
                    last_epoch = epoch
                    gm.train()
                    neg_graph = neg_sampler(self.G)

                    orig_pos, orig_neg, _, _ = gm.graphmask_forward(
                        self.G,
                        self.G,
                        neg_graph,
                        graphmask_mode=False,
                        only_relation=norm_rel,
                        no_base=no_base,
                    )
                    orig_pos_cat = mx.concatenate(
                        [orig_pos[et].reshape(-1) for et in etypes_train], axis=0
                    )
                    orig_neg_cat = mx.concatenate(
                        [orig_neg[et].reshape(-1) for et in etypes_train], axis=0
                    )
                    original_predictions = mx.stop_gradient(
                        mx.sigmoid(mx.concatenate([orig_pos_cat, orig_neg_cat], axis=0))
                    )
                    labels = mx.concatenate(
                        [
                            mx.ones((int(orig_pos_cat.shape[0]),), dtype=mx.float32),
                            mx.zeros((int(orig_neg_cat.shape[0]),), dtype=mx.float32),
                        ],
                        axis=0,
                    )
                    loss_pred_ori = nn.losses.binary_cross_entropy(
                        mx.clip(original_predictions, 1e-7, 1.0 - 1e-7),
                        labels,
                        with_logits=False,
                    )

                    def gm_loss_fn(
                        _neg_g: HeteroGraphData = neg_graph,
                        _orig_p: mx.array = original_predictions,
                    ) -> tuple[
                        mx.array,
                        mx.array,
                        tuple[mx.array, mx.array, mx.array, mx.array],
                    ]:
                        upd_pos, upd_neg, penalty, num_masked = gm.graphmask_forward(
                            self.G,
                            self.G,
                            _neg_g,
                            graphmask_mode=True,
                            only_relation=norm_rel,
                            no_base=no_base,
                        )
                        upd_pos_cat = mx.concatenate(
                            [upd_pos[et].reshape(-1) for et in etypes_train], axis=0
                        )
                        upd_neg_cat = mx.concatenate(
                            [upd_neg[et].reshape(-1) for et in etypes_train], axis=0
                        )
                        updated_predictions = mx.sigmoid(
                            mx.concatenate([upd_pos_cat, upd_neg_cat], axis=0)
                        )
                        divergence = nn.losses.mse_loss(_orig_p, updated_predictions)
                        f = penalty * penalty_scaling
                        g = mx.maximum(divergence - allowance, 0.0).mean()
                        return (
                            f,
                            g,
                            (
                                divergence,
                                updated_predictions,
                                num_masked[0],
                                num_masked[1],
                            ),
                        )

                    (
                        loss_gm,
                        f_gm,
                        g_gm,
                        (divergence, updated_predictions, masked_l1, masked_l2),
                    ) = lagrangian_optimization.update(gm, gm_loss_fn)

                    loss_pred = nn.losses.binary_cross_entropy(
                        mx.clip(updated_predictions, 1e-7, 1.0 - 1e-7),
                        labels,
                        with_logits=False,
                    )

                    mx.eval(
                        gm.parameters(),
                        optimizer.state,
                        lagrangian_optimization.optimizer_alpha.state,
                        lagrangian_optimization.alpha,
                        loss_gm,
                        f_gm,
                        g_gm,
                        divergence,
                        loss_pred,
                        loss_pred_ori,
                        masked_l1,
                        masked_l2,
                    )

                    f_moving_average.register(float(f_gm.item()))
                    g_moving_average.register(float(divergence.mean().item()))

                    frac_l1 = (
                        float(masked_l1.item()) / total_edges
                        if total_edges > 0
                        else 0.0
                    )
                    frac_l2 = (
                        float(masked_l2.item()) / total_edges
                        if total_edges > 0
                        else 0.0
                    )
                    bce_upd = float(loss_pred.item())
                    bce_ori = float(loss_pred_ori.item())

                    progress.update(
                        task_id,
                        advance=1,
                        description=f"GraphMask L{layer} ep {epoch} pen={f_moving_average.get_value():.4f}",
                    )
                    self.logger.log_metrics(
                        "graphmask_train",
                        {
                            "layer": layer,
                            "divergence": g_moving_average.get_value(),
                            "penalty": f_moving_average.get_value(),
                            "bce_update": bce_upd,
                            "bce_original": bce_ori,
                            "masked_l1": frac_l1,
                            "masked_l2": frac_l2,
                        },
                        epoch=epoch,
                        show=True,
                    )

                    if (
                        epoch % valid_per_n == 0
                        and self.g_valid_pos is not None
                        and self.g_valid_neg is not None
                    ):
                        loss_sum = evaluate_graphmask(
                            gm,
                            self.G,
                            self.g_valid_pos,
                            self.g_valid_neg,
                            norm_rel,
                            epoch,
                            etypes_train=etypes_train,
                            allowance=allowance,
                            penalty_scaling=penalty_scaling,
                            mode="validation",
                            no_base=no_base,
                            logger=self.logger,
                        )
                        assert isinstance(loss_sum, float)
                        if best_gm_weights is None or loss_sum < best_loss_sum:
                            best_loss_sum = loss_sum
                            best_gm_weights = _snapshot_weights(gm)

        final_gm_weights = (
            best_gm_weights if best_gm_weights is not None else _snapshot_weights(gm)
        )
        assert self.graphmask_config is not None
        best_gm = self._build_graphmask_model(
            _snapshot_weights(self.best_model), self.graphmask_config
        )
        _load_weight_snapshot(best_gm, final_gm_weights)
        self.best_graphmask_model = best_gm

        metrics: dict[str, float] = {}
        if self.g_test_pos is not None and self.g_test_neg is not None:
            result = evaluate_graphmask(
                self.best_graphmask_model,
                self.G,
                self.g_test_pos,
                self.g_test_neg,
                norm_rel,
                last_epoch,
                etypes_train=etypes_train,
                allowance=allowance,
                penalty_scaling=penalty_scaling,
                mode="testing",
                no_base=no_base,
                logger=self.logger,
            )
            assert isinstance(result, tuple)
            _, metrics = result

        mx.clear_cache()
        return metrics

    def save_graphmask_model(self, path: str | Path) -> Path:
        if (
            self.config is None
            or self.best_graphmask_model is None
            or self.graphmask_config is None
        ):
            raise ValueError("No GraphMask model is initialized...")

        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)

        with open(out_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.config, f)
        with open(out_dir / "graphmask_config.json", "w", encoding="utf-8") as f:
            json.dump(self.graphmask_config, f)

        self.best_graphmask_model.save_weights(
            str(out_dir / "graphmask_model.safetensors")
        )
        return out_dir

    def load_pretrained_graphmask(
        self,
        path: str | Path,
        threshold: float | None = None,
        remove_key_parts: bool | None = None,
        use_top_k: bool | None = None,
        top_k: float | None = None,
        gate_hidden_size: int | None = None,
    ) -> HeteroRGCN:
        in_dir = Path(path)
        with open(in_dir / "config.json", "r", encoding="utf-8") as f:
            config = json.load(f)

        saved_gm_cfg: dict[str, Any] = {}
        gm_cfg_path = in_dir / "graphmask_config.json"
        if gm_cfg_path.exists():
            with open(gm_cfg_path, "r", encoding="utf-8") as f:
                saved_gm_cfg = json.load(f)

        gm_config: dict[str, Any] = {
            "threshold": threshold
            if threshold is not None
            else saved_gm_cfg.get("threshold", 0.5),
            "remove_key_parts": remove_key_parts
            if remove_key_parts is not None
            else saved_gm_cfg.get("remove_key_parts", False),
            "use_top_k": use_top_k
            if use_top_k is not None
            else saved_gm_cfg.get("use_top_k", False),
            "top_k": top_k if top_k is not None else saved_gm_cfg.get("top_k", 0.05),
            "gate_hidden_size": gate_hidden_size
            if gate_hidden_size is not None
            else saved_gm_cfg.get("gate_hidden_size", 32),
        }

        self.model_initialize(**config)
        assert self.best_model is not None
        self.graphmask_config = gm_config
        gm = self._build_graphmask_model(_snapshot_weights(self.best_model), gm_config)
        gm.load_weights(str(in_dir / "graphmask_model.safetensors"), strict=True)
        mx.eval(gm.parameters())
        self.graphmask_model = gm
        self.best_graphmask_model = gm
        return gm

    def retrieve_gates_scores_penalties(
        self,
        relation: str | None = None,
        no_base: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        rel_raw = relation if relation is not None else self.relation
        if rel_raw is None:
            raise ValueError(
                "relation must be provided or train_graphmask() must have been run."
            )
        norm_rel = _normalize_relation(rel_raw)

        gm = (
            self.best_graphmask_model
            if self.best_graphmask_model is not None
            else self.graphmask_model
        )
        if gm is None:
            raise RuntimeError(
                "No GraphMask model found. Call train_graphmask() or load_pretrained_graphmask() first."
            )
        gm.eval()

        def _run_eval(pos_g: HeteroGraphData, neg_g: HeteroGraphData) -> dict[str, Any]:
            orig_pos, orig_neg, _, _ = gm.graphmask_forward(
                self.G,
                pos_g,
                neg_g,
                graphmask_mode=False,
                only_relation=norm_rel,
                no_base=no_base,
            )
            upd_pos, upd_neg, _, num_masked = gm.graphmask_forward(
                self.G,
                pos_g,
                neg_g,
                graphmask_mode=True,
                only_relation=norm_rel,
                return_gates=True,
                no_base=no_base,
            )
            gates = _snapshot_gate_list(gm.get_gates())
            scores = _snapshot_gate_list(gm.get_gates_scores())
            penalties = _snapshot_gate_list(gm.get_gates_penalties())
            to_eval: list[mx.array] = [
                *orig_pos.values(),
                *orig_neg.values(),
                *upd_pos.values(),
                *upd_neg.values(),
                *num_masked,
            ]
            if to_eval:
                mx.eval(*to_eval)
            return {
                "original_predictions_pos": orig_pos,
                "original_predictions_neg": orig_neg,
                "updated_predictions_pos": upd_pos,
                "updated_predictions_neg": upd_neg,
                "num_masked": [int(m.item()) for m in num_masked],
                "gates": gates,
                "scores": scores,
                "penalties": penalties,
            }

        neg_sampler = FullGraphNegativeSampler(self.G, 1, "fix_dst")
        whole_graph = _run_eval(self.G, neg_sampler(self.G))

        if self.g_test_pos is not None and self.g_test_neg is not None:
            test_graph = _run_eval(self.g_test_pos, self.g_test_neg)
        else:
            test_graph = {}

        return whole_graph, test_graph

    def _resolve_node_lookup_maps(
        self,
    ) -> tuple[dict[str, dict[int, str]], dict[str, dict[str, str]]]:
        idx2id_all: dict[str, dict[int, str]] = {}
        id2name_all: dict[str, dict[str, str]] = {}

        if self.mappings is not None:
            raw_idx2id = self.mappings.get("idx2id", {})
            raw_id2name = self.mappings.get("id2name", {})
            for ntype in self.G.num_nodes:
                id_list = raw_idx2id.get(ntype, [])
                idx2id_all[ntype] = {i: str(nid) for i, nid in enumerate(id_list)}
                names = raw_id2name.get(ntype, {})
                id2name_all[ntype] = {str(k): str(v) for k, v in names.items()}
            return idx2id_all, id2name_all

        for ntype in self.G.num_nodes:
            idx2id_all[ntype] = {}
            id2name_all[ntype] = {}

        if self.df is not None:
            for type_col, id_col, idx_col in (
                ("x_type", "x_id", "x_idx"),
                ("y_type", "y_id", "y_idx"),
            ):
                for ntype, raw_id, idx in zip(
                    self.df[type_col].tolist(),
                    self.df[id_col].tolist(),
                    self.df[idx_col].tolist(),
                ):
                    if ntype in idx2id_all:
                        idx2id_all[ntype][int(idx)] = convert2str(raw_id)

        raw_kg_path = self.data_dir / "kg.csv"
        if raw_kg_path.exists():
            with open(raw_kg_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    for type_col, id_col, name_col in (
                        ("x_type", "x_id", "x_name"),
                        ("y_type", "y_id", "y_name"),
                    ):
                        ntype = row[type_col]
                        if ntype in id2name_all:
                            id2name_all[ntype][convert2str(row[id_col])] = row[name_col]

        return idx2id_all, id2name_all

    def retrieve_save_gates(
        self,
        path: str | Path,
        relation: str | None = None,
        no_base: bool = False,
    ) -> Path:
        rel_raw = relation if relation is not None else self.relation
        if rel_raw is None:
            raise ValueError(
                "relation must be provided or train_graphmask() must have been run."
            )
        norm_rel = _normalize_relation(rel_raw)

        whole_graph, _ = self.retrieve_gates_scores_penalties(norm_rel, no_base=no_base)
        scores: list[dict[EdgeType, mx.array]] = whole_graph["scores"]

        idx2id_all, id2name_all = self._resolve_node_lookup_maps()

        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"graphmask_output_{norm_rel}.csv"

        fieldnames = [
            "x_idx",
            "y_idx",
            "x_id",
            "y_id",
            "x_name",
            "y_name",
            "x_type",
            "y_type",
            "relation",
            f"{norm_rel}_layer1_att",
            f"{norm_rel}_layer2_att",
        ]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(fieldnames)
            for etype in self.G.edge_types:
                src_t, rel, dst_t = etype
                edge_index = self.G.edge_index_dict[etype]
                n_edges = int(edge_index.shape[1])
                if n_edges == 0:
                    continue
                src_np = np.asarray(edge_index[0], dtype=np.int64)
                dst_np = np.asarray(edge_index[1], dtype=np.int64)
                l1_np = np.asarray(scores[0][etype], dtype=np.float32).reshape(-1)
                l2_np = np.asarray(scores[1][etype], dtype=np.float32).reshape(-1)
                src_idx2id = idx2id_all.get(src_t, {})
                dst_idx2id = idx2id_all.get(dst_t, {})
                src_id2name = id2name_all.get(src_t, {})
                dst_id2name = id2name_all.get(dst_t, {})

                for i in range(n_edges):
                    sx = int(src_np[i])
                    sy = int(dst_np[i])
                    x_id = src_idx2id.get(sx, str(sx))
                    y_id = dst_idx2id.get(sy, str(sy))
                    writer.writerow(
                        [
                            sx,
                            sy,
                            x_id,
                            y_id,
                            src_id2name.get(x_id, x_id),
                            dst_id2name.get(y_id, y_id),
                            src_t,
                            dst_t,
                            rel,
                            float(l1_np[i]),
                            float(l2_np[i]),
                        ]
                    )

        return out_path

    def evaluator(self) -> TxGNN_Eval:
        return TxGNN_Eval.from_runner(self)
