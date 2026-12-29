from collections.abc import Sequence
from typing import Any

import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore
import numpy as np  # type: ignore
from mlx_graphs.data import HeteroGraphData  # type: ignore
from mlx_graphs.metrics import average_precision_score, roc_auc_score  # type: ignore

from .TrainLogger import TrainLogger

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/utils.py

EdgeType = tuple[str, str, str]


def evaluate_graphmask(
    model: nn.Module,
    G: HeteroGraphData,
    g_valid_pos: HeteroGraphData,
    g_valid_neg: HeteroGraphData,
    only_relation: Any,
    epoch: int,
    etypes_train: Sequence[EdgeType],
    allowance: float,
    penalty_scaling: float,
    mode: str = "validation",
    no_base: bool = False,
    logger: TrainLogger | None = None,
) -> float | tuple[float, dict[str, float]]:
    model.eval()

    original_predictions_pos, original_predictions_neg, _, _ = model.graphmask_forward(
        G,
        g_valid_pos,
        g_valid_neg,
        graphmask_mode=False,
        only_relation=only_relation,
        no_base=no_base,
    )
    orig_pos = mx.concatenate(
        [original_predictions_pos[et].reshape(-1) for et in etypes_train], axis=0
    )
    orig_neg = mx.concatenate(
        [original_predictions_neg[et].reshape(-1) for et in etypes_train], axis=0
    )
    original_predictions = mx.sigmoid(mx.concatenate([orig_pos, orig_neg], axis=0))

    updated_predictions_pos, updated_predictions_neg, penalty, num_masked = (
        model.graphmask_forward(
            G,
            g_valid_pos,
            g_valid_neg,
            graphmask_mode=True,
            only_relation=only_relation,
            no_base=no_base,
        )
    )
    upd_pos = mx.concatenate(
        [updated_predictions_pos[et].reshape(-1) for et in etypes_train], axis=0
    )
    upd_neg = mx.concatenate(
        [updated_predictions_neg[et].reshape(-1) for et in etypes_train], axis=0
    )
    updated_predictions = mx.sigmoid(mx.concatenate([upd_pos, upd_neg], axis=0))

    labels = mx.concatenate(
        [
            mx.ones((int(upd_pos.shape[0]),), dtype=mx.float32),
            mx.zeros((int(upd_neg.shape[0]),), dtype=mx.float32),
        ],
        axis=0,
    )
    loss_pred = nn.losses.binary_cross_entropy(
        updated_predictions, labels, with_logits=False
    )
    loss_pred_ori = nn.losses.binary_cross_entropy(
        original_predictions, labels, with_logits=False
    )
    loss = nn.losses.mse_loss(original_predictions, updated_predictions)
    f = penalty * penalty_scaling
    _g = mx.maximum(loss - allowance, 0.0).mean()

    mx.eval(
        original_predictions,
        updated_predictions,
        loss_pred,
        loss_pred_ori,
        loss,
        f,
        _g,
        num_masked[0],
        num_masked[1],
    )

    total_edges = sum(G.num_edges.values())
    raw_m0 = (
        float(num_masked[0].item())
        if isinstance(num_masked[0], mx.array)
        else float(num_masked[0])
    )
    raw_m1 = (
        float(num_masked[1].item())
        if isinstance(num_masked[1], mx.array)
        else float(num_masked[1])
    )
    masked_l1 = raw_m0 / total_edges if total_edges > 0 else 0.0
    masked_l2 = raw_m1 / total_edges if total_edges > 0 else 0.0

    g_val = float(loss.mean().item())
    f_val = float(f.item()) if isinstance(f, mx.array) else float(f)
    bce_upd = float(loss_pred.item())
    bce_ori = float(loss_pred_ori.item())

    test_metrics: dict[str, float] = {}
    if mode == "testing":
        pred_update = np.asarray(updated_predictions)
        pred_ori = np.asarray(original_predictions)
        y_ = np.asarray(labels)
        test_metrics["test auroc original"] = roc_auc_score(y_, pred_ori)
        test_metrics["test auprc original"] = average_precision_score(y_, pred_ori)
        test_metrics["test auroc update"] = roc_auc_score(y_, pred_update)
        test_metrics["test auprc update"] = average_precision_score(y_, pred_update)
        test_metrics["test %masked_L1"] = masked_l1
        test_metrics["test %masked_L2"] = masked_l2

    if logger is not None:
        logger.log_metrics(
            f"graphmask_{mode}",
            {
                "divergence": g_val,
                "penalty": f_val,
                "bce_update": bce_upd,
                "bce_original": bce_ori,
                "masked_l1": masked_l1,
                "masked_l2": masked_l2,
                **test_metrics,
            },
            epoch=epoch,
        )
    else:
        print(f"----- {mode} Result -----")
        print(
            f"Epoch {epoch}, Mean divergence={g_val:.4f}, mean penalty={f_val:.4f}, "
            f"bce_update={bce_upd:.4f}, bce_original={bce_ori:.4f}, "
            f"num_masked_l1={masked_l1:.4f}, num_masked_l2={masked_l2:.4f}"
        )
        print("-------------------------------")

    if mode == "testing":
        return g_val + f_val, test_metrics
    return g_val + f_val
