from collections.abc import Sequence

import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore
import numpy as np  # type: ignore
from mlx_graphs.data import HeteroGraphData  # type: ignore
from mlx_graphs.metrics import average_precision_score, roc_auc_score  # type: ignore

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/utils.py

EdgeType = tuple[str, str, str]

_DEFAULT_DD_ETYPES: tuple[EdgeType, ...] = (
    ("drug", "contraindication", "disease"),
    ("drug", "indication", "disease"),
    ("drug", "off-label use", "disease"),
    ("disease", "rev_contraindication", "drug"),
    ("disease", "rev_indication", "drug"),
    ("disease", "rev_off-label use", "drug"),
)

MetricsFB = tuple[
    dict[EdgeType, float],
    dict[EdgeType, float],
    float,
    float,
    float,
    float,
]


def get_all_metrics_fb(
    pred_score_pos: dict[EdgeType, mx.array],
    pred_score_neg: dict[EdgeType, mx.array],
    scores: mx.array | np.ndarray,
    labels: mx.array | np.ndarray | Sequence[int | float],
    G: HeteroGraphData,
    full_mode: bool = False,
) -> MetricsFB:
    auroc_rel: dict[EdgeType, float] = {}
    auprc_rel: dict[EdgeType, float] = {}

    etypes: Sequence[EdgeType] = G.edge_types if full_mode else _DEFAULT_DD_ETYPES

    for etype in etypes:
        if etype not in pred_score_pos or etype not in pred_score_neg:
            continue
        out_pos = np.asarray(pred_score_pos[etype]).reshape(-1)
        out_neg = np.asarray(pred_score_neg[etype]).reshape(-1)
        if out_pos.size == 0 or out_neg.size == 0:
            continue
        pred_ = np.concatenate((out_pos, out_neg))
        y_ = np.concatenate((np.ones(out_pos.size), np.zeros(out_neg.size)))
        auroc_rel[etype] = roc_auc_score(y_, pred_)
        auprc_rel[etype] = average_precision_score(y_, pred_)

    micro_auroc = roc_auc_score(labels, scores)
    micro_auprc = average_precision_score(labels, scores)
    macro_auroc = (
        float(np.mean(list(auroc_rel.values()))) if auroc_rel else float("nan")
    )
    macro_auprc = (
        float(np.mean(list(auprc_rel.values()))) if auprc_rel else float("nan")
    )

    return auroc_rel, auprc_rel, micro_auroc, micro_auprc, macro_auroc, macro_auprc


def evaluate_fb(
    model: nn.Module,
    g_pos: HeteroGraphData,
    g_neg: HeteroGraphData,
    G: HeteroGraphData,
    dd_etypes: Sequence[EdgeType],
    return_embed: bool = False,
    mode: str = "valid",
) -> (
    tuple[MetricsFB, float]
    | tuple[MetricsFB, float, dict[EdgeType, mx.array], dict[EdgeType, mx.array]]
):
    model.eval()
    pred_score_pos, pred_score_neg, _, _ = model(
        G, g_neg, g_pos, pretrain_mode=False, mode=mode
    )

    pos_parts = [pred_score_pos[et].reshape(-1) for et in dd_etypes]
    neg_parts = [pred_score_neg[et].reshape(-1) for et in dd_etypes]
    pos_score = mx.concatenate(pos_parts, axis=0)
    neg_score = mx.concatenate(neg_parts, axis=0)

    scores = mx.sigmoid(mx.concatenate([pos_score, neg_score], axis=0))
    labels = mx.concatenate(
        [
            mx.ones((int(pos_score.shape[0]),), dtype=mx.float32),
            mx.zeros((int(neg_score.shape[0]),), dtype=mx.float32),
        ],
        axis=0,
    )
    loss = nn.losses.binary_cross_entropy(scores, labels, with_logits=False)
    mx.eval(scores, loss)

    metrics = get_all_metrics_fb(
        pred_score_pos, pred_score_neg, scores, labels, G, full_mode=True
    )
    loss_val = float(loss.item())
    if return_embed:
        return metrics, loss_val, pred_score_pos, pred_score_neg
    return metrics, loss_val
