import mlx.core as mx  # type: ignore
import numpy as np  # type: ignore
from mlx_graphs.data import HeteroGraphData  # type: ignore

from .FullGraphNegativeSampler import EdgeType, FullGraphNegativeSampler

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/utils.py

KGTable = dict[str, np.ndarray]


def evaluate_graph_construct(
    kg_valid: KGTable,
    g: HeteroGraphData,
    neg_sampler: str,
    k: int,
) -> tuple[HeteroGraphData, HeteroGraphData]:
    out: dict[EdgeType, mx.array] = {}
    has_types = "x_type" in kg_valid and "y_type" in kg_valid

    rels = kg_valid["relation"]
    x_idx_all = kg_valid["x_idx"]
    y_idx_all = kg_valid["y_idx"]

    for etype in g.edge_types:
        x_t, rel, y_t = etype
        if has_types:
            mask = (
                (kg_valid["x_type"] == x_t)
                & (rels == rel)
                & (kg_valid["y_type"] == y_t)
            )
        else:
            mask = rels == rel

        if not np.any(mask):
            continue

        src = mx.array(np.asarray(x_idx_all[mask], dtype=np.int32), dtype=mx.int32)
        dst = mx.array(np.asarray(y_idx_all[mask], dtype=np.int32), dtype=mx.int32)
        out[etype] = mx.stack([src, dst], axis=0)

    g_valid = HeteroGraphData(edge_index_dict=out, num_nodes_dict=dict(g.num_nodes))
    ng = FullGraphNegativeSampler(g_valid, k, neg_sampler)
    g_neg_valid = ng(g_valid)
    return g_valid, g_neg_valid
