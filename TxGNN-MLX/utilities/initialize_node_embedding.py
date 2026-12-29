import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore
from mlx_graphs.data import HeteroGraphData  # type: ignore

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/utils.py


def initialize_node_embedding(g: HeteroGraphData, n_inp: int) -> HeteroGraphData:
    if isinstance(n_inp, bool) or n_inp <= 0:
        raise ValueError(f"n_inp must be a positive integer, got {n_inp}")

    init_fn = nn.init.glorot_uniform(dtype=mx.float32)
    node_features_dict: dict[str, mx.array] = {}
    for ntype in sorted(g.num_nodes.keys()):
        count = g.num_nodes[ntype]
        node_features_dict[ntype] = init_fn(mx.zeros((count, n_inp), dtype=mx.float32))

    g.node_features_dict = node_features_dict
    return g
