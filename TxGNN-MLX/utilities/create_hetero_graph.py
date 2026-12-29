import mlx.core as mx  # type: ignore
import numpy as np  # type: ignore
from mlx_graphs.data import HeteroGraphData  # type: ignore

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/utils.py

EdgeType = tuple[str, str, str]
KGTable = dict[str, np.ndarray]


def create_hetero_graph(kg_train: KGTable, kg_all: KGTable) -> HeteroGraphData:
    edge_index_dict: dict[EdgeType, mx.array] = {}
    unique_triples = list(
        dict.fromkeys(
            zip(
                (str(x) for x in kg_train["x_type"].tolist()),
                (str(r) for r in kg_train["relation"].tolist()),
                (str(y) for y in kg_train["y_type"].tolist()),
            )
        )
    )

    tr_x_type = kg_train["x_type"]
    tr_rel = kg_train["relation"]
    tr_y_type = kg_train["y_type"]
    tr_x_idx = kg_train["x_idx"]
    tr_y_idx = kg_train["y_idx"]

    for etype in unique_triples:
        x_t, rel, y_t = etype
        mask = (tr_x_type == x_t) & (tr_rel == rel) & (tr_y_type == y_t)
        src = mx.array(np.asarray(tr_x_idx[mask], dtype=np.int32), dtype=mx.int32)
        dst = mx.array(np.asarray(tr_y_idx[mask], dtype=np.int32), dtype=mx.int32)
        edge_index_dict[etype] = mx.stack([src, dst], axis=0)

    num_nodes_dict: dict[str, int] = {}
    for type_col, idx_col in (("x_type", "x_idx"), ("y_type", "y_idx")):
        for ntype, idx in zip(kg_all[type_col].tolist(), kg_all[idx_col].tolist()):
            key = str(ntype)
            count = int(idx) + 1
            if key not in num_nodes_dict or count > num_nodes_dict[key]:
                num_nodes_dict[key] = count

    node_dict: dict[str, int] = {}
    for ntype in sorted(num_nodes_dict.keys()):
        node_dict[ntype] = len(node_dict)

    edge_dict: dict[str, int] = {}
    edge_features_dict: dict[EdgeType, mx.array] = {}
    for etype, edge_index in edge_index_dict.items():
        rel_name = etype[1]
        if rel_name not in edge_dict:
            edge_dict[rel_name] = len(edge_dict)
        eid = edge_dict[rel_name]
        edge_features_dict[etype] = mx.full(
            (int(edge_index.shape[1]),), eid, dtype=mx.int32
        )

    return HeteroGraphData(
        edge_index_dict=edge_index_dict,
        edge_features_dict=edge_features_dict,
        num_nodes_dict=num_nodes_dict,
        node_dict=node_dict,
        edge_dict=edge_dict,
    )
