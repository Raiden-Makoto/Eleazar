import mlx.core as mx  # type: ignore
import numpy as np  # type: ignore
from mlx_graphs.data import HeteroGraphData  # type: ignore

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/utils.py

EdgeType = tuple[str, str, str]

_SUPPORTED_METHODS = frozenset(
    {
        "corrupt_dst",
        "corrupt_src",
        "corrupt_both",
        "multinomial_src",
        "multinomial_dst",
        "inverse_src",
        "inverse_dst",
        "fix_src",
        "fix_dst",
    }
)


def _sample_categorical(weights: mx.array, num_samples: int) -> mx.array:
    if num_samples == 0 or float(weights.sum().item()) <= 0.0:
        return mx.zeros((0,), dtype=mx.int32)
    logits = mx.where(weights > 0, mx.log(mx.maximum(weights, 1e-30)), -mx.inf)
    return mx.random.categorical(logits, num_samples=num_samples).astype(mx.int32)


def construct_negative_graph_each_etype(
    graph: HeteroGraphData,
    k: int,
    etype: EdgeType,
    method: str,
    weights: dict[EdgeType, mx.array],
) -> dict[EdgeType, mx.array]:
    if method not in _SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported negative sampling method '{method}'. "
            f"Expected one of {sorted(_SUPPORTED_METHODS)}"
        )

    utype, _, vtype = etype
    edge_index = graph.edge_index_dict[etype]
    src = edge_index[0].astype(mx.int32)
    dst = edge_index[1].astype(mx.int32)
    num_edges = int(src.shape[0])
    if num_edges == 0:
        return {etype: mx.zeros((2, 0), dtype=mx.int32)}

    num_samples = num_edges * k
    num_nodes = graph.num_nodes

    if method == "corrupt_dst":
        neg_src = mx.repeat(src, k)
        neg_dst = mx.random.randint(
            0, num_nodes[vtype], shape=(num_samples,), dtype=mx.int32
        )
    elif method == "corrupt_src":
        neg_dst = mx.repeat(dst, k)
        neg_src = mx.random.randint(
            0, num_nodes[utype], shape=(num_samples,), dtype=mx.int32
        )
    elif method == "corrupt_both":
        neg_src = mx.random.randint(
            0, num_nodes[utype], shape=(num_samples,), dtype=mx.int32
        )
        neg_dst = mx.random.randint(
            0, num_nodes[vtype], shape=(num_samples,), dtype=mx.int32
        )
    elif method in ("multinomial_src", "inverse_src", "fix_src"):
        neg_dst = mx.repeat(dst, k)
        neg_src = _sample_categorical(weights[etype], num_samples)
        if int(neg_src.shape[0]) == 0:
            return {etype: mx.zeros((2, 0), dtype=mx.int32)}
    else:
        neg_src = mx.repeat(src, k)
        neg_dst = _sample_categorical(weights[etype], num_samples)
        if int(neg_dst.shape[0]) == 0:
            return {etype: mx.zeros((2, 0), dtype=mx.int32)}

    return {
        etype: mx.stack([neg_src.astype(mx.int32), neg_dst.astype(mx.int32)], axis=0)
    }


class FullGraphNegativeSampler:
    weights: dict[EdgeType, mx.array]
    k: int
    method: str

    def __init__(self, g: HeteroGraphData, k: int, method: str) -> None:
        if isinstance(k, bool) or k < 1:
            raise ValueError(f"k must be an integer >= 1, got {k}")
        if method not in _SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported negative sampling method '{method}'. "
                f"Expected one of {sorted(_SUPPORTED_METHODS)}"
            )

        num_nodes = g.num_nodes
        self.weights = {}

        if method not in ("corrupt_dst", "corrupt_src", "corrupt_both"):
            for etype in g.edge_types:
                utype, _, vtype = etype
                edge_index = g.edge_index_dict[etype]
                if method.endswith("_src"):
                    idx = np.asarray(edge_index[0], dtype=np.int64)
                    n = num_nodes[utype]
                else:
                    idx = np.asarray(edge_index[1], dtype=np.int64)
                    n = num_nodes[vtype]

                deg_np = np.bincount(idx, minlength=n).astype(np.float32)
                deg = mx.array(deg_np, dtype=mx.float32)

                if method.startswith("multinomial_"):
                    self.weights[etype] = mx.power(deg, 0.75)
                elif method.startswith("inverse_"):
                    self.weights[etype] = mx.where(
                        deg > 0, mx.power(mx.maximum(deg, 1.0), -0.75), 0.0
                    )
                else:
                    self.weights[etype] = (deg > 0).astype(mx.float32)

        self.k = k
        self.method = method

    def __call__(self, graph: HeteroGraphData) -> HeteroGraphData:
        out: dict[EdgeType, mx.array] = {}
        for etype in graph.edge_types:
            temp = construct_negative_graph_each_etype(
                graph, self.k, etype, self.method, self.weights
            )
            if int(temp[etype].shape[1]) > 0:
                out.update(temp)
        return HeteroGraphData(
            edge_index_dict=out, num_nodes_dict=dict(graph.num_nodes)
        )
