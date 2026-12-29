import mlx.core as mx  # type: ignore
import numpy as np  # type: ignore
from mlx_graphs.data import HeteroGraphData  # type: ignore

from .FullGraphNegativeSampler import EdgeType, _sample_categorical

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/utils.py

_SUPPORTED_METHODS = frozenset({"multinomial_dst", "fix_dst"})


class MinibatchNegativeSampler:
    weights: dict[EdgeType, mx.array]
    k: int
    method: str

    def __init__(
        self,
        g: HeteroGraphData,
        k: int,
        method: str = "multinomial_dst",
    ) -> None:
        if isinstance(k, bool) or k < 1:
            raise ValueError(f"k must be an integer >= 1, got {k}")
        if method not in _SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported negative sampling method '{method}'. "
                f"Expected one of {sorted(_SUPPORTED_METHODS)}"
            )

        num_nodes = g.num_nodes
        self.weights = {}
        for etype in g.edge_types:
            _, _, vtype = etype
            dst_idx = np.asarray(g.edge_index_dict[etype][1], dtype=np.int64)
            deg_np = np.bincount(dst_idx, minlength=num_nodes[vtype]).astype(np.float32)
            deg = mx.array(deg_np, dtype=mx.float32)
            if method == "multinomial_dst":
                self.weights[etype] = mx.power(deg, 0.75)
            else:
                self.weights[etype] = (deg > 0).astype(mx.float32)

        self.k = k
        self.method = method

    def __call__(
        self,
        g: HeteroGraphData,
        eids_dict: dict[EdgeType, mx.array],
    ) -> dict[EdgeType, mx.array]:
        result_dict: dict[EdgeType, mx.array] = {}
        for etype, eids in eids_dict.items():
            eids_arr = eids.astype(mx.int32)
            if int(eids_arr.shape[0]) == 0:
                result_dict[etype] = mx.zeros((2, 0), dtype=mx.int32)
                continue

            src = g.edge_index_dict[etype][0][eids_arr].astype(mx.int32)
            neg_src = mx.repeat(src, self.k)
            neg_dst = _sample_categorical(self.weights[etype], int(neg_src.shape[0]))
            if int(neg_dst.shape[0]) == 0:
                result_dict[etype] = mx.zeros((2, 0), dtype=mx.int32)
            else:
                result_dict[etype] = mx.stack([neg_src, neg_dst], axis=0)
        return result_dict
