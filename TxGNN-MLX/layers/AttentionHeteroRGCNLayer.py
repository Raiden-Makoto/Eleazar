from collections.abc import Sequence
import mlx.core as mx # type: ignore
import mlx.nn as nn # type: ignore
from mlx_graphs.data import HeteroGraphData # type: ignore
from mlx_graphs.utils.scatter import scatter, scatter_softmax # type: ignore

from .HeteroRGCNLayer import EdgeType, _resolve_dst_rel

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/model.py


class AttentionHeteroRGCNLayer(nn.Module):
    in_size: int
    out_size: int
    weight: dict[str, nn.Linear]
    attn_fc: dict[str, nn.Linear]

    def __init__(
        self,
        in_size: int,
        out_size: int,
        etypes: Sequence[str],
    ) -> None:
        super().__init__()
        if isinstance(in_size, bool) or in_size <= 0:
            raise ValueError(f"in_size must be a positive int, got {in_size}")
        if isinstance(out_size, bool) or out_size <= 0:
            raise ValueError(f"out_size must be a positive int, got {out_size}")
        unique_etypes = list(dict.fromkeys(etypes))
        if not unique_etypes:
            raise ValueError("etypes must be non-empty")

        self.in_size = in_size
        self.out_size = out_size
        self.weight = {
            name: nn.Linear(in_size, out_size) for name in unique_etypes
        }
        self.attn_fc = {
            name: nn.Linear(out_size * 2, 1, bias=False) for name in unique_etypes
        }

    def __call__(
        self,
        G: HeteroGraphData,
        feat_dict: dict[str, mx.array],
        return_att: bool = False,
    ) -> tuple[dict[str, mx.array], dict[EdgeType, mx.array]]:
        num_nodes = G.num_nodes
        ref_feat = next(iter(feat_dict.values()))
        dtype = ref_feat.dtype

        wh: dict[tuple[str, str], mx.array] = {}
        non_empty_etypes: list[EdgeType] = []
        for et in G.edge_types:
            srctype, rel, _ = et
            edge_index = G.edge_index_dict[et]
            if int(edge_index.shape[1]) == 0:
                continue
            non_empty_etypes.append(et)
            wh[(srctype, rel)] = self.weight[rel](feat_dict[srctype])

        out: dict[str, mx.array] = {
            ntype: mx.zeros((count, self.out_size), dtype=dtype)
            for ntype, count in num_nodes.items()
        }
        att: dict[EdgeType, mx.array] = {}

        for et in non_empty_etypes:
            srctype, rel, dsttype = et
            edge_index = G.edge_index_dict[et]
            src = edge_index[0]
            dst = edge_index[1]

            wh_src = wh[(srctype, rel)][src]
            dst_key = _resolve_dst_rel(et, wh)
            wh_dst = wh[dst_key][dst]

            wh2 = mx.concatenate([wh_src, wh_dst], axis=1)
            e = nn.leaky_relu(self.attn_fc[rel](wh2))
            if return_att:
                att[et] = mx.stop_gradient(e)

            alpha = scatter_softmax(e, dst, out_size=num_nodes[dsttype])
            h_et = scatter(
                alpha * wh_src, dst, out_size=num_nodes[dsttype], aggr="add"
            )
            out[dsttype] = out[dsttype] + h_et

        return out, att
