from collections.abc import Sequence

import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore
from graph_mask_utils.MILayerNorm import MultipleInputLayerNorm
from mlx_graphs.data import HeteroGraphData  # type: ignore
from mlx_graphs.utils.scatter import scatter  # type: ignore

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/model.py

EdgeType = tuple[str, str, str]


def _resolve_dst_rel(
    et: EdgeType,
    wh: dict[tuple[str, str], mx.array],
) -> tuple[str, str]:
    srctype, rel, dsttype = et
    if srctype == dsttype:
        return (srctype, rel)
    candidate = rel[4:] if rel.startswith("rev_") else f"rev_{rel}"
    if (dsttype, candidate) in wh:
        return (dsttype, candidate)
    return (srctype, rel)


class HeteroRGCNLayer(nn.Module):
    in_size: int
    out_size: int
    weight: dict[str, nn.Linear]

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
        self.weight = {name: nn.Linear(in_size, out_size) for name in unique_etypes}

        self._gate: dict[str, list[nn.Module]] | None = None
        self._baseline: dict[str, list[nn.Module]] | None = None
        self._layer: int | None = None
        self._gate_storage: dict[EdgeType, mx.array] = {}
        self._gate_score_storage: dict[EdgeType, mx.array] = {}
        self._gate_penalty_storage: dict[EdgeType, mx.array] = {}

    @property
    def gate_storage(self) -> dict[EdgeType, mx.array]:
        return self._gate_storage

    @property
    def gate_score_storage(self) -> dict[EdgeType, mx.array]:
        return self._gate_score_storage

    @property
    def gate_penalty_storage(self) -> dict[EdgeType, mx.array]:
        return self._gate_penalty_storage

    def add_graphmask_parameter(
        self,
        gate: dict[str, list[nn.Module]],
        baseline: dict[str, list[nn.Module]],
        layer: int,
    ) -> None:
        self._gate = gate
        self._baseline = baseline
        self._layer = layer

    def __call__(
        self,
        G: HeteroGraphData,
        feat_dict: dict[str, mx.array],
    ) -> dict[str, mx.array]:
        num_nodes = G.num_nodes
        ref_feat = next(iter(feat_dict.values()))
        dtype = ref_feat.dtype

        out: dict[str, mx.array] = {
            ntype: mx.zeros((count, self.out_size), dtype=dtype)
            for ntype, count in num_nodes.items()
        }

        for et in G.edge_types:
            srctype, rel, dsttype = et
            edge_index = G.edge_index_dict[et]
            if int(edge_index.shape[1]) == 0:
                continue
            src = edge_index[0]
            dst = edge_index[1]
            wh = self.weight[rel](feat_dict[srctype])
            h_et = scatter(wh[src], dst, out_size=num_nodes[dsttype], aggr="mean")
            out[dsttype] = out[dsttype] + h_et

        return out

    def graphmask_forward(
        self,
        G: HeteroGraphData,
        feat_dict: dict[str, mx.array],
        graphmask_mode: bool = False,
        return_gates: bool = False,
        no_base: bool = False,
    ) -> tuple[dict[str, mx.array], mx.array, mx.array]:
        if graphmask_mode and (
            self._gate is None or self._baseline is None or self._layer is None
        ):
            raise RuntimeError(
                "Call add_graphmask_parameter() before graphmask_forward(graphmask_mode=True)."
            )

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
        penalties: list[mx.array] = []
        num_masked = mx.array(0, dtype=mx.int32)

        if return_gates:
            self._gate_storage = {}
            self._gate_score_storage = {}
            self._gate_penalty_storage = {}

        for et in non_empty_etypes:
            srctype, rel, dsttype = et
            edge_index = G.edge_index_dict[et]
            src = edge_index[0]
            dst = edge_index[1]
            src_h = wh[(srctype, rel)][src]

            if graphmask_mode:
                assert self._gate is not None
                assert self._baseline is not None
                assert self._layer is not None
                dst_key = _resolve_dst_rel(et, wh)
                gate_module = self._gate[rel][self._layer]

                if (
                    isinstance(gate_module, nn.Sequential)
                    and len(gate_module.layers) > 0
                    and isinstance(gate_module.layers[0], MultipleInputLayerNorm)
                ):
                    h_gate = gate_module.layers[0].call_indexed(
                        [wh[(srctype, rel)], wh[dst_key]], [src, dst]
                    )
                    for sublayer in gate_module.layers[1:]:
                        h_gate = sublayer(h_gate)
                    gate, penalty, gate_score, penalty_not_sum = h_gate
                else:
                    dst_h = wh[dst_key][dst]
                    gate, penalty, gate_score, penalty_not_sum = gate_module(
                        [src_h, dst_h]
                    )

                penalties.append(penalty)
                num_masked = num_masked + mx.sum(
                    mx.stop_gradient(gate).reshape(-1) != 1
                ).astype(mx.int32)

                gate_col = mx.expand_dims(gate, axis=-1)
                h_et = scatter(
                    gate_col * src_h, dst, out_size=num_nodes[dsttype], aggr="mean"
                )
                if not no_base:
                    baseline_vec = self._baseline[rel][self._layer].value
                    inv_gate_mean = scatter(
                        1.0 - gate_col, dst, out_size=num_nodes[dsttype], aggr="mean"
                    )
                    h_et = h_et + inv_gate_mean * mx.expand_dims(baseline_vec, axis=0)

                if return_gates:
                    self._gate_storage[et] = mx.stop_gradient(gate)
                    self._gate_penalty_storage[et] = mx.stop_gradient(penalty_not_sum)
                    self._gate_score_storage[et] = mx.stop_gradient(gate_score)
            else:
                h_et = scatter(src_h, dst, out_size=num_nodes[dsttype], aggr="mean")

            out[dsttype] = out[dsttype] + h_et

        if graphmask_mode and penalties:
            total_penalty = mx.mean(mx.stack(penalties))
        else:
            total_penalty = mx.array(0.0, dtype=mx.float32)

        return out, total_penalty, num_masked
