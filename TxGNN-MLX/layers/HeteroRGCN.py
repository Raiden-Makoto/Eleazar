import math
from collections.abc import Sequence

import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore
from graph_mask_utils.MILayerNorm import MultipleInputLayerNorm
from graph_mask_utils.sigmoid_penalty import SigmoidPenalty
from mlx_graphs.data import HeteroGraphData  # type: ignore
from utilities.Squeezer import Squeezer

from .AttentionHeteroRGCNLayer import AttentionHeteroRGCNLayer
from .DistMultPredictor import DistMultPredictor
from .HeteroRGCNLayer import EdgeType, HeteroRGCNLayer

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/model.py


class _BaselineVector(nn.Module):
    value: mx.array

    def __init__(self, dim: int) -> None:
        super().__init__()
        stdv = 1.0 / math.sqrt(dim)
        self.value = mx.random.uniform(-stdv, stdv, shape=(dim,), dtype=mx.float32)


class HeteroRGCN(nn.Module):
    layer1: HeteroRGCNLayer | AttentionHeteroRGCNLayer
    layer2: HeteroRGCNLayer | AttentionHeteroRGCNLayer
    pred: DistMultPredictor
    attention: bool
    hidden_size: int
    out_size: int
    trainable_node_emb: bool
    node_emb: dict[str, mx.array] | None
    dropout: nn.Dropout | None
    gates_all: dict[str, list[nn.Sequential]] | None
    baselines_all: dict[str, list[_BaselineVector]] | None

    def __init__(
        self,
        G: HeteroGraphData,
        in_size: int,
        hidden_size: int,
        out_size: int,
        attention: bool = False,
        proto: bool = False,
        proto_num: int = 5,
        sim_measure: str = "all_nodes_profile",
        agg_measure: str = "learn",
        num_walks: int = 200,
        walk_mode: str = "bit",
        path_length: int = 2,
        exp_lambda: float = 0.7,
        trainable_node_emb: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        etypes = list(dict.fromkeys(et[1] for et in G.edge_types))
        if not etypes:
            raise ValueError("Graph G must contain at least one edge type")

        if attention:
            self.layer1 = AttentionHeteroRGCNLayer(in_size, hidden_size, etypes)
            self.layer2 = AttentionHeteroRGCNLayer(hidden_size, out_size, etypes)
        else:
            self.layer1 = HeteroRGCNLayer(in_size, hidden_size, etypes)
            self.layer2 = HeteroRGCNLayer(hidden_size, out_size, etypes)

        rel2idx: dict[EdgeType, int] = {et: i for i, et in enumerate(G.edge_types)}
        self.pred = DistMultPredictor(
            n_hid=out_size,
            num_rels=len(rel2idx),
            G=G,
            rel2idx=rel2idx,
            proto=proto,
            proto_num=proto_num,
            sim_measure=sim_measure,
            agg_measure=agg_measure,
            num_walks=num_walks,
            walk_mode=walk_mode,
            path_length=path_length,
            exp_lambda=exp_lambda,
        )
        self.attention = attention
        self.hidden_size = hidden_size
        self.out_size = out_size
        self.trainable_node_emb = trainable_node_emb
        if trainable_node_emb:
            scale = 1.0 / math.sqrt(in_size)
            self.node_emb = {
                nt: mx.random.normal((cnt, in_size), dtype=mx.float32) * scale
                for nt, cnt in sorted(G.num_nodes.items())
            }
        else:
            self.node_emb = None
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None
        self._etypes = etypes
        self.gates_all = None
        self.baselines_all = None

    @property
    def w_rels(self) -> mx.array:
        return self.pred.W

    @property
    def etypes(self) -> list[str]:
        return self._etypes

    def forward_minibatch(
        self,
        pos_G: HeteroGraphData,
        neg_G: HeteroGraphData,
        blocks: Sequence[HeteroGraphData],
        G: HeteroGraphData,
        mode: str = "train",
        pretrain_mode: bool = False,
    ) -> tuple[
        dict[EdgeType, mx.array],
        dict[EdgeType, mx.array],
        mx.array,
        mx.array,
    ]:
        if len(blocks) != 2:
            raise ValueError(f"Expected 2 blocks, got {len(blocks)}")
        input_dict = (
            blocks[0].node_features_dict
            if blocks[0].node_features_dict is not None
            else self.node_emb
        )
        if input_dict is None:
            raise ValueError("blocks[0].node_features_dict or node_emb must be set")

        if self.attention:
            h_dict, _ = self.layer1(blocks[0], input_dict)
            h_dict = {k: nn.leaky_relu(v) for k, v in h_dict.items()}
            if self.dropout is not None:
                h_dict = {k: self.dropout(v) for k, v in h_dict.items()}
            h, _ = self.layer2(blocks[1], h_dict)
        else:
            h_dict = self.layer1(blocks[0], input_dict)
            h_dict = {k: nn.leaky_relu(v) for k, v in h_dict.items()}
            if self.dropout is not None:
                h_dict = {k: self.dropout(v) for k, v in h_dict.items()}
            h = self.layer2(blocks[1], h_dict)

        scores_pos, out_pos = self.pred(
            pos_G,
            G,
            h,
            pretrain_mode=pretrain_mode,
            mode=f"{mode}_pos",
            block=blocks[1],
        )
        scores_neg, out_neg = self.pred(
            neg_G,
            G,
            h,
            pretrain_mode=pretrain_mode,
            mode=f"{mode}_neg",
            block=blocks[1],
        )
        return scores_pos, scores_neg, out_pos, out_neg

    def __call__(
        self,
        G: HeteroGraphData,
        neg_G: HeteroGraphData | None = None,
        eval_pos_G: HeteroGraphData | None = None,
        return_h: bool = False,
        return_att: bool = False,
        mode: str = "train",
        pretrain_mode: bool = False,
    ):
        input_dict = (
            self.node_emb if self.node_emb is not None else G.node_features_dict
        )
        if input_dict is None:
            raise ValueError("G.node_features_dict or node_emb must be set")

        if self.attention:
            assert isinstance(self.layer1, AttentionHeteroRGCNLayer)
            assert isinstance(self.layer2, AttentionHeteroRGCNLayer)
            h_dict, a_dict_l1 = self.layer1(G, input_dict, return_att=return_att)
            h_dict = {k: nn.leaky_relu(v) for k, v in h_dict.items()}
            if self.dropout is not None:
                h_dict = {k: self.dropout(v) for k, v in h_dict.items()}
            h, a_dict_l2 = self.layer2(G, h_dict, return_att=return_att)
        else:
            if return_att:
                raise ValueError("return_att=True requires attention=True")
            assert isinstance(self.layer1, HeteroRGCNLayer)
            assert isinstance(self.layer2, HeteroRGCNLayer)
            h_dict = self.layer1(G, input_dict)
            h_dict = {k: nn.leaky_relu(v) for k, v in h_dict.items()}
            if self.dropout is not None:
                h_dict = {k: self.dropout(v) for k, v in h_dict.items()}
            h = self.layer2(G, h_dict)

        if return_h:
            return h
        if return_att:
            return a_dict_l1, a_dict_l2

        if neg_G is None:
            raise ValueError(
                "neg_G is required when return_h=False and return_att=False"
            )

        pos_graph = eval_pos_G if eval_pos_G is not None else G
        scores_pos, out_pos = self.pred(
            pos_graph, G, h, pretrain_mode=pretrain_mode, mode=f"{mode}_pos"
        )
        scores_neg, out_neg = self.pred(
            neg_G, G, h, pretrain_mode=pretrain_mode, mode=f"{mode}_neg"
        )
        return scores_pos, scores_neg, out_pos, out_neg

    def graphmask_forward(
        self,
        G: HeteroGraphData,
        pos_graph: HeteroGraphData,
        neg_graph: HeteroGraphData,
        graphmask_mode: bool = False,
        return_gates: bool = False,
        only_relation: str | None = None,
        no_base: bool = False,
    ) -> tuple[
        dict[EdgeType, mx.array],
        dict[EdgeType, mx.array],
        mx.array,
        list[mx.array],
    ]:
        if self.attention:
            raise NotImplementedError(
                "graphmask_forward is only supported for non-attention HeteroRGCN"
            )
        input_dict = (
            self.node_emb if self.node_emb is not None else G.node_features_dict
        )
        if input_dict is None:
            raise ValueError("G.node_features_dict or node_emb must be set")

        assert isinstance(self.layer1, HeteroRGCNLayer)
        assert isinstance(self.layer2, HeteroRGCNLayer)

        h_dict_l1, penalty_l1, num_masked_l1 = self.layer1.graphmask_forward(
            G, input_dict, graphmask_mode, return_gates, no_base
        )
        h_dict = {k: nn.leaky_relu(v) for k, v in h_dict_l1.items()}
        h, penalty_l2, num_masked_l2 = self.layer2.graphmask_forward(
            G, h_dict, graphmask_mode, return_gates, no_base
        )

        scores_pos, _ = self.pred(
            pos_graph,
            G,
            h,
            pretrain_mode=False,
            mode="train_pos",
            only_relation=only_relation,
        )
        scores_neg, _ = self.pred(
            neg_graph,
            G,
            h,
            pretrain_mode=False,
            mode="train_neg",
            only_relation=only_relation,
        )
        return (
            scores_pos,
            scores_neg,
            penalty_l1 + penalty_l2,
            [num_masked_l1, num_masked_l2],
        )

    def add_graphmask_parameters(
        self,
        G: HeteroGraphData,
        threshold: float = 0.5,
        remove_key_parts: bool = False,
        use_top_k: bool = False,
        top_k: float = 0.05,
        gate_hidden_size: int = 32,
    ) -> None:
        if self.attention:
            raise NotImplementedError(
                "GraphMask parameters are only supported for non-attention HeteroRGCN"
            )
        assert isinstance(self.layer1, HeteroRGCNLayer)
        assert isinstance(self.layer2, HeteroRGCNLayer)

        gates_all: dict[str, list[nn.Sequential]] = {}
        baselines_all: dict[str, list[_BaselineVector]] = {}
        message_dims = (self.hidden_size, self.out_size)
        etypes = list(dict.fromkeys(et[1] for et in G.edge_types))
        print("gate_hidden_size: ", gate_hidden_size)

        for name in etypes:
            gates: list[nn.Sequential] = []
            baselines: list[_BaselineVector] = []
            for m_dim in message_dims:
                gate = nn.Sequential(
                    MultipleInputLayerNorm([m_dim, m_dim], gate_hidden_size),
                    nn.ReLU(),
                    nn.Linear(gate_hidden_size, 1),
                    Squeezer(),
                    SigmoidPenalty(threshold, remove_key_parts, use_top_k, top_k),
                )
                gates.append(gate)
                baselines.append(_BaselineVector(m_dim))
            gates_all[name] = gates
            baselines_all[name] = baselines

        self.gates_all = gates_all
        self.baselines_all = baselines_all

        self.freeze(recurse=True)
        self.layer1.add_graphmask_parameter(self.gates_all, self.baselines_all, 0)
        self.layer2.add_graphmask_parameter(self.gates_all, self.baselines_all, 1)

    def enable_layer(self, layer: int, graphmask: bool = True) -> None:
        if layer not in (0, 1):
            raise ValueError(f"layer must be 0 or 1, got {layer}")
        if self.gates_all is None or self.baselines_all is None:
            raise RuntimeError("Call add_graphmask_parameters() before enable_layer().")

        print(f"Enabling layer {layer}")
        for name in self.gates_all:
            if graphmask:
                self.gates_all[name][layer].unfreeze(recurse=True)
                self.baselines_all[name][layer].unfreeze(recurse=True)
            else:
                for gate in self.gates_all[name]:
                    gate.unfreeze(recurse=True)

    def count_layers(self) -> int:
        return 2

    def get_gates(self) -> list[dict[EdgeType, mx.array]]:
        assert isinstance(self.layer1, HeteroRGCNLayer)
        assert isinstance(self.layer2, HeteroRGCNLayer)
        return [self.layer1.gate_storage, self.layer2.gate_storage]

    def get_gates_scores(self) -> list[dict[EdgeType, mx.array]]:
        assert isinstance(self.layer1, HeteroRGCNLayer)
        assert isinstance(self.layer2, HeteroRGCNLayer)
        return [self.layer1.gate_score_storage, self.layer2.gate_score_storage]

    def get_gates_penalties(self) -> list[dict[EdgeType, mx.array]]:
        assert isinstance(self.layer1, HeteroRGCNLayer)
        assert isinstance(self.layer2, HeteroRGCNLayer)
        return [self.layer1.gate_penalty_storage, self.layer2.gate_penalty_storage]
