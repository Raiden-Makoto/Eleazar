import math
from collections import Counter
from collections.abc import Sequence

import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore
import numpy as np  # type: ignore
from mlx_graphs.data import HeteroGraphData  # type: ignore
from utilities.similarity_matrix import cosine_similarity

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/model.py

EdgeType = tuple[str, str, str]

_DEFAULT_DD_ETYPES: tuple[EdgeType, ...] = (
    ("drug", "contraindication", "disease"),
    ("drug", "indication", "disease"),
    ("drug", "off-label use", "disease"),
    ("disease", "rev_contraindication", "drug"),
    ("disease", "rev_indication", "drug"),
    ("disease", "rev_off-label use", "drug"),
)

_SIM_MEASURES = frozenset(
    {
        "all_nodes_profile",
        "all_nodes_profile_more",
        "protein_profile",
        "protein_random_walk",
        "embedding",
    }
)
_AGG_MEASURES = frozenset(
    {
        "learn",
        "heuristics-0.8",
        "avg",
        "rarity",
        "100proto",
    }
)
_PROFILE_MEASURES = frozenset(
    {
        "all_nodes_profile",
        "all_nodes_profile_more",
        "protein_profile",
        "protein_random_walk",
    }
)


def exponential(x: mx.array, lamb: float) -> mx.array:
    return lamb * mx.exp(-lamb * x) + 0.2


def _build_disease_neighbors(
    G: HeteroGraphData,
    target_node_types: Sequence[str],
) -> dict[str, dict[int, set[int]]]:
    targets = set(target_node_types)
    adj: dict[str, dict[int, set[int]]] = {nt: {} for nt in target_node_types}
    for (src_t, _, dst_t), edge_index in G.edge_index_dict.items():
        if int(edge_index.shape[1]) == 0:
            continue
        if src_t == "disease" and dst_t in targets:
            src_np = np.asarray(edge_index[0], dtype=np.int64)
            dst_np = np.asarray(edge_index[1], dtype=np.int64)
            bucket = adj[dst_t]
            for d_id, n_id in zip(src_np.tolist(), dst_np.tolist()):
                bucket.setdefault(d_id, set()).add(n_id)
        elif dst_t == "disease" and src_t in targets:
            src_np = np.asarray(edge_index[0], dtype=np.int64)
            dst_np = np.asarray(edge_index[1], dtype=np.int64)
            bucket = adj[src_t]
            for n_id, d_id in zip(src_np.tolist(), dst_np.tolist()):
                bucket.setdefault(d_id, set()).add(n_id)
    return adj


def _build_protein_adj(G: HeteroGraphData) -> dict[int, list[int]]:
    adj: dict[int, set[int]] = {}
    for (src_t, rel, dst_t), edge_index in G.edge_index_dict.items():
        if src_t == "gene/protein" and dst_t == "gene/protein" and "protein" in rel:
            if int(edge_index.shape[1]) == 0:
                continue
            src_np = np.asarray(edge_index[0], dtype=np.int64)
            dst_np = np.asarray(edge_index[1], dtype=np.int64)
            for u, v in zip(src_np.tolist(), dst_np.tolist()):
                adj.setdefault(u, set()).add(v)
                adj.setdefault(v, set()).add(u)
    return {k: list(v) for k, v in adj.items()}


def _disease_profile_sparse(
    disease_id: int,
    adj_by_type: dict[str, dict[int, set[int]]],
    target_node_types: Sequence[str],
) -> dict[tuple[str, int], float]:
    prof: dict[tuple[str, int], float] = {}
    for nt in target_node_types:
        for nbr in adj_by_type[nt].get(disease_id, ()):
            prof[(nt, nbr)] = 1.0
    return prof


def _protein_random_walk_profile(
    disease_id: int,
    num_walks: int,
    path_len: int,
    disease_to_protein: dict[int, set[int]],
    protein_adj: dict[int, list[int]],
    walk_mode: str,
    rng: np.random.Generator,
) -> dict[tuple[str, int], float]:
    seeds = list(disease_to_protein.get(disease_id, ()))
    if not seeds:
        return {}

    visited: list[int] = []
    for _ in range(num_walks):
        current = seeds[int(rng.integers(0, len(seeds)))]
        visited.append(current)
        for _ in range(path_len):
            nbrs = protein_adj.get(current)
            if not nbrs:
                break
            current = nbrs[int(rng.integers(0, len(nbrs)))]
            visited.append(current)

    if walk_mode == "bit":
        return {("gene/protein", nid): 1.0 for nid in set(visited)}
    counts = Counter(visited)
    total = float(len(visited))
    return {("gene/protein", nid): cnt / total for nid, cnt in counts.items()}


def _sparse_cosine_similarity(
    query_ids: Sequence[int],
    key_ids: Sequence[int],
    profiles_by_id: dict[int, dict[tuple[str, int], float]],
    eps: float = 1e-8,
) -> mx.array:
    nq = len(query_ids)
    nk = len(key_ids)
    sim = np.zeros((nq, nk), dtype=np.float32)
    if nq == 0 or nk == 0:
        return mx.array(sim, dtype=mx.float32)

    key_norms = np.zeros(nk, dtype=np.float32)
    inverted: dict[tuple[str, int], list[tuple[int, float]]] = {}
    for j, kid in enumerate(key_ids):
        prof = profiles_by_id.get(kid)
        if not prof:
            continue
        sq = 0.0
        for feat, val in prof.items():
            sq += val * val
            inverted.setdefault(feat, []).append((j, val))
        key_norms[j] = math.sqrt(sq)

    key_norms = np.maximum(key_norms, eps)
    for i, qid in enumerate(query_ids):
        prof = profiles_by_id.get(qid)
        if not prof:
            continue
        sq = 0.0
        dots = np.zeros(nk, dtype=np.float32)
        for feat, qval in prof.items():
            sq += qval * qval
            postings = inverted.get(feat)
            if postings:
                for j, kval in postings:
                    dots[j] += qval * kval
        qnorm = max(math.sqrt(sq), eps)
        sim[i] = dots / (qnorm * key_norms)

    return mx.array(sim, dtype=mx.float32)


def _aggregate_proto(
    sim: mx.array,
    key_h: mx.array,
    k: int,
    exclude_self: bool,
) -> mx.array:
    num_keys = int(key_h.shape[0])
    if num_keys == 0:
        return mx.zeros((int(sim.shape[0]), int(key_h.shape[1])), dtype=key_h.dtype)

    if exclude_self and num_keys > 1:
        k_eff = min(k, num_keys - 1)
        order = mx.argsort(-sim, axis=1)[:, 1 : k_eff + 1]
    else:
        k_eff = min(k, num_keys)
        order = mx.argsort(-sim, axis=1)[:, :k_eff]

    order = mx.stop_gradient(order)
    coef = mx.take_along_axis(sim, order, axis=1)
    coef_norm = mx.maximum(mx.sum(mx.abs(coef), axis=1, keepdims=True), 1e-12)
    coef = coef / coef_norm
    embed = key_h[order]
    return mx.sum(embed * mx.expand_dims(coef, axis=-1), axis=1)


def _active_nodes_from_edges(edge_index: mx.array, side: int) -> np.ndarray:
    if int(edge_index.shape[1]) == 0:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.asarray(edge_index[side], dtype=np.int64))


def _node_degrees(edge_index: mx.array, side: int, num_nodes: int) -> np.ndarray:
    if int(edge_index.shape[1]) == 0:
        return np.zeros(num_nodes, dtype=np.float32)
    idx = np.asarray(edge_index[side], dtype=np.int64)
    return np.bincount(idx, minlength=num_nodes).astype(np.float32)


def _replace_rows(base: mx.array, indices: mx.array, values: mx.array) -> mx.array:
    return base.at[indices].add(values - base[indices])


class DistMultPredictor(nn.Module):
    W: mx.array
    W_gate: dict[str, nn.Linear]
    proto: bool
    sim_measure: str
    agg_measure: str
    num_walks: int
    walk_mode: str
    path_length: int
    exp_lambda: float
    k: int

    def __init__(
        self,
        n_hid: int,
        num_rels: int,
        G: HeteroGraphData,
        rel2idx: dict[EdgeType, int],
        proto: bool = False,
        proto_num: int = 5,
        sim_measure: str = "all_nodes_profile",
        agg_measure: str = "learn",
        num_walks: int = 200,
        walk_mode: str = "bit",
        path_length: int = 2,
        exp_lambda: float = 0.7,
        w_rels: mx.array | None = None,
    ) -> None:
        super().__init__()
        if isinstance(n_hid, bool) or n_hid <= 0:
            raise ValueError(f"n_hid must be a positive int, got {n_hid}")
        if isinstance(num_rels, bool) or num_rels <= 0:
            raise ValueError(f"num_rels must be a positive int, got {num_rels}")
        if sim_measure not in _SIM_MEASURES:
            raise ValueError(
                f"Unsupported sim_measure '{sim_measure}'. Expected one of {sorted(_SIM_MEASURES)}"
            )
        if agg_measure not in _AGG_MEASURES:
            raise ValueError(
                f"Unsupported agg_measure '{agg_measure}'. Expected one of {sorted(_AGG_MEASURES)}"
            )
        if proto and (isinstance(proto_num, bool) or proto_num <= 0):
            raise ValueError(f"proto_num must be a positive int, got {proto_num}")
        if walk_mode not in ("bit", "prob"):
            raise ValueError(f"walk_mode must be 'bit' or 'prob', got {walk_mode}")

        self.proto = proto
        self.sim_measure = sim_measure
        self.agg_measure = agg_measure
        self.num_walks = num_walks
        self.walk_mode = walk_mode
        self.path_length = path_length
        self.exp_lambda = exp_lambda
        self.k = proto_num
        self._rel2idx = dict(rel2idx)
        self._etypes_dd = list(_DEFAULT_DD_ETYPES)
        self._node_types_dd = ("disease", "drug")

        if w_rels is not None:
            self.W = w_rels
        else:
            init_fn = nn.init.glorot_uniform(dtype=mx.float32)
            self.W = init_fn(
                mx.zeros((num_rels, n_hid), dtype=mx.float32), gain=math.sqrt(2.0)
            )

        self._sim_all_etypes: dict[EdgeType, mx.array] = {}
        self._diseaseid2id_etypes: dict[EdgeType, dict[int, int]] = {}
        self._key_ids_etypes: dict[EdgeType, list[int]] = {}
        self._profiles_cache: dict[int, dict[tuple[str, int], float]] = {}
        self._target_node_types: tuple[str, ...] = ()
        self._adj_by_type: dict[str, dict[int, set[int]]] = {}
        self._protein_adj: dict[int, list[int]] = {}
        self._deg_in_G: dict[EdgeType, tuple[np.ndarray, np.ndarray]] = {}

        if proto:
            gate_init = nn.init.glorot_uniform(dtype=mx.float32)
            self.W_gate = {}
            for nt in self._node_types_dd:
                lin = nn.Linear(n_hid * 2, 1)
                lin.weight = gate_init(lin.weight)
                lin.bias = mx.zeros_like(lin.bias)
                self.W_gate[nt] = lin

            num_nodes = G.num_nodes
            for etype in self._etypes_dd:
                if etype not in G.edge_index_dict:
                    continue
                src_t, _, dst_t = etype
                ei = G.edge_index_dict[etype]
                self._deg_in_G[etype] = (
                    _node_degrees(ei, 0, num_nodes[src_t]),
                    _node_degrees(ei, 1, num_nodes[dst_t]),
                )

            if sim_measure in _PROFILE_MEASURES:
                if sim_measure == "all_nodes_profile":
                    self._target_node_types = ("disease", "gene/protein")
                elif sim_measure == "all_nodes_profile_more":
                    self._target_node_types = (
                        "disease",
                        "gene/protein",
                        "effect/phenotype",
                        "exposure",
                    )
                else:
                    self._target_node_types = ("gene/protein",)

                self._adj_by_type = _build_disease_neighbors(G, self._target_node_types)
                if sim_measure == "protein_random_walk":
                    self._protein_adj = _build_protein_adj(G)

                rng = np.random.default_rng(0)
                for etype in self._etypes_dd:
                    if etype not in G.edge_index_dict:
                        continue
                    src_t, _, dst_t = etype
                    ei = G.edge_index_dict[etype]
                    side = 0 if src_t == "disease" else 1
                    key_ids = _active_nodes_from_edges(ei, side).tolist()
                    if not key_ids:
                        continue

                    for d_id in key_ids:
                        self._ensure_profile(d_id, rng)

                    self._key_ids_etypes[etype] = key_ids
                    self._diseaseid2id_etypes[etype] = {
                        d_id: i for i, d_id in enumerate(key_ids)
                    }
                    self._sim_all_etypes[etype] = _sparse_cosine_similarity(
                        key_ids, key_ids, self._profiles_cache
                    )
        else:
            self.W_gate = {}

    def _ensure_profile(
        self,
        disease_id: int,
        rng: np.random.Generator | None = None,
    ) -> dict[tuple[str, int], float]:
        if disease_id in self._profiles_cache:
            return self._profiles_cache[disease_id]
        if self.sim_measure == "protein_random_walk":
            local_rng = rng if rng is not None else np.random.default_rng(disease_id)
            prof = _protein_random_walk_profile(
                disease_id,
                self.num_walks,
                self.path_length,
                self._adj_by_type["gene/protein"],
                self._protein_adj,
                self.walk_mode,
                local_rng,
            )
        else:
            prof = _disease_profile_sparse(
                disease_id, self._adj_by_type, self._target_node_types
            )
        self._profiles_cache[disease_id] = prof
        return prof

    def _apply_agg(
        self,
        query_h: mx.array,
        proto_h: mx.array,
        ntype: str,
        deg_arr: np.ndarray | None = None,
        node_ids: np.ndarray | None = None,
    ) -> mx.array:
        if self.agg_measure == "learn":
            coef = mx.sigmoid(
                self.W_gate[ntype](mx.concatenate([query_h, proto_h], axis=1))
            )
            return (1.0 - coef) * query_h + coef * proto_h
        if self.agg_measure == "heuristics-0.8":
            return 0.8 * query_h + 0.2 * proto_h
        if self.agg_measure == "avg":
            return 0.5 * query_h + 0.5 * proto_h
        if self.agg_measure == "100proto":
            return proto_h
        if self.agg_measure == "rarity":
            if deg_arr is None or node_ids is None:
                return 0.5 * query_h + 0.5 * proto_h
            degs = mx.array(deg_arr[node_ids], dtype=query_h.dtype)
            coef = exponential(degs, self.exp_lambda).reshape(-1, 1)
            return (1.0 - coef) * query_h + coef * proto_h
        raise ValueError(f"Unsupported agg_measure '{self.agg_measure}'")

    def _score_edges(
        self,
        edge_index: mx.array,
        h_src: mx.array,
        h_dst: mx.array,
        etype: EdgeType,
    ) -> mx.array:
        src = edge_index[0]
        dst = edge_index[1]
        h_r = self.W[self._rel2idx[etype]]
        return mx.sum(h_src[src] * h_r * h_dst[dst], axis=1)

    def __call__(
        self,
        graph: HeteroGraphData,
        G: HeteroGraphData,
        h: dict[str, mx.array],
        pretrain_mode: bool = False,
        mode: str = "train",
        block: HeteroGraphData | None = None,
        only_relation: str | None = None,
    ) -> tuple[dict[EdgeType, mx.array], mx.array]:
        scores: dict[EdgeType, mx.array] = {}
        s_l: list[mx.array] = []

        if len(graph.edge_types) == 1:
            etypes_train: list[EdgeType] = list(graph.edge_types)
        else:
            etypes_train = list(self._etypes_dd)

        if only_relation is not None:
            if only_relation == "indication":
                etypes_train = [
                    ("drug", "indication", "disease"),
                    ("disease", "rev_indication", "drug"),
                ]
            elif only_relation == "contraindication":
                etypes_train = [
                    ("drug", "contraindication", "disease"),
                    ("disease", "rev_contraindication", "drug"),
                ]
            elif only_relation == "off-label":
                etypes_train = [
                    ("drug", "off-label use", "disease"),
                    ("disease", "rev_off-label use", "drug"),
                ]
            else:
                raise ValueError(
                    f"Unsupported only_relation '{only_relation}'. "
                    "Expected 'indication', 'contraindication', or 'off-label'."
                )

        if pretrain_mode:
            for etype in graph.edge_types:
                ei = graph.edge_index_dict[etype]
                if int(ei.shape[1]) == 0:
                    continue
                src_t, _, dst_t = etype
                out = mx.sigmoid(self._score_edges(ei, h[src_t], h[dst_t], etype))
                scores[etype] = out
                s_l.append(out)
        else:
            for etype in etypes_train:
                if etype not in graph.edge_index_dict:
                    continue
                ei = graph.edge_index_dict[etype]
                if int(ei.shape[1]) == 0:
                    continue
                src_t, _, dst_t = etype
                h_src = h[src_t]
                h_dst = h[dst_t]

                if self.proto:
                    src_q_ids = _active_nodes_from_edges(ei, 0)
                    dst_q_ids = _active_nodes_from_edges(ei, 1)
                    if etype in G.edge_index_dict:
                        g_ei = G.edge_index_dict[etype]
                        src_k_ids = _active_nodes_from_edges(g_ei, 0)
                        dst_k_ids = _active_nodes_from_edges(g_ei, 1)
                    else:
                        src_k_ids = np.empty(0, dtype=np.int64)
                        dst_k_ids = np.empty(0, dtype=np.int64)

                    if self.sim_measure in _PROFILE_MEASURES:
                        d_side = 0 if src_t == "disease" else 1
                        q_ids = src_q_ids if d_side == 0 else dst_q_ids
                        k_ids = src_k_ids if d_side == 0 else dst_k_ids
                        if len(q_ids) > 0 and len(k_ids) > 0:
                            q_idx_mx = mx.array(q_ids, dtype=mx.int32)
                            k_idx_mx = mx.array(k_ids, dtype=mx.int32)
                            h_d = h["disease"]
                            d_query = h_d[q_idx_mx]
                            d_keys = h_d[k_idx_mx]

                            cached_map = self._diseaseid2id_etypes.get(etype)
                            cached_keys = self._key_ids_etypes.get(etype)
                            if (
                                cached_map is not None
                                and cached_keys is not None
                                and len(k_ids) == len(cached_keys)
                                and all(int(qid) in cached_map for qid in q_ids)
                            ):
                                row_idx = mx.array(
                                    [cached_map[int(qid)] for qid in q_ids],
                                    dtype=mx.int32,
                                )
                                sim = self._sim_all_etypes[etype][row_idx]
                            else:
                                for qid in q_ids:
                                    self._ensure_profile(int(qid))
                                for kid in k_ids:
                                    self._ensure_profile(int(kid))
                                sim = _sparse_cosine_similarity(
                                    q_ids.tolist(),
                                    k_ids.tolist(),
                                    self._profiles_cache,
                                )

                            exclude_self = len(q_ids) == len(k_ids) and bool(
                                np.array_equal(q_ids, k_ids)
                            )
                            proto_out = _aggregate_proto(
                                sim, d_keys, self.k, exclude_self=exclude_self
                            )
                            deg_pair = self._deg_in_G.get(etype)
                            deg_arr = deg_pair[d_side] if deg_pair is not None else None
                            proto_emb = self._apply_agg(
                                d_query, proto_out, "disease", deg_arr, q_ids
                            )
                            updated_d = _replace_rows(h_d, q_idx_mx, proto_emb)
                            if d_side == 0:
                                h_src = updated_d
                            else:
                                h_dst = updated_d
                    else:
                        # sim_measure == "embedding"
                        deg_pair = self._deg_in_G.get(etype)
                        if len(src_q_ids) > 0 and len(src_k_ids) > 0:
                            sq_mx = mx.array(src_q_ids, dtype=mx.int32)
                            sk_mx = mx.array(src_k_ids, dtype=mx.int32)
                            src_q_h = h_src[sq_mx]
                            src_k_h = h_src[sk_mx]
                            sim_s = cosine_similarity(src_q_h, src_k_h)
                            ex_s = len(src_q_ids) == len(src_k_ids) and bool(
                                np.array_equal(src_q_ids, src_k_ids)
                            )
                            proto_s = _aggregate_proto(
                                sim_s, src_k_h, self.k, exclude_self=ex_s
                            )
                            deg_s = deg_pair[0] if deg_pair is not None else None
                            new_src_q = self._apply_agg(
                                src_q_h, proto_s, src_t, deg_s, src_q_ids
                            )
                            h_src = _replace_rows(h_src, sq_mx, new_src_q)

                        if len(dst_q_ids) > 0 and len(dst_k_ids) > 0:
                            dq_mx = mx.array(dst_q_ids, dtype=mx.int32)
                            dk_mx = mx.array(dst_k_ids, dtype=mx.int32)
                            dst_q_h = h_dst[dq_mx]
                            dst_k_h = h_dst[dk_mx]
                            sim_d = cosine_similarity(dst_q_h, dst_k_h)
                            ex_d = len(dst_q_ids) == len(dst_k_ids) and bool(
                                np.array_equal(dst_q_ids, dst_k_ids)
                            )
                            proto_d = _aggregate_proto(
                                sim_d, dst_k_h, self.k, exclude_self=ex_d
                            )
                            deg_d = deg_pair[1] if deg_pair is not None else None
                            new_dst_q = self._apply_agg(
                                dst_q_h, proto_d, dst_t, deg_d, dst_q_ids
                            )
                            h_dst = _replace_rows(h_dst, dq_mx, new_dst_q)

                out = self._score_edges(ei, h_src, h_dst, etype)
                scores[etype] = out
                s_l.append(out)

        cat = mx.concatenate(s_l, axis=0) if s_l else mx.zeros((0,), dtype=mx.float32)
        return scores, cat

    def get_similar_diseases(
        self,
        etype: EdgeType,
        query_ids: Sequence[int] | None = None,
        k: int = 5,
        h_disease: mx.array | None = None,
    ) -> dict[int, list[tuple[int, float]]]:
        if not self.proto:
            raise RuntimeError("get_similar_diseases() requires proto=True.")
        if isinstance(k, bool) or k < 1:
            raise ValueError(f"k must be an integer >= 1, got {k}")

        src_t, _, dst_t = etype
        if src_t != "disease" and dst_t != "disease":
            raise ValueError(f"etype {etype} does not involve 'disease' nodes.")

        if self.sim_measure in _PROFILE_MEASURES:
            key_ids = self._key_ids_etypes.get(etype, [])
            if not key_ids:
                raise ValueError(f"No disease keys found for edge type {etype}.")
            q_ids = list(key_ids) if query_ids is None else [int(q) for q in query_ids]
            if not q_ids:
                return {}

            cached_map = self._diseaseid2id_etypes.get(etype)
            if (
                cached_map is not None
                and etype in self._sim_all_etypes
                and all(qid in cached_map for qid in q_ids)
            ):
                row_idx = mx.array([cached_map[qid] for qid in q_ids], dtype=mx.int32)
                sim = self._sim_all_etypes[etype][row_idx]
            else:
                for qid in q_ids:
                    self._ensure_profile(qid)
                sim = _sparse_cosine_similarity(q_ids, key_ids, self._profiles_cache)
        else:
            if h_disease is None:
                raise ValueError(
                    "h_disease embeddings are required when sim_measure='embedding'."
                )
            deg_pair = self._deg_in_G.get(etype)
            if deg_pair is None:
                raise ValueError(f"No degree information found for edge type {etype}.")
            d_side = 0 if src_t == "disease" else 1
            key_ids = np.flatnonzero(deg_pair[d_side] > 0).tolist()
            if not key_ids:
                raise ValueError(f"No disease keys found for edge type {etype}.")
            q_ids = list(key_ids) if query_ids is None else [int(q) for q in query_ids]
            if not q_ids:
                return {}
            q_idx = mx.array(q_ids, dtype=mx.int32)
            k_idx = mx.array(key_ids, dtype=mx.int32)
            sim = cosine_similarity(h_disease[q_idx], h_disease[k_idx])

        mx.eval(sim)
        sim_np = np.asarray(sim, dtype=np.float32)

        results: dict[int, list[tuple[int, float]]] = {}
        for row_i, qid in enumerate(q_ids):
            scores_row = sim_np[row_i]
            order = np.argsort(-scores_row, kind="mergesort")
            neighbors: list[tuple[int, float]] = []
            for col_j in order.tolist():
                kid = key_ids[col_j]
                if kid == qid:
                    continue
                neighbors.append((kid, float(scores_row[col_j])))
                if len(neighbors) >= k:
                    break
            results[qid] = neighbors
        return results
