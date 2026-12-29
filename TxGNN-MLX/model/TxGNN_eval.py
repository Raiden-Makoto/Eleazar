import csv
import json
import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx  # type: ignore
import numpy as np  # type: ignore
from layers.HeteroRGCN import HeteroRGCN
from mlx_graphs.data import HeteroGraphData  # type: ignore
from mlx_graphs.metrics import average_precision_score, roc_auc_score  # type: ignore
from tqdm.auto import tqdm  # type: ignore
from utilities.convert2str import convert2str

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/TxEval.py

EdgeType = tuple[str, str, str]
KGTable = dict[str, np.ndarray]

DD_RELATIONS: tuple[str, ...] = ("contraindication", "indication", "off-label use")
DISEASE_REL_TYPES: tuple[str, ...] = (
    "rev_contraindication",
    "rev_indication",
    "rev_off-label use",
)


def _safe_div(num: float, den: float) -> float:
    return num / den if den != 0.0 else 0.0


def _mean_reciprocal_rank(binary_rel: np.ndarray) -> float:
    hits = np.flatnonzero(binary_rel)
    return float(1.0 / (hits[0] + 1)) if hits.size > 0 else 0.0


def _average_precision(binary_rel: np.ndarray) -> float:
    rel = binary_rel != 0
    hits = np.flatnonzero(rel)
    if hits.size == 0:
        return 0.0
    cum_hits = np.cumsum(rel)[hits]
    precisions = cum_hits / (hits + 1)
    return float(np.mean(precisions))


def _binary_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    yt = y_true == 1
    yp = y_pred == 1
    tp = float(np.sum(yt & yp))
    tn = float(np.sum(~yt & ~yp))
    fp = float(np.sum(~yt & yp))
    fn = float(np.sum(yt & ~yp))
    total = tp + tn + fp + fn

    ppv = _safe_div(tp, tp + fp)
    sens = _safe_div(tp, tp + fn)
    return {
        "Accuracy": _safe_div(tp + tn, total),
        "Sensitivity": sens,
        "Specificity": _safe_div(tn, tn + fp),
        "F1": _safe_div(2.0 * tp, 2.0 * tp + fp + fn),
        "PPV": ppv,
        "NPV": _safe_div(tn, tn + fn),
        "FPR": _safe_div(fp, fp + tn),
        "FNR": _safe_div(fn, tp + fn),
        "FDR": _safe_div(fp, tp + fp),
    }


def _extract_rel_edges(
    source: KGTable | dict[EdgeType, mx.array] | None,
    rev_rel: str,
) -> dict[int, set[int]]:
    mapping: dict[int, set[int]] = {}
    if source is None:
        return mapping

    fwd_rel = rev_rel[4:] if rev_rel.startswith("rev_") else rev_rel
    if "relation" in source and "x_idx" in source and "y_idx" in source:
        rels = source["relation"]
        x_idx = np.asarray(source["x_idx"], dtype=np.int64)
        y_idx = np.asarray(source["y_idx"], dtype=np.int64)
        mask_rev = rels == rev_rel
        for d_i, dr_i in zip(x_idx[mask_rev].tolist(), y_idx[mask_rev].tolist()):
            mapping.setdefault(d_i, set()).add(dr_i)
        if not mapping:
            mask_fwd = rels == fwd_rel
            for dr_i, d_i in zip(x_idx[mask_fwd].tolist(), y_idx[mask_fwd].tolist()):
                mapping.setdefault(d_i, set()).add(dr_i)
        return mapping

    rev_et: EdgeType = ("disease", rev_rel, "drug")
    fwd_et: EdgeType = ("drug", fwd_rel, "disease")
    if rev_et in source:
        ei = source[rev_et]
        if int(ei.shape[1]) > 0:
            src_np = np.asarray(ei[0], dtype=np.int64)
            dst_np = np.asarray(ei[1], dtype=np.int64)
            for d_i, dr_i in zip(src_np.tolist(), dst_np.tolist()):
                mapping.setdefault(d_i, set()).add(dr_i)
    elif fwd_et in source:
        ei = source[fwd_et]
        if int(ei.shape[1]) > 0:
            src_np = np.asarray(ei[0], dtype=np.int64)
            dst_np = np.asarray(ei[1], dtype=np.int64)
            for dr_i, d_i in zip(src_np.tolist(), dst_np.tolist()):
                mapping.setdefault(d_i, set()).add(dr_i)
    return mapping


def _resolve_entity_maps(
    G: HeteroGraphData,
    mappings: dict[str, Any] | None,
    df: KGTable | None,
    data_dir: Path | None,
) -> tuple[dict[int, str], dict[int, str], dict[str, str], dict[str, str]]:
    num_drugs = G.num_nodes["drug"]
    num_diseases = G.num_nodes["disease"]

    idx2id_drug: dict[int, str] = {}
    idx2id_disease: dict[int, str] = {}
    id2name_drug: dict[str, str] = {}
    id2name_disease: dict[str, str] = {}

    if mappings is not None:
        raw_idx2id = mappings.get("idx2id", {})
        for i, nid in enumerate(raw_idx2id.get("drug", [])):
            idx2id_drug[i] = str(nid)
        for i, nid in enumerate(raw_idx2id.get("disease", [])):
            idx2id_disease[i] = str(nid)

        raw_id2name = mappings.get("id2name", {})
        id2name_drug = {str(k): str(v) for k, v in raw_id2name.get("drug", {}).items()}
        id2name_disease = {
            str(k): str(v) for k, v in raw_id2name.get("disease", {}).items()
        }
    elif df is not None:
        for type_col, id_col, idx_col in (
            ("x_type", "x_id", "x_idx"),
            ("y_type", "y_id", "y_idx"),
        ):
            for ntype, raw_id, idx in zip(
                df[type_col].tolist(),
                df[id_col].tolist(),
                df[idx_col].tolist(),
            ):
                norm_id = convert2str(raw_id)
                idx_int = int(idx)
                if ntype == "drug":
                    idx2id_drug[idx_int] = norm_id
                elif ntype == "disease":
                    idx2id_disease[idx_int] = norm_id

        if data_dir is not None and (data_dir / "kg.csv").exists():
            with open(data_dir / "kg.csv", "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    for type_col, id_col, name_col in (
                        ("x_type", "x_id", "x_name"),
                        ("y_type", "y_id", "y_name"),
                    ):
                        ntype = row[type_col]
                        if ntype == "drug":
                            id2name_drug[convert2str(row[id_col])] = row[name_col]
                        elif ntype == "disease":
                            id2name_disease[convert2str(row[id_col])] = row[name_col]

    for i in range(num_drugs):
        nid = idx2id_drug.setdefault(i, str(i))
        id2name_drug.setdefault(nid, nid)
    for i in range(num_diseases):
        nid = idx2id_disease.setdefault(i, str(i))
        id2name_disease.setdefault(nid, nid)

    return idx2id_drug, idx2id_disease, id2name_drug, id2name_disease


def _compute_k_map(num_candidates: int, subset_mode: bool) -> dict[str, int]:
    if num_candidates <= 0:
        return {"1%": 0, "5%": 0, "10%": 0, "10": 0, "50": 0, "100": 0}
    if subset_mode:
        return {
            "1%": max(int(num_candidates * 0.01), 1),
            "5%": max(int(num_candidates * 0.05), 1),
            "10%": max(int(num_candidates * 0.10), 1),
            "10": min(10, num_candidates),
            "50": min(50, num_candidates),
            "100": min(100, num_candidates),
        }
    return {
        "1%": max(int(num_candidates * 0.01), 1),
        "5%": max(int(num_candidates * 0.05), 1),
        "10%": max(int(num_candidates * 0.10), 1),
        "10": min(10, num_candidates),
        "50": min(50, num_candidates),
        "100": min(100, num_candidates),
    }


def _calculate_disease_metrics(
    preds_rel: dict[str, dict[str, float]],
    labels_rel: dict[str, dict[str, int]],
    candidate_drug_ids: Sequence[str],
    id2name_drug: dict[str, str],
    id2name_disease: dict[str, str],
    *,
    simulate_random: bool = True,
    num_random_trials: int = 500,
    seed: int = 42,
    subset_mode: bool = True,
) -> dict[str, dict[str, Any]]:
    k_map = _compute_k_map(len(candidate_drug_ids), subset_mode)
    candidate_set = set(candidate_drug_ids)
    rng = np.random.default_rng(seed)

    out_dict: dict[str, dict[str, Any]] = {
        "ID": {},
        "Name": {},
        "Ranked List": {},
        "AUROC": {},
        "AUPRC": {},
        "Accuracy": {},
        "Sensitivity": {},
        "Specificity": {},
        "F1": {},
        "PPV": {},
        "NPV": {},
        "FPR": {},
        "FNR": {},
        "FDR": {},
        "# of Pos": {},
        "Prediction": preds_rel,
        "Labels": labels_rel,
    }
    for k_name in k_map:
        out_dict[f"Recall@{k_name}"] = {}
        out_dict[f"Recall_Random@{k_name}"] = {}
        out_dict[f"Enrichment@{k_name}"] = {}
        out_dict[f"MRR@{k_name}"] = {}
        out_dict[f"AP@{k_name}"] = {}
        out_dict[f"Hits@{k_name}"] = {}
        out_dict[f"Missed@{k_name}"] = {}

    for entity_id, pred_map in preds_rel.items():
        lab_map = labels_rel[entity_id]
        fixed_keys = [
            did
            for did in candidate_drug_ids
            if did in candidate_set and lab_map.get(did, -1) != -1
        ]
        n_fixed = len(fixed_keys)
        pred_array = np.asarray([pred_map[did] for did in fixed_keys], dtype=np.float64)
        lab_array = np.asarray([lab_map[did] for did in fixed_keys], dtype=np.int64)

        pos_idx = np.flatnonzero(lab_array == 1)
        pos_set = set(pos_idx.tolist())
        num_pos = int(pos_idx.size)
        has_both_classes = 0 < num_pos < n_fixed

        out_dict["ID"][entity_id] = entity_id
        out_dict["Name"][entity_id] = id2name_disease.get(entity_id, entity_id)
        out_dict["# of Pos"][entity_id] = num_pos

        if has_both_classes:
            out_dict["AUROC"][entity_id] = roc_auc_score(lab_array, pred_array)
            out_dict["AUPRC"][entity_id] = average_precision_score(
                lab_array, pred_array
            )
        else:
            out_dict["AUROC"][entity_id] = -1.0
            out_dict["AUPRC"][entity_id] = -1.0

        ranked_indices = np.argsort(-pred_array, kind="mergesort")
        out_dict["Ranked List"][entity_id] = [
            id2name_drug.get(fixed_keys[i], fixed_keys[i])
            for i in ranked_indices.tolist()
        ]

        rand_perms: list[np.ndarray] = []
        if simulate_random and num_pos > 0 and n_fixed > 0:
            rand_perms = [rng.permutation(n_fixed) for _ in range(num_random_trials)]

        for k_name, k_val in k_map.items():
            k_eff = min(k_val, n_fixed)
            top_k_idx = ranked_indices[:k_eff]
            recalled = [i for i in top_k_idx.tolist() if i in pos_set]
            recalled_set = set(recalled)

            out_dict[f"Hits@{k_name}"][entity_id] = [
                id2name_drug.get(fixed_keys[i], fixed_keys[i]) for i in recalled
            ]
            out_dict[f"Missed@{k_name}"][entity_id] = [
                id2name_drug.get(fixed_keys[i], fixed_keys[i])
                for i in pos_idx.tolist()
                if i not in recalled_set
            ]

            if num_pos == 0 or k_eff == 0:
                out_dict[f"Recall@{k_name}"][entity_id] = -1.0
                out_dict[f"Recall_Random@{k_name}"][entity_id] = -1.0
                out_dict[f"Enrichment@{k_name}"][entity_id] = -1.0
                out_dict[f"AP@{k_name}"][entity_id] = -1.0
                out_dict[f"MRR@{k_name}"][entity_id] = -1.0
            else:
                recall = len(recalled) / num_pos
                if simulate_random and rand_perms:
                    rand_recalls = [
                        sum(1 for idx in perm[:k_eff].tolist() if idx in pos_set)
                        / num_pos
                        for perm in rand_perms
                    ]
                    recall_rand = float(np.mean(rand_recalls))
                else:
                    recall_rand = k_eff / float(max(n_fixed, 1))

                enrichment = _safe_div(float(len(recalled)), recall_rand * num_pos)
                rs = np.asarray(
                    [1 if i in pos_set else 0 for i in top_k_idx.tolist()],
                    dtype=np.int64,
                )
                out_dict[f"Recall@{k_name}"][entity_id] = recall
                out_dict[f"Recall_Random@{k_name}"][entity_id] = recall_rand
                out_dict[f"Enrichment@{k_name}"][entity_id] = enrichment
                out_dict[f"AP@{k_name}"][entity_id] = _average_precision(rs)
                out_dict[f"MRR@{k_name}"][entity_id] = _mean_reciprocal_rank(rs)

        y_pred = (pred_array >= 0.5).astype(np.int64)
        cls_metrics = _binary_classification_metrics(lab_array, y_pred)
        for metric_name, val in cls_metrics.items():
            out_dict[metric_name][entity_id] = val

    return out_dict


def _summarize_metrics(
    results: dict[str, dict[str, Any]],
    verbose: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for metric_name, values_dict in results.items():
        if not values_dict:
            continue
        vals = [
            float(v)
            for v in values_dict.values()
            if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
        ]
        if not vals:
            continue
        valid_vals = (
            [v for v in vals if v != -1.0] if metric_name != "# of Pos" else vals
        )
        target = valid_vals if valid_vals else vals
        mean_val = float(np.mean(target))
        std_val = float(np.std(target))
        means[metric_name] = mean_val
        stds[metric_name] = std_val
        if verbose:
            print("---------")
            print(f"{metric_name} mean: {mean_val:.4f}")
            print(f"{metric_name} std:  {std_val:.4f}")
            print("---------")
    return means, stds


class TxGNN_Eval:
    best_model: HeteroRGCN
    G: HeteroGraphData
    split: str
    data_dir: Path | None
    mappings: dict[str, Any] | None
    df: KGTable | None
    df_train: KGTable | None
    df_valid: KGTable | None
    df_test: KGTable | None
    val_edges: dict[EdgeType, mx.array] | None
    disease_rel_types: tuple[str, ...]
    out: dict[str, Any] | None

    def __init__(
        self,
        model: HeteroRGCN,
        G: HeteroGraphData,
        *,
        split: str = "full_graph",
        data_dir: str | Path | None = None,
        mappings: dict[str, Any] | None = None,
        df: KGTable | None = None,
        df_train: KGTable | None = None,
        df_valid: KGTable | None = None,
        df_test: KGTable | None = None,
        val_edges: dict[EdgeType, mx.array] | None = None,
    ) -> None:
        self.best_model = model
        self.G = G
        self.split = split
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self.mappings = mappings
        self.df = df
        self.df_train = df_train
        self.df_valid = df_valid
        self.df_test = df_test
        self.val_edges = val_edges
        self.disease_rel_types = DISEASE_REL_TYPES
        self.out = None

    @classmethod
    def from_runner(cls, runner: Any) -> "TxGNN_Eval":
        data_dir = getattr(runner, "data_dir", None) or getattr(
            runner, "data_folder", None
        )
        return cls(
            model=runner.best_model,
            G=runner.G,
            split=getattr(runner, "split", "full_graph"),
            data_dir=data_dir,
            mappings=getattr(runner, "mappings", None),
            df=getattr(runner, "df", None),
            df_train=getattr(runner, "df_train", None),
            df_valid=getattr(runner, "df_valid", None),
            df_test=getattr(runner, "df_test", None),
            val_edges=getattr(runner, "val_edges", None),
        )

    def _compute_embeddings(self) -> dict[str, mx.array]:
        self.best_model.eval()
        h = self.best_model(self.G, return_h=True)
        mx.eval(*h.values())
        return h

    def _score_single_disease(
        self,
        h: dict[str, mx.array],
        disease_idx: int,
        rev_rel: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        num_drugs = self.G.num_nodes["drug"]
        src = mx.full((num_drugs,), disease_idx, dtype=mx.int32)
        dst = mx.arange(num_drugs, dtype=mx.int32)
        etype: EdgeType = ("disease", rev_rel, "drug")
        g_eval = HeteroGraphData(
            edge_index_dict={etype: mx.stack([src, dst], axis=0)},
            num_nodes_dict=dict(self.G.num_nodes),
        )
        pred_score_rel, _ = self.best_model.pred(g_eval, self.G, h, pretrain_mode=False)
        logits = pred_score_rel[etype].reshape(-1)
        probs = mx.sigmoid(logits)
        mx.eval(logits, probs)
        return np.asarray(probs, dtype=np.float64), np.asarray(logits, dtype=np.float64)

    def _known_train_val_edges(self, rev_rel: str) -> dict[int, set[int]]:
        known = _extract_rel_edges(self.df_train, rev_rel)
        for d_i, drugs in _extract_rel_edges(self.df_valid, rev_rel).items():
            known.setdefault(d_i, set()).update(drugs)
        if not known:
            known = _extract_rel_edges(self.G.edge_index_dict, rev_rel)
        return known

    def _test_edges(self, rev_rel: str) -> dict[int, set[int]]:
        if self.df_test is not None:
            return _extract_rel_edges(self.df_test, rev_rel)
        if self.val_edges is not None:
            return _extract_rel_edges(self.val_edges, rev_rel)
        return {}

    def _candidate_drug_ids(
        self,
        rev_rel: str,
        idx2id_drug: dict[int, str],
    ) -> list[str]:
        seen_drugs: set[int] = set()
        for adj in (
            self._known_train_val_edges(rev_rel),
            self._test_edges(rev_rel),
        ):
            for dr_set in adj.values():
                seen_drugs.update(dr_set)
        if seen_drugs:
            return [idx2id_drug[i] for i in sorted(seen_drugs)]
        return [idx2id_drug[i] for i in range(self.G.num_nodes["drug"])]

    def _clinical_drug_indices(self) -> set[int]:
        clinical: set[int] = set()
        for rev_rel in self.disease_rel_types:
            for adj in (
                self._known_train_val_edges(rev_rel),
                self._test_edges(rev_rel),
            ):
                for dr_set in adj.values():
                    clinical.update(dr_set)
        return clinical

    def rank_drugs_for_disease(
        self,
        disease_idx: int,
        relation: str = "indication",
        top_k: int | None = None,
        exclude_known: bool = False,
        clinical_only: bool = False,
    ) -> list[dict[str, Any]]:
        if relation not in DD_RELATIONS:
            raise ValueError(
                f"Unsupported relation '{relation}'. Expected one of {DD_RELATIONS}."
            )
        num_diseases = self.G.num_nodes["disease"]
        if not (0 <= disease_idx < num_diseases):
            raise ValueError(
                f"disease_idx {disease_idx} out of range [0, {num_diseases})."
            )

        rev_rel = f"rev_{relation}"
        idx2id_drug, _, id2name_drug, _ = _resolve_entity_maps(
            self.G, self.mappings, self.df, self.data_dir
        )
        h = self._compute_embeddings()
        probs, logits = self._score_single_disease(h, disease_idx, rev_rel)

        excluded: set[int] = set()
        if exclude_known:
            excluded = self._known_train_val_edges(rev_rel).get(disease_idx, set())
        clinical_drugs = self._clinical_drug_indices() if clinical_only else set()

        order = np.argsort(-probs, kind="mergesort")
        results: list[dict[str, Any]] = []
        for drug_idx in order.tolist():
            if drug_idx in excluded:
                continue
            if clinical_only and clinical_drugs and drug_idx not in clinical_drugs:
                continue
            drug_id = idx2id_drug[drug_idx]
            results.append(
                {
                    "rank": len(results) + 1,
                    "drug_idx": drug_idx,
                    "drug_id": drug_id,
                    "drug_name": id2name_drug.get(drug_id, drug_id),
                    "score": float(probs[drug_idx]),
                    "logit": float(logits[drug_idx]),
                }
            )
            if top_k is not None and len(results) >= top_k:
                break
        return results

    def rank_drugs_margin(
        self,
        disease_idx: int,
        top_k: int | None = None,
        exclude_known: bool = False,
        clinical_only: bool = False,
        sort_by: str = "net_score",
    ) -> list[dict[str, Any]]:
        if sort_by not in ("net_score", "margin_logit"):
            raise ValueError(
                f"sort_by must be 'net_score' or 'margin_logit', got {sort_by!r}."
            )
        num_diseases = self.G.num_nodes["disease"]
        if not (0 <= disease_idx < num_diseases):
            raise ValueError(
                f"disease_idx {disease_idx} out of range [0, {num_diseases})."
            )

        idx2id_drug, _, id2name_drug, _ = _resolve_entity_maps(
            self.G, self.mappings, self.df, self.data_dir
        )
        h = self._compute_embeddings()
        ind_probs, ind_logits = self._score_single_disease(
            h, disease_idx, "rev_indication"
        )
        contra_probs, contra_logits = self._score_single_disease(
            h, disease_idx, "rev_contraindication"
        )
        margin_logits = ind_logits - contra_logits
        net_scores = ind_probs * (1.0 - contra_probs)

        excluded: set[int] = set()
        if exclude_known:
            excluded = self._known_train_val_edges("rev_indication").get(
                disease_idx, set()
            )
        clinical_drugs = self._clinical_drug_indices() if clinical_only else set()

        if sort_by == "net_score":
            order = np.lexsort((-margin_logits, -net_scores))
        else:
            order = np.argsort(-margin_logits, kind="mergesort")
        results: list[dict[str, Any]] = []
        for drug_idx in order.tolist():
            if drug_idx in excluded:
                continue
            if clinical_only and clinical_drugs and drug_idx not in clinical_drugs:
                continue
            drug_id = idx2id_drug[drug_idx]
            results.append(
                {
                    "rank": len(results) + 1,
                    "drug_idx": drug_idx,
                    "drug_id": drug_id,
                    "drug_name": id2name_drug.get(drug_id, drug_id),
                    "margin_logit": float(margin_logits[drug_idx]),
                    "net_score": float(net_scores[drug_idx]),
                    "indication_score": float(ind_probs[drug_idx]),
                    "contraindication_score": float(contra_probs[drug_idx]),
                    "indication_logit": float(ind_logits[drug_idx]),
                    "contraindication_logit": float(contra_logits[drug_idx]),
                }
            )
            if top_k is not None and len(results) >= top_k:
                break
        return results

    def eval_disease_centric(
        self,
        disease_idxs: Sequence[int] | str | None = None,
        relation: str | None = None,
        save_result: bool = False,
        verbose: bool = False,
        save_name: str | Path | None = None,
        return_raw: bool = False,
        simulate_random: bool = True,
        num_random_trials: int = 500,
        seed: int = 42,
        subset_mode: bool = True,
    ) -> dict[str, Any]:
        only_prediction = self.split in ("full_graph", "eleazar_95_5")
        if disease_idxs == "test_set":
            disease_idxs = None

        if disease_idxs is not None and relation not in DD_RELATIONS:
            raise ValueError(
                f"When specifying disease_idxs, relation must be one of {DD_RELATIONS}, "
                f"got {relation!r}."
            )

        idx2id_drug, idx2id_disease, id2name_drug, id2name_disease = (
            _resolve_entity_maps(self.G, self.mappings, self.df, self.data_dir)
        )
        num_drugs = self.G.num_nodes["drug"]
        h = self._compute_embeddings()

        def _evaluate_relation(
            rev_rel: str, target_ids: Sequence[int]
        ) -> tuple[
            dict[str, dict[str, float]],
            dict[str, dict[str, int]],
            dict[str, dict[str, Any]],
        ]:
            test_adj = self._test_edges(rev_rel)
            train_val_adj = self._known_train_val_edges(rev_rel)
            preds_rel: dict[str, dict[str, float]] = {}
            labels_rel: dict[str, dict[str, int]] = {}

            for d_idx in tqdm(target_ids, disable=not verbose):
                d_int = int(d_idx)
                probs, _ = self._score_single_disease(h, d_int, rev_rel)
                pos_set = test_adj.get(d_int, set())
                tv_set = train_val_adj.get(d_int, set())

                d_id = idx2id_disease[d_int]
                preds_rel[d_id] = {
                    idx2id_drug[i]: float(probs[i]) for i in range(num_drugs)
                }
                label_map: dict[str, int] = {}
                for i in range(num_drugs):
                    if i in pos_set:
                        lab = 1
                    elif i in tv_set:
                        lab = 1 if only_prediction else -1
                    else:
                        lab = 0
                    label_map[idx2id_drug[i]] = lab
                labels_rel[d_id] = label_map

            cand_ids = self._candidate_drug_ids(rev_rel, idx2id_drug)
            metrics = _calculate_disease_metrics(
                preds_rel,
                labels_rel,
                cand_ids,
                id2name_drug,
                id2name_disease,
                simulate_random=simulate_random,
                num_random_trials=num_random_trials,
                seed=seed,
                subset_mode=subset_mode,
            )
            return preds_rel, labels_rel, metrics

        if disease_idxs is None:
            preds_all: dict[str, dict[str, dict[str, float]]] = {}
            labels_all: dict[str, dict[str, dict[str, int]]] = {}
            summary_all: dict[str, list[list[Any]]] = {}
            results_all: dict[str, dict[str, dict[str, Any]]] = {}

            for rev_rel in self.disease_rel_types:
                if verbose:
                    print(f"Evaluating relation: {rev_rel[4:]}")
                target_ids = sorted(self._test_edges(rev_rel).keys())
                if not target_ids:
                    continue
                preds_rel, labels_rel, metrics = _evaluate_relation(rev_rel, target_ids)
                means, stds = _summarize_metrics(metrics, verbose=verbose)
                summary_rows = [
                    [idx, m_name, means[m_name], stds[m_name]]
                    for idx, m_name in enumerate(means)
                ]
                preds_all[rev_rel] = preds_rel
                labels_all[rev_rel] = labels_rel
                summary_all[rev_rel] = summary_rows
                results_all[rev_rel] = metrics

            if return_raw:
                self.out = {
                    "prediction": preds_all,
                    "label": labels_all,
                    "summary": summary_all,
                    "result": results_all,
                }
            else:
                self.out = results_all
        else:
            assert relation is not None
            rev_rel = f"rev_{relation}"
            preds_rel, labels_rel, metrics = _evaluate_relation(rev_rel, disease_idxs)
            if return_raw:
                self.out = {
                    "prediction": preds_rel,
                    "label": labels_rel,
                    "result": metrics,
                }
            else:
                self.out = metrics

        if save_result:
            if save_name is None:
                base_dir = self.data_dir if self.data_dir is not None else Path(".")
                out_path = base_dir / "disease_centric_eval.pkl"
            else:
                out_path = Path(save_name)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.suffix == ".json":
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(self.out, f)
            else:
                with open(out_path, "wb") as f:
                    pickle.dump(self.out, f)

        return self.out

    def retrieve_disease_idxs_test_set(self, relation: str) -> np.ndarray:
        if relation not in DD_RELATIONS:
            raise ValueError(
                f"Unsupported relation '{relation}'. Expected one of {DD_RELATIONS}."
            )
        rev_rel = f"rev_{relation}"
        return np.asarray(sorted(self._test_edges(rev_rel).keys()), dtype=np.int64)

    def retrieve_all_disease_idxs(self) -> np.ndarray:
        return np.arange(self.G.num_nodes["disease"], dtype=np.int64)
