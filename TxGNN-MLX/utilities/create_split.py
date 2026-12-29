import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np  # type: ignore

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/utils.py

KGTable = dict[str, np.ndarray]

_DD_REL_TYPES = frozenset({"contraindication", "indication", "off-label use"})
_DEFAULT_FRAC = (0.83125, 0.11875, 0.05)


def _slice_table(table: KGTable, indices: np.ndarray) -> KGTable:
    return {k: v[indices] for k, v in table.items()}


def _concat_tables(tables: Sequence[KGTable]) -> KGTable:
    non_empty = [t for t in tables if len(t["relation"]) > 0]
    if not non_empty:
        base = tables[0]
        return {k: v[:0].copy() for k, v in base.items()}
    keys = list(non_empty[0].keys())
    return {k: np.concatenate([t[k] for t in non_empty], axis=0) for k in keys}


def _split_by_relation(
    table: KGTable,
    fold_seed: int,
    frac: Sequence[float],
) -> tuple[KGTable, KGTable, KGTable]:
    _, val_frac, test_frac = frac
    train_parts: list[np.ndarray] = []
    valid_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    rels = table["relation"]
    unique_rels = list(dict.fromkeys(rels.tolist()))
    for rel in unique_rels:
        rel_idx = np.flatnonzero(rels == rel)
        n = rel_idx.size
        rng_test = np.random.default_rng(fold_seed)
        perm_test = rng_test.permutation(n)
        n_test = int(round(n * test_frac)) if test_frac > 0.0 else 0
        test_local = perm_test[:n_test]
        train_val_idx = rel_idx[perm_test[n_test:]]

        n_tv = train_val_idx.size
        denom = 1.0 - test_frac
        rel_val_frac = (val_frac / denom) if denom > 0.0 else 0.0
        rng_val = np.random.default_rng(1)
        perm_val = rng_val.permutation(n_tv)
        n_val = int(round(n_tv * rel_val_frac)) if rel_val_frac > 0.0 else 0
        val_local = perm_val[:n_val]
        train_local = perm_val[n_val:]

        test_parts.append(rel_idx[test_local])
        valid_parts.append(train_val_idx[val_local])
        train_parts.append(train_val_idx[train_local])

    def _gather(parts: list[np.ndarray]) -> KGTable:
        idx = np.concatenate(parts, axis=0) if parts else np.empty(0, dtype=np.int64)
        return _slice_table(table, idx)

    return _gather(train_parts), _gather(valid_parts), _gather(test_parts)


def random_fold(
    df: KGTable,
    fold_seed: int,
    frac: Sequence[float],
) -> dict[str, KGTable]:
    tr, va, te = _split_by_relation(df, fold_seed, frac)
    return {"train": tr, "valid": va, "test": te}


def disease_eval_fold(
    df: KGTable,
    fold_seed: int,
    disease_idx: int | Sequence[int] | np.ndarray,
) -> dict[str, KGTable]:
    if isinstance(disease_idx, (list, tuple, np.ndarray)):
        disease_arr = np.asarray(disease_idx)
    else:
        disease_arr = np.asarray([disease_idx])

    is_dd = np.isin(df["relation"], list(_DD_REL_TYPES))
    df_not_dd = _slice_table(df, np.flatnonzero(~is_dd))
    df_dd = _slice_table(df, np.flatnonzero(is_dd))

    unique_diseases = np.unique(df_dd["y_idx"])
    train_diseases = np.setdiff1d(unique_diseases, disease_arr)
    dd_tv_mask = np.isin(df_dd["y_idx"], train_diseases)
    dd_test_mask = np.isin(df_dd["y_idx"], disease_arr)

    df_dd_tv = _slice_table(df_dd, np.flatnonzero(dd_tv_mask))
    df_dd_test = _slice_table(df_dd, np.flatnonzero(dd_test_mask))

    n_tv = len(df_dd_tv["relation"])
    rng = np.random.default_rng(fold_seed)
    perm = rng.permutation(n_tv)
    n_val = int(round(n_tv * 0.05))
    df_dd_val = _slice_table(df_dd_tv, perm[:n_val])
    df_dd_train = _slice_table(df_dd_tv, perm[n_val:])

    return {
        "train": _concat_tables([df_not_dd, df_dd_train]),
        "valid": df_dd_val,
        "test": df_dd_test,
    }


def _split_dd_by_disease_sets(
    df_not_dd: KGTable,
    df_dd: KGTable,
    train_diseases: np.ndarray,
    valid_diseases: np.ndarray,
    test_diseases: np.ndarray,
    fold_seed: int,
    frac: Sequence[float],
) -> dict[str, KGTable]:
    df_dd_train = _slice_table(
        df_dd, np.flatnonzero(np.isin(df_dd["y_idx"], train_diseases))
    )
    df_dd_valid = _slice_table(
        df_dd, np.flatnonzero(np.isin(df_dd["y_idx"], valid_diseases))
    )
    df_dd_test = _slice_table(
        df_dd, np.flatnonzero(np.isin(df_dd["y_idx"], test_diseases))
    )

    tr_bg, va_bg, te_bg = _split_by_relation(df_not_dd, fold_seed, frac)
    return {
        "train": _concat_tables([tr_bg, df_dd_train]),
        "valid": _concat_tables([va_bg, df_dd_valid]),
        "test": _concat_tables([te_bg, df_dd_test]),
    }


def complex_disease_fold(
    df: KGTable,
    fold_seed: int,
    frac: Sequence[float],
) -> dict[str, KGTable]:
    is_dd = np.isin(df["relation"], list(_DD_REL_TYPES))
    df_not_dd = _slice_table(df, np.flatnonzero(~is_dd))
    df_dd = _slice_table(df, np.flatnonzero(is_dd))

    unique_diseases = np.unique(df_dd["y_idx"]).copy()
    rng = np.random.default_rng(fold_seed)
    rng.shuffle(unique_diseases)
    n = len(unique_diseases)
    train_d, valid_d, test_d = np.split(
        unique_diseases, [int(frac[0] * n), int((frac[0] + frac[1]) * n)]
    )
    return _split_dd_by_disease_sets(
        df_not_dd, df_dd, train_d, valid_d, test_d, fold_seed, frac
    )


def few_edges_to_kg_fold(
    df: KGTable,
    fold_seed: int,
    frac: Sequence[float],
) -> dict[str, KGTable]:
    is_dd = np.isin(df["relation"], list(_DD_REL_TYPES))
    df_not_dd = _slice_table(df, np.flatnonzero(~is_dd))
    df_dd = _slice_table(df, np.flatnonzero(is_dd))

    disease_neighbors: dict[int, int] = {}
    for x_t, x_i in zip(df_not_dd["x_type"], df_not_dd["x_idx"]):
        if x_t == "disease":
            key = int(x_i)
            disease_neighbors[key] = disease_neighbors.get(key, 0) + 1
    for y_t, y_i in zip(df_not_dd["y_type"], df_not_dd["y_idx"]):
        if y_t == "disease":
            key = int(y_i)
            disease_neighbors[key] = disease_neighbors.get(key, 0) + 1

    few = np.asarray(
        [d for d, cnt in disease_neighbors.items() if cnt <= 3], dtype=np.int64
    )
    unique_diseases = np.unique(df_dd["y_idx"])
    train_val_d = np.setdiff1d(unique_diseases, few)
    test_d = np.intersect1d(unique_diseases, few)

    rng = np.random.default_rng(fold_seed)
    rng.shuffle(train_val_d)
    cut = int(frac[0] * len(unique_diseases))
    train_d, valid_d = np.split(train_val_d, [cut])
    return _split_dd_by_disease_sets(
        df_not_dd, df_dd, train_d, valid_d, test_d, fold_seed, frac
    )


def few_edges_to_indications_fold(
    df: KGTable,
    fold_seed: int,
    frac: Sequence[float],
) -> dict[str, KGTable]:
    is_dd = np.isin(df["relation"], list(_DD_REL_TYPES))
    df_not_dd = _slice_table(df, np.flatnonzero(~is_dd))
    df_dd = _slice_table(df, np.flatnonzero(is_dd))

    disease_indications: dict[int, int] = {}
    for y_t, rel, y_i in zip(df_dd["y_type"], df_dd["relation"], df_dd["y_idx"]):
        if y_t == "disease" and rel == "indication":
            key = int(y_i)
            disease_indications[key] = disease_indications.get(key, 0) + 1

    few = np.asarray(
        [d for d, cnt in disease_indications.items() if cnt <= 3], dtype=np.int64
    )
    unique_diseases = np.unique(df_dd["y_idx"])
    train_val_d = np.setdiff1d(unique_diseases, few)
    test_d = np.intersect1d(unique_diseases, few)

    rng = np.random.default_rng(fold_seed)
    rng.shuffle(train_val_d)
    cut = int(frac[0] * len(unique_diseases))
    train_d, valid_d = np.split(train_val_d, [cut])
    return _split_dd_by_disease_sets(
        df_not_dd, df_dd, train_d, valid_d, test_d, fold_seed, frac
    )


def create_fold_cv(
    df: KGTable,
    split_num: int,
    num_splits: int = 20,
) -> tuple[KGTable, KGTable, KGTable]:
    if split_num < 1 or split_num > num_splits:
        raise ValueError(
            f"split_num must be between 1 and {num_splits}, got {split_num}"
        )

    is_dd = np.isin(df["relation"], list(_DD_REL_TYPES))
    df_not_dd = _slice_table(df, np.flatnonzero(~is_dd))
    df_dd = _slice_table(df, np.flatnonzero(is_dd))

    unique_diseases = np.unique(df_dd["y_idx"]).copy()
    rng = np.random.default_rng(42)
    rng.shuffle(unique_diseases)

    folds = np.array_split(unique_diseases, num_splits)
    test_d = folds[split_num - 1]
    train_val_d = np.concatenate(
        [folds[i] for i in range(num_splits) if i != split_num - 1], axis=0
    )
    cut = int(0.9 * len(train_val_d))
    train_d, valid_d = train_val_d[:cut], train_val_d[cut:]

    out = _split_dd_by_disease_sets(
        df_not_dd, df_dd, train_d, valid_d, test_d, split_num, _DEFAULT_FRAC
    )
    return out["train"], out["valid"], out["test"]


def create_fold(
    df: KGTable,
    fold_seed: int = 100,
    frac: Sequence[float] = (0.7, 0.1, 0.2),
    method: str = "random",
    disease_idx: int | Sequence[int] | np.ndarray = 0,
) -> tuple[KGTable, KGTable, KGTable]:
    if method == "random":
        out = random_fold(df, fold_seed, frac)
    elif method == "complex_disease":
        out = complex_disease_fold(df, fold_seed, frac)
    elif method in ("few_edges_to_kg", "few_edeges_to_kg"):
        out = few_edges_to_kg_fold(df, fold_seed, (0.7, 0.1, 0.2))
    elif method in ("few_edges_to_indications", "few_edeges_to_indications"):
        out = few_edges_to_indications_fold(df, fold_seed, (0.7, 0.1, 0.2))
    elif method in ("downstream_pred", "disease_eval"):
        out = disease_eval_fold(df, fold_seed, disease_idx)
    elif method == "full_graph":
        out = random_fold(df, fold_seed, (0.95, 0.05, 0.0))
        out["test"] = {k: v.copy() for k, v in out["valid"].items()}
    else:
        if "split" not in df:
            raise ValueError(
                f"Unknown split method '{method}' and table has no 'split' column."
            )
        train_val = _slice_table(df, np.flatnonzero(df["split"] == "train"))
        test = _slice_table(df, np.flatnonzero(df["split"] == "test"))
        out = random_fold(train_val, fold_seed, (0.875, 0.125, 0.0))
        out["test"] = test

    return out["train"], out["valid"], out["test"]


def reverse_rel_generation(
    df_split: KGTable,
    unique_rel: Sequence[tuple[str, str, str]],
) -> KGTable:
    parts: list[KGTable] = [df_split]
    rels = df_split["relation"]
    for x_type, rel, y_type in unique_rel:
        mask = rels == rel
        if not np.any(mask):
            continue
        sub = _slice_table(df_split, np.flatnonzero(mask))
        rev_rel = f"rev_{rel}" if x_type != y_type else rel
        rev_table: KGTable = dict(sub)
        rev_table["x_type"] = sub["y_type"]
        rev_table["x_id"] = sub["y_id"]
        rev_table["x_idx"] = sub["y_idx"]
        rev_table["y_type"] = sub["x_type"]
        rev_table["y_id"] = sub["x_id"]
        rev_table["y_idx"] = sub["x_idx"]
        rev_table["relation"] = np.full(len(sub["relation"]), rev_rel, dtype=object)
        parts.append(rev_table)
    return _concat_tables(parts)


def _write_split_csv(csv_path: Path, table: KGTable) -> None:
    columns = list(table.keys())
    n_rows = len(table["relation"])
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for i in range(n_rows):
            writer.writerow([table[c][i] for c in columns])


def create_split(
    df: KGTable,
    split: str,
    disease_eval_index: int | Sequence[int] | np.ndarray,
    split_data_path: str | Path,
    seed: int,
) -> tuple[KGTable, KGTable, KGTable]:
    out_dir = Path(split_data_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("split_data_path: ", out_dir)

    if split == "complex_disease_cv":
        if seed < 1 or seed > 20:
            raise ValueError(
                "Complex disease cross validation 20 folds, select seed from 1-20."
            )
        df_train, df_valid, df_test = create_fold_cv(df, split_num=seed, num_splits=20)
    else:
        df_train, df_valid, df_test = create_fold(
            df,
            fold_seed=seed,
            frac=_DEFAULT_FRAC,
            method=split,
            disease_idx=disease_eval_index,
        )

    unique_rel = list(
        dict.fromkeys(
            zip(
                (str(x) for x in df["x_type"].tolist()),
                (str(r) for r in df["relation"].tolist()),
                (str(y) for y in df["y_type"].tolist()),
            )
        )
    )
    df_train = reverse_rel_generation(df_train, unique_rel)
    df_valid = reverse_rel_generation(df_valid, unique_rel)
    df_test = reverse_rel_generation(df_test, unique_rel)

    _write_split_csv(out_dir / "train.csv", df_train)
    _write_split_csv(out_dir / "valid.csv", df_valid)
    _write_split_csv(out_dir / "test.csv", df_test)
    return df_train, df_valid, df_test
