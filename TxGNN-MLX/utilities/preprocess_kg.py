import csv
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore
from tqdm.auto import tqdm  # type: ignore

from .convert2str import convert2str

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/utils.py

_DISEASE_AREA_NAME2ID: dict[str, str] = {
    "cell_proliferation": "14566",
    "mental_health": "150",
    "cardiovascular": "1287",
    "anemia": "2355",
    "adrenal_gland": "9553",
    "autoimmune": "417",
    "metabolic_disorder": "655",
    "diabetes": "9351",
    "neurodigenerative": "1289",
}

_REQUIRED_COLUMNS = ("x_type", "x_id", "relation", "y_type", "y_id")
_DD_RELATIONS = frozenset({"indication", "contraindication", "off-label use"})


def _read_kg_csv(csv_path: Path) -> tuple[dict[str, np.ndarray], bool]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Knowledge graph file not found: {csv_path}")

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {csv_path}")
        missing = [c for c in _REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV missing required columns {missing}: {csv_path}")
        has_split = "split" in reader.fieldnames

        cols: dict[str, list[str]] = {c: [] for c in _REQUIRED_COLUMNS}
        if has_split:
            cols["split"] = []

        for row in reader:
            for c in _REQUIRED_COLUMNS:
                cols[c].append(row[c])
            if has_split:
                cols["split"].append(row["split"])

    table: dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=object) for k, v in cols.items()
    }
    return table, has_split


def _write_kg_csv(csv_path: Path, table: dict[str, np.ndarray]) -> None:
    columns = ["x_type", "x_id", "relation", "y_type", "y_id"]
    if "split" in table:
        columns.append("split")
    columns.extend(["x_idx", "y_idx"])

    n_rows = len(table["relation"])
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for i in range(n_rows):
            writer.writerow([table[c][i] for c in columns])


def preprocess_kg(
    path: str | Path,
    split: str = "random",
    test_size: float = 0.05,
    one_hop: bool = False,
    mask_ratio: float = 0.1,
    splitter: Callable[..., Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, int]]]:
    base_path = Path(path)

    if split in _DISEASE_AREA_NAME2ID:
        if splitter is not None:
            folder_name = (
                f"{split}_kg_frac{test_size}"
                if test_size != 0.05
                else (
                    f"{split}_kg_one_hop_ratio{mask_ratio}"
                    if one_hop
                    else f"{split}_kg"
                )
            )
            out_dir = base_path / folder_name
            out_dir.mkdir(parents=True, exist_ok=True)
            table, has_split = splitter(
                base_path,
                _DISEASE_AREA_NAME2ID[split],
                test_size=test_size,
                one_hop=one_hop,
                mask_ratio=mask_ratio,
                out_dir=out_dir,
            )
            base_path = out_dir
        else:
            kg_csv = base_path / "kg.csv"
            table, has_split = _read_kg_csv(kg_csv)
            if not has_split:
                raise NotImplementedError(
                    f"Disease-area split '{split}' requires a 'splitter' callable "
                    "or a pre-split kg.csv containing a 'split' column."
                )
    else:
        table, has_split = _read_kg_csv(base_path / "kg.csv")
        if "split" in table:
            del table["split"]
            has_split = False

    n_rows = len(table["relation"])
    keep_indices: list[int] = []

    rel_to_indices: dict[str, list[int]] = {}
    for i in range(n_rows):
        rel = str(table["relation"][i])
        rel_to_indices.setdefault(rel, []).append(i)

    print("Iterating over relations...")
    for rel in tqdm(sorted(rel_to_indices.keys())):
        indices = rel_to_indices[rel]
        is_homogeneous = table["x_type"][indices[0]] == table["y_type"][indices[0]]
        if is_homogeneous:
            seen_pairs: set[tuple[str, str]] = set()
            for idx in indices:
                a = convert2str(table["x_id"][idx])
                b = convert2str(table["y_id"][idx])
                pair = (a, b) if a <= b else (b, a)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    keep_indices.append(idx)
        else:
            if rel in _DD_RELATIONS and any(
                table["x_type"][idx] == "drug" for idx in indices
            ):
                target_x_type = "drug"
            else:
                target_x_type = table["x_type"][indices[0]]
            seen_directed: set[tuple[str, str]] = set()
            for idx in indices:
                if table["x_type"][idx] == target_x_type:
                    a = convert2str(table["x_id"][idx])
                    b = convert2str(table["y_id"][idx])
                    pair = (a, b)
                    if pair not in seen_directed:
                        seen_directed.add(pair)
                        keep_indices.append(idx)

    keep_indices.sort()
    keep_arr = np.asarray(keep_indices, dtype=np.int64)
    filtered: dict[str, np.ndarray] = {k: v[keep_arr] for k, v in table.items()}

    filtered["x_id"] = np.asarray(
        [convert2str(x) for x in filtered["x_id"]], dtype=object
    )
    filtered["y_id"] = np.asarray(
        [convert2str(y) for y in filtered["y_id"]], dtype=object
    )

    m = len(filtered["relation"])
    x_idx = np.full(m, -1, dtype=np.int64)
    y_idx = np.full(m, -1, dtype=np.int64)

    unique_node_types = sorted(
        set(filtered["x_type"].tolist()) | set(filtered["y_type"].tolist())
    )
    idx_map: dict[str, dict[str, int]] = {}

    print("Iterating over node types...")
    for ntype in tqdm(unique_node_types):
        x_mask = filtered["x_type"] == ntype
        y_mask = filtered["y_type"] == ntype
        names = sorted(
            set(filtered["x_id"][x_mask].tolist())
            | set(filtered["y_id"][y_mask].tolist())
        )
        names2idx = {name: i for i, name in enumerate(names)}
        if np.any(x_mask):
            x_idx[x_mask] = [names2idx[val] for val in filtered["x_id"][x_mask]]
        if np.any(y_mask):
            y_idx[y_mask] = [names2idx[val] for val in filtered["y_id"][y_mask]]
        idx_map[ntype] = names2idx

    filtered["x_idx"] = x_idx
    filtered["y_idx"] = y_idx

    if has_split and "split" not in filtered:
        filtered["split"] = table["split"][keep_arr]

    out_csv = base_path / "kg_directed.csv"
    print(f"save {out_csv}...")
    _write_kg_csv(out_csv, filtered)
    return filtered, idx_map
