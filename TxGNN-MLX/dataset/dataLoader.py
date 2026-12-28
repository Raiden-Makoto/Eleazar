import csv
import os
import shutil
import tarfile
from pathlib import Path
import numpy as np # type: ignore
from mlx_graphs.data import HeteroGraphData # type: ignore

from utilities import (
    convert2str,
    create_hetero_graph,
    create_split,
    data_download_wrapper,
    preprocess_kg,
)

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/TxData.py
# dataset: https://doi.org/10.5281/zenodo.20796545 (PrimeKG-Plus)

KGTable = dict[str, np.ndarray]

_ZENODO_PRIMEKG_PLUS_URL = (
    "https://zenodo.org/api/records/20796545/files/zenodo_bundle.tar.gz/content"
)
_SUPPORTED_SPLITS = frozenset({"complex_disease", "full_graph"})
_DD_RELATIONS = ("off-label use", "indication", "contraindication")
_ARCHIVE_SUFFIX_MAP_BASE: dict[tuple[str, ...], str] = {
    ("dataset", "primekg_plus.csv"): "kg.csv",
    ("dataset", "nodes.csv"): "node.csv",
    ("dataset", "edges.csv"): "edges.csv",
}
_ARCHIVE_SUFFIX_MAP_RD: dict[tuple[str, ...], str] = {
    ("dataset", "literature_curation", "20260529-primekg_plus_rd.csv"): "kg.csv",
    ("dataset", "literature_curation", "20260529-primekg_plus_rd_nodes.csv"): "node.csv",
    ("dataset", "literature_curation", "20260529-primekg_plus_rd_edges.csv"): "edges.csv",
}
_REQUIRED_FILES = ("kg.csv", "node.csv", "edges.csv")


def _extract_primekg_plus(
    archive_path: Path, data_dir: Path, use_rd: bool = False
) -> None:
    suffix_map = _ARCHIVE_SUFFIX_MAP_RD if use_rd else _ARCHIVE_SUFFIX_MAP_BASE
    extracted: set[str] = set()
    seen_members: list[str] = []

    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            if not parts or parts[-1].startswith("._"):
                continue
            seen_members.append(member.name)

            target_name: str | None = None
            for suffix, mapped_name in suffix_map.items():
                if len(parts) >= len(suffix) and parts[-len(suffix) :] == suffix:
                    target_name = mapped_name
                    break
            if target_name is None or target_name in extracted:
                continue

            dest_path = data_dir / target_name
            tmp_path = dest_path.with_name(dest_path.name + ".part")
            src_stream = tf.extractfile(member)
            if src_stream is None:
                continue
            try:
                with src_stream, open(tmp_path, "wb") as dst_file:
                    shutil.copyfileobj(src_stream, dst_file)
                os.replace(tmp_path, dest_path)
                extracted.add(target_name)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink()
                raise

            if len(extracted) == len(_REQUIRED_FILES):
                break

    missing = [name for name in _REQUIRED_FILES if name not in extracted]
    if missing:
        label = "PrimeKG-Plus-RD" if use_rd else "PrimeKG-Plus"
        raise FileNotFoundError(
            f"Missing {missing} for '{label}' in {archive_path}. "
            f"Archive members found: {seen_members[:25]}"
        )


def _load_kg_csv(csv_path: Path) -> KGTable:
    if not csv_path.exists():
        raise FileNotFoundError(f"KG CSV file not found: {csv_path}")

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {csv_path}")
        cols: dict[str, list[str]] = {name: [] for name in reader.fieldnames}
        for row in reader:
            for name in reader.fieldnames:
                cols[name].append(row[name])

    table: KGTable = {}
    for name, values in cols.items():
        if name in ("x_idx", "y_idx"):
            table[name] = np.asarray([int(float(v)) for v in values], dtype=np.int64)
        else:
            table[name] = np.asarray(values, dtype=object)
    return table


class DataLoader:
    data_dir: Path
    split: str | None
    seed: int | None
    no_kg: bool
    use_rd: bool
    G: HeteroGraphData | None
    df: KGTable | None
    df_train: KGTable | None
    df_valid: KGTable | None
    df_test: KGTable | None

    def __init__(
        self,
        data_dir: str | Path = ".",
        source_url: str = _ZENODO_PRIMEKG_PLUS_URL,
        keep_archive: bool = False,
        use_rd: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.split = None
        self.seed = None
        self.no_kg = False
        self.use_rd = use_rd
        self.G = None
        self.df = None
        self.df_train = None
        self.df_valid = None
        self.df_test = None

        if all(
            (self.data_dir / name).exists() and (self.data_dir / name).stat().st_size > 0
            for name in _REQUIRED_FILES
        ):
            print("Found local copy...")
            return

        archive_path = self.data_dir / "zenodo_bundle.tar.gz"
        data_download_wrapper(source_url, archive_path)
        _extract_primekg_plus(archive_path, self.data_dir, use_rd=self.use_rd)
        if not keep_archive and archive_path.exists():
            archive_path.unlink()

    def prepare_split(
        self,
        split: str = "complex_disease",
        seed: int = 42,
        no_kg: bool = False,
    ) -> HeteroGraphData:
        if split not in _SUPPORTED_SPLITS:
            raise ValueError(
                f"Unsupported split '{split}'. "
                f"Expected one of {sorted(_SUPPORTED_SPLITS)}."
            )

        self.split = split
        self.seed = seed
        self.no_kg = no_kg

        kg_path = self.data_dir / "kg_directed.csv"
        if kg_path.exists():
            print("Found saved processed KG... Loading...")
            df = _load_kg_csv(kg_path)
        else:
            raw_kg_path = self.data_dir / "kg.csv"
            if not raw_kg_path.exists():
                raise FileNotFoundError(f"KG file path does not exist: {raw_kg_path}")
            print("First time usage... Mapping raw KG to directed csv...")
            df, _ = preprocess_kg(self.data_dir, split=split)

        folder_name = f"{split}_no_kg_{seed}" if no_kg else f"{split}_{seed}"
        split_data_path = self.data_dir / folder_name

        if no_kg:
            mask = np.isin(df["relation"], _DD_RELATIONS)
            idx = np.flatnonzero(mask)
            df = {k: v[idx] for k, v in df.items()}

        if (split_data_path / "train.csv").exists():
            print("Splits detected... Loading splits...")
            df_train = _load_kg_csv(split_data_path / "train.csv")
            df_valid = _load_kg_csv(split_data_path / "valid.csv")
            df_test = _load_kg_csv(split_data_path / "test.csv")
        else:
            split_data_path.mkdir(parents=True, exist_ok=True)
            print("Creating splits...")
            df_train, df_valid, df_test = create_split(
                df, split, 0, split_data_path, seed
            )

        print("Creating heterogeneous graph...")
        g = create_hetero_graph(df_train, df)

        self.G = g
        self.df = df
        self.df_train = df_train
        self.df_valid = df_valid
        self.df_test = df_test
        print("Done!")
        return g

    def retrieve_id_mapping(self) -> dict[str, dict]:
        if self.df is None:
            raise RuntimeError("Call prepare_split() before retrieve_id_mapping().")

        df = self.df
        idx2id_drug: dict[int, str] = {}
        idx2id_disease: dict[int, str] = {}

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

        id2name_drug: dict[str, str] = {}
        id2name_disease: dict[str, str] = {}
        raw_kg_path = self.data_dir / "kg.csv"
        if not raw_kg_path.exists():
            raise FileNotFoundError(f"KG file path does not exist: {raw_kg_path}")

        with open(raw_kg_path, "r", newline="", encoding="utf-8") as f:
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

        return {
            "id2name_drug": id2name_drug,
            "id2name_disease": id2name_disease,
            "idx2id_disease": idx2id_disease,
            "idx2id_drug": idx2id_drug,
        }
