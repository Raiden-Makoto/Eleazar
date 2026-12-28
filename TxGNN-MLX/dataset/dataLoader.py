import csv
import json
import os
import shutil
import tarfile
from pathlib import Path
from typing import Any
import mlx.core as mx # type: ignore
import numpy as np # type: ignore
from mlx_graphs.data import HeteroGraphData # type: ignore

from utilities import (
    convert2str,
    create_hetero_graph,
    create_split,
    data_download_wrapper,
    initialize_node_embedding,
    preprocess_kg,
)
from .eleazar import (
    ELEAZAR_NAME,
    ELEAZAR_NODE_ID,
    ELEAZAR_NODE_TYPE,
    resolve_eleazar_edges,
)

# source: https://github.com/mims-harvard/TxGNN/blob/main/txgnn/TxData.py
# dataset: https://doi.org/10.5281/zenodo.20796545 (PrimeKG-Plus)

EdgeType = tuple[str, str, str]
KGTable = dict[str, np.ndarray]

_ZENODO_PRIMEKG_PLUS_URL = (
    "https://zenodo.org/api/records/20796545/files/zenodo_bundle.tar.gz/content"
)
_SUPPORTED_SPLITS = frozenset({"complex_disease", "full_graph"})
_DD_RELATIONS = ("off-label use", "indication", "contraindication")
_DD_RELATIONS_SET = frozenset(_DD_RELATIONS)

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


def _encode_etype(etype: EdgeType) -> str:
    return f"{etype[0]}__{etype[1]}__{etype[2]}"


def _decode_etype(key: str) -> EdgeType:
    parts = key.split("__")
    if len(parts) != 3:
        raise ValueError(f"Expected edge key 'src__rel__dst', got {key!r}")
    return (parts[0], parts[1], parts[2])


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


def _mirror_reverse_edges(
    fwd_edges: dict[EdgeType, np.ndarray],
) -> dict[EdgeType, mx.array]:
    mirrored: dict[EdgeType, mx.array] = {}
    for etype, arr in fwd_edges.items():
        if arr.shape[1] == 0:
            continue
        src_t, rel, dst_t = etype
        if src_t == dst_t:
            flipped = arr[[1, 0], :]
            combined = np.concatenate([arr, flipped], axis=1)
            mirrored[etype] = mx.array(combined, dtype=mx.int32)
        else:
            mirrored[etype] = mx.array(arr, dtype=mx.int32)
            rev_etype: EdgeType = (dst_t, f"rev_{rel}", src_t)
            mirrored[rev_etype] = mx.array(arr[[1, 0], :], dtype=mx.int32)
    return mirrored


class DataLoader:
    data_dir: Path
    split: str | None
    seed: int | None
    no_kg: bool
    use_rd: bool
    G: HeteroGraphData | None
    val_edges: dict[EdgeType, mx.array] | None
    mappings: dict[str, Any] | None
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
        self.val_edges = None
        self.mappings = None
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

    def prepare_eleazar_dataset(
        self,
        seed: int = 42,
        val_frac: float = 0.05,
        feature_dim: int = 100,
        include_disease_disease: bool = False,
        force_rebuild: bool = False,
    ) -> tuple[HeteroGraphData, dict[EdgeType, mx.array], dict[str, Any]]:
        if not (0.0 < val_frac < 1.0):
            raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")
        if isinstance(feature_dim, bool) or feature_dim <= 0:
            raise ValueError(f"feature_dim must be a positive int, got {feature_dim}")

        folder_name = (
            f"eleazar_95_5_seed{seed}_dd"
            if include_disease_disease
            else f"eleazar_95_5_seed{seed}"
        )
        cache_dir = self.data_dir / folder_name
        mappings_path = cache_dir / "mappings.json"
        train_path = cache_dir / "train_edges.safetensors"
        val_path = cache_dir / "val_edges.safetensors"

        if (
            not force_rebuild
            and mappings_path.exists()
            and train_path.exists()
            and val_path.exists()
        ):
            print(f"Found cached Eleazar dataset at {cache_dir}... Loading...")
            with open(mappings_path, "r", encoding="utf-8") as f:
                mappings = json.load(f)
            train_raw = mx.load(str(train_path))
            val_raw = mx.load(str(val_path))
            train_edges = {_decode_etype(k): v.astype(mx.int32) for k, v in train_raw.items()}
            val_edges = {_decode_etype(k): v.astype(mx.int32) for k, v in val_raw.items()}
            num_nodes = {str(k): int(v) for k, v in mappings["num_nodes"].items()}
            train_graph = HeteroGraphData(
                edge_index_dict=train_edges, num_nodes_dict=num_nodes
            )
            mx.random.seed(seed)
            initialize_node_embedding(train_graph, feature_dim)
            self.G = train_graph
            self.val_edges = val_edges
            self.mappings = mappings
            self.split = "eleazar_95_5"
            self.seed = seed
            return train_graph, val_edges, mappings

        raw_kg_path = self.data_dir / "kg.csv"
        if not raw_kg_path.exists():
            raise FileNotFoundError(f"KG file path does not exist: {raw_kg_path}")

        print("Loading kg.csv and canonicalizing forward edges...")
        canonical_sets: dict[EdgeType, set[tuple[str, str]]] = {}
        id2name: dict[str, dict[str, str]] = {}
        name_to_id: dict[str, dict[str, tuple[str, str]]] = {}
        node_ids_by_type: dict[str, set[str]] = {}

        with open(raw_kg_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                raise ValueError(f"CSV file has no header: {raw_kg_path}")
            col_idx = {name: i for i, name in enumerate(header)}
            required = ("relation", "x_id", "x_type", "x_name", "y_id", "y_type", "y_name")
            missing = [c for c in required if c not in col_idx]
            if missing:
                raise ValueError(f"kg.csv missing required columns {missing}")

            i_rel = col_idx["relation"]
            i_xid = col_idx["x_id"]
            i_xt = col_idx["x_type"]
            i_xn = col_idx["x_name"]
            i_yid = col_idx["y_id"]
            i_yt = col_idx["y_type"]
            i_yn = col_idx["y_name"]

            for row in reader:
                rel = row[i_rel]
                x_id = str(row[i_xid]).strip()
                x_type = row[i_xt]
                x_name = row[i_xn]
                y_id = str(row[i_yid]).strip()
                y_type = row[i_yt]
                y_name = row[i_yn]

                # Track names and IDs (string IDs preserved verbatim)
                xt_names = id2name.setdefault(x_type, {})
                if x_id not in xt_names:
                    xt_names[x_id] = x_name
                    name_to_id.setdefault(x_type, {}).setdefault(
                        x_name.strip().lower(), (x_id, x_name)
                    )
                    node_ids_by_type.setdefault(x_type, set()).add(x_id)

                yt_names = id2name.setdefault(y_type, {})
                if y_id not in yt_names:
                    yt_names[y_id] = y_name
                    name_to_id.setdefault(y_type, {}).setdefault(
                        y_name.strip().lower(), (y_id, y_name)
                    )
                    node_ids_by_type.setdefault(y_type, set()).add(y_id)

                # Canonicalize direction to forward edges
                if rel in _DD_RELATIONS_SET:
                    if x_type == "disease" and y_type == "drug":
                        x_type, y_type = y_type, x_type
                        x_id, y_id = y_id, x_id
                elif x_type != y_type:
                    if x_type > y_type:
                        x_type, y_type = y_type, x_type
                        x_id, y_id = y_id, x_id
                elif x_id > y_id:
                    x_id, y_id = y_id, x_id

                etype: EdgeType = (x_type, rel, y_type)
                edge_set = canonical_sets.get(etype)
                if edge_set is None:
                    edge_set = set()
                    canonical_sets[etype] = edge_set
                edge_set.add((x_id, y_id))

        # Inject Eleazar (zero drug edges, pinned to train)
        print("Resolving and injecting Eleazar node...")
        eleazar_edges, eleazar_resolved = resolve_eleazar_edges(
            name_to_id, include_disease_disease=include_disease_disease
        )
        id2name.setdefault(ELEAZAR_NODE_TYPE, {})[ELEAZAR_NODE_ID] = ELEAZAR_NAME
        node_ids_by_type.setdefault(ELEAZAR_NODE_TYPE, set()).add(ELEAZAR_NODE_ID)

        eleazar_by_etype: dict[EdgeType, list[tuple[str, str]]] = {}
        for x_t, x_id, rel, y_t, y_id in eleazar_edges:
            etype = (x_t, rel, y_t)
            eleazar_by_etype.setdefault(etype, []).append((x_id, y_id))

        # Re-index per node type into contiguous 0..N-1 int32
        print("Re-indexing nodes per type...")
        id2idx: dict[str, dict[str, int]] = {}
        idx2id: dict[str, list[str]] = {}
        num_nodes: dict[str, int] = {}
        for ntype in sorted(node_ids_by_type.keys()):
            ordered_ids = sorted(node_ids_by_type[ntype])
            id2idx[ntype] = {nid: i for i, nid in enumerate(ordered_ids)}
            idx2id[ntype] = ordered_ids
            num_nodes[ntype] = len(ordered_ids)

        # Stratified 95/5 split on forward edges, pinning 100% of Eleazar rows to train
        print(f"Splitting forward edges ({1.0 - val_frac:.0%}/{val_frac:.0%}) stratified per relation...")
        rng = np.random.default_rng(seed)
        train_fwd: dict[EdgeType, np.ndarray] = {}
        val_fwd: dict[EdgeType, np.ndarray] = {}

        all_etypes = sorted(set(canonical_sets.keys()) | set(eleazar_by_etype.keys()))
        for etype in all_etypes:
            src_t, _, dst_t = etype
            src_map = id2idx[src_t]
            dst_map = id2idx[dst_t]

            base_pairs = sorted(canonical_sets.get(etype, ()))
            n_base = len(base_pairs)
            if n_base > 0:
                src_arr = np.fromiter(
                    (src_map[u] for u, _ in base_pairs), dtype=np.int32, count=n_base
                )
                dst_arr = np.fromiter(
                    (dst_map[v] for _, v in base_pairs), dtype=np.int32, count=n_base
                )
                perm = rng.permutation(n_base)
                n_val = int(round(n_base * val_frac))
                val_idx = perm[:n_val]
                train_idx = perm[n_val:]
                tr_arr = np.stack([src_arr[train_idx], dst_arr[train_idx]], axis=0)
                va_arr = np.stack([src_arr[val_idx], dst_arr[val_idx]], axis=0)
            else:
                tr_arr = np.zeros((2, 0), dtype=np.int32)
                va_arr = np.zeros((2, 0), dtype=np.int32)

            el_pairs = eleazar_by_etype.get(etype)
            if el_pairs:
                el_src = np.asarray([src_map[u] for u, _ in el_pairs], dtype=np.int32)
                el_dst = np.asarray([dst_map[v] for _, v in el_pairs], dtype=np.int32)
                el_arr = np.stack([el_src, el_dst], axis=0)
                tr_arr = (
                    np.concatenate([tr_arr, el_arr], axis=1)
                    if tr_arr.shape[1] > 0
                    else el_arr
                )

            if tr_arr.shape[1] > 0:
                train_fwd[etype] = tr_arr
            if va_arr.shape[1] > 0:
                val_fwd[etype] = va_arr

        # Mirror reverse edges independently inside train and val
        print("Mirroring reverse edges inside train and val...")
        train_edges = _mirror_reverse_edges(train_fwd)
        val_edges = _mirror_reverse_edges(val_fwd)

        # Cache to safetensors + mappings.json
        cache_dir.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(
            str(train_path), {_encode_etype(k): v for k, v in train_edges.items()}
        )
        mx.save_safetensors(
            str(val_path), {_encode_etype(k): v for k, v in val_edges.items()}
        )

        mappings: dict[str, Any] = {
            "seed": seed,
            "val_frac": val_frac,
            "num_nodes": num_nodes,
            "id2idx": id2idx,
            "idx2id": idx2id,
            "id2name": id2name,
            "eleazar": {
                "node_id": ELEAZAR_NODE_ID,
                "node_type": ELEAZAR_NODE_TYPE,
                "name": ELEAZAR_NAME,
                "disease_idx": id2idx[ELEAZAR_NODE_TYPE][ELEAZAR_NODE_ID],
                "include_disease_disease": include_disease_disease,
                "resolved_edges": eleazar_resolved,
            },
        }
        with open(mappings_path, "w", encoding="utf-8") as f:
            json.dump(mappings, f)

        print(f"Cached Eleazar dataset to {cache_dir}.")
        train_graph = HeteroGraphData(
            edge_index_dict=train_edges, num_nodes_dict=num_nodes
        )
        mx.random.seed(seed)
        initialize_node_embedding(train_graph, feature_dim)
        self.G = train_graph
        self.val_edges = val_edges
        self.mappings = mappings
        self.split = "eleazar_95_5"
        self.seed = seed
        return train_graph, val_edges, mappings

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
