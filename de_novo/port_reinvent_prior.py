from __future__ import annotations

import codecs
import collections
import functools
import hashlib
import io
import json
import pickle
import zipfile
from pathlib import Path
from typing import Any

import mlx.core as mx  # type: ignore
import numpy as np
import requests
from mlx.utils import tree_flatten  # type: ignore
from rich.console import Console

from de_novo.reinvent_mlx import ReinventPrior
from de_novo.scoring import (
    DEFAULT_DE_NOVO_DIR,
    clean_canonical_smiles,
    evaluate_medchem_admet,
)

ZENODO_PRIOR_URL = "https://zenodo.org/records/15641297/files/reinvent.prior?download=1"
DEFAULT_PRIORS_DIR = DEFAULT_DE_NOVO_DIR / "priors"
BERAPROST_SMILES = (
    "CC#CCC(C)[C@H](O)/C=C/[C@@H]1[C@H]2c3cccc(CCCC(=O)O)c3O[C@H]2C[C@H]1O"
)

_TORCH_STORAGE_DTYPES: dict[str, np.dtype[Any]] = {
    "FloatStorage": np.dtype("<f4"),
    "DoubleStorage": np.dtype("<f8"),
    "HalfStorage": np.dtype("<f2"),
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("<i1"),
    "ByteStorage": np.dtype("<u1"),
    "BoolStorage": np.dtype("?"),
}


class _StorageMarker:
    def __init__(self, dtype: np.dtype[Any]) -> None:
        self.dtype = dtype


class _GenericObject:
    """Placeholder for REINVENT4 metadata dataclasses during PyTorch-free unpickling."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if args:
            self._args = args
        if kwargs:
            self.__dict__.update(kwargs)

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2:
            d_state, slot_state = state
            if isinstance(d_state, dict):
                self.__dict__.update(d_state)
            if isinstance(slot_state, dict):
                self.__dict__.update(slot_state)
        else:
            self._state = state


def _rebuild_tensor_v2(
    storage: np.ndarray,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool,
    backward_hooks: Any,
    metadata: Any = None,
) -> np.ndarray:
    del requires_grad, backward_hooks, metadata
    itemsize = storage.dtype.itemsize
    base = storage[storage_offset:]
    if not size:
        return np.array(base[0], dtype=storage.dtype)
    byte_strides = tuple(int(s) * itemsize for s in stride)
    view = np.lib.stride_tricks.as_strided(
        base, shape=tuple(int(d) for d in size), strides=byte_strides
    )
    return np.array(view, copy=True)


def _rebuild_parameter(
    data: np.ndarray, requires_grad: bool, backward_hooks: Any
) -> np.ndarray:
    del requires_grad, backward_hooks
    return data


def _load_pytorch_zip_no_torch(ckpt_path: Path) -> Any:
    """Read a PyTorch ZIP checkpoint purely in Python + NumPy (zero torch dependency)."""
    with zipfile.ZipFile(ckpt_path, "r") as zf:
        pkl_candidates = [
            n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"
        ]
        if not pkl_candidates:
            raise RuntimeError(
                f"Expected PyTorch ZIP checkpoint with data.pkl, found: {zf.namelist()[:15]}"
            )
        pkl_name = pkl_candidates[0]
        prefix = pkl_name.rsplit("data.pkl", 1)[0]
        pkl_bytes = zf.read(pkl_name)

        storage_cache: dict[str, np.ndarray] = {}

        class _TorchFreeUnpickler(pickle.Unpickler):
            def persistent_load(self, pid: Any) -> Any:
                if isinstance(pid, tuple) and pid[0] == "storage":
                    storage_cls, key, _location, numel = (
                        pid[1],
                        str(pid[2]),
                        pid[3],
                        int(pid[4]),
                    )
                    if key in storage_cache:
                        return storage_cache[key]
                    dtype = (
                        storage_cls.dtype
                        if isinstance(storage_cls, _StorageMarker)
                        else np.dtype("<f4")
                    )
                    raw = zf.read(f"{prefix}data/{key}")
                    arr = np.frombuffer(raw, dtype=dtype, count=numel).copy()
                    storage_cache[key] = arr
                    return arr
                raise pickle.UnpicklingError(f"Unsupported persistent_id: {pid!r}")

            def find_class(self, module: str, name: str) -> Any:
                if module == "torch._utils" and name in {
                    "_rebuild_tensor_v2",
                    "_rebuild_tensor",
                }:
                    return _rebuild_tensor_v2
                if module == "torch._utils" and name == "_rebuild_parameter":
                    return _rebuild_parameter
                if module == "torch" and name in _TORCH_STORAGE_DTYPES:
                    return _StorageMarker(_TORCH_STORAGE_DTYPES[name])
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if module == "functools" and name == "partial":
                    return functools.partial
                if module == "_codecs" and name == "encode":
                    return codecs.encode
                if module == "builtins":
                    return (
                        __builtins__[name]
                        if isinstance(__builtins__, dict)
                        else getattr(__builtins__, name)
                    )
                if module == "numpy" and name == "dtype":
                    return np.dtype
                if (
                    module in {"numpy.core.multiarray", "numpy._core.multiarray"}
                    and name == "scalar"
                ):
                    return lambda dt, raw: np.frombuffer(raw, dtype=dt, count=1)[0]
                return type(f"{module}.{name}", (_GenericObject,), {})

        return _TorchFreeUnpickler(io.BytesIO(pkl_bytes)).load()


def _download_prior(dest: Path, console: Console) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        console.print(
            f"  Using cached {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)"
        )
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    console.print(f"  Downloading {ZENODO_PRIOR_URL} ...")
    tmp = dest.with_suffix(".part")
    sha = hashlib.sha256()
    total = 0
    with requests.get(
        ZENODO_PRIOR_URL,
        stream=True,
        timeout=120,
        headers={"User-Agent": "Eleazar-DeNovo/1.0"},
    ) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    fh.write(chunk)
                    sha.update(chunk)
                    total += len(chunk)
    tmp.replace(dest)
    console.print(
        f"  Downloaded {total / 1e6:.2f} MB (sha256={sha.hexdigest()[:16]}...)"
    )


def _extract_tokens(vocab_obj: Any) -> list[str]:
    if isinstance(vocab_obj, list):
        return [str(t) for t in vocab_obj]
    if isinstance(vocab_obj, dict):
        if "tokens" in vocab_obj:
            return _extract_tokens(vocab_obj["tokens"])
        if "_tokens" in vocab_obj:
            return _extract_tokens(vocab_obj["_tokens"])
        # REINVENT4 stores a bidirectional {token: int, int: token} dict
        str_to_int = {
            k: v
            for k, v in vocab_obj.items()
            if isinstance(k, str) and isinstance(v, int)
        }
        if str_to_int:
            return [k for k, _ in sorted(str_to_int.items(), key=lambda kv: kv[1])]
    if hasattr(vocab_obj, "__dict__"):
        d = vocab_obj.__dict__
        for key in ("_tokens", "tokens", "_vocabulary", "vocabulary"):
            if key in d:
                return _extract_tokens(d[key])
    raise RuntimeError(
        f"Could not extract vocabulary tokens from {type(vocab_obj)}: {vocab_obj!r}"
    )


def _map_state_dict_to_mlx(
    pt_state: dict[str, np.ndarray],
    cell_type: str,
    num_layers: int,
) -> dict[str, np.ndarray]:
    # Strip optional leading underscore used by REINVENT4 (_embedding, _rnn, _linear)
    norm_state = {k.lstrip("_"): v for k, v in pt_state.items()}
    used: set[str] = set()
    mlx_state: dict[str, np.ndarray] = {}

    def _take(key: str) -> np.ndarray:
        if key not in norm_state:
            raise RuntimeError(
                f"Missing expected PyTorch key {key!r} (have {sorted(norm_state)})"
            )
        used.add(key)
        return np.asarray(norm_state[key], dtype=np.float32)

    mlx_state["embedding.weight"] = _take("embedding.weight")
    mlx_state["linear.weight"] = _take("linear.weight")
    mlx_state["linear.bias"] = _take("linear.bias")

    for i in range(num_layers):
        w_ih = _take(f"rnn.weight_ih_l{i}")
        w_hh = _take(f"rnn.weight_hh_l{i}")
        b_ih = _take(f"rnn.bias_ih_l{i}")
        b_hh = _take(f"rnn.bias_hh_l{i}")
        mlx_state[f"rnns.{i}.Wx"] = w_ih
        mlx_state[f"rnns.{i}.Wh"] = w_hh
        if cell_type == "lstm":
            # Both PyTorch LSTM and MLX nn.LSTM use exact (i, f, g, o) gate order.
            mlx_state[f"rnns.{i}.bias"] = b_ih + b_hh
        elif cell_type == "gru":
            # MLX nn.GRU uses (r, z, n) order with separate b and bhn (added to h_proj_n).
            hid = b_ih.shape[0] // 3
            mlx_state[f"rnns.{i}.b"] = np.concatenate(
                [b_ih[: 2 * hid] + b_hh[: 2 * hid], b_ih[2 * hid :]], axis=0
            )
            mlx_state[f"rnns.{i}.bhn"] = b_hh[2 * hid :]
        else:
            raise ValueError(f"Unsupported cell_type: {cell_type!r}")

    unmapped = sorted(set(norm_state.keys()) - used)
    if unmapped:
        raise RuntimeError(f"Unmapped PyTorch state_dict keys: {unmapped}")

    for k, arr in mlx_state.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Non-finite values detected in mapped tensor {k}")
    return mlx_state


def port_reinvent_prior(
    priors_dir: Path = DEFAULT_PRIORS_DIR,
) -> dict[str, Any]:
    console = Console()
    ckpt_path = priors_dir / "reinvent.prior"
    weights_path = priors_dir / "reinvent_prior_mlx.safetensors"
    config_path = priors_dir / "reinvent_prior_config.json"

    console.print("[bold cyan]1/4 Downloading official REINVENT4 prior...[/bold cyan]")
    _download_prior(ckpt_path, console)

    console.print(
        "[bold cyan]2/4 Unpickling PyTorch ZIP checkpoint (zero torch)...[/bold cyan]"
    )
    ckpt = _load_pytorch_zip_no_torch(ckpt_path)
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"Expected dict checkpoint, got {type(ckpt)}")
    console.print(f"  Top-level keys: {sorted(ckpt.keys())}")

    net_params = dict(ckpt["network_params"])
    console.print(f"  network_params: {net_params}")
    tokens = _extract_tokens(ckpt["vocabulary"])
    console.print(f"  vocabulary size: {len(tokens)} | first 10: {tokens[:10]}")

    pt_state: dict[str, np.ndarray] = dict(ckpt["network"])
    console.print("  Source tensors:")
    for k, v in pt_state.items():
        console.print(f"    {k:28s} {tuple(v.shape)} {v.dtype}")

    cell_type = str(net_params.get("cell_type", "lstm")).lower()
    num_layers = int(net_params["num_layers"])
    emb_size = int(net_params["embedding_layer_size"])
    layer_size = int(net_params["layer_size"])

    console.print(
        "[bold cyan]3/4 Mapping weights to MLX & saving .safetensors...[/bold cyan]"
    )
    mlx_np_state = _map_state_dict_to_mlx(
        pt_state, cell_type=cell_type, num_layers=num_layers
    )

    # Validate exact shapes against freshly instantiated MLX model
    ref_model = ReinventPrior(
        vocab_size=len(tokens),
        embedding_size=emb_size,
        layer_size=layer_size,
        num_layers=num_layers,
        cell_type=cell_type,
    )
    expected_shapes = {
        k: tuple(v.shape) for k, v in tree_flatten(ref_model.parameters())
    }
    mapped_shapes = {k: tuple(v.shape) for k, v in mlx_np_state.items()}
    if expected_shapes != mapped_shapes:
        raise RuntimeError(
            f"Shape mismatch!\n  expected={expected_shapes}\n  mapped={mapped_shapes}"
        )

    mx_state = {k: mx.array(v, dtype=mx.float32) for k, v in mlx_np_state.items()}
    mx.save_safetensors(str(weights_path), mx_state)

    bos_token = "^" if "^" in tokens else tokens[0]
    eos_token = "$" if "$" in tokens else tokens[-1]
    cfg = {
        "source_url": ZENODO_PRIOR_URL,
        "source_file": ckpt_path.name,
        "model_type": str(ckpt.get("model_type", "Reinvent")),
        "version": ckpt.get("version"),
        "max_sequence_length": int(ckpt.get("max_sequence_length", 256)),
        "network_params": {
            "num_layers": num_layers,
            "layer_size": layer_size,
            "embedding_layer_size": emb_size,
            "cell_type": cell_type,
        },
        "bos_token": bos_token,
        "eos_token": eos_token,
        "vocabulary_size": len(tokens),
        "vocabulary_tokens": tokens,
    }
    config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    console.print(
        f"  Saved {weights_path.name} ({weights_path.stat().st_size / 1e6:.2f} MB)"
    )
    console.print(f"  Saved {config_path.name}")

    # 4. Pure-inference parity smoke test (NO training!)
    console.print(
        "[bold cyan]4/4 Pure-inference parity smoke test (64 samples, temp=1.0)...[/bold cyan]"
    )
    model, tokenizer = ReinventPrior.from_pretrained(weights_path, config_path)
    tok_mx, nll_mx = model.sample(
        batch_size=64, tokenizer=tokenizer, max_len=128, temperature=1.0
    )
    tok_np = np.array(tok_mx, dtype=np.int32)
    nll_np = np.array(nll_mx, dtype=np.float32)

    valid_smiles: list[str] = []
    qeds: list[float] = []
    sas: list[float] = []
    for row in tok_np:
        smi = tokenizer.decode(row.tolist())
        if not smi:
            continue
        m = evaluate_medchem_admet(smi)
        if m is not None:
            valid_smiles.append(m["smiles"])
            qeds.append(m["qed"])
            sas.append(m["sa_score"])

    validity = len(valid_smiles) / len(tok_np)
    uniq_rate = len(set(valid_smiles)) / max(1, len(valid_smiles))
    mean_qed = float(np.mean(qeds)) if qeds else 0.0
    mean_sa = float(np.mean(sas)) if sas else 0.0
    mean_nll = float(np.mean(nll_np))

    console.print(
        f"  Validity: {validity * 100:.1f}% ({len(valid_smiles)}/64) | "
        f"Unique: {uniq_rate * 100:.1f}% | mean QED={mean_qed:.3f} | "
        f"mean SA={mean_sa:.2f} | mean NLL={mean_nll:.2f}"
    )
    console.print("  Sample ChEMBL-like molecules:")
    for smi in valid_smiles[:8]:
        console.print(f"    {smi}")

    # Teacher-forced NLL check on A1L30 & Beraprost
    corpus_path = DEFAULT_DE_NOVO_DIR / "corpus.json"
    ref_nlls: dict[str, float] = {}
    test_refs = {"Beraprost": BERAPROST_SMILES}
    if corpus_path.exists():
        corp = json.loads(corpus_path.read_text(encoding="utf-8"))
        test_refs["A1L30"] = str(corp["a1l30_reference"]["smiles"])
    for name, smi in test_refs.items():
        cleaned = clean_canonical_smiles(smi)
        if cleaned is None:
            continue
        ids = tokenizer.encode(cleaned[0])
        b_mx, m_mx = tokenizer.pad_batch([ids])
        nll = float(model.sequence_nll(b_mx, m_mx)[0])
        ref_nlls[name] = round(nll, 3)
        console.print(f"  Teacher-forced NLL({name}): {nll:.3f}")

    if validity < 0.85:
        raise RuntimeError(
            f"Ported REINVENT4 prior validity too low ({validity * 100:.1f}% < 85%) — "
            "check gate order / bias / vocab mapping!"
        )

    summary = {
        "weights_path": str(weights_path),
        "config_path": str(config_path),
        "network_params": cfg["network_params"],
        "vocabulary_size": len(tokens),
        "sampled_validity": round(validity, 4),
        "sampled_unique_rate": round(uniq_rate, 4),
        "sampled_mean_qed": round(mean_qed, 4),
        "sampled_mean_sa": round(mean_sa, 4),
        "sampled_mean_nll": round(mean_nll, 4),
        "teacher_forced_nlls": ref_nlls,
        "example_smiles": valid_smiles[:8],
    }
    console.print(
        "[bold green]REINVENT4 prior ported cleanly to MLX .safetensors![/bold green]"
    )
    return summary


def main() -> None:
    port_reinvent_prior()


if __name__ == "__main__":
    main()
