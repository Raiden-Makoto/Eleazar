from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from rdkit import Chem  # type: ignore
from rich.console import Console

from de_novo.scoring import (
    DEFAULT_DE_NOVO_DIR,
    clean_canonical_smiles,
    dock_smiles_batch,
    evaluate_medchem_admet,
    load_receptor_config,
)

CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
RCSB_CHEMCOMP_API = "https://data.rcsb.org/rest/v1/core/chemcomp"
HTTP_HEADERS = {
    "User-Agent": "Eleazar-DeNovo/1.0",
    "Accept": "application/json",
}
TGFBR1_CHEMBL_TARGET = "CHEMBL4439"


def _http_get_json_retry(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 40,
    retries: int = 3,
    delay_s: float = 0.25,
) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            time.sleep(delay_s)
            resp = requests.get(
                url,
                params=params,
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            if resp.status_code in {429, 500, 502, 503, 504}:
                last_err = RuntimeError(f"HTTP {resp.status_code} for {url}")
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} attempts for {url}: {last_err}")


def _fetch_a1l30_smiles() -> str:
    data = _http_get_json_retry(f"{RCSB_CHEMCOMP_API}/A1L30")
    # RCSB chemcomp stores canonical SMILES under rcsb_chem_comp_descriptor.smiles_stereo or smiles
    desc = data.get("rcsb_chem_comp_descriptor", {}) or {}
    raw = desc.get("smiles_stereo") or desc.get("smiles")
    if not raw:
        for item in data.get("pdbx_chem_comp_descriptor", []) or []:
            if str(item.get("type", "")).upper().startswith("SMILES"):
                raw = item.get("descriptor")
                break
    if not raw:
        raise RuntimeError(f"Could not extract SMILES for A1L30: {desc}")
    cleaned = clean_canonical_smiles(str(raw))
    if cleaned is None:
        raise RuntimeError(f"Failed to sanitize A1L30 SMILES: {raw}")
    return cleaned[0]


def _fetch_chembl_tgfbr1_actives(
    max_records: int = 1000,
) -> tuple[list[str], list[str]]:
    known: set[str] = set()
    potent: set[str] = set()
    offset = 0
    limit = 200
    while offset < max_records:
        data = _http_get_json_retry(
            f"{CHEMBL_API}/activity.json",
            params={
                "target_chembl_id": TGFBR1_CHEMBL_TARGET,
                "standard_type__in": "IC50,Ki,Kd",
                "standard_relation": "=",
                "standard_value__lte": 10000,
                "limit": limit,
                "offset": offset,
            },
        )
        acts = data.get("activities", []) or []
        if not acts:
            break
        for act in acts:
            if str(act.get("standard_units", "")).lower() != "nm":
                continue
            smi = act.get("canonical_smiles")
            if not smi:
                continue
            cleaned = clean_canonical_smiles(str(smi))
            if cleaned is None:
                continue
            canon, mol = cleaned
            if not (12 <= mol.GetNumHeavyAtoms() <= 42) or len(canon) > 85:
                continue
            known.add(canon)
            try:
                val = float(act["standard_value"])
                if val <= 100.0:
                    potent.add(canon)
            except (TypeError, ValueError):
                pass
        if not (data.get("page_meta", {}) or {}).get("next"):
            break
        offset += limit
    return sorted(known), sorted(potent)


def _fetch_chembl_druglike(max_records: int = 2500) -> list[str]:
    smiles_set: set[str] = set()
    offset = 0
    limit = 250
    while offset < max_records:
        data = _http_get_json_retry(
            f"{CHEMBL_API}/molecule.json",
            params={
                "max_phase__gte": 3,
                "molecule_type": "Small molecule",
                "limit": limit,
                "offset": offset,
            },
        )
        mols = data.get("molecules", []) or []
        if not mols:
            break
        for m in mols:
            structs = m.get("molecule_structures") or {}
            smi = structs.get("canonical_smiles")
            if not smi:
                continue
            cleaned = clean_canonical_smiles(str(smi))
            if cleaned is None:
                continue
            canon, mol = cleaned
            if not (12 <= mol.GetNumHeavyAtoms() <= 38) or len(canon) > 85:
                continue
            smiles_set.add(canon)
        if not (data.get("page_meta", {}) or {}).get("next"):
            break
        offset += limit
    return sorted(smiles_set)


def prepare_corpus(
    output_path: Path = DEFAULT_DE_NOVO_DIR / "corpus.json",
) -> dict[str, Any]:
    console = Console()
    console.print(
        "[bold cyan]1/4 Fetching 9J9D reference ligand A1L30 from RCSB...[/bold cyan]"
    )
    a1l30_smiles = _fetch_a1l30_smiles()
    a1l30_metrics = evaluate_medchem_admet(a1l30_smiles)
    if a1l30_metrics is None:
        raise RuntimeError(f"Failed to compute metrics for A1L30: {a1l30_smiles}")

    console.print(
        "[bold cyan]2/4 Docking A1L30 into TGFBR1 (9J9D, exhaustiveness=32)...[/bold cyan]"
    )
    pose_dir = output_path.parent / "poses"
    a1l30_pose = pose_dir / "A1L30_9J9D_ref.pdbqt"
    a1l30_aff = dock_smiles_batch(
        [a1l30_smiles],
        receptor_gene="TGFBR1",
        exhaustiveness=32,
        num_modes=9,
        max_workers=1,
        cpu_per_job=8,
        num_confs=5,
        seed=42,
        pose_paths=[a1l30_pose],
        timeout_s=120,
    )[0]
    console.print(f"    A1L30 SMILES: {a1l30_smiles}")
    console.print(f"    A1L30 TGFBR1 Vina affinity: {a1l30_aff} kcal/mol")

    console.print(
        f"[bold cyan]3/4 Fetching ChEMBL TGFBR1 ({TGFBR1_CHEMBL_TARGET}) actives...[/bold cyan]"
    )
    tgfbr1_known, tgfbr1_potent = _fetch_chembl_tgfbr1_actives(max_records=1000)
    console.print(
        f"    Cleaned TGFBR1 actives: {len(tgfbr1_known)} total, {len(tgfbr1_potent)} potent (<=100 nM)"
    )

    console.print(
        "[bold cyan]4/4 Fetching ChEMBL phase 3/4 drug-like SMILES...[/bold cyan]"
    )
    druglike = _fetch_chembl_druglike(max_records=2500)
    console.print(f"    Cleaned drug-like SMILES: {len(druglike)}")

    # Combine into Prior training corpus, filtering out PAINS
    raw_prior = sorted(set(druglike) | set(tgfbr1_known) | {a1l30_smiles})
    prior_smiles: list[str] = []
    for smi in raw_prior:
        m = evaluate_medchem_admet(smi)
        if m is not None and m["pains_count"] == 0:
            prior_smiles.append(m["smiles"])

    # Compute InChIKeys of all known TGFBR1 actives + A1L30 for exact novelty filtering
    known_with_ref = sorted(set(tgfbr1_known) | {a1l30_smiles})
    known_inchikeys: list[str] = []
    for smi in known_with_ref:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            known_inchikeys.append(Chem.MolToInchiKey(mol))

    tgfbr1_rec = load_receptor_config("TGFBR1")
    payload: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "receptor": {
            "gene": "TGFBR1",
            "pdb_id": tgfbr1_rec["pdb_id"],
            "resolution": tgfbr1_rec["resolution"],
            "box_center": tgfbr1_rec["box_center"],
            "box_size": tgfbr1_rec["box_size"],
        },
        "a1l30_reference": {
            "smiles": a1l30_smiles,
            "tgfbr1_vina_affinity_kcal": a1l30_aff,
            "pose_path": str(a1l30_pose),
            "metrics": a1l30_metrics,
        },
        "counts": {
            "prior_smiles": len(prior_smiles),
            "tgfbr1_known_smiles": len(known_with_ref),
            "tgfbr1_potent_smiles": len(tgfbr1_potent),
            "druglike_smiles": len(druglike),
        },
        "tgfbr1_known_smiles": known_with_ref,
        "tgfbr1_known_inchikeys": sorted(set(known_inchikeys)),
        "tgfbr1_potent_smiles": tgfbr1_potent,
        "prior_smiles": prior_smiles,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    console.print(
        f"[bold green]Saved corpus ({len(prior_smiles)} prior SMILES, "
        f"{len(known_with_ref)} known TGFBR1 actives) to {output_path}[/bold green]"
    )
    return payload


def main() -> None:
    prepare_corpus()


if __name__ == "__main__":
    main()
