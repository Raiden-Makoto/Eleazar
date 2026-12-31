from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
from rich.console import Console
from rich.table import Table

from de_novo.scoring import (
    DEFAULT_DE_NOVO_DIR,
    dock_smiles_batch,
    load_receptor_config,
)

PUBCHEM_REST = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
CHEMBL_REST = "https://www.ebi.ac.uk/chembl/api/data"
HTTP_HEADERS = {
    "User-Agent": "Eleazar-DeNovo/1.0",
    "Accept": "application/json",
}
BERAPROST_TGFBR1_REF_KCAL = -9.95


def _parse_pdb_atoms(path: Path) -> list[dict[str, Any]]:
    atoms: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        if len(line) < 54:
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        chain = line[21].strip()
        resseq = line[22:26].strip()
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        elem = line[76:78].strip().upper() if len(line) >= 78 else ""
        if not elem:
            elem = "".join(ch for ch in atom_name if ch.isalpha())[:1].upper()
        if elem == "H":
            continue
        atoms.append(
            {
                "name": atom_name,
                "resname": resname,
                "chain": chain,
                "resseq": resseq,
                "elem": elem,
                "coord": np.array([x, y, z], dtype=np.float64),
            }
        )
    return atoms


def _parse_pdbqt_first_model_atoms(path: Path) -> list[dict[str, Any]]:
    atoms: list[dict[str, Any]] = []
    in_model = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("MODEL 1"):
            in_model = True
            continue
        if in_model and line.startswith("ENDMDL"):
            break
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        if len(line) < 54:
            continue
        atom_name = line[12:16].strip()
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        autodock_type = line[77:79].strip().upper() if len(line) >= 79 else ""
        elem = "".join(ch for ch in autodock_type if ch.isalpha())[:1].upper()
        if not elem:
            elem = "".join(ch for ch in atom_name if ch.isalpha())[:1].upper()
        if elem in {"H", "HD"} or autodock_type == "HD":
            continue
        atoms.append(
            {
                "name": atom_name,
                "elem": elem,
                "ad_type": autodock_type,
                "coord": np.array([x, y, z], dtype=np.float64),
            }
        )
    return atoms


def _identify_9j9d_anchor_residues(
    receptor_pdb: Path,
    ref_lig_pdb: Path,
    cutoff_angstrom: float = 3.6,
) -> tuple[list[dict[str, Any]], set[str]]:
    rec_atoms = _parse_pdb_atoms(receptor_pdb)
    ref_atoms = _parse_pdb_atoms(ref_lig_pdb)
    rec_polar = [a for a in rec_atoms if a["elem"] in {"N", "O"}]
    ref_polar = [a for a in ref_atoms if a["elem"] in {"N", "O"}]
    anchors: set[str] = set()
    for rp in rec_polar:
        for lp in ref_polar:
            dist = float(np.linalg.norm(rp["coord"] - lp["coord"]))
            if dist <= cutoff_angstrom:
                anchors.add(f"{rp['resname']}{rp['resseq']}")
                break
    return rec_atoms, anchors


def _analyze_pose_contacts_and_exit_vector(
    pose_path: Path,
    rec_atoms: list[dict[str, Any]],
    anchor_residues: set[str],
    polar_cutoff: float = 3.6,
    burial_cutoff: float = 5.0,
) -> dict[str, Any]:
    if not pose_path.exists():
        return {
            "anchor_contacts": [],
            "has_hinge_contact": False,
            "best_exit_vector_atom": None,
            "exit_vector_burial_contacts": None,
            "protac_ready": False,
        }
    lig_atoms = _parse_pdbqt_first_model_atoms(pose_path)
    if not lig_atoms:
        return {
            "anchor_contacts": [],
            "has_hinge_contact": False,
            "best_exit_vector_atom": None,
            "exit_vector_burial_contacts": None,
            "protac_ready": False,
        }

    rec_coords = np.stack([a["coord"] for a in rec_atoms], axis=0)
    # 1. Polar contacts to 9J9D A1L30 anchor residues (hinge / catalytic Lys)
    contact_residues: set[str] = set()
    anchor_polar_indices = [
        i
        for i, a in enumerate(rec_atoms)
        if a["elem"] in {"N", "O"} and f"{a['resname']}{a['resseq']}" in anchor_residues
    ]
    if anchor_polar_indices:
        anc_coords = rec_coords[anchor_polar_indices]
        for la in lig_atoms:
            if la["elem"] not in {"N", "O"}:
                continue
            dists = np.linalg.norm(anc_coords - la["coord"], axis=1)
            for hit in np.where(dists <= polar_cutoff)[0]:
                ra = rec_atoms[anchor_polar_indices[int(hit)]]
                contact_residues.add(f"{ra['resname']}{ra['resseq']}")

    # 2. Solvent-exposed PROTAC exit-vector analysis (receptor heavy atoms within 5.0 A)
    best_atom: dict[str, Any] | None = None
    best_burial = 999999
    for la in lig_atoms:
        dists = np.linalg.norm(rec_coords - la["coord"], axis=1)
        burial = int(np.sum(dists <= burial_cutoff))
        if burial < best_burial:
            best_burial = burial
            best_atom = la

    return {
        "anchor_contacts": sorted(contact_residues),
        "has_hinge_contact": len(contact_residues) > 0,
        "best_exit_vector_atom": best_atom["name"] if best_atom is not None else None,
        "exit_vector_burial_contacts": best_burial if best_atom is not None else None,
        "protac_ready": bool(best_burial <= 12),
    }


def _check_pubchem_chembl_novelty(inchikey: str) -> dict[str, Any]:
    time.sleep(0.25)
    # PubChem PUG-REST: 404 means not found in PubChem
    in_pubchem: bool | None = None
    pubchem_cids: list[int] = []
    try:
        r_pc = requests.get(
            f"{PUBCHEM_REST}/compound/inchikey/{inchikey}/cids/JSON",
            headers=HTTP_HEADERS,
            timeout=20,
        )
        if r_pc.status_code == 404:
            in_pubchem = False
        elif r_pc.status_code == 200:
            cids = (r_pc.json().get("IdentifierList", {}) or {}).get("CID", [])
            pubchem_cids = [int(c) for c in cids]
            in_pubchem = len(pubchem_cids) > 0
    except Exception:  # noqa: BLE001
        in_pubchem = None

    time.sleep(0.20)
    in_chembl: bool | None = None
    chembl_ids: list[str] = []
    try:
        r_ch = requests.get(
            f"{CHEMBL_REST}/molecule.json",
            params={"molecule_structures__standard_inchi_key": inchikey},
            headers=HTTP_HEADERS,
            timeout=20,
        )
        if r_ch.status_code == 200:
            mols = r_ch.json().get("molecules", []) or []
            chembl_ids = [str(m.get("molecule_chembl_id", "")) for m in mols]
            in_chembl = len(chembl_ids) > 0
    except Exception:  # noqa: BLE001
        in_chembl = None

    return {
        "in_pubchem": in_pubchem,
        "pubchem_cids": pubchem_cids,
        "in_chembl": in_chembl,
        "chembl_ids": chembl_ids,
        "strictly_novel_public_dbs": (in_pubchem is False and in_chembl is False),
    }


def validate_candidates(
    corpus_path: Path = DEFAULT_DE_NOVO_DIR / "corpus.json",
    candidates_path: Path = DEFAULT_DE_NOVO_DIR / "rl_candidates.json",
    output_path: Path = DEFAULT_DE_NOVO_DIR / "validated_denovo_candidates.json",
    top_n_scaffolds: int = 20,
    top_n_novelty: int = 10,
) -> dict[str, Any]:
    console = Console()
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    rl_data = json.loads(candidates_path.read_text(encoding="utf-8"))
    known_inchikeys: set[str] = set(corpus["tgfbr1_known_inchikeys"])
    a1l30_ref = corpus["a1l30_reference"]

    # Pick top distinct Murcko scaffolds passing all hard filters & novelty cap
    selected: list[dict[str, Any]] = []
    seen_scaf: set[str] = set()
    for cand in rl_data["candidates"]:
        if not cand["passes_hard_filter"]:
            continue
        if cand["max_tanimoto_to_known"] >= 0.70:
            continue
        if cand["inchikey"] in known_inchikeys:
            continue
        scaf = cand["murcko_scaffold"]
        if scaf in seen_scaf:
            continue
        selected.append(cand)
        seen_scaf.add(scaf)
        if len(selected) >= top_n_scaffolds:
            break

    if not selected:
        raise RuntimeError("No novel alert-free scaffolds available for validation!")

    console.print(
        f"[bold cyan]1/3 Re-docking {len(selected)} unique de novo scaffolds into "
        "TGFBR1 (9J9D, exhaustiveness=32)...[/bold cyan]"
    )
    pose_dir = output_path.parent / "poses"
    smiles_list = [c["smiles"] for c in selected]
    pose_paths = [
        pose_dir / f"denovo_{i + 1:02d}_TGFBR1.pdbqt" for i in range(len(selected))
    ]
    affs_r1 = dock_smiles_batch(
        smiles_list,
        receptor_gene="TGFBR1",
        exhaustiveness=32,
        num_modes=9,
        max_workers=4,
        cpu_per_job=2,
        num_confs=5,
        seed=42,
        pose_paths=pose_paths,
        timeout_s=150,
    )

    console.print(
        f"[bold cyan]2/3 Counter-docking {len(selected)} scaffolds into "
        "TGFBR2 (5QIN, exhaustiveness=32)...[/bold cyan]"
    )
    affs_r2 = dock_smiles_batch(
        smiles_list,
        receptor_gene="TGFBR2",
        exhaustiveness=32,
        num_modes=9,
        max_workers=4,
        cpu_per_job=2,
        num_confs=5,
        seed=42,
        timeout_s=150,
    )

    # Identify 9J9D hinge/anchor residues from crystal complex
    tgfbr1_rec = load_receptor_config("TGFBR1")
    rec_atoms, anchor_residues = _identify_9j9d_anchor_residues(
        Path(tgfbr1_rec["clean_pdb_path"]),
        Path(tgfbr1_rec["ref_ligand_path"]),
    )
    console.print(f"    9J9D A1L30 anchor residues: {sorted(anchor_residues)}")

    validated: list[dict[str, Any]] = []
    for idx, (cand, r1, r2, ppath) in enumerate(
        zip(selected, affs_r1, affs_r2, pose_paths)
    ):
        if r1 is None or not math.isfinite(r1):
            continue
        le_r1 = -r1 / max(1, int(cand["heavy_atoms"]))
        delta_r1_r2 = (r1 - r2) if (r2 is not None and math.isfinite(r2)) else None
        struct = _analyze_pose_contacts_and_exit_vector(
            ppath, rec_atoms, anchor_residues
        )
        validated.append(
            {
                "initial_rank": idx + 1,
                "smiles": cand["smiles"],
                "inchikey": cand["inchikey"],
                "murcko_scaffold": cand["murcko_scaffold"],
                "source": cand.get("source", "mlx_rl"),
                "tgfbr1_vina32_kcal": round(r1, 3),
                "tgfbr2_vina32_kcal": round(r2, 3) if r2 is not None else None,
                "delta_tgfbr1_minus_tgfbr2": round(delta_r1_r2, 3)
                if delta_r1_r2 is not None
                else None,
                "ligand_efficiency_r1": round(le_r1, 4),
                "mw": cand["mw"],
                "heavy_atoms": cand["heavy_atoms"],
                "clogp": cand["clogp"],
                "tpsa": cand["tpsa"],
                "qed": cand["qed"],
                "sa_score": cand["sa_score"],
                "log_kp": cand["log_kp"],
                "log_bb": cand["log_bb"],
                "herg_risk_flag": cand["herg_risk_flag"],
                "pains_count": cand["pains_count"],
                "brenk_count": cand["brenk_count"],
                "max_tanimoto_to_known": cand["max_tanimoto_to_known"],
                "pose_path": str(ppath),
                "structure_analysis": struct,
                "public_novelty": None,
            }
        )

    validated.sort(key=lambda x: x["tgfbr1_vina32_kcal"])

    console.print(
        f"[bold cyan]3/3 Checking PubChem & ChEMBL novelty for top {min(top_n_novelty, len(validated))} leads...[/bold cyan]"
    )
    for rank, item in enumerate(validated, start=1):
        item["rank"] = rank
        if rank <= top_n_novelty:
            item["public_novelty"] = _check_pubchem_chembl_novelty(item["inchikey"])

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target": "TGFBR1 (PDB 9J9D, 1.337 A holo) / counter-target TGFBR2 (PDB 5QIN, 1.57 A holo)",
        "anchor_residues_9j9d": sorted(anchor_residues),
        "benchmarks": {
            "a1l30_crystal_ligand_kcal": a1l30_ref["tgfbr1_vina_affinity_kcal"],
            "a1l30_smiles": a1l30_ref["smiles"],
            "beraprost_repurposing_kcal": BERAPROST_TGFBR1_REF_KCAL,
        },
        "total_validated": len(validated),
        "leads": validated,
    }
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Summary table
    tbl = Table(
        title=f"Validated De Novo TGFBR1 Leads (Vina ex=32 | A1L30={a1l30_ref['tgfbr1_vina_affinity_kcal']}, Beraprost={BERAPROST_TGFBR1_REF_KCAL})"
    )
    tbl.add_column("#", justify="right")
    tbl.add_column("TGFBR1", justify="right", style="green")
    tbl.add_column("TGFBR2", justify="right")
    tbl.add_column("LE", justify="right")
    tbl.add_column("QED", justify="right")
    tbl.add_column("SA", justify="right")
    tbl.add_column("MaxTan", justify="right")
    tbl.add_column("Novel?", justify="center")
    tbl.add_column("Hinge", justify="center")
    tbl.add_column("SMILES", overflow="fold")
    for item in validated[:10]:
        nov = item["public_novelty"]
        if nov is None:
            nov_str = "—"
        elif nov["strictly_novel_public_dbs"]:
            nov_str = "[green]NEW[/green]"
        elif nov["in_pubchem"] is False:
            nov_str = "[green]no-PC[/green]"
        else:
            nov_str = "[yellow]known[/yellow]"
        sa_info = item["structure_analysis"]
        tbl.add_row(
            str(item["rank"]),
            f"{item['tgfbr1_vina32_kcal']:.2f}",
            f"{item['tgfbr2_vina32_kcal']:.2f}"
            if item["tgfbr2_vina32_kcal"] is not None
            else "—",
            f"{item['ligand_efficiency_r1']:.3f}",
            f"{item['qed']:.2f}",
            f"{item['sa_score']:.2f}",
            f"{item['max_tanimoto_to_known']:.2f}",
            nov_str,
            "Y" if sa_info["has_hinge_contact"] else "n",
            item["smiles"],
        )
    console.print(tbl)
    console.print(
        f"[bold green]Saved validated de novo leads to {output_path}[/bold green]"
    )
    return payload


def main() -> None:
    validate_candidates()


if __name__ == "__main__":
    main()
