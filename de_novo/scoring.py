from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from meeko import MoleculePreparation, PDBQTWriterLegacy  # type: ignore
from rdkit import Chem, DataStructs, RDConfig, RDLogger  # type: ignore
from rdkit.Chem import (  # type: ignore
    QED,
    AllChem,
    Descriptors,
    FilterCatalog,
    Lipinski,
    rdMolDescriptors,
)
from rdkit.Chem.Scaffolds import MurckoScaffold  # type: ignore

RDLogger.DisableLog("rdApp.*")

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRUCTURES_INDEX_PATH = (
    PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "docking" / "structures_index.json"
)
DEFAULT_DE_NOVO_DIR = PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "de_novo"
VINA_BIN = Path(sys.executable).parent / "vina"

ALLOWED_ATOMIC_NUMS = frozenset({1, 6, 7, 8, 9, 16, 17, 35})  # H,C,N,O,F,S,Cl,Br

_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)

_BRENK_PARAMS = FilterCatalog.FilterCatalogParams()
_BRENK_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
_BRENK_CATALOG = FilterCatalog.FilterCatalog(_BRENK_PARAMS)

_VINA_AFFINITY_RE = re.compile(r"^\s*1\s+(-?\d+\.\d+)\s+", re.MULTILINE)


def load_receptor_config(gene: str) -> dict[str, Any]:
    import json

    index = json.loads(STRUCTURES_INDEX_PATH.read_text(encoding="utf-8"))
    rec = index["receptors"].get(gene)
    if rec is None or rec.get("status") != "ok":
        raise RuntimeError(
            f"Receptor {gene} missing or not ready in {STRUCTURES_INDEX_PATH}"
        )
    return rec


def clean_canonical_smiles(raw_smiles: str) -> tuple[str, Chem.Mol] | None:
    """Parse, desalt (keep largest organic fragment), and canonicalize SMILES."""
    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return None
    mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    if mol.GetNumHeavyAtoms() == 0:
        return None
    # Reject disconnected, radicals, isotopes, or unsupported elements
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() not in ALLOWED_ATOMIC_NUMS:
            return None
        if atom.GetNumRadicalElectrons() > 0 or atom.GetIsotope() != 0:
            return None
    canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    # Re-parse canonical SMILES to guarantee round-trip validity
    clean_mol = Chem.MolFromSmiles(canon)
    if clean_mol is None:
        return None
    return canon, clean_mol


def compute_morgan_fp(mol: Chem.Mol) -> Any:
    return rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)


def max_tanimoto(fp: Any, ref_fps: list[Any]) -> float:
    if not ref_fps:
        return 0.0
    sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps)
    return float(max(sims)) if sims else 0.0


def evaluate_medchem_admet(smiles: str) -> dict[str, Any] | None:
    """Compute medchem, structural alerts, and ADMET proxy descriptors for a SMILES."""
    cleaned = clean_canonical_smiles(smiles)
    if cleaned is None:
        return None
    canon, mol = cleaned
    heavy = mol.GetNumHeavyAtoms()
    mw = Descriptors.MolWt(mol)
    clogp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    rot_bonds = Lipinski.NumRotatableBonds(mol)
    qed = float(QED.qed(mol))
    sa = float(sascorer.calculateScore(mol))
    inchikey = Chem.MolToInchiKey(mol)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)

    pains_hits = [e.GetDescription() for e in _PAINS_CATALOG.GetMatches(mol)]
    brenk_hits = [e.GetDescription() for e in _BRENK_CATALOG.GetMatches(mol)]

    ro5_violations = int(mw > 500) + int(clogp > 5) + int(hbd > 5) + int(hba > 10)
    veber_pass = (rot_bonds <= 10) and (tpsa <= 140)
    # Potts-Guy dermal permeability (cm/s log10) & Clark BBB proxy
    log_kp = -2.72 + 0.71 * clogp - 0.0061 * mw
    log_bb = 0.152 * clogp - 0.0148 * tpsa + 0.139
    # Simple basic-amine hERG liability proxy (basic tertiary/secondary amine + lipophilic)
    basic_amine_smarts = Chem.MolFromSmarts("[NX3;H1,H2,H0;!$(NC=O);!$(NS=O);!$(Nc)]")
    has_basic_amine = mol.HasSubstructMatch(basic_amine_smarts)
    herg_risk_flag = bool(has_basic_amine and clogp > 3.7)

    passes_hard_filter = (
        len(pains_hits) == 0
        and len(brenk_hits) == 0
        and 220.0 <= mw <= 500.0
        and 0.5 <= clogp <= 4.5
        and 35.0 <= tpsa <= 120.0
        and hbd <= 3
        and hba <= 9
        and rot_bonds <= 7
        and sa <= 5.0
    )

    return {
        "smiles": canon,
        "inchikey": inchikey,
        "murcko_scaffold": scaffold or canon,
        "heavy_atoms": int(heavy),
        "mw": round(float(mw), 2),
        "clogp": round(float(clogp), 3),
        "tpsa": round(float(tpsa), 2),
        "hbd": int(hbd),
        "hba": int(hba),
        "rot_bonds": int(rot_bonds),
        "qed": round(qed, 4),
        "sa_score": round(sa, 3),
        "pains_count": len(pains_hits),
        "brenk_count": len(brenk_hits),
        "pains_alerts": pains_hits,
        "brenk_alerts": brenk_hits,
        "ro5_violations": ro5_violations,
        "veber_pass": veber_pass,
        "log_kp": round(float(log_kp), 3),
        "log_bb": round(float(log_bb), 3),
        "herg_risk_flag": herg_risk_flag,
        "passes_hard_filter": passes_hard_filter,
    }


def _linear_ramp(val: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    return float(max(0.0, min(1.0, (val - low) / (high - low))))


def compute_mpo_reward(
    affinity_kcal: float | None,
    metrics: dict[str, Any],
    max_tanimoto_to_known: float,
) -> tuple[float, dict[str, float]]:
    """Multi-objective RL reward in [0, 1] balancing binding, QED, SA, ADMET, novelty."""
    if affinity_kcal is None:
        return 0.0, {
            "aff_score": 0.0,
            "le_score": 0.0,
            "qed_score": 0.0,
            "sa_score": 0.0,
            "admet_score": 0.0,
        }

    heavy = max(1, int(metrics["heavy_atoms"]))
    le = -affinity_kcal / heavy

    aff_score = _linear_ramp(-affinity_kcal, 7.0, 11.0)
    le_score = _linear_ramp(le, 0.25, 0.42)
    qed_score = float(metrics["qed"])
    sa_score = _linear_ramp(5.0 - float(metrics["sa_score"]), 0.0, 2.5)

    clogp = float(metrics["clogp"])
    tpsa = float(metrics["tpsa"])
    clogp_ok = (
        1.0
        if 1.5 <= clogp <= 3.8
        else max(0.0, 1.0 - 0.5 * min(abs(clogp - 1.5), abs(clogp - 3.8)))
    )
    tpsa_ok = (
        1.0
        if 45.0 <= tpsa <= 95.0
        else max(0.0, 1.0 - 0.025 * min(abs(tpsa - 45.0), abs(tpsa - 95.0)))
    )
    ro5_ok = 1.0 if metrics["ro5_violations"] == 0 else 0.3
    veber_ok = 1.0 if metrics["veber_pass"] else 0.4
    admet_score = 0.35 * clogp_ok + 0.35 * tpsa_ok + 0.15 * ro5_ok + 0.15 * veber_ok

    base_reward = (
        0.45 * aff_score
        + 0.10 * le_score
        + 0.15 * qed_score
        + 0.15 * sa_score
        + 0.15 * admet_score
    )

    if (not metrics["passes_hard_filter"]) or (max_tanimoto_to_known >= 0.70):
        reward = 0.15 * base_reward
    else:
        reward = base_reward

    return float(max(0.0, min(1.0, reward))), {
        "aff_score": round(aff_score, 4),
        "le_score": round(le_score, 4),
        "qed_score": round(qed_score, 4),
        "sa_reward_score": round(sa_score, 4),
        "admet_score": round(admet_score, 4),
        "ligand_efficiency": round(le, 4),
    }


def _smiles_to_pdbqt_string(
    smiles: str, num_confs: int = 1, seed: int = 42
) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(
            AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, num_confs), params=params)
        )
    if not cids:
        return None

    best_cid = cids[0]
    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        best_e = float("inf")
        for cid in cids:
            props = AllChem.MMFFGetMoleculeProperties(mol_h)
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=cid)
            if ff is None:
                continue
            ff.Minimize(maxIts=300)
            e = float(ff.CalcEnergy())
            if e < best_e:
                best_e = e
                best_cid = cid
    else:
        best_e = float("inf")
        for cid in cids:
            ff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
            if ff is None:
                continue
            ff.Minimize(maxIts=300)
            e = float(ff.CalcEnergy())
            if e < best_e:
                best_e = e
                best_cid = cid

    # Keep single lowest-energy conformer
    single = Chem.Mol(mol_h)
    single.RemoveAllConformers()
    conf = Chem.Conformer(mol_h.GetConformer(best_cid))
    single.AddConformer(conf, assignId=True)

    preparator = MoleculePreparation()
    mol_setups = preparator.prepare(single)
    if not mol_setups:
        return None
    pdbqt_str, is_ok, _ = PDBQTWriterLegacy.write_string(mol_setups[0])
    if not is_ok or "ROOT" not in pdbqt_str or "ENDROOT" not in pdbqt_str:
        return None
    return pdbqt_str


def _dock_one(
    smiles: str,
    receptor_pdbqt: str,
    box_center: list[float],
    box_size: list[float],
    exhaustiveness: int,
    num_modes: int,
    cpu_per_job: int,
    num_confs: int,
    seed: int,
    save_pose_path: Path | None,
    timeout_s: int,
) -> float | None:
    try:
        pdbqt_str = _smiles_to_pdbqt_string(smiles, num_confs=num_confs, seed=seed)
        if pdbqt_str is None:
            return None
        with tempfile.TemporaryDirectory(prefix="eleazar_vina_") as tmpdir:
            tmp = Path(tmpdir)
            lig_file = tmp / "lig.pdbqt"
            out_file = (
                save_pose_path if save_pose_path is not None else (tmp / "out.pdbqt")
            )
            lig_file.write_text(pdbqt_str, encoding="utf-8")
            cmd = [
                str(VINA_BIN),
                "--receptor",
                receptor_pdbqt,
                "--ligand",
                str(lig_file),
                "--center_x",
                str(box_center[0]),
                "--center_y",
                str(box_center[1]),
                "--center_z",
                str(box_center[2]),
                "--size_x",
                str(box_size[0]),
                "--size_y",
                str(box_size[1]),
                "--size_z",
                str(box_size[2]),
                "--exhaustiveness",
                str(exhaustiveness),
                "--num_modes",
                str(num_modes),
                "--cpu",
                str(cpu_per_job),
                "--seed",
                str(seed),
                "--out",
                str(out_file),
            ]
            if save_pose_path is not None:
                save_pose_path.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                return None
            match = _VINA_AFFINITY_RE.search(proc.stdout)
            if match is None:
                return None
            aff = float(match.group(1))
            if not np.isfinite(aff):
                return None
            return aff
    except Exception:  # noqa: BLE001
        return None


def dock_smiles_batch(
    smiles_list: list[str],
    receptor_gene: str = "TGFBR1",
    exhaustiveness: int = 4,
    num_modes: int = 3,
    max_workers: int = 4,
    cpu_per_job: int = 2,
    num_confs: int = 1,
    seed: int = 42,
    pose_paths: list[Path | None] | None = None,
    timeout_s: int = 90,
) -> list[float | None]:
    """Dock a batch of SMILES concurrently using local AutoDock Vina."""
    if not smiles_list:
        return []
    rec = load_receptor_config(receptor_gene)
    rec_pdbqt = str(rec["pdbqt_path"])
    box_center = [float(x) for x in rec["box_center"]]
    box_size = [float(x) for x in rec["box_size"]]
    paths = pose_paths if pose_paths is not None else [None] * len(smiles_list)

    def _run(idx_smi: tuple[int, str]) -> float | None:
        idx, smi = idx_smi
        return _dock_one(
            smiles=smi,
            receptor_pdbqt=rec_pdbqt,
            box_center=box_center,
            box_size=box_size,
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            cpu_per_job=cpu_per_job,
            num_confs=num_confs,
            seed=seed,
            save_pose_path=paths[idx],
            timeout_s=timeout_s,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_run, enumerate(smiles_list)))
