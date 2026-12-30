import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import gemmi  # type: ignore
import numpy as np  # type: ignore
import requests  # type: ignore
from meeko import MoleculePreparation, PDBQTWriterLegacy  # type: ignore
from rdkit import Chem  # type: ignore
from rdkit.Chem import AllChem  # type: ignore
from rich.console import Console  # type: ignore
from rich.table import Table  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = (
    PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "docking" / "docking_manifest.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "docking"

_STANDARD_AA: frozenset[str] = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    }
)

_BUFFER_ION_SOLVENT_IDS: frozenset[str] = frozenset(
    {
        "HOH",
        "DOD",
        "SO4",
        "PO4",
        "GOL",
        "EDO",
        "PEG",
        "PGE",
        "PG4",
        "1PE",
        "P6G",
        "DMS",
        "ACT",
        "ACE",
        "CL",
        "NA",
        "MG",
        "ZN",
        "CA",
        "K",
        "FE",
        "FE2",
        "MN",
        "CU",
        "NI",
        "CO",
        "BR",
        "IOD",
        "TRS",
        "MES",
        "EPE",
        "CIT",
        "MPD",
        "FMT",
        "UNX",
        "UNL",
        "NAG",
        "BMA",
        "MAN",
        "FUC",
        "NDG",
        "GLC",
        "GAL",
        "SIA",
        "BOG",
        "BGC",
        "LMT",
        "OLC",
        "CLR",
        "PLM",
        "MYR",
        "STE",
        "OLA",
        "TAR",
        "TLA",
        "MLA",
        "SUC",
        "TRE",
        "FLC",
        "IPA",
        "BME",
        "DTT",
        "NO3",
        "SCN",
        "ACY",
        "IMD",
        "NHE",
        "EGD",
        "MRD",
        "C8E",
        "LDA",
        "OCT",
        "DAO",
        "PC1",
        "PEF",
        "POP",
        "POE",
        "15P",
        "PE4",
        "PE8",
        "7PE",
        "DCX",
        "B3P",
        "41D",
        "12P",
        "BU1",
        "ACM",
        "AKR",
        "OAS",
        "HEZ",
        "PG0",
        "1PG",
        "P33",
        "2PE",
        "C10",
        "DMU",
        "LFA",
        "D10",
        "D12",
        "SOG",
        "BNG",
        "XYP",
        "N8E",
        "MLI",
        "PIP",
        "NDS",
        "NDB",
    }
)

_NON_DRUG_NAME_SUBSTRINGS: tuple[str, ...] = (
    "ethylene glycol",
    "phosphine oxide",
    "glucoside",
    "maltoside",
    "glucopyranose",
    "propane-1,3-diol",
    "protoporphyrin",
)

_MIN_CHAIN_RESIDUES_DEFAULT = 180
_MIN_CHAIN_RESIDUES_OVERRIDE: dict[str, int] = {
    "POU5F1": 120,
}

_COFACTOR_IDS: frozenset[str] = frozenset(
    {
        "HEM",
        "HEC",
        "FAD",
        "FMN",
        "NAD",
        "NAP",
        "NDP",
        "NAI",
        "ATP",
        "ADP",
        "AMP",
        "ANP",
        "ACP",
        "GTP",
        "GDP",
        "GNP",
        "GCP",
        "SAM",
        "SAH",
        "PLP",
        "TPP",
        "COA",
        "COH",
        "HEA",
        "HEB",
        "HDD",
        "FES",
        "SF4",
    }
)

_RCSB_GRAPHQL_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_entry_info {
      resolution_combined
    }
    exptl {
      method
    }
    polymer_entities {
      entity_poly {
        rcsb_sample_sequence_length
      }
      rcsb_polymer_entity_container_identifiers {
        auth_asym_ids
        reference_sequence_identifiers {
          database_name
          database_accession
        }
      }
    }
    nonpolymer_entities {
      nonpolymer_comp {
        chem_comp {
          id
          name
          formula_weight
        }
      }
      nonpolymer_entity_instances {
        rcsb_nonpolymer_entity_instance_container_identifiers {
          auth_asym_id
          auth_seq_id
        }
      }
    }
  }
}
"""


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()
    return slug or "compound"


def _make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "Eleazar-TxGNN-MLX-Docking/1.0"})
    return session


def _request_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    *,
    retries: int = 3,
    timeout: int = 45,
    **kwargs: Any,
) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = session.request(method, url, timeout=timeout, **kwargs)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = requests.HTTPError(
                    f"HTTP {resp.status_code} for {url}", response=resp
                )
                time.sleep(1.5 * (attempt + 1))
                continue
            return resp
        except requests.RequestException as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _valid_ligand_pdbqt(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    text = path.read_text(encoding="utf-8", errors="ignore")
    return "ROOT" in text and "ENDROOT" in text


def _valid_receptor_pdbqt(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 1000:
        return False
    text = path.read_text(encoding="utf-8", errors="ignore")
    return "ATOM " in text


def _prepare_ligand(
    session: requests.Session,
    drug_id: str,
    drug_name: str,
    ligands_dir: Path,
    *,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    slug = _slugify(drug_name)
    sdf_path = ligands_dir / f"{drug_id}_{slug}.sdf"
    pdbqt_path = ligands_dir / f"{drug_id}_{slug}.pdbqt"
    meta_path = ligands_dir / f"{drug_id}_{slug}.json"

    if not force and _valid_ligand_pdbqt(pdbqt_path) and meta_path.exists():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if cached.get("status") == "ok" and cached.get("smiles"):
            cached["cached"] = True
            return cached

    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{quote(drug_name)}/property/"
        "IsomericSMILES,CanonicalSMILES,MolecularWeight,MolecularFormula,InChIKey/JSON"
    )
    resp = _request_with_retry(session, "GET", url)
    resp.raise_for_status()
    payload = resp.json()
    props_list = payload.get("PropertyTable", {}).get("Properties", [])
    if not props_list:
        raise ValueError(f"No PubChem properties returned for {drug_name!r}")

    props = props_list[0]
    raw_smiles = (
        props.get("IsomericSMILES")
        or props.get("SMILES")
        or props.get("CanonicalSMILES")
        or props.get("ConnectivitySMILES")
        or ""
    )
    if not raw_smiles:
        raise ValueError(f"Empty SMILES returned by PubChem for {drug_name!r}")

    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES {raw_smiles!r} for {drug_name}")

    desalted = False
    if "." in raw_smiles:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        desalted = True

    clean_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
    mol_h = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    embed_rc = AllChem.EmbedMolecule(mol_h, params)
    if embed_rc != 0:
        embed_rc = AllChem.EmbedMolecule(mol_h, randomSeed=seed, useRandomCoords=True)
    if embed_rc != 0:
        raise RuntimeError(f"RDKit 3D embedding failed for {drug_name}")

    opt_method = "MMFF94"
    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        rc = AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
        if rc == -1:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)
            opt_method = "UFF"
    else:
        AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)
        opt_method = "UFF"

    mol_h.SetProp("_Name", f"{drug_id}_{drug_name}")
    mol_h.SetProp("DrugBank_ID", drug_id)
    mol_h.SetProp("SMILES", clean_smiles)
    writer = Chem.SDWriter(str(sdf_path))
    writer.write(mol_h)
    writer.close()

    preparator = MoleculePreparation()
    mol_setups = preparator.prepare(mol_h)
    if not mol_setups:
        raise RuntimeError(f"Meeko returned no setups for {drug_name}")
    pdbqt_str, is_ok, err_msg = PDBQTWriterLegacy.write_string(mol_setups[0])
    if not is_ok or "ROOT" not in pdbqt_str or "ENDROOT" not in pdbqt_str:
        raise RuntimeError(f"Meeko PDBQT write failed for {drug_name}: {err_msg}")

    pdbqt_path.write_text(pdbqt_str, encoding="utf-8")

    result: dict[str, Any] = {
        "drug_id": drug_id,
        "drug_name": drug_name,
        "status": "ok",
        "cached": False,
        "pubchem_cid": props.get("CID"),
        "smiles": clean_smiles,
        "raw_smiles": raw_smiles,
        "desalted": desalted,
        "molecular_formula": props.get("MolecularFormula"),
        "molecular_weight": float(props["MolecularWeight"])
        if props.get("MolecularWeight") is not None
        else None,
        "inchikey": props.get("InChIKey"),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "opt_method": opt_method,
        "sdf_path": str(sdf_path),
        "pdbqt_path": str(pdbqt_path),
        "pdbqt_bytes": int(pdbqt_path.stat().st_size),
    }
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _lookup_uniprot(session: requests.Session, gene: str) -> dict[str, Any]:
    url = (
        "https://rest.uniprot.org/uniprotkb/search"
        f"?query=gene_exact:{quote(gene)}+AND+organism_id:9606+AND+reviewed:true"
        "&format=json&size=1"
    )
    resp = _request_with_retry(session, "GET", url)
    resp.raise_for_status()
    results = resp.json().get("results", [])
    if not results:
        raise ValueError(f"No reviewed human UniProt entry found for {gene}")

    entry = results[0]
    uniprot_id = str(entry["primaryAccession"])
    protein_name = (
        entry.get("proteinDescription", {})
        .get("recommendedName", {})
        .get("fullName", {})
        .get("value", "")
    )
    site_positions: set[int] = set()
    for feat in entry.get("features", []):
        if feat.get("type") not in ("Active site", "Binding site"):
            continue
        loc = feat.get("location", {})
        start = loc.get("start", {}).get("value")
        end = loc.get("end", {}).get("value")
        if isinstance(start, int) and isinstance(end, int) and 0 < end - start <= 10:
            site_positions.update(range(start, end + 1))
        elif isinstance(start, int):
            site_positions.add(start)

    return {
        "uniprot_id": uniprot_id,
        "protein_name": protein_name,
        "active_site_positions": sorted(site_positions),
    }


def _search_rcsb_candidates(
    session: requests.Session,
    uniprot_id: str,
    *,
    min_residues: int = _MIN_CHAIN_RESIDUES_DEFAULT,
) -> list[dict[str, Any]]:
    search_url = "https://search.rcsb.org/rcsbsearch/v2/query"
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": (
                            "rcsb_polymer_entity_container_identifiers."
                            "reference_sequence_identifiers.database_accession"
                        ),
                        "operator": "exact_match",
                        "value": uniprot_id,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": 3.5,
                    },
                },
            ],
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": 50},
            "sort": [
                {
                    "sort_by": "rcsb_entry_info.resolution_combined",
                    "direction": "asc",
                }
            ],
        },
    }
    resp = _request_with_retry(session, "POST", search_url, json=query)
    if resp.status_code == 204:
        return []
    resp.raise_for_status()
    hits = resp.json().get("result_set", [])
    pdb_ids = [str(h["identifier"]) for h in hits if h.get("identifier")]
    if not pdb_ids:
        return []

    gql_resp = _request_with_retry(
        session,
        "POST",
        "https://data.rcsb.org/graphql",
        json={"query": _RCSB_GRAPHQL_QUERY, "variables": {"ids": pdb_ids}},
    )
    gql_resp.raise_for_status()
    entries = gql_resp.json().get("data", {}).get("entries", []) or []

    ranked: list[dict[str, Any]] = []
    for entry in entries:
        pdb_id = entry.get("rcsb_id")
        if not pdb_id:
            continue
        res_list = entry.get("rcsb_entry_info", {}).get("resolution_combined") or []
        res = float(res_list[0]) if res_list else 9.9
        exptl = entry.get("exptl") or []
        method = str(exptl[0].get("method", "")) if exptl else ""

        target_chains: list[str] = []
        target_seq_len = 0
        for pe in entry.get("polymer_entities") or []:
            ids_block = pe.get("rcsb_polymer_entity_container_identifiers") or {}
            refs = ids_block.get("reference_sequence_identifiers") or []
            if not any(r.get("database_accession") == uniprot_id for r in refs):
                continue
            seq_len = int(
                (pe.get("entity_poly") or {}).get("rcsb_sample_sequence_length") or 0
            )
            if seq_len < min_residues:
                continue
            target_seq_len = max(target_seq_len, seq_len)
            for cid in ids_block.get("auth_asym_ids") or []:
                if cid not in target_chains:
                    target_chains.append(str(cid))
        if not target_chains:
            continue

        holo_ligands: list[dict[str, Any]] = []
        cofactors: list[dict[str, Any]] = []
        for ne in entry.get("nonpolymer_entities") or []:
            cc = (ne.get("nonpolymer_comp") or {}).get("chem_comp") or {}
            comp_id = str(cc.get("id", "")).upper()
            comp_name = str(cc.get("name", ""))
            comp_name_lower = comp_name.lower()
            fw_raw = cc.get("formula_weight")
            fw = float(fw_raw) if fw_raw is not None else 0.0
            if not comp_id or comp_id in _BUFFER_ION_SOLVENT_IDS:
                continue
            if any(sub in comp_name_lower for sub in _NON_DRUG_NAME_SUBSTRINGS):
                continue
            lig_info = {
                "comp_id": comp_id,
                "name": comp_name,
                "formula_weight": fw,
            }
            if comp_id in _COFACTOR_IDS:
                cofactors.append(lig_info)
            elif 140.0 <= fw <= 900.0:
                holo_ligands.append(lig_info)

        if holo_ligands and res <= 3.2:
            tier = 1
            source = "RCSB_HOLO"
        elif cofactors and res <= 3.5:
            tier = 2
            source = "RCSB_COFACTOR"
        elif res <= 3.2:
            tier = 3
            source = "RCSB_APO"
        else:
            continue

        ranked.append(
            {
                "tier": tier,
                "source": source,
                "pdb_id": str(pdb_id),
                "resolution": res,
                "method": method,
                "seq_length": target_seq_len,
                "target_chain": target_chains[0],
                "target_chains": target_chains,
                "holo_ligands": holo_ligands,
                "cofactors": cofactors,
            }
        )

    ranked.sort(key=lambda c: (c["tier"], c["resolution"]))
    return ranked


def _fetch_alphafold_url(session: requests.Session, uniprot_id: str) -> str:
    url = f"https://alphafold.ebi.ac.uk/api/prediction/{quote(uniprot_id)}"
    resp = _request_with_retry(session, "GET", url)
    resp.raise_for_status()
    entries = resp.json()
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"No AlphaFold prediction found for {uniprot_id}")
    pdb_url = str(entries[0].get("pdbUrl", ""))
    if not pdb_url:
        raise ValueError(f"AlphaFold API returned empty pdbUrl for {uniprot_id}")
    return pdb_url


def _is_primary_altloc(altloc: str) -> bool:
    return altloc in ("\x00", " ", "A")


def _extract_heavy_coords(residue: gemmi.Residue) -> np.ndarray:
    coords: list[list[float]] = []
    for atom in residue:
        if not _is_primary_altloc(atom.altloc):
            continue
        if atom.element.name == "H":
            continue
        coords.append([float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)])
    return (
        np.asarray(coords, dtype=np.float64)
        if coords
        else np.empty((0, 3), dtype=np.float64)
    )


def _min_distance(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return float("inf")
    diffs = a[:, None, :] - b[None, :, :]
    dists_sq = np.sum(diffs * diffs, axis=-1)
    return float(np.sqrt(np.min(dists_sq)))


def _select_target_chain(
    model: gemmi.Model,
    preferred_chain: str | None,
) -> gemmi.Chain:
    if preferred_chain is not None:
        for chain in model:
            if chain.name == preferred_chain:
                return chain
    best_chain = None
    best_count = -1
    for chain in model:
        aa_count = sum(1 for res in chain if res.name in _STANDARD_AA)
        if aa_count > best_count:
            best_count = aa_count
            best_chain = chain
    if best_chain is None or best_count <= 0:
        raise ValueError("No valid protein chain found in structure")
    return best_chain


def _clean_structure_and_box(
    raw_path: Path,
    clean_pdb_path: Path,
    ref_ligand_path: Path,
    *,
    source: str,
    preferred_chain: str | None,
    candidate_ligand_ids: list[str],
    candidate_ligand_names: dict[str, str],
    active_site_positions: list[int],
) -> dict[str, Any]:
    st = gemmi.read_structure(str(raw_path))
    if len(st) == 0:
        raise ValueError(f"Structure {raw_path} has no models")
    model = st[0]
    chain = _select_target_chain(model, preferred_chain)

    # Build clean single-chain protein structure (standard 20 AA, single altloc)
    clean_st = gemmi.Structure()
    clean_st.name = st.name or clean_pdb_path.stem
    clean_model = gemmi.Model("1")
    clean_chain = gemmi.Chain(chain.name or "A")

    protein_heavy_coords: list[list[float]] = []
    all_ca_coords: list[list[float]] = []
    high_conf_ca_coords: list[list[float]] = []
    active_site_ca_coords: list[list[float]] = []
    residue_nums: list[int] = []
    active_set = set(active_site_positions)

    for res in chain:
        if res.name not in _STANDARD_AA:
            continue
        new_res = gemmi.Residue()
        new_res.name = res.name
        new_res.seqid = gemmi.SeqId(res.seqid.num, " ")
        new_res.entity_type = gemmi.EntityType.Polymer
        for atom in res:
            if not _is_primary_altloc(atom.altloc):
                continue
            if atom.element.name == "H":
                continue
            new_atom = gemmi.Atom()
            new_atom.name = atom.name
            new_atom.element = atom.element
            new_atom.pos = atom.pos
            new_atom.occ = float(atom.occ)
            new_atom.b_iso = float(atom.b_iso)
            new_atom.altloc = "\x00"
            new_res.add_atom(new_atom)
            xyz = [float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)]
            protein_heavy_coords.append(xyz)
            if atom.name == "CA":
                all_ca_coords.append(xyz)
                if float(atom.b_iso) >= 70.0:
                    high_conf_ca_coords.append(xyz)
                if res.seqid.num in active_set:
                    active_site_ca_coords.append(xyz)
        if len(new_res) > 0:
            clean_chain.add_residue(new_res)
            residue_nums.append(int(res.seqid.num))

    if len(clean_chain) == 0:
        raise ValueError(f"Cleaned chain is empty for {raw_path}")

    clean_model.add_chain(clean_chain)
    clean_st.add_model(clean_model)
    clean_st.write_pdb(str(clean_pdb_path))

    prot_arr = np.asarray(protein_heavy_coords, dtype=np.float64)

    # Try extracting closest co-crystallized ligand / cofactor pocket box
    best_lig: tuple[float, gemmi.Residue, np.ndarray] | None = None
    cand_set = {c.upper() for c in candidate_ligand_ids}
    if source in ("RCSB_HOLO", "RCSB_COFACTOR") and cand_set:
        for ch in model:
            for res in ch:
                if res.name in _STANDARD_AA or res.name in _BUFFER_ION_SOLVENT_IDS:
                    continue
                if res.name.upper() not in cand_set:
                    continue
                l_coords = _extract_heavy_coords(res)
                if l_coords.shape[0] < 5:
                    continue
                dist = _min_distance(l_coords, prot_arr)
                if dist <= 5.0 and (best_lig is None or dist < best_lig[0]):
                    best_lig = (dist, res, l_coords)

    ref_lig_comp_id: str | None = None
    ref_lig_name: str | None = None
    ref_lig_saved: str | None = None
    if best_lig is not None:
        _, lig_res, lig_coords = best_lig
        lig_st = gemmi.Structure()
        lig_st.name = f"REF_{lig_res.name}"
        lig_model = gemmi.Model("1")
        lig_chain = gemmi.Chain("L")
        new_lig = gemmi.Residue()
        new_lig.name = lig_res.name
        new_lig.seqid = gemmi.SeqId(1, " ")
        new_lig.het_flag = "H"
        for atom in lig_res:
            if not _is_primary_altloc(atom.altloc) or atom.element.name == "H":
                continue
            na = gemmi.Atom()
            na.name = atom.name
            na.element = atom.element
            na.pos = atom.pos
            na.occ = float(atom.occ)
            na.b_iso = float(atom.b_iso)
            na.altloc = "\x00"
            new_lig.add_atom(na)
        lig_chain.add_residue(new_lig)
        lig_model.add_chain(lig_chain)
        lig_st.add_model(lig_model)
        lig_st.write_pdb(str(ref_ligand_path))

        center = np.mean(lig_coords, axis=0)
        size = np.clip(np.ptp(lig_coords, axis=0) + 10.0, 20.0, 30.0)
        box_source = f"ref_ligand:{lig_res.name}"
        ref_lig_comp_id = str(lig_res.name)
        ref_lig_name = candidate_ligand_names.get(ref_lig_comp_id.upper(), "")
        ref_lig_saved = str(ref_ligand_path)
    elif active_site_ca_coords:
        site_arr = np.asarray(active_site_ca_coords, dtype=np.float64)
        center = np.mean(site_arr, axis=0)
        size = np.clip(np.ptp(site_arr, axis=0) + 12.0, 22.0, 30.0)
        box_source = "uniprot_active_site"
    else:
        if source == "ALPHAFOLD" and high_conf_ca_coords:
            ca_arr = np.asarray(high_conf_ca_coords, dtype=np.float64)
            box_source = "alphafold_plddt70_centroid"
        else:
            ca_arr = np.asarray(all_ca_coords, dtype=np.float64)
            box_source = "protein_centroid"
        center = np.mean(ca_arr, axis=0)
        size = np.array([26.0, 26.0, 26.0], dtype=np.float64)

    return {
        "chain_id": clean_chain.name,
        "num_residues": len(clean_chain),
        "residue_range": [min(residue_nums), max(residue_nums)],
        "active_site_hits": len(active_site_ca_coords),
        "box_source": box_source,
        "box_center": [round(float(x), 3) for x in center.tolist()],
        "box_size": [round(float(x), 3) for x in size.tolist()],
        "ref_ligand_id": ref_lig_comp_id,
        "ref_ligand_name": ref_lig_name,
        "ref_ligand_path": ref_lig_saved,
    }


def _protonate_and_convert_receptor(
    clean_pdb: Path,
    protonated_pdb: Path,
    protonated_pqr: Path,
    receptor_basename: Path,
) -> str:
    bin_dir = Path(sys.executable).parent
    pdb2pqr_bin = str(bin_dir / "pdb2pqr")
    mk_rec_bin = str(bin_dir / "mk_prepare_receptor.py")
    pdbqt_path = receptor_basename.with_suffix(".pdbqt")

    if pdbqt_path.exists():
        pdbqt_path.unlink()

    p2p_cmd = [
        pdb2pqr_bin,
        "--ff=AMBER",
        "--titration-state-method=propka",
        "--with-ph=7.4",
        "--keep-chain",
        "--drop-water",
        "--nodebump",
        "--whitespace",
        "--pdb-output",
        str(protonated_pdb),
        str(clean_pdb),
        str(protonated_pqr),
    ]
    p2p_proc = subprocess.run(p2p_cmd, capture_output=True, text=True, timeout=180)
    if (
        p2p_proc.returncode != 0
        or not protonated_pqr.exists()
        or not protonated_pdb.exists()
    ):
        raise RuntimeError(
            f"pdb2pqr failed (rc={p2p_proc.returncode}): {p2p_proc.stderr[-400:]}"
        )

    # First attempt: --read_pqr
    mk_pqr_cmd = [
        mk_rec_bin,
        "--read_pqr",
        str(protonated_pqr),
        "--config_preset",
        "vina",
        "-o",
        str(receptor_basename),
        "-p",
        "-x",
    ]
    mk_proc = subprocess.run(mk_pqr_cmd, capture_output=True, text=True, timeout=180)
    if mk_proc.returncode == 0 and _valid_receptor_pdbqt(pdbqt_path):
        return "pdb2pqr_pqr"

    # Fallback: --read_pdb on protonated PDB
    if pdbqt_path.exists():
        pdbqt_path.unlink()
    mk_pdb_cmd = [
        mk_rec_bin,
        "--read_pdb",
        str(protonated_pdb),
        "--config_preset",
        "vina",
        "--default_altloc",
        "A",
        "-o",
        str(receptor_basename),
        "-p",
        "-x",
    ]
    mk_proc2 = subprocess.run(mk_pdb_cmd, capture_output=True, text=True, timeout=180)
    if mk_proc2.returncode == 0 and _valid_receptor_pdbqt(pdbqt_path):
        return "pdb2pqr_pdb"

    raise RuntimeError(
        "mk_prepare_receptor.py failed for both PQR and PDB: "
        f"PQR={mk_proc.stderr[-250:].strip()} | PDB={mk_proc2.stderr[-250:].strip()}"
    )


def _prepare_receptor(
    session: requests.Session,
    gene: str,
    receptors_dir: Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    raw_dir = receptors_dir / "raw"
    clean_dir = receptors_dir / "clean"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    pdbqt_path = receptors_dir / f"{gene}.pdbqt"
    meta_path = receptors_dir / f"{gene}.json"
    if not force and _valid_receptor_pdbqt(pdbqt_path) and meta_path.exists():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if cached.get("status") == "ok" and cached.get("box_center"):
            cached["cached"] = True
            return cached

    uniprot = _lookup_uniprot(session, gene)
    uniprot_id = uniprot["uniprot_id"]
    site_positions = uniprot["active_site_positions"]
    min_residues = _MIN_CHAIN_RESIDUES_OVERRIDE.get(gene, _MIN_CHAIN_RESIDUES_DEFAULT)

    candidates = _search_rcsb_candidates(
        session,
        uniprot_id,
        min_residues=min_residues,
    )
    attempt_errors: list[str] = []

    for cand in candidates[:8]:
        pdb_id = cand["pdb_id"]
        source = cand["source"]
        raw_path = raw_dir / f"{gene}_{pdb_id}.cif"
        clean_pdb = clean_dir / f"{gene}_clean.pdb"
        ref_lig = clean_dir / f"{gene}_ref_ligand.pdb"
        prot_pdb = clean_dir / f"{gene}_protonated.pdb"
        prot_pqr = clean_dir / f"{gene}_protonated.pqr"

        try:
            if force or not raw_path.exists() or raw_path.stat().st_size < 1000:
                cif_url = f"https://files.rcsb.org/download/{pdb_id}.cif"
                resp = _request_with_retry(session, "GET", cif_url, timeout=60)
                resp.raise_for_status()
                raw_path.write_bytes(resp.content)

            cand_ligs = (
                cand["holo_ligands"] if source == "RCSB_HOLO" else cand["cofactors"]
            )
            cand_lig_ids = [x["comp_id"] for x in cand_ligs]
            cand_lig_names = {x["comp_id"].upper(): x["name"] for x in cand_ligs}
            box_info = _clean_structure_and_box(
                raw_path,
                clean_pdb,
                ref_lig,
                source=source,
                preferred_chain=cand["target_chain"],
                candidate_ligand_ids=cand_lig_ids,
                candidate_ligand_names=cand_lig_names,
                active_site_positions=site_positions,
            )
            if box_info["num_residues"] < min_residues:
                raise ValueError(
                    f"chain too short ({box_info['num_residues']} < {min_residues} aa)"
                )
            if site_positions and box_info["active_site_hits"] < 1:
                raise ValueError(
                    "chain does not cover any UniProt active/binding site residue"
                )
            if source == "RCSB_HOLO" and box_info["ref_ligand_id"] is None:
                raise ValueError("no non-buffer holo ligand within 5.0 A of chain")

            prep_mode = _protonate_and_convert_receptor(
                clean_pdb,
                prot_pdb,
                prot_pqr,
                receptors_dir / gene,
            )
            result: dict[str, Any] = {
                "gene": gene,
                "status": "ok",
                "cached": False,
                "uniprot_id": uniprot_id,
                "protein_name": uniprot["protein_name"],
                "source": source,
                "pdb_id": pdb_id,
                "resolution": cand["resolution"],
                "method": cand["method"],
                "prep_mode": prep_mode,
                "raw_path": str(raw_path),
                "clean_pdb_path": str(clean_pdb),
                "protonated_pdb_path": str(prot_pdb),
                "protonated_pqr_path": str(prot_pqr),
                "pdbqt_path": str(pdbqt_path),
                "pdbqt_bytes": int(pdbqt_path.stat().st_size),
                "rcsb_fallbacks": attempt_errors,
                **box_info,
            }
            meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            return result
        except Exception as exc:
            attempt_errors.append(f"{pdb_id} ({source}): {exc}")

    # Fallback: AlphaFold DB
    af_url = _fetch_alphafold_url(session, uniprot_id)
    af_raw = raw_dir / f"{gene}_AF_{uniprot_id}.pdb"
    clean_pdb = clean_dir / f"{gene}_clean.pdb"
    ref_lig = clean_dir / f"{gene}_ref_ligand.pdb"
    prot_pdb = clean_dir / f"{gene}_protonated.pdb"
    prot_pqr = clean_dir / f"{gene}_protonated.pqr"

    if force or not af_raw.exists() or af_raw.stat().st_size < 1000:
        resp = _request_with_retry(session, "GET", af_url, timeout=60)
        resp.raise_for_status()
        af_raw.write_bytes(resp.content)

    box_info = _clean_structure_and_box(
        af_raw,
        clean_pdb,
        ref_lig,
        source="ALPHAFOLD",
        preferred_chain="A",
        candidate_ligand_ids=[],
        candidate_ligand_names={},
        active_site_positions=site_positions,
    )
    prep_mode = _protonate_and_convert_receptor(
        clean_pdb,
        prot_pdb,
        prot_pqr,
        receptors_dir / gene,
    )
    result = {
        "gene": gene,
        "status": "ok",
        "cached": False,
        "uniprot_id": uniprot_id,
        "protein_name": uniprot["protein_name"],
        "source": "ALPHAFOLD",
        "pdb_id": f"AF-{uniprot_id}",
        "resolution": None,
        "method": "ALPHAFOLD",
        "prep_mode": prep_mode,
        "raw_path": str(af_raw),
        "clean_pdb_path": str(clean_pdb),
        "protonated_pdb_path": str(prot_pdb),
        "protonated_pqr_path": str(prot_pqr),
        "pdbqt_path": str(pdbqt_path),
        "pdbqt_bytes": int(pdbqt_path.stat().st_size),
        "rcsb_fallbacks": attempt_errors,
        **box_info,
    }
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch, clean, protonate, and prepare PDBQT structures and pocket boxes "
            "for Eleazar docking candidates and receptors."
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--genes",
        nargs="*",
        default=None,
        help="Optional subset of receptor genes to re-prepare (preserves cached ligands and other receptors).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    console = Console()
    t0 = time.perf_counter()

    if not args.manifest.exists():
        console.print(f"[red]Manifest not found: {args.manifest}[/red]")
        sys.exit(1)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    unique_drugs: list[dict[str, str]] = manifest["unique_drugs"]
    unique_receptors: list[dict[str, Any]] = manifest["unique_receptors"]

    ligands_dir: Path = args.output_dir / "ligands"
    receptors_dir: Path = args.output_dir / "receptors"
    ligands_dir.mkdir(parents=True, exist_ok=True)
    receptors_dir.mkdir(parents=True, exist_ok=True)

    session = _make_session()

    target_genes = {g.upper() for g in args.genes} if args.genes else None
    index_path = args.output_dir / "structures_index.json"
    existing_index: dict[str, Any] = {}
    if index_path.exists():
        existing_index = json.loads(index_path.read_text(encoding="utf-8"))

    console.print(
        f"[bold cyan]Preparing {len(unique_drugs)} ligands and "
        f"{len(unique_receptors)} receptors"
        + (f" (refreshing genes: {sorted(target_genes)})" if target_genes else "")
        + "...[/bold cyan]"
    )

    ligands_out: dict[str, dict[str, Any]] = {}
    for d in unique_drugs:
        drug_id = str(d["drug_id"])
        drug_name = str(d["drug_name"])
        if target_genes is not None:
            cached_lig = existing_index.get("ligands", {}).get(drug_id)
            if cached_lig and cached_lig.get("status") == "ok":
                ligands_out[drug_id] = cached_lig | {"cached": True}
                console.print(f"  [green][LIGAND kept][/green] {drug_id} {drug_name}")
                continue
        try:
            res = _prepare_ligand(
                session,
                drug_id,
                drug_name,
                ligands_dir,
                seed=args.seed,
                force=args.force,
            )
            tag = "cached" if res.get("cached") else "prepared"
            console.print(f"  [green][LIGAND {tag}][/green] {drug_id} {drug_name}")
            ligands_out[drug_id] = res
        except Exception as exc:
            console.print(f"  [red][LIGAND FAILED][/red] {drug_id} {drug_name}: {exc}")
            ligands_out[drug_id] = {
                "drug_id": drug_id,
                "drug_name": drug_name,
                "status": "failed",
                "error": str(exc),
            }

    receptors_out: dict[str, dict[str, Any]] = {}
    for r in unique_receptors:
        gene = str(r["gene"])
        if target_genes is not None and gene.upper() not in target_genes:
            cached_rec = existing_index.get("receptors", {}).get(gene)
            if cached_rec and cached_rec.get("status") == "ok":
                receptors_out[gene] = cached_rec | {"cached": True}
                console.print(
                    f"  [green][RECEPTOR kept][/green] {gene} -> "
                    f"{cached_rec['source']} ({cached_rec['pdb_id']})"
                )
                continue
        try:
            res = _prepare_receptor(
                session,
                gene,
                receptors_dir,
                force=args.force
                and (target_genes is None or gene.upper() in target_genes),
            )
            tag = "cached" if res.get("cached") else "prepared"
            console.print(
                f"  [green][RECEPTOR {tag}][/green] {gene} -> "
                f"{res['source']} ({res['pdb_id']}, {res['num_residues']}aa, "
                f"box={res['box_source']})"
            )
            receptors_out[gene] = res
        except Exception as exc:
            console.print(f"  [red][RECEPTOR FAILED][/red] {gene}: {exc}")
            receptors_out[gene] = {
                "gene": gene,
                "status": "failed",
                "error": str(exc),
            }

    lig_ok = sum(1 for v in ligands_out.values() if v.get("status") == "ok")
    rec_ok = sum(1 for v in receptors_out.values() if v.get("status") == "ok")
    source_counts: dict[str, int] = {}
    for v in receptors_out.values():
        if v.get("status") == "ok":
            src = str(v["source"])
            source_counts[src] = source_counts.get(src, 0) + 1

    lig_table = Table(
        title=f"Prepared Ligands ({lig_ok}/{len(unique_drugs)})",
        header_style="bold magenta",
    )
    lig_table.add_column("DrugBank", style="dim")
    lig_table.add_column("Name", style="bold white")
    lig_table.add_column("Formula", style="cyan")
    lig_table.add_column("MW", justify="right")
    lig_table.add_column("HA", justify="right")
    lig_table.add_column("Opt", style="yellow")
    lig_table.add_column("PDBQT B", justify="right", style="green")
    lig_table.add_column("Status")
    for drug_id, v in ligands_out.items():
        if v.get("status") == "ok":
            mw_str = (
                f"{v['molecular_weight']:.1f}"
                if v.get("molecular_weight") is not None
                else "-"
            )
            lig_table.add_row(
                drug_id,
                str(v["drug_name"]),
                str(v.get("molecular_formula") or "-"),
                mw_str,
                str(v.get("heavy_atoms", "-")),
                str(v.get("opt_method", "-")),
                str(v.get("pdbqt_bytes", "-")),
                "[green]ok[/green]",
            )
        else:
            lig_table.add_row(
                drug_id,
                str(v["drug_name"]),
                "-",
                "-",
                "-",
                "-",
                "-",
                f"[red]failed[/red]: {v.get('error', '')[:40]}",
            )
    console.print(lig_table)

    rec_table = Table(
        title=f"Prepared Receptors & Pocket Boxes ({rec_ok}/{len(unique_receptors)})",
        header_style="bold cyan",
    )
    rec_table.add_column("Gene", style="bold white")
    rec_table.add_column("UniProt", style="dim")
    rec_table.add_column("Source", style="yellow")
    rec_table.add_column("Structure", style="white")
    rec_table.add_column("Res (A)", justify="right")
    rec_table.add_column("Box Source", style="cyan")
    rec_table.add_column("Box Size", style="dim")
    rec_table.add_column("PDBQT B", justify="right", style="green")
    rec_table.add_column("Status")
    for gene, v in receptors_out.items():
        if v.get("status") == "ok":
            res_str = (
                f"{v['resolution']:.2f}" if v.get("resolution") is not None else "-"
            )
            sz_str = "x".join(f"{x:.0f}" for x in v["box_size"])
            rec_table.add_row(
                gene,
                str(v.get("uniprot_id", "-")),
                str(v.get("source", "-")),
                str(v.get("pdb_id", "-")),
                res_str,
                str(v.get("box_source", "-")),
                sz_str,
                str(v.get("pdbqt_bytes", "-")),
                "[green]ok[/green]",
            )
        else:
            rec_table.add_row(
                gene,
                "-",
                "-",
                "-",
                "-",
                "-",
                "-",
                "-",
                f"[red]failed[/red]: {v.get('error', '')[:40]}",
            )
    console.print(rec_table)

    elapsed_s = time.perf_counter() - t0
    index_path = args.output_dir / "structures_index.json"
    index_payload: dict[str, Any] = {
        "manifest_path": str(args.manifest),
        "summary": {
            "ligands_ok": lig_ok,
            "ligands_total": len(unique_drugs),
            "receptors_ok": rec_ok,
            "receptors_total": len(unique_receptors),
            "receptor_sources": source_counts,
            "elapsed_seconds": elapsed_s,
        },
        "ligands": ligands_out,
        "receptors": receptors_out,
    }
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    console.print(
        f"[green]Saved structures index to {index_path} ({elapsed_s:.1f}s)[/green]"
    )

    if lig_ok != len(unique_drugs) or rec_ok != len(unique_receptors):
        sys.exit(1)


if __name__ == "__main__":
    main()
