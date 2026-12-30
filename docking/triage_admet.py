import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests  # type: ignore
from rdkit import Chem  # type: ignore
from rdkit.Chem import QED, Crippen, FilterCatalog, rdMolDescriptors  # type: ignore
from rich.console import Console  # type: ignore
from rich.table import Table  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VINA_RESULTS = (
    PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "docking" / "vina_results.json"
)
DEFAULT_STRUCTURES_INDEX = (
    PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "docking" / "structures_index.json"
)
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "docking" / "admet_triage.json"
)

_NEUROTOX_TERMS: tuple[str, ...] = (
    "peripheral neuropathy",
    "neurotoxicity",
    "encephalopathy",
    "intracranial hypertension",
    "pseudotumor cerebri",
    "seizure",
    "extravasation",
    "tissue necrosis",
)

_SEVERE_RISK_TERMS: tuple[str, ...] = (
    "stevens-johnson",
    "toxic epidermal necrolysis",
    "teratogenic",
    "embryo-fetal",
    "necrosis",
)

_DIST_TERMS: tuple[str, ...] = (
    "skin",
    "cutaneous",
    "cerebrospinal",
    "nerve",
    "bone",
)

_VERDICT_PRIORITY: dict[str, int] = {
    "PASS": 3,
    "CAUTION": 2,
    "FAIL": 1,
}

# Well-established clinical PK/formulation caveats kept strictly separate from live API fields.
_KNOWN_PK_NOTES: dict[str, dict[str, Any]] = {
    "Norepinephrine": {
        "chronic_route_ok": False,
        "fail_reason": "iv_only_acute_vasopressor_extravasation_necrosis",
        "caution_flags": [],
        "summary": (
            "IV-only acute vasopressor (~2 min half-life, extravasation tissue "
            "necrosis); intolerable for chronic skin/peripheral-nerve therapy."
        ),
    },
    "Etidronic acid": {
        "chronic_route_ok": False,
        "fail_reason": "bone_sequestering_bisphosphonate_poor_skin_nerve_exposure",
        "caution_flags": [],
        "summary": (
            "Bisphosphonate sequestered in bone hydroxyapatite with poor "
            "skin/peripheral-nerve exposure; oral US product discontinued."
        ),
    },
    "Beraprost": {
        "chronic_route_ok": True,
        "fail_reason": None,
        "caution_flags": ["non_us_regional_approval", "short_half_life_tid"],
        "summary": (
            "Oral prostacyclin analog approved in Japan/Korea/China (not US FDA) "
            "for peripheral arterial disease/Raynaud's; short ~1h half-life (TID)."
        ),
    },
    "Sulfasalazine": {
        "chronic_route_ok": True,
        "fail_reason": None,
        "caution_flags": ["colonic_prodrug_low_intact_plasma", "sulfonamide_risk"],
        "summary": (
            "Colonic prodrug (~70% cleaved by gut flora to 5-ASA + sulfapyridine); "
            "modest intact plasma levels and rare sulfonamide hypersensitivity/neuropathy."
        ),
    },
    "Riboflavin": {
        "chronic_route_ok": True,
        "fail_reason": None,
        "caution_flags": [],
        "summary": (
            "OTC essential vitamin B2 (GRAS); actively transported into skin/nerve "
            "via RFVT1-3 despite polar TPSA; non-neurotoxic at 100-400 mg/day."
        ),
    },
    "Isotretinoin": {
        "chronic_route_ok": True,
        "fail_reason": None,
        "caution_flags": ["fda_boxed_teratogenicity", "mucocutaneous_xerosis"],
        "summary": (
            "FDA-approved oral retinoid with strong dermal delivery; Boxed Warning "
            "teratogenicity (iPLEDGE) + mucocutaneous dryness (xerosis/cheilitis)."
        ),
    },
    "Acyclovir": {
        "chronic_route_ok": True,
        "fail_reason": None,
        "caution_flags": ["renal_dose_neurotoxicity_9cmmg"],
        "summary": (
            "FDA-approved oral/topical/IV; penetrates skin & CSF (~50% CSF/plasma); "
            "dose-dependent neurotoxicity/encephalopathy (9-CMMG) in renal impairment."
        ),
    },
    "Sulfadiazine": {
        "chronic_route_ok": True,
        "fail_reason": None,
        "caution_flags": ["sulfonamide_sjs_ten_risk"],
        "summary": (
            "FDA-approved oral + topical silver sulfadiazine; sulfonamide SJS/TEN "
            "cutaneous hypersensitivity risk on damaged skin."
        ),
    },
    "Benzoic acid": {
        "chronic_route_ok": True,
        "fail_reason": None,
        "caution_flags": [],
        "summary": (
            "Approved topical keratolytic (Whitfield's ointment) + oral nitrogen "
            "scavenger; high dermal permeability, non-neurotoxic at therapeutic doses."
        ),
    },
    "Aminobenzoic acid": {
        "chronic_route_ok": True,
        "fail_reason": None,
        "caution_flags": [],
        "summary": (
            "Historically FDA-approved oral antifibrotic (Potaba for Peyronie's/"
            "scleroderma) & topical agent; reaches skin/fibrotic tissue; high pill burden/GI upset."
        ),
    },
}


def _make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "Eleazar-TxGNN-MLX-ADMET/1.0"})
    return session


def _request_with_retry(
    session: requests.Session,
    method: str,
    url: str,
    *,
    retries: int = 3,
    timeout: int = 30,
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


def _build_filter_catalogs() -> tuple[
    FilterCatalog.FilterCatalog, FilterCatalog.FilterCatalog
]:
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return (
        FilterCatalog.FilterCatalog(pains_params),
        FilterCatalog.FilterCatalog(brenk_params),
    )


def _compute_rdkit_admet(
    smiles: str,
    pains_cat: FilterCatalog.FilterCatalog,
    brenk_cat: FilterCatalog.FilterCatalog,
) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles!r}")

    mw = float(rdMolDescriptors.CalcExactMolWt(mol))
    logp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    rot_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    qed = float(QED.qed(mol))

    ro5_violations = int(mw > 500.0) + int(logp > 5.0) + int(hbd > 5) + int(hba > 10)
    veber_pass = bool(tpsa <= 140.0 and rot_bonds <= 10)

    # Potts-Guy dermal permeability log Kp (cm/s)
    log_kp = -2.72 + 0.71 * logp - 0.0061 * mw
    if log_kp >= -6.0:
        skin_perm = "high"
    elif log_kp >= -7.5:
        skin_perm = "moderate"
    else:
        skin_perm = "low"

    # Clark logBB & BOILED-Egg passive permeability
    log_bb = 0.152 * logp - 0.0148 * tpsa + 0.139
    boiled_egg_gi = bool(tpsa <= 131.6 and logp <= 5.88)
    boiled_egg_bbb = bool(tpsa <= 79.0 and 0.4 <= logp <= 6.0)
    if log_bb >= -0.3 or boiled_egg_bbb:
        nerve_bnb_passive = "high"
    elif log_bb >= -1.0:
        nerve_bnb_passive = "moderate"
    else:
        nerve_bnb_passive = "low_passive"

    pains_alerts = [m.GetDescription() for m in pains_cat.GetMatches(mol)]
    brenk_alerts = [m.GetDescription() for m in brenk_cat.GetMatches(mol)]

    return {
        "mw": round(mw, 2),
        "logp": round(logp, 3),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rot_bonds,
        "qed": round(qed, 3),
        "ro5_violations": ro5_violations,
        "veber_pass": veber_pass,
        "log_kp": round(log_kp, 3),
        "skin_permeability": skin_perm,
        "log_bb": round(log_bb, 3),
        "boiled_egg_gi": boiled_egg_gi,
        "boiled_egg_bbb": boiled_egg_bbb,
        "nerve_bnb_passive": nerve_bnb_passive,
        "pains_alerts": pains_alerts,
        "brenk_alerts": brenk_alerts,
    }


def _fetch_chembl(
    session: requests.Session,
    drug_name: str,
    inchikey: str | None,
) -> dict[str, Any]:
    molecules: list[dict[str, Any]] = []
    lookup_method = ""

    if inchikey:
        url = (
            "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
            f"?molecule_structures__standard_inchi_key={quote(inchikey)}&limit=5"
        )
        resp = _request_with_retry(session, "GET", url)
        if resp.status_code == 200:
            molecules = resp.json().get("molecules", []) or []
            if molecules:
                lookup_method = "inchikey"

    if not molecules:
        url = (
            "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
            f"?pref_name__iexact={quote(drug_name)}&limit=5"
        )
        resp = _request_with_retry(session, "GET", url)
        if resp.status_code == 200:
            molecules = resp.json().get("molecules", []) or []
            if molecules:
                lookup_method = "pref_name"

    if not molecules:
        return {"found": False, "lookup_method": None, "warnings": []}

    mol = max(
        molecules,
        key=lambda m: (
            float(m.get("max_phase") or 0),
            int(bool(m.get("first_approval"))),
        ),
    )
    chembl_id = str(mol["molecule_chembl_id"])
    parent_id = (
        str(mol.get("molecule_hierarchy", {}).get("parent_chembl_id") or "")
        or chembl_id
    )

    warnings: list[dict[str, Any]] = []
    seen_warn_ids: set[Any] = set()
    for cid in dict.fromkeys((chembl_id, parent_id)):
        w_url = (
            "https://www.ebi.ac.uk/chembl/api/data/drug_warning.json"
            f"?molecule_chembl_id={quote(cid)}&limit=50"
        )
        w_resp = _request_with_retry(session, "GET", w_url)
        if w_resp.status_code != 200:
            continue
        for w in w_resp.json().get("drug_warnings", []) or []:
            wid = w.get("warning_id")
            if wid in seen_warn_ids:
                continue
            seen_warn_ids.add(wid)
            warnings.append(
                {
                    "warning_type": w.get("warning_type"),
                    "warning_class": w.get("warning_class"),
                    "warning_country": w.get("warning_country"),
                    "warning_year": w.get("warning_year"),
                    "warning_description": str(w.get("warning_description") or "")[
                        :300
                    ],
                }
            )

    raw_phase = mol.get("max_phase")
    max_phase = float(raw_phase) if raw_phase is not None else None
    routes: list[str] = []
    if mol.get("oral"):
        routes.append("ORAL")
    if mol.get("topical"):
        routes.append("TOPICAL")
    if mol.get("parenteral"):
        routes.append("PARENTERAL")

    return {
        "found": True,
        "lookup_method": lookup_method,
        "chembl_id": chembl_id,
        "parent_chembl_id": parent_id,
        "pref_name": mol.get("pref_name"),
        "max_phase": max_phase,
        "first_approval": mol.get("first_approval"),
        "routes": routes,
        "oral": bool(mol.get("oral")),
        "topical": bool(mol.get("topical")),
        "parenteral": bool(mol.get("parenteral")),
        "black_box_warning": bool(mol.get("black_box_warning")),
        "withdrawn_flag": bool(mol.get("withdrawn_flag")),
        "warnings": warnings,
    }


def _fetch_openfda(session: requests.Session, drug_name: str) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for field in ("openfda.generic_name", "openfda.substance_name"):
        search_expr = f'{field}:"{drug_name}"'
        url = f"https://api.fda.gov/drug/label.json?search={quote(search_expr)}&limit=5"
        resp = _request_with_retry(session, "GET", url)
        if resp.status_code == 404:
            continue
        if resp.status_code == 200:
            results = resp.json().get("results", []) or []
            if results:
                break

    if not results:
        return {
            "fda_label_found": False,
            "fda_routes": [],
            "fda_has_boxed_warning": False,
            "boxed_warning_excerpt": None,
            "neurotox_hits": [],
            "severe_risk_hits": [],
            "distribution_hits": [],
        }

    # Prefer single-ingredient labels over multivitamin/combination products.
    single_ing = [
        lbl
        for lbl in results
        if len((lbl.get("openfda") or {}).get("substance_name") or []) == 1
    ]
    scan_labels = single_ing if single_ing else results

    routes: set[str] = set()
    boxed_excerpts: list[str] = []
    combined_chunks: list[str] = []
    for lbl in scan_labels:
        openfda = lbl.get("openfda") or {}
        for rt in openfda.get("route") or []:
            routes.add(str(rt).upper())
        bw = lbl.get("boxed_warning") or []
        if bw:
            txt = " ".join(" ".join(str(x) for x in bw).split())
            if "iron-containing products" not in txt.lower():
                boxed_excerpts.append(txt[:260])
        for section in (
            "boxed_warning",
            "warnings_and_cautions",
            "warnings",
            "contraindications",
            "adverse_reactions",
            "clinical_pharmacology",
        ):
            vals = lbl.get(section) or []
            if vals:
                combined_chunks.append(" ".join(str(x) for x in vals))

    full_text = " ".join(combined_chunks).lower()
    neurotox_hits = [t for t in _NEUROTOX_TERMS if t in full_text]
    severe_hits = [t for t in _SEVERE_RISK_TERMS if t in full_text]
    dist_hits = [t for t in _DIST_TERMS if t in full_text]

    return {
        "fda_label_found": True,
        "num_labels_scanned": len(results),
        "fda_routes": sorted(routes),
        "fda_has_boxed_warning": len(boxed_excerpts) > 0,
        "boxed_warning_excerpt": boxed_excerpts[0] if boxed_excerpts else None,
        "neurotox_hits": neurotox_hits,
        "severe_risk_hits": severe_hits,
        "distribution_hits": dist_hits,
    }


def _classify_triage(
    drug_name: str,
    vina_row: dict[str, Any],
    rdkit_info: dict[str, Any],
    chembl: dict[str, Any],
    openfda: dict[str, Any],
    pk_note: dict[str, Any] | None,
) -> tuple[str, list[str]]:
    reasons: list[str] = []

    routes = set(chembl.get("routes") or []) | set(openfda.get("fda_routes") or [])
    has_oral_or_topical = bool(
        {"ORAL", "TOPICAL", "OPHTHALMIC", "CUTANEOUS", "TRANSDERMAL"} & routes
    )
    max_phase = float(chembl.get("max_phase") or 0.0)
    is_approved = max_phase >= 4.0 or bool(openfda.get("fda_label_found"))
    has_bbw = bool(chembl.get("black_box_warning")) or bool(
        openfda.get("fda_has_boxed_warning")
    )
    withdrawn = bool(chembl.get("withdrawn_flag"))
    vina_tier = str(vina_row["best_tier"])

    # FAIL checks
    if pk_note and pk_note.get("fail_reason"):
        reasons.append(str(pk_note["fail_reason"]))
        return "FAIL", reasons
    if routes and not has_oral_or_topical:
        reasons.append("parenteral_only_no_chronic_oral_or_topical_route")
        return "FAIL", reasons
    if withdrawn:
        reasons.append("chembl_safety_withdrawn")
        return "FAIL", reasons

    # CAUTION checks
    if not is_approved:
        reasons.append(f"max_phase_{chembl.get('max_phase')}")
    if has_bbw:
        reasons.append("black_box_warning")
    if openfda.get("neurotox_hits"):
        reasons.append("fda_label_neurotox_term")
    if any(
        t in (openfda.get("severe_risk_hits") or [])
        for t in (
            "stevens-johnson",
            "toxic epidermal necrolysis",
            "teratogenic",
            "embryo-fetal",
        )
    ):
        reasons.append("fda_label_severe_risk")
    if pk_note:
        for flag in pk_note.get("caution_flags") or []:
            if flag not in reasons:
                reasons.append(str(flag))
    if vina_tier != "strong":
        reasons.append(f"vina_tier_{vina_tier}")
    if rdkit_info["ro5_violations"] > 0:
        reasons.append(f"ro5_violations_{rdkit_info['ro5_violations']}")

    if reasons:
        return "CAUTION", reasons

    return "PASS", ["approved_oral_or_topical_non_neurotoxic_strong_dock"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Triage docked Eleazar candidates for regulatory approval, "
            "neurotoxicity/safety, and skin/peripheral-nerve delivery."
        )
    )
    parser.add_argument("--vina-results", type=Path, default=DEFAULT_VINA_RESULTS)
    parser.add_argument(
        "--structures-index", type=Path, default=DEFAULT_STRUCTURES_INDEX
    )
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    console = Console()
    t0 = time.perf_counter()

    vina = json.loads(args.vina_results.read_text(encoding="utf-8"))
    structures = json.loads(args.structures_index.read_text(encoding="utf-8"))
    drug_summary: list[dict[str, Any]] = vina["drug_summary"]
    ligands: dict[str, dict[str, Any]] = structures["ligands"]

    pains_cat, brenk_cat = _build_filter_catalogs()
    session = _make_session()

    console.print(
        f"[bold cyan]Triaging {len(drug_summary)} docked Eleazar candidates "
        "against ChEMBL, openFDA, and RDKit ADMET...[/bold cyan]"
    )

    candidates: list[dict[str, Any]] = []
    for vina_rank, row in enumerate(drug_summary, start=1):
        drug_id = str(row["drug_id"])
        drug_name = str(row["drug_name"])
        lig = ligands[drug_id]
        smiles = str(lig["smiles"])
        inchikey = lig.get("inchikey")

        rdkit_info = _compute_rdkit_admet(smiles, pains_cat, brenk_cat)
        chembl = _fetch_chembl(session, drug_name, inchikey)
        openfda = _fetch_openfda(session, drug_name)
        pk_note = _KNOWN_PK_NOTES.get(drug_name)

        verdict, reasons = _classify_triage(
            drug_name, row, rdkit_info, chembl, openfda, pk_note
        )
        print(
            f"  [{verdict:7s}] #{vina_rank:2d} {drug_name:18s} | "
            f"ChEMBL={chembl.get('chembl_id', 'N/A'):12s} "
            f"phase={str(chembl.get('max_phase')):>4s} "
            f"BBW={int(bool(chembl.get('black_box_warning')) or bool(openfda.get('fda_has_boxed_warning')))} | "
            f"logKp={rdkit_info['log_kp']:6.2f} logBB={rdkit_info['log_bb']:6.2f}",
            flush=True,
        )

        candidates.append(
            {
                "vina_rank": vina_rank,
                "drug_id": drug_id,
                "drug_name": drug_name,
                "smiles": smiles,
                "inchikey": inchikey,
                "best_target": row["best_target"],
                "best_affinity_kcal_mol": row["best_affinity_kcal_mol"],
                "best_le": row["best_le"],
                "best_tier": row["best_tier"],
                "txgnn_score": row["txgnn_score"],
                "verdict": verdict,
                "verdict_reasons": reasons,
                "chembl": chembl,
                "openfda": openfda,
                "rdkit_admet": rdkit_info,
                "pk_note": pk_note,
            }
        )

    candidates.sort(key=lambda c: (-_VERDICT_PRIORITY[c["verdict"]], c["vina_rank"]))
    for rk, c in enumerate(candidates, start=1):
        c["triage_rank"] = rk

    verdict_counts = Counter(c["verdict"] for c in candidates)
    chembl_found = sum(1 for c in candidates if c["chembl"].get("found"))
    fda_found = sum(1 for c in candidates if c["openfda"].get("fda_label_found"))

    t1 = Table(
        title="Eleazar Delivery & Safety Triage (10 Docked Candidates)",
        header_style="bold magenta",
    )
    t1.add_column("Verdict", style="bold")
    t1.add_column("Drug", style="bold white")
    t1.add_column("Vina", style="green")
    t1.add_column("Phase / FDA", style="cyan")
    t1.add_column("Routes", style="white")
    t1.add_column("BBW/Warn", style="yellow")
    t1.add_column("Neurotox", style="white")
    t1.add_column("logKp (Skin)", justify="right")
    t1.add_column("logBB (Nerve)", justify="right")
    t1.add_column("Key Caveat", style="dim")

    for c in candidates:
        v = c["verdict"]
        v_fmt = (
            "[green]PASS[/green]"
            if v == "PASS"
            else ("[yellow]CAUTION[/yellow]" if v == "CAUTION" else "[red]FAIL[/red]")
        )
        ch = c["chembl"]
        fda = c["openfda"]
        rd = c["rdkit_admet"]
        routes = sorted(set(ch.get("routes") or []) | set(fda.get("fda_routes") or []))
        has_bbw = bool(ch.get("black_box_warning")) or bool(
            fda.get("fda_has_boxed_warning")
        )
        warn_n = len(ch.get("warnings") or [])
        ntox = ", ".join(fda.get("neurotox_hits") or [])[:24] or "none"
        caveat = (
            c["pk_note"]["summary"][:52]
            if c["pk_note"]
            else ", ".join(c["verdict_reasons"])
        )
        t1.add_row(
            v_fmt,
            c["drug_name"],
            f"#{c['vina_rank']} {c['best_target']} {c['best_affinity_kcal_mol']:.2f}",
            f"P{ch.get('max_phase') or '?'} / {'Y' if fda.get('fda_label_found') else 'N'}",
            ",".join(routes[:3]) or "-",
            f"{'BBW' if has_bbw else 'no'}/{warn_n}",
            ntox,
            f"{rd['log_kp']:.2f} ({rd['skin_permeability'][:3]})",
            f"{rd['log_bb']:.2f} ({rd['nerve_bnb_passive'][:3]})",
            caveat,
        )
    console.print(t1)

    t2 = Table(
        title="RDKit Physicochemical & Structural Alerts",
        header_style="bold cyan",
    )
    t2.add_column("Drug", style="bold white")
    t2.add_column("MW", justify="right")
    t2.add_column("LogP", justify="right")
    t2.add_column("TPSA", justify="right")
    t2.add_column("QED", justify="right")
    t2.add_column("Ro5", justify="right")
    t2.add_column("Veber", justify="center")
    t2.add_column("PAINS / Brenk", style="yellow")

    for c in candidates:
        rd = c["rdkit_admet"]
        alerts = rd["pains_alerts"] + rd["brenk_alerts"]
        t2.add_row(
            c["drug_name"],
            f"{rd['mw']:.1f}",
            f"{rd['logp']:.2f}",
            f"{rd['tpsa']:.1f}",
            f"{rd['qed']:.3f}",
            str(rd["ro5_violations"]),
            "Y" if rd["veber_pass"] else "N",
            ", ".join(alerts[:3]) if alerts else "clean",
        )
    console.print(t2)

    elapsed_s = time.perf_counter() - t0
    payload: dict[str, Any] = {
        "summary": {
            "total_candidates": len(candidates),
            "verdict_counts": dict(verdict_counts),
            "chembl_found": chembl_found,
            "openfda_found": fda_found,
            "elapsed_seconds": elapsed_s,
        },
        "candidates": candidates,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    console.print(
        f"[green]Saved ADMET triage to {args.output_path} ({elapsed_s:.1f}s)[/green]"
    )


if __name__ == "__main__":
    main()
