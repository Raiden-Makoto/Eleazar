import argparse
import json
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from rich.console import Console  # type: ignore
from rich.table import Table  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = (
    PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "docking" / "docking_manifest.json"
)
DEFAULT_STRUCTURES_INDEX = (
    PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "docking" / "structures_index.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "docking"

_VINA_RESULT_RE = re.compile(
    r"^REMARK VINA RESULT:\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)"
)

_TIER_RANK: dict[str, int] = {
    "strong": 3,
    "moderate": 2,
    "weak": 1,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run local AutoDock Vina on all Eleazar (drug, target) pairs "
            "from docking_manifest.json and structures_index.json."
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--structures-index", type=Path, default=DEFAULT_STRUCTURES_INDEX
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--exhaustiveness", type=int, default=32)
    parser.add_argument("--num-modes", type=int, default=9)
    parser.add_argument("--cpu", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _parse_vina_modes(pose_pdbqt: Path) -> list[dict[str, float]]:
    modes: list[dict[str, float]] = []
    if not pose_pdbqt.exists():
        return modes
    for line in pose_pdbqt.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _VINA_RESULT_RE.match(line.strip())
        if m:
            modes.append(
                {
                    "mode": float(len(modes) + 1),
                    "affinity_kcal_mol": float(m.group(1)),
                    "rmsd_lb": float(m.group(2)),
                    "rmsd_ub": float(m.group(3)),
                }
            )
    return modes


def _classify_binding(best_affinity: float, ligand_efficiency: float) -> str:
    if best_affinity <= -7.5 or (best_affinity <= -5.5 and ligand_efficiency >= 0.35):
        return "strong"
    if best_affinity <= -6.0 or (best_affinity <= -4.5 and ligand_efficiency >= 0.28):
        return "moderate"
    return "weak"


def _run_pair(
    vina_bin: Path,
    pair: dict[str, Any],
    lig_info: dict[str, Any],
    rec_info: dict[str, Any],
    poses_dir: Path,
    *,
    exhaustiveness: int,
    num_modes: int,
    cpu: int,
    seed: int,
    force: bool,
) -> dict[str, Any]:
    drug_id = str(pair["drug_id"])
    drug_name = str(pair["drug_name"])
    target_gene = str(pair["target_gene"])
    heavy_atoms = int(lig_info["heavy_atoms"])

    pose_path = poses_dir / f"{drug_id}_{target_gene}.pdbqt"
    meta_path = poses_dir / f"{drug_id}_{target_gene}.json"

    if not force and pose_path.exists() and meta_path.exists():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            cached.get("status") == "ok"
            and cached.get("exhaustiveness") == exhaustiveness
            and cached.get("seed") == seed
            and cached.get("modes")
        ):
            cached["cached"] = True
            return cached

    center = rec_info["box_center"]
    size = rec_info["box_size"]
    cmd = [
        str(vina_bin),
        "--receptor",
        str(rec_info["pdbqt_path"]),
        "--ligand",
        str(lig_info["pdbqt_path"]),
        "--center_x",
        str(center[0]),
        "--center_y",
        str(center[1]),
        "--center_z",
        str(center[2]),
        "--size_x",
        str(size[0]),
        "--size_y",
        str(size[1]),
        "--size_z",
        str(size[2]),
        "--exhaustiveness",
        str(exhaustiveness),
        "--num_modes",
        str(num_modes),
        "--cpu",
        str(cpu),
        "--seed",
        str(seed),
        "--out",
        str(pose_path),
    ]

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    elapsed_s = time.perf_counter() - t0

    if proc.returncode != 0:
        raise RuntimeError(
            f"Vina failed (rc={proc.returncode}) for {drug_name} -> {target_gene}: "
            f"{(proc.stderr or proc.stdout)[-400:].strip()}"
        )

    modes = _parse_vina_modes(pose_path)
    if not modes:
        raise RuntimeError(
            f"No VINA RESULT modes parsed from {pose_path} for {drug_name} -> {target_gene}"
        )

    best_affinity = float(modes[0]["affinity_kcal_mol"])
    le = (-best_affinity / heavy_atoms) if heavy_atoms > 0 else 0.0
    binding_tier = _classify_binding(best_affinity, le)

    result: dict[str, Any] = {
        "drug_id": drug_id,
        "drug_name": drug_name,
        "drug_idx": int(pair["drug_idx"]),
        "heavy_atoms": heavy_atoms,
        "molecular_weight": lig_info.get("molecular_weight"),
        "target_gene": target_gene,
        "target_axis": str(pair["target_axis"]),
        "pair_kind": str(pair["pair_kind"]),
        "source_path_type": str(pair["source_path_type"]),
        "evidence_tier": str(pair["evidence_tier"]),
        "txgnn_score": float(pair["txgnn_score"]),
        "receptor_source": str(rec_info["source"]),
        "receptor_pdb_id": str(rec_info["pdb_id"]),
        "box_source": str(rec_info["box_source"]),
        "box_size": list(size),
        "exhaustiveness": exhaustiveness,
        "num_modes_requested": num_modes,
        "cpu": cpu,
        "seed": seed,
        "status": "ok",
        "cached": False,
        "best_affinity_kcal_mol": best_affinity,
        "ligand_efficiency": round(le, 4),
        "binding_tier": binding_tier,
        "num_modes": len(modes),
        "modes": modes,
        "pose_pdbqt_path": str(pose_path),
        "elapsed_seconds": elapsed_s,
    }
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    args = _parse_args()
    console = Console()
    t_start = time.perf_counter()

    vina_bin = Path(sys.executable).parent / "vina"
    if not vina_bin.exists():
        console.print(f"[red]AutoDock Vina binary not found: {vina_bin}[/red]")
        sys.exit(1)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    structures = json.loads(args.structures_index.read_text(encoding="utf-8"))
    pairs: list[dict[str, Any]] = manifest["docking_pairs"]
    ligands: dict[str, dict[str, Any]] = structures["ligands"]
    receptors: dict[str, dict[str, Any]] = structures["receptors"]

    poses_dir: Path = args.output_dir / "poses"
    poses_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        f"[bold cyan]Running AutoDock Vina on {len(pairs)} pairs "
        f"(exh={args.exhaustiveness}, num_modes={args.num_modes}, "
        f"cpu={args.cpu}, seed={args.seed})...[/bold cyan]"
    )

    pair_results: list[dict[str, Any]] = []
    for idx, pair in enumerate(pairs, start=1):
        drug_id = str(pair["drug_id"])
        drug_name = str(pair["drug_name"])
        target_gene = str(pair["target_gene"])
        try:
            res = _run_pair(
                vina_bin,
                pair,
                ligands[drug_id],
                receptors[target_gene],
                poses_dir,
                exhaustiveness=args.exhaustiveness,
                num_modes=args.num_modes,
                cpu=args.cpu,
                seed=args.seed,
                force=args.force,
            )
            tag = "cached" if res.get("cached") else f"{res['elapsed_seconds']:.2f}s"
            print(
                f"[{idx:2d}/{len(pairs)}] {drug_name:18s} -> {target_gene:7s} | "
                f"best={res['best_affinity_kcal_mol']:7.3f} kcal/mol | "
                f"LE={res['ligand_efficiency']:.3f} | "
                f"{res['binding_tier']:8s} | {tag}",
                flush=True,
            )
            pair_results.append(res)
        except Exception as exc:
            print(
                f"[{idx:2d}/{len(pairs)}] {drug_name:18s} -> {target_gene:7s} | "
                f"FAILED: {exc}",
                flush=True,
            )
            pair_results.append(
                {
                    "drug_id": drug_id,
                    "drug_name": drug_name,
                    "target_gene": target_gene,
                    "target_axis": str(pair["target_axis"]),
                    "pair_kind": str(pair["pair_kind"]),
                    "status": "failed",
                    "error": str(exc),
                }
            )

    ok_pairs = [r for r in pair_results if r.get("status") == "ok"]
    ok_pairs_sorted = sorted(ok_pairs, key=lambda r: r["best_affinity_kcal_mol"])

    # Per-drug rollup (keep ALL 10 candidates)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in ok_pairs:
        grouped.setdefault(str(r["drug_id"]), []).append(r)

    drug_summary: list[dict[str, Any]] = []
    for drug_id, rows in grouped.items():
        best_overall = min(rows, key=lambda r: r["best_affinity_kcal_mol"])
        best_le_row = max(rows, key=lambda r: r["ligand_efficiency"])
        core_rows = [
            r
            for r in rows
            if r["pair_kind"]
            in ("winning_path_eleazar_gene", "axis_representative_pocket")
        ]
        ppi_rows = [r for r in rows if r["pair_kind"] == "winning_path_ppi_target"]
        best_core = (
            min(core_rows, key=lambda r: r["best_affinity_kcal_mol"])
            if core_rows
            else None
        )
        best_ppi = (
            min(ppi_rows, key=lambda r: r["best_affinity_kcal_mol"])
            if ppi_rows
            else None
        )
        best_tier = max(
            (str(r["binding_tier"]) for r in rows), key=lambda t: _TIER_RANK[t]
        )
        drug_summary.append(
            {
                "drug_id": drug_id,
                "drug_name": str(best_overall["drug_name"]),
                "heavy_atoms": int(best_overall["heavy_atoms"]),
                "evidence_tier": str(best_overall["evidence_tier"]),
                "txgnn_score": float(best_overall["txgnn_score"]),
                "num_targets_docked": len(rows),
                "best_tier": best_tier,
                "best_affinity_kcal_mol": float(best_overall["best_affinity_kcal_mol"]),
                "best_target": str(best_overall["target_gene"]),
                "best_target_axis": str(best_overall["target_axis"]),
                "best_le": float(best_le_row["ligand_efficiency"]),
                "best_le_target": str(best_le_row["target_gene"]),
                "best_eleazar_core": (
                    {
                        "target_gene": best_core["target_gene"],
                        "affinity_kcal_mol": best_core["best_affinity_kcal_mol"],
                        "ligand_efficiency": best_core["ligand_efficiency"],
                        "binding_tier": best_core["binding_tier"],
                    }
                    if best_core is not None
                    else None
                ),
                "best_ppi_target": (
                    {
                        "target_gene": best_ppi["target_gene"],
                        "affinity_kcal_mol": best_ppi["best_affinity_kcal_mol"],
                        "ligand_efficiency": best_ppi["ligand_efficiency"],
                        "binding_tier": best_ppi["binding_tier"],
                    }
                    if best_ppi is not None
                    else None
                ),
            }
        )

    drug_summary.sort(
        key=lambda d: (-_TIER_RANK[d["best_tier"]], d["best_affinity_kcal_mol"])
    )

    tier_counts_pairs = Counter(str(r["binding_tier"]) for r in ok_pairs)
    tier_counts_drugs = Counter(str(d["best_tier"]) for d in drug_summary)
    total_elapsed = time.perf_counter() - t_start

    # Rich Table 1: Per-drug rollup
    drug_table = Table(
        title=f"Per-Drug 3D Binding Summary (10 Candidates, exh={args.exhaustiveness})",
        header_style="bold magenta",
    )
    drug_table.add_column("Drug", style="bold white")
    drug_table.add_column("HA", justify="right", style="dim")
    drug_table.add_column("TxGNN", justify="right")
    drug_table.add_column("Best Overall", style="green")
    drug_table.add_column("Best LE", style="yellow")
    drug_table.add_column("Best Eleazar Core", style="cyan")
    drug_table.add_column("Best PPI Target", style="white")
    drug_table.add_column("Tier", style="bold")
    for d in drug_summary:
        core_str = (
            f"{d['best_eleazar_core']['target_gene']} "
            f"({d['best_eleazar_core']['affinity_kcal_mol']:.2f})"
            if d["best_eleazar_core"] is not None
            else "-"
        )
        ppi_str = (
            f"{d['best_ppi_target']['target_gene']} "
            f"({d['best_ppi_target']['affinity_kcal_mol']:.2f})"
            if d["best_ppi_target"] is not None
            else "-"
        )
        tier = d["best_tier"]
        tier_fmt = (
            f"[green]{tier}[/green]"
            if tier == "strong"
            else (
                f"[yellow]{tier}[/yellow]"
                if tier == "moderate"
                else f"[dim]{tier}[/dim]"
            )
        )
        drug_table.add_row(
            d["drug_name"],
            str(d["heavy_atoms"]),
            f"{d['txgnn_score']:.3f}",
            f"{d['best_target']} ({d['best_affinity_kcal_mol']:.2f})",
            f"{d['best_le']:.3f} ({d['best_le_target']})",
            core_str,
            ppi_str,
            tier_fmt,
        )
    console.print(drug_table)

    # Rich Table 2: All 34 docked pairs
    pair_table = Table(
        title=f"All Docked (Drug, Target) Pairs ({len(ok_pairs)}/{len(pairs)} ok)",
        header_style="bold cyan",
    )
    pair_table.add_column("Drug", style="bold white")
    pair_table.add_column("Target", style="cyan")
    pair_table.add_column("Structure", style="dim")
    pair_table.add_column("Kind", style="dim")
    pair_table.add_column("kcal/mol", justify="right", style="green")
    pair_table.add_column("LE", justify="right", style="yellow")
    pair_table.add_column("Tier")
    pair_table.add_column("Time", justify="right", style="dim")
    for r in ok_pairs_sorted:
        tier = r["binding_tier"]
        tier_fmt = (
            f"[green]{tier}[/green]"
            if tier == "strong"
            else (
                f"[yellow]{tier}[/yellow]"
                if tier == "moderate"
                else f"[dim]{tier}[/dim]"
            )
        )
        pair_table.add_row(
            r["drug_name"],
            r["target_gene"],
            str(r["receptor_pdb_id"]),
            str(r["pair_kind"]),
            f"{r['best_affinity_kcal_mol']:.3f}",
            f"{r['ligand_efficiency']:.3f}",
            tier_fmt,
            f"{r['elapsed_seconds']:.1f}s",
        )
    console.print(pair_table)

    out_path = args.output_dir / "vina_results.json"
    payload: dict[str, Any] = {
        "config": {
            "manifest": str(args.manifest),
            "structures_index": str(args.structures_index),
            "output_dir": str(args.output_dir),
            "exhaustiveness": args.exhaustiveness,
            "num_modes": args.num_modes,
            "cpu": args.cpu,
            "seed": args.seed,
        },
        "summary": {
            "pairs_total": len(pairs),
            "pairs_ok": len(ok_pairs),
            "pairs_failed": len(pairs) - len(ok_pairs),
            "pair_tier_counts": dict(tier_counts_pairs),
            "drug_tier_counts": dict(tier_counts_drugs),
            "elapsed_seconds": total_elapsed,
        },
        "drug_summary": drug_summary,
        "pair_results": pair_results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    console.print(
        f"[green]Saved Vina results to {out_path} ({total_elapsed:.1f}s)[/green]"
    )

    if len(ok_pairs) != len(pairs):
        sys.exit(1)


if __name__ == "__main__":
    main()
