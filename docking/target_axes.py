import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rich.console import Console  # type: ignore
from rich.table import Table  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MECH_PATHS = (
    PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "eleazar_mechanistic_paths.json"
)
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "outputs" / "eleazar_zeroshot" / "docking" / "docking_manifest.json"
)


@dataclass(frozen=True)
class TargetSpec:
    gene: str
    axis: str
    role: str
    druggable_pocket: bool
    pocket_note: str


@dataclass(frozen=True)
class DockingPair:
    drug_idx: int
    drug_id: str
    drug_name: str
    target_gene: str
    target_axis: str
    pair_kind: str
    source_path_type: str
    evidence_tier: str
    txgnn_score: float


TARGET_AXES: dict[str, dict[str, Any]] = {
    "FBN1/TGF-beta": {
        "description": "Fibrosis, ECM hardening, and dermal scaling",
        "representative_pockets": ("TGFBR1", "TGFBR2"),
        "targets": {
            "TGFBR1": TargetSpec(
                gene="TGFBR1",
                axis="FBN1/TGF-beta",
                role="eleazar_core",
                druggable_pocket=True,
                pocket_note="ALK5 kinase ATP-binding pocket",
            ),
            "TGFBR2": TargetSpec(
                gene="TGFBR2",
                axis="FBN1/TGF-beta",
                role="eleazar_core",
                druggable_pocket=True,
                pocket_note="Type-II receptor kinase ATP-binding pocket",
            ),
            "SMAD3": TargetSpec(
                gene="SMAD3",
                axis="FBN1/TGF-beta",
                role="eleazar_core",
                druggable_pocket=True,
                pocket_note="MH2 protein-interaction domain pocket",
            ),
            "FBN1": TargetSpec(
                gene="FBN1",
                axis="FBN1/TGF-beta",
                role="eleazar_core",
                druggable_pocket=False,
                pocket_note="Extracellular fibrillin-1 structural scaffold (non-pocket)",
            ),
            "COL1A1": TargetSpec(
                gene="COL1A1",
                axis="FBN1/TGF-beta",
                role="eleazar_core",
                druggable_pocket=False,
                pocket_note="Fibrous triple-helix collagen (non-pocket)",
            ),
            "CCN2": TargetSpec(
                gene="CCN2",
                axis="FBN1/TGF-beta",
                role="eleazar_core",
                druggable_pocket=False,
                pocket_note="Matricellular signaling protein (non-pocket)",
            ),
            "TGFB1": TargetSpec(
                gene="TGFB1",
                axis="FBN1/TGF-beta",
                role="eleazar_core",
                druggable_pocket=False,
                pocket_note="Secreted cytokine dimer (proxy via TGFBR1/TGFBR2)",
            ),
            "RARA": TargetSpec(
                gene="RARA",
                axis="FBN1/TGF-beta",
                role="ppi_bridge",
                druggable_pocket=True,
                pocket_note="Retinoic acid receptor alpha ligand-binding pocket (Isotretinoin)",
            ),
            "PTPRS": TargetSpec(
                gene="PTPRS",
                axis="FBN1/TGF-beta",
                role="ppi_bridge",
                druggable_pocket=True,
                pocket_note="Receptor tyrosine phosphatase sigma catalytic pocket",
            ),
            "CHUK": TargetSpec(
                gene="CHUK",
                axis="FBN1/TGF-beta",
                role="ppi_bridge",
                druggable_pocket=True,
                pocket_note="IKK-alpha kinase ATP-binding pocket",
            ),
            "RELA": TargetSpec(
                gene="RELA",
                axis="FBN1/TGF-beta",
                role="ppi_bridge",
                druggable_pocket=True,
                pocket_note="NF-kappa-B p65 DNA/effector-binding cleft",
            ),
            "PCK2": TargetSpec(
                gene="PCK2",
                axis="FBN1/TGF-beta",
                role="ppi_bridge",
                druggable_pocket=True,
                pocket_note="Mitochondrial PEPCK active site",
            ),
            "POU5F1": TargetSpec(
                gene="POU5F1",
                axis="FBN1/TGF-beta",
                role="ppi_bridge",
                druggable_pocket=True,
                pocket_note="OCT4 POU domain interface",
            ),
        },
    },
    "Lipid-clearance/barrier": {
        "description": "Toxic fatty-aldehyde / lipid storage and epidermal hyperkeratosis",
        "representative_pockets": ("ALDH3A2", "ALOX12B"),
        "targets": {
            "ALDH3A2": TargetSpec(
                gene="ALDH3A2",
                axis="Lipid-clearance/barrier",
                role="eleazar_core",
                druggable_pocket=True,
                pocket_note="Fatty aldehyde dehydrogenase active site (Sjogren-Larsson enzyme)",
            ),
            "ALOX12B": TargetSpec(
                gene="ALOX12B",
                axis="Lipid-clearance/barrier",
                role="eleazar_core",
                druggable_pocket=True,
                pocket_note="12R-lipoxygenase catalytic site",
            ),
            "PHYH": TargetSpec(
                gene="PHYH",
                axis="Lipid-clearance/barrier",
                role="eleazar_core",
                druggable_pocket=True,
                pocket_note="Phytanoyl-CoA hydroxylase active site (Refsum enzyme)",
            ),
            "ABCA12": TargetSpec(
                gene="ABCA12",
                axis="Lipid-clearance/barrier",
                role="eleazar_core",
                druggable_pocket=False,
                pocket_note="Giant ABC lipid transporter (hard whole-protein docking target)",
            ),
            "TGM1": TargetSpec(
                gene="TGM1",
                axis="Lipid-clearance/barrier",
                role="eleazar_core",
                druggable_pocket=False,
                pocket_note="Membrane-bound transglutaminase crosslinking enzyme (non-pocket)",
            ),
            "PEX7": TargetSpec(
                gene="PEX7",
                axis="Lipid-clearance/barrier",
                role="eleazar_core",
                druggable_pocket=False,
                pocket_note="Peroxisomal import receptor scaffold (non-pocket)",
            ),
            "MAOA": TargetSpec(
                gene="MAOA",
                axis="Lipid-clearance/barrier",
                role="ppi_bridge",
                druggable_pocket=True,
                pocket_note="Monoamine oxidase A FAD-axis active site (Riboflavin)",
            ),
            "PTGS2": TargetSpec(
                gene="PTGS2",
                axis="Lipid-clearance/barrier",
                role="ppi_bridge",
                druggable_pocket=True,
                pocket_note="Cyclooxygenase-2 (COX-2) catalytic channel (Sulfasalazine)",
            ),
            "CYP2C8": TargetSpec(
                gene="CYP2C8",
                axis="Lipid-clearance/barrier",
                role="ppi_bridge",
                druggable_pocket=True,
                pocket_note="Cytochrome P450 2C8 heme pocket (Beraprost)",
            ),
            "ADRB2": TargetSpec(
                gene="ADRB2",
                axis="Lipid-clearance/barrier",
                role="ppi_bridge",
                druggable_pocket=True,
                pocket_note="Beta-2 adrenergic receptor orthosteric pocket (Norepinephrine)",
            ),
        },
    },
    "Myelin/nerve": {
        "description": "Demyelinating peripheral neuropathy and axonal degeneration",
        "representative_pockets": ("MFN2",),
        "targets": {
            "MFN2": TargetSpec(
                gene="MFN2",
                axis="Myelin/nerve",
                role="eleazar_core",
                druggable_pocket=True,
                pocket_note="Mitofusin-2 GTPase pocket (CMT2A target)",
            ),
            "PMP22": TargetSpec(
                gene="PMP22",
                axis="Myelin/nerve",
                role="eleazar_core",
                druggable_pocket=False,
                pocket_note="Compact myelin tetraspan structural protein (non-pocket)",
            ),
            "MPZ": TargetSpec(
                gene="MPZ",
                axis="Myelin/nerve",
                role="eleazar_core",
                druggable_pocket=False,
                pocket_note="Myelin protein zero adhesion scaffold (non-pocket)",
            ),
            "SLC18A1": TargetSpec(
                gene="SLC18A1",
                axis="Myelin/nerve",
                role="ppi_bridge",
                druggable_pocket=True,
                pocket_note="VMAT1 vesicular monoamine transporter pocket (Norepinephrine)",
            ),
        },
    },
}


def _target_lookup() -> dict[str, TargetSpec]:
    lookup: dict[str, TargetSpec] = {}
    for axis_data in TARGET_AXES.values():
        for gene, spec in axis_data["targets"].items():
            lookup[gene] = spec
    return lookup


def build_docking_pairs(
    mechanistic_paths_path: Path | str = DEFAULT_MECH_PATHS,
) -> list[DockingPair]:
    """Extract deduplicated (drug, target_protein) docking pairs from winning paths."""
    with open(mechanistic_paths_path, encoding="utf-8") as f:
        data = json.load(f)

    lookup = _target_lookup()
    seen: set[tuple[int, str]] = set()
    pairs: list[DockingPair] = []

    def _add_pair(
        *,
        entry: dict[str, Any],
        gene: str,
        axis: str,
        pair_kind: str,
        source_path_type: str,
    ) -> None:
        drug_idx = int(entry["drug_idx"])
        key = (drug_idx, gene)
        if key in seen:
            return
        seen.add(key)
        pairs.append(
            DockingPair(
                drug_idx=drug_idx,
                drug_id=str(entry["drug_id"]),
                drug_name=str(entry["drug_name"]),
                target_gene=gene,
                target_axis=axis,
                pair_kind=pair_kind,
                source_path_type=source_path_type,
                evidence_tier=str(entry["evidence_tier"]),
                txgnn_score=float(entry["best_score"]),
            )
        )

    for entry in data["validated_core"]:
        mech_paths: list[dict[str, Any]] = entry["mechanistic_paths"]
        # 1. Direct winning-path 1-hop PPI pockets
        for path in mech_paths:
            if path["path_type"] != "endpoint_ppi":
                continue
            target_gene = str(path["drug_target"])
            spec = lookup.get(target_gene)
            if spec is not None and not spec.druggable_pocket:
                continue
            axis = spec.axis if spec is not None else str(path["target_axis"])
            _add_pair(
                entry=entry,
                gene=target_gene,
                axis=axis,
                pair_kind="winning_path_ppi_target",
                source_path_type=str(path["path_type"]),
            )

        # 2. Winning-path Eleazar core genes with druggable pockets
        for path in mech_paths:
            el_gene = str(path["eleazar_gene"])
            spec = lookup.get(el_gene)
            if spec is not None and spec.druggable_pocket:
                _add_pair(
                    entry=entry,
                    gene=el_gene,
                    axis=spec.axis,
                    pair_kind="winning_path_eleazar_gene",
                    source_path_type=str(path["path_type"]),
                )

        # 3. Map non-pocket structural/secreted Eleazar genes onto axis representative pockets
        for path in mech_paths:
            el_gene = str(path["eleazar_gene"])
            spec = lookup.get(el_gene)
            if spec is not None and not spec.druggable_pocket:
                rep_pockets: tuple[str, ...] = TARGET_AXES[spec.axis][
                    "representative_pockets"
                ]
                for rep_gene in rep_pockets:
                    rep_spec = lookup[rep_gene]
                    _add_pair(
                        entry=entry,
                        gene=rep_gene,
                        axis=rep_spec.axis,
                        pair_kind="axis_representative_pocket",
                        source_path_type=str(path["path_type"]),
                    )

    return pairs


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the Eleazar 3D docking target-axes and drug-target pair manifest."
    )
    parser.add_argument(
        "--mechanistic-paths",
        type=Path,
        default=DEFAULT_MECH_PATHS,
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.mechanistic_paths.exists():
        print(
            f"Error: mechanistic paths file not found: {args.mechanistic_paths}",
            file=sys.stderr,
        )
        sys.exit(1)

    pairs = build_docking_pairs(args.mechanistic_paths)
    lookup = _target_lookup()
    unique_drugs = sorted({(p.drug_id, p.drug_name) for p in pairs})
    unique_targets = sorted({p.target_gene for p in pairs})
    by_kind: dict[str, int] = {}
    for p in pairs:
        by_kind[p.pair_kind] = by_kind.get(p.pair_kind, 0) + 1

    console = Console()

    axis_table = Table(
        title="Eleazar Target Axes (Druggable Pockets vs. Non-Pocket Provenance Genes)",
        header_style="bold magenta",
    )
    axis_table.add_column("Axis", style="bold cyan")
    axis_table.add_column("Description", style="white")
    axis_table.add_column("Druggable Eleazar Core", style="green")
    axis_table.add_column("Non-Pocket (Skipped)", style="dim")
    axis_table.add_column("Winning-Path PPI Pockets", style="yellow")
    for axis_name, axis_info in TARGET_AXES.items():
        specs: list[TargetSpec] = list(axis_info["targets"].values())
        core_ok = [
            s.gene for s in specs if s.role == "eleazar_core" and s.druggable_pocket
        ]
        core_skip = [
            s.gene for s in specs if s.role == "eleazar_core" and not s.druggable_pocket
        ]
        ppi_ok = [
            s.gene for s in specs if s.role == "ppi_bridge" and s.druggable_pocket
        ]
        axis_table.add_row(
            axis_name,
            axis_info["description"],
            ", ".join(core_ok),
            ", ".join(core_skip),
            ", ".join(ppi_ok),
        )
    console.print(axis_table)

    pair_table = Table(
        title=(
            f"Extracted Docking Pairs: {len(pairs)} pairs | "
            f"{len(unique_drugs)} drugs | {len(unique_targets)} receptors"
        ),
        header_style="bold green",
    )
    pair_table.add_column("Drug", style="bold white")
    pair_table.add_column("DrugBank", style="dim")
    pair_table.add_column("Target", style="cyan")
    pair_table.add_column("Axis", style="white")
    pair_table.add_column("Pair Kind", style="yellow")
    pair_table.add_column("Score", justify="right", style="green")
    for p in pairs:
        pair_table.add_row(
            p.drug_name,
            p.drug_id,
            p.target_gene,
            p.target_axis,
            p.pair_kind,
            f"{p.txgnn_score:.3f}",
        )
    console.print(pair_table)

    receptors_payload = [
        asdict(lookup[gene])
        if gene in lookup
        else {
            "gene": gene,
            "axis": "unknown",
            "role": "ppi_bridge",
            "druggable_pocket": True,
            "pocket_note": "",
        }
        for gene in unique_targets
    ]

    manifest: dict[str, Any] = {
        "source_mechanistic_paths": str(args.mechanistic_paths),
        "summary": {
            "num_axes": len(TARGET_AXES),
            "num_unique_drugs": len(unique_drugs),
            "num_unique_receptors": len(unique_targets),
            "num_docking_pairs": len(pairs),
            "pairs_by_kind": by_kind,
        },
        "target_axes": {
            axis_name: {
                "description": info["description"],
                "representative_pockets": list(info["representative_pockets"]),
                "targets": {g: asdict(s) for g, s in info["targets"].items()},
            }
            for axis_name, info in TARGET_AXES.items()
        },
        "unique_receptors": receptors_payload,
        "unique_drugs": [
            {"drug_id": did, "drug_name": dname} for did, dname in unique_drugs
        ],
        "docking_pairs": [asdict(p) for p in pairs],
    }

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    console.print(f"[green]Saved docking manifest to {args.output_path}[/green]")


if __name__ == "__main__":
    main()
