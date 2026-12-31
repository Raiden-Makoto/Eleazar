from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from rich.console import Console
from rich.table import Table

ENSEMBL_REST = "https://rest.ensembl.org"
UCSC_REST = "https://api.genome.ucsc.edu"
HTTP_HEADERS = {
    "User-Agent": "Eleazar-GeneEditing/1.0",
    "Accept": "application/json",
}
DEFAULT_OUTPUT_DIR = Path("outputs/eleazar_zeroshot/gene_editing")

CODON_TABLE: dict[str, str] = {
    "TTT": "F",
    "TTC": "F",
    "TTA": "L",
    "TTG": "L",
    "CTT": "L",
    "CTC": "L",
    "CTA": "L",
    "CTG": "L",
    "ATT": "I",
    "ATC": "I",
    "ATA": "I",
    "ATG": "M",
    "GTT": "V",
    "GTC": "V",
    "GTA": "V",
    "GTG": "V",
    "TCT": "S",
    "TCC": "S",
    "TCA": "S",
    "TCG": "S",
    "CCT": "P",
    "CCC": "P",
    "CCA": "P",
    "CCG": "P",
    "ACT": "T",
    "ACC": "T",
    "ACA": "T",
    "ACG": "T",
    "GCT": "A",
    "GCC": "A",
    "GCA": "A",
    "GCG": "A",
    "TAT": "Y",
    "TAC": "Y",
    "TAA": "*",
    "TAG": "*",
    "CAT": "H",
    "CAC": "H",
    "CAA": "Q",
    "CAG": "Q",
    "AAT": "N",
    "AAC": "N",
    "AAA": "K",
    "AAG": "K",
    "GAT": "D",
    "GAC": "D",
    "GAA": "E",
    "GAG": "E",
    "TGT": "C",
    "TGC": "C",
    "TGA": "*",
    "TGG": "W",
    "CGT": "R",
    "CGC": "R",
    "CGA": "R",
    "CGG": "R",
    "AGT": "S",
    "AGC": "S",
    "AGA": "R",
    "AGG": "R",
    "GGT": "G",
    "GGC": "G",
    "GGA": "G",
    "GGG": "G",
}

AA_3LETTER: dict[str, str] = {
    "A": "Ala",
    "R": "Arg",
    "N": "Asn",
    "D": "Asp",
    "C": "Cys",
    "E": "Glu",
    "Q": "Gln",
    "G": "Gly",
    "H": "His",
    "I": "Ile",
    "L": "Leu",
    "K": "Lys",
    "M": "Met",
    "F": "Phe",
    "P": "Pro",
    "S": "Ser",
    "T": "Thr",
    "W": "Trp",
    "Y": "Tyr",
    "V": "Val",
    "*": "Ter",
}

_COMPLEMENT_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


@dataclass(frozen=True)
class VariantTargetSpec:
    gene: str
    rsid: str
    expected_refseq_prefix: str
    expected_cds_pos: int
    expected_ref_cds_base: str
    expected_alt_cds_base: str
    expected_wt_aa: str
    expected_mut_aa: str
    expected_aa_pos: int
    flank_bp: int = 150


LOCKED_TARGET = VariantTargetSpec(
    gene="ALDH3A2",
    rsid="rs72547571",
    expected_refseq_prefix="NM_000382",
    expected_cds_pos=943,
    expected_ref_cds_base="C",
    expected_alt_cds_base="T",
    expected_wt_aa="P",
    expected_mut_aa="S",
    expected_aa_pos=315,
    flank_bp=150,
)


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT_TABLE)[::-1]


def translate_codon(codon: str) -> str:
    upper = codon.upper()
    if len(upper) != 3 or upper not in CODON_TABLE:
        raise ValueError(f"Invalid DNA codon: {codon!r}")
    return CODON_TABLE[upper]


def translate_sequence(seq: str) -> str:
    if len(seq) % 3 != 0:
        raise ValueError(f"CDS length must be divisible by 3, got {len(seq)}")
    return "".join(translate_codon(seq[i : i + 3]) for i in range(0, len(seq), 3))


def _http_get_json(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
) -> Any:
    req_headers = HTTP_HEADERS if headers is None else {**HTTP_HEADERS, **headers}
    resp = requests.get(url, headers=req_headers, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _select_primary_mapping(variation_data: dict[str, Any]) -> dict[str, Any]:
    mappings = variation_data.get("mappings", [])
    primary = [
        m
        for m in mappings
        if m.get("coord_system") == "chromosome"
        and "_" not in str(m.get("seq_region_name", ""))
        and str(m.get("assembly_name", "")).upper().startswith("GRCH38")
    ]
    if not primary:
        primary = [
            m
            for m in mappings
            if m.get("coord_system") == "chromosome"
            and "_" not in str(m.get("seq_region_name", ""))
        ]
    if len(primary) != 1:
        raise RuntimeError(
            f"Expected 1 primary GRCh38 chromosome mapping, found {len(primary)}: {primary}"
        )
    mapping = primary[0]
    if int(mapping["start"]) != int(mapping["end"]):
        raise RuntimeError(f"Expected SNV (start == end), got mapping: {mapping}")
    return mapping


def _extract_mane_info(transcript: dict[str, Any]) -> tuple[bool, list[str]]:
    mane_raw = transcript.get("MANE")
    if not mane_raw:
        return False, []
    entries = mane_raw if isinstance(mane_raw, list) else [mane_raw]
    refseqs: list[str] = []
    is_select = False
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get("type") == "MANE_Select":
            is_select = True
        refseq_id = entry.get("id")
        if refseq_id:
            refseqs.append(str(refseq_id))
    return is_select, refseqs


def _resolve_transcript(
    gene_data: dict[str, Any],
    spec: VariantTargetSpec,
    pos: int,
) -> tuple[dict[str, Any], str, bool, list[str]]:
    transcripts = gene_data.get("Transcript", [])
    coding_txs = [tx for tx in transcripts if tx.get("biotype") == "protein_coding"]
    if not coding_txs:
        raise RuntimeError(f"No protein_coding transcripts found for {spec.gene}")

    matched: list[tuple[dict[str, Any], str, bool]] = []
    other_isoforms: list[str] = []

    # Fast path: check MANE metadata first to avoid dozens of xref calls.
    for tx in coding_txs:
        enst_id = str(tx["id"])
        is_mane_select, mane_refseqs = _extract_mane_info(tx)
        prefix_hits = [
            rid for rid in mane_refseqs if rid.startswith(spec.expected_refseq_prefix)
        ]
        if prefix_hits:
            matched.append((tx, prefix_hits[0], is_mane_select))
        for rid in mane_refseqs:
            if not rid.startswith(spec.expected_refseq_prefix):
                other_isoforms.append(f"{rid} ({enst_id})")

    if not matched:
        for tx in coding_txs:
            enst_id = str(tx["id"])
            is_mane_select, mane_refseqs = _extract_mane_info(tx)
            xrefs = _http_get_json(
                f"{ENSEMBL_REST}/xrefs/id/{enst_id}?external_db=RefSeq_mRNA"
            )
            refseq_ids = sorted(
                {
                    str(x["display_id"])
                    for x in xrefs
                    if isinstance(x, dict)
                    and str(x.get("display_id", "")).startswith("NM_")
                }
                | set(mane_refseqs)
            )
            prefix_hits = [
                rid for rid in refseq_ids if rid.startswith(spec.expected_refseq_prefix)
            ]
            if prefix_hits:
                matched.append((tx, prefix_hits[0], is_mane_select))
            for rid in refseq_ids:
                if not rid.startswith(spec.expected_refseq_prefix):
                    other_isoforms.append(f"{rid} ({enst_id})")

    if not matched:
        raise RuntimeError(
            f"Could not find transcript matching {spec.expected_refseq_prefix}.* for {spec.gene}"
        )

    matched.sort(
        key=lambda item: (
            not item[2],
            not bool(item[0].get("is_canonical")),
            -len(item[0].get("Exon", [])),
        )
    )
    tx, refseq_mrna, is_mane_select = matched[0]
    containing = [
        exon
        for exon in tx.get("Exon", [])
        if int(exon["start"]) <= pos <= int(exon["end"])
    ]
    if not containing:
        raise RuntimeError(
            f"Position {pos} does not fall inside any exon of {tx['id']} ({refseq_mrna})"
        )
    return tx, refseq_mrna, is_mane_select, sorted(set(other_isoforms))


def _audit_abe_guides(
    antisense_mut: str,
    cds_mut: str,
    cds_idx: int,
    pos: int,
    gene_strand: int,
    exon_start: int,
    exon_end: int,
    flank_bp: int,
) -> list[dict[str, Any]]:
    guides: list[dict[str, Any]] = []
    # 1-based protospacer position of target 'A' is flank_bp - s + 1 in [3..10]
    for s in range(flank_bp - 9, flank_bp - 1):
        if s < 0 or s + 23 > len(antisense_mut):
            continue
        spacer = antisense_mut[s : s + 20]
        pam = antisense_mut[s + 20 : s + 23]
        target_pos = flank_bp - s + 1
        assert antisense_mut[flank_bp] == "A"

        if pam[1:] == "GG":
            pam_class = "SpCas9 (NGG)"
            pam_tier = 0
        elif pam[1] == "G":
            pam_class = "SpCas9-NG (NGN)"
            pam_tier = 1
        elif pam[1] == "A" and 4 <= target_pos <= 8:
            pam_class = "SpRY (NRN)"
            pam_tier = 2
        else:
            continue

        bystanders: list[dict[str, Any]] = []
        for bystander_idx in range(2, 10):
            bystander_pos = bystander_idx + 1
            if bystander_pos == target_pos:
                continue
            if spacer[bystander_idx] != "A":
                continue

            coding_offset = target_pos - bystander_pos
            gpos = pos + coding_offset * gene_strand
            in_core_4_8 = 4 <= bystander_pos <= 8

            if exon_start <= gpos <= exon_end:
                b_cds_idx = cds_idx + coding_offset
                b_coding_base = cds_mut[b_cds_idx]
                if b_coding_base != "T":
                    raise RuntimeError(
                        f"Expected coding base 'T' paired with antisense 'A' at CDS {b_cds_idx + 1}, got {b_coding_base}"
                    )
                codon_start_0 = (b_cds_idx // 3) * 3
                aa_pos = (b_cds_idx // 3) + 1
                pos_in_codon = b_cds_idx % 3
                orig_codon = cds_mut[codon_start_0 : codon_start_0 + 3]
                edited_codon = (
                    orig_codon[:pos_in_codon] + "C" + orig_codon[pos_in_codon + 1 :]
                )
                orig_aa = translate_codon(orig_codon)
                edited_aa = translate_codon(edited_codon)
                if orig_aa == edited_aa:
                    consequence = "synonymous"
                elif orig_aa == "*" and edited_aa != "*":
                    consequence = "stop_loss"
                elif orig_aa != "*" and edited_aa == "*":
                    consequence = "nonsense"
                else:
                    consequence = "missense"
                bystanders.append(
                    {
                        "protospacer_pos": bystander_pos,
                        "in_core_window_4_8": in_core_4_8,
                        "genomic_pos": gpos,
                        "cds_pos": b_cds_idx + 1,
                        "aa_pos": aa_pos,
                        "location": "exonic",
                        "codon_change": f"{orig_codon}>{edited_codon}",
                        "aa_change": f"p.{AA_3LETTER[orig_aa]}{aa_pos}{AA_3LETTER[edited_aa]}",
                        "consequence": consequence,
                    }
                )
            else:
                dist_to_exon = (
                    exon_start - gpos if gpos < exon_start else gpos - exon_end
                )
                location = "splice_region" if dist_to_exon <= 2 else "intronic"
                bystanders.append(
                    {
                        "protospacer_pos": bystander_pos,
                        "in_core_window_4_8": in_core_4_8,
                        "genomic_pos": gpos,
                        "cds_pos": None,
                        "aa_pos": None,
                        "location": location,
                        "dist_to_exon_bp": dist_to_exon,
                        "codon_change": None,
                        "aa_change": None,
                        "consequence": location,
                    }
                )

        core_bystanders = [b for b in bystanders if b["in_core_window_4_8"]]
        blocking_core = [
            b
            for b in core_bystanders
            if b["consequence"]
            in {"missense", "stop_loss", "nonsense", "splice_region"}
        ]
        clean_core = (4 <= target_pos <= 8) and len(blocking_core) == 0

        guides.append(
            {
                "pam_class": pam_class,
                "pam_tier": pam_tier,
                "strand": "antisense",
                "spacer_20nt": spacer,
                "pam": pam,
                "target_pos_in_spacer": target_pos,
                "in_core_window_4_8": 4 <= target_pos <= 8,
                "bystanders_3_10": bystanders,
                "num_bystanders_in_4_8": len(core_bystanders),
                "clean_no_missense_bystander_in_4_8": clean_core,
            }
        )

    guides.sort(
        key=lambda g: (
            g["pam_tier"],
            not g["clean_no_missense_bystander_in_4_8"],
            not g["in_core_window_4_8"],
            abs(g["target_pos_in_spacer"] - 6),
            g["num_bystanders_in_4_8"],
        )
    )
    return guides


def _audit_prime_editing_nicks(
    coding_strand_mut: str,
    antisense_mut: str,
    flank_bp: int,
) -> list[dict[str, Any]]:
    sites: list[dict[str, Any]] = []
    for strand_name, seq in (
        ("coding_sense", coding_strand_mut),
        ("antisense", antisense_mut),
    ):
        for s in range(0, len(seq) - 22):
            pam = seq[s + 20 : s + 23]
            if pam[1:] != "GG":
                continue
            # SpCas9 nicks non-target strand between spacer positions 17 and 18 (s+16 | s+17)
            nick_right_idx = s + 17
            if flank_bp >= nick_right_idx:
                nick_to_edit_nt = (flank_bp - nick_right_idx) + 1
            else:
                nick_to_edit_nt = flank_bp - nick_right_idx
            # Keep nick sites placing the edit within [-5, +20] nt relative to nick
            if not (-5 <= nick_to_edit_nt <= 20):
                continue
            pam_disrupted_by_edit = (s + 21) <= flank_bp <= (s + 22)
            sites.append(
                {
                    "strand": strand_name,
                    "spacer_20nt": seq[s : s + 20],
                    "pam": pam,
                    "nick_between_idx": [s + 16, s + 17],
                    "nick_to_edit_nt": nick_to_edit_nt,
                    "ideal_pe_window_1_15": 1 <= nick_to_edit_nt <= 15,
                    "pam_disrupted_by_edit": pam_disrupted_by_edit,
                }
            )

    sites.sort(
        key=lambda site: (
            not site["ideal_pe_window_1_15"],
            not site["pam_disrupted_by_edit"],
            abs(site["nick_to_edit_nt"] - 5),
            site["strand"],
        )
    )
    return sites


def _write_fasta(path: Path, header: str, sequence: str, width: int = 70) -> None:
    lines = [f">{header}"]
    lines.extend(sequence[i : i + width] for i in range(0, len(sequence), width))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_summary(payload: dict[str, Any]) -> None:
    console = Console()
    loc = payload["locus"]
    tx = payload["transcript"]
    prot = payload["protein"]
    ver = payload["verification"]

    info = Table(
        title=f"Locked Gene-Editing Target: {payload['spec']['gene']} ({payload['spec']['rsid']})",
        show_header=False,
        box=None,
    )
    info.add_column("Field", style="bold cyan", no_wrap=True)
    info.add_column("Value")
    info.add_row(
        "GRCh38 Locus",
        f"chr{loc['chrom']}:{loc['pos']} (strand {'+' if loc['gene_strand'] == 1 else '-'})",
    )
    info.add_row(
        "Transcript",
        f"{tx['refseq_mrna']} / {tx['ensembl_transcript_id']} "
        f"(MANE Select: {tx['is_mane_select']}, Canonical: {tx['is_canonical']})",
    )
    info.add_row(
        "Exon & Boundaries",
        f"Exon {tx['exon_number']}/{tx['total_exons']} ({tx['exon_id']}, "
        f"{tx['exon_length']} bp) | 5' dist: {tx['dist_to_5p_exon_boundary']} bp | "
        f"3' dist: {tx['dist_to_3p_exon_boundary']} bp",
    )
    info.add_row(
        "Variant & Protein",
        f"{prot['hgvsc']} | {prot['hgvsp']} | codon {prot['wt_codon']} -> {prot['mut_codon']} "
        f"(pos {prot['pos_in_codon'] + 1}/3)",
    )
    info.add_row(
        "Peptide (±5 aa)",
        f"WT:  {prot['wt_peptide_window']}\nMUT: {prot['mut_peptide_window']}",
    )
    info.add_row(
        "Clinical Sig",
        ", ".join(loc["clinical_significance"]) or "N/A",
    )
    info.add_row(
        "Verifications",
        " | ".join(f"{k}={'OK' if v else 'FAIL'}" for k, v in ver.items()),
    )
    console.print(info)

    flank = payload["spec"]["flank_bp"]
    wt = payload["sequences"]["coding_strand_wt"]
    mut = payload["sequences"]["coding_strand_mut"]
    w = 30
    left = wt[flank - w : flank]
    right = wt[flank + 1 : flank + 1 + w]
    console.print("\n[bold]Coding-Strand ±30 bp Window (5' → 3'):[/bold]")
    console.print(f"  WT  : {left}[bold green][{wt[flank]}][/bold green]{right}")
    console.print(f"  MUT : {left}[bold red][{mut[flank]}][/bold red]{right}")

    abe_table = Table(title="\nABE Candidate Guides (antisense A→G to revert c.943T→C)")
    abe_table.add_column("PAM Class", style="cyan")
    abe_table.add_column("Spacer (20 nt)")
    abe_table.add_column("PAM", style="magenta")
    abe_table.add_column("A Pos", justify="right")
    abe_table.add_column("Core 4–8", justify="center")
    abe_table.add_column("Bystanders (3–10)")
    abe_table.add_column("Clean Core?", justify="center")
    for guide in payload["abe_guides"][:10]:
        if guide["bystanders_3_10"]:
            bys_str = "; ".join(
                f"A{b['protospacer_pos']}: {b['aa_change'] or b['location']} ({b['consequence']})"
                for b in guide["bystanders_3_10"]
            )
        else:
            bys_str = "none"
        abe_table.add_row(
            guide["pam_class"],
            guide["spacer_20nt"],
            guide["pam"],
            str(guide["target_pos_in_spacer"]),
            "Y" if guide["in_core_window_4_8"] else "N",
            bys_str,
            "[green]YES[/green]"
            if guide["clean_no_missense_bystander_in_4_8"]
            else "[yellow]NO[/yellow]",
        )
    console.print(abe_table)

    pe_table = Table(title="\nCanonical SpCas9 (NGG) Prime Editing Nick Sites")
    pe_table.add_column("Strand", style="cyan")
    pe_table.add_column("Spacer (20 nt)")
    pe_table.add_column("PAM", style="magenta")
    pe_table.add_column("Nick→Edit", justify="right")
    pe_table.add_column("Ideal 1–15", justify="center")
    pe_table.add_column("Disrupts PAM", justify="center")
    for site in payload["prime_editing_nick_sites"][:10]:
        pe_table.add_row(
            site["strand"],
            site["spacer_20nt"],
            site["pam"],
            f"{site['nick_to_edit_nt']:+d} nt",
            "[green]Y[/green]" if site["ideal_pe_window_1_15"] else "N",
            "[green]Y[/green]" if site["pam_disrupted_by_edit"] else "N",
        )
    console.print(pe_table)


def fetch_and_verify_variant(
    spec: VariantTargetSpec = LOCKED_TARGET,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    # 1. Ensembl Variation lookup
    variation = _http_get_json(f"{ENSEMBL_REST}/variation/human/{spec.rsid}")
    mapping = _select_primary_mapping(variation)
    chrom = str(mapping["seq_region_name"])
    pos = int(mapping["start"])
    mapping_strand = int(mapping["strand"])

    # 2. Ensembl Gene & Transcript lookup
    gene_data = _http_get_json(
        f"{ENSEMBL_REST}/lookup/symbol/homo_sapiens/{spec.gene}?expand=1;mane=1"
    )
    gene_id = str(gene_data["id"])
    gene_strand = int(gene_data["strand"])
    tx, refseq_mrna, is_mane_select, other_isoforms = _resolve_transcript(
        gene_data, spec, pos
    )
    transcript_id = str(tx["id"])
    is_canonical = bool(tx.get("is_canonical"))
    exons = tx.get("Exon", [])
    exon_number = -1
    target_exon: dict[str, Any] = {}
    for idx, exon in enumerate(exons, start=1):
        if int(exon["start"]) <= pos <= int(exon["end"]):
            exon_number = idx
            target_exon = exon
            break
    if exon_number == -1:
        raise RuntimeError(f"Failed to locate exon containing {chrom}:{pos}")

    exon_start = int(target_exon["start"])
    exon_end = int(target_exon["end"])
    exon_length = exon_end - exon_start + 1
    if gene_strand == 1:
        dist_to_5p = pos - exon_start
        dist_to_3p = exon_end - pos
    else:
        dist_to_5p = exon_end - pos
        dist_to_3p = pos - exon_start

    # 3. Ensembl VEP cross-check (refseq=1 returns RefSeq IDs; filter multiallelic by hgvsc)
    vep_list = _http_get_json(
        f"{ENSEMBL_REST}/vep/human/id/{spec.rsid}?hgvs=1;refseq=1;mane=1;canonical=1"
    )
    if not vep_list:
        raise RuntimeError(f"Empty VEP response for {spec.rsid}")
    vep_tx_list = vep_list[0].get("transcript_consequences", [])
    expected_hgvsc_token = f"c.{spec.expected_cds_pos}{spec.expected_ref_cds_base}>{spec.expected_alt_cds_base}"
    expected_hgvsp_token = (
        f"p.{AA_3LETTER[spec.expected_wt_aa]}{spec.expected_aa_pos}"
        f"{AA_3LETTER[spec.expected_mut_aa]}"
    )
    vep_match = next(
        (
            c
            for c in vep_tx_list
            if c.get("transcript_id") == refseq_mrna
            and expected_hgvsc_token in str(c.get("hgvsc", ""))
        ),
        None,
    )
    if vep_match is None:
        raise RuntimeError(
            f"VEP response missing {refseq_mrna}:{expected_hgvsc_token} consequence"
        )
    other_isoforms = sorted(
        set(other_isoforms)
        | {
            str(c["transcript_id"])
            for c in vep_tx_list
            if c.get("gene_symbol") == spec.gene
            and str(c.get("transcript_id", "")).startswith("NM_")
            and c.get("transcript_id") != refseq_mrna
        }
    )

    hgvsc = str(vep_match.get("hgvsc", ""))
    hgvsp = str(vep_match.get("hgvsp", ""))
    vep_verified = (
        expected_hgvsc_token in hgvsc
        and expected_hgvsp_token in hgvsp
        and int(vep_match.get("cds_start", -1)) == spec.expected_cds_pos
        and int(vep_match.get("protein_start", -1)) == spec.expected_aa_pos
        and vep_match.get("amino_acids")
        == f"{spec.expected_wt_aa}/{spec.expected_mut_aa}"
    )
    if not vep_verified:
        raise RuntimeError(f"VEP mismatch against locked target spec: {vep_match}")

    # 4. Ensembl CDS fetch & independent translation proof
    cds_resp = _http_get_json(f"{ENSEMBL_REST}/sequence/id/{transcript_id}?type=cds")
    cds_wt = str(cds_resp["seq"]).upper()
    if len(cds_wt) % 3 != 0:
        raise RuntimeError(f"CDS length {len(cds_wt)} is not divisible by 3")
    if cds_wt[:3] != "ATG":
        raise RuntimeError(f"CDS does not start with ATG: {cds_wt[:12]}")

    cds_idx = spec.expected_cds_pos - 1
    if cds_wt[cds_idx] != spec.expected_ref_cds_base:
        raise RuntimeError(
            f"Expected CDS base {spec.expected_ref_cds_base} at c.{spec.expected_cds_pos}, "
            f"got {cds_wt[cds_idx]}"
        )

    codon_index_0 = cds_idx // 3
    codon_start_0 = codon_index_0 * 3
    pos_in_codon = cds_idx % 3
    wt_codon = cds_wt[codon_start_0 : codon_start_0 + 3]
    mut_codon = (
        wt_codon[:pos_in_codon]
        + spec.expected_alt_cds_base
        + wt_codon[pos_in_codon + 1 :]
    )
    wt_aa = translate_codon(wt_codon)
    mut_aa = translate_codon(mut_codon)
    if (
        codon_index_0 + 1 != spec.expected_aa_pos
        or wt_aa != spec.expected_wt_aa
        or mut_aa != spec.expected_mut_aa
    ):
        raise RuntimeError(
            f"Translation mismatch: codon {codon_index_0 + 1} {wt_codon}({wt_aa}) -> "
            f"{mut_codon}({mut_aa})"
        )

    cds_mut = cds_wt[:cds_idx] + spec.expected_alt_cds_base + cds_wt[cds_idx + 1 :]
    win_start_aa = max(0, codon_index_0 - 5)
    win_end_aa = min(len(cds_wt) // 3, codon_index_0 + 6)
    wt_peptide_window = translate_sequence(cds_wt[win_start_aa * 3 : win_end_aa * 3])
    mut_peptide_window = translate_sequence(cds_mut[win_start_aa * 3 : win_end_aa * 3])

    # 5. GRCh38 genomic window (±flank_bp) + independent UCSC hg38 cross-check
    genomic_start = pos - spec.flank_bp
    genomic_end = pos + spec.flank_bp
    ensembl_seq_resp = _http_get_json(
        f"{ENSEMBL_REST}/sequence/region/human/{chrom}:{genomic_start}..{genomic_end}:1"
    )
    ensembl_seq = str(ensembl_seq_resp["seq"]).upper()

    ucsc_resp = _http_get_json(
        f"{UCSC_REST}/getData/sequence?genome=hg38;chrom=chr{chrom};"
        f"start={genomic_start - 1};end={genomic_end}"
    )
    ucsc_seq = str(ucsc_resp["dna"]).upper()

    expected_len = 2 * spec.flank_bp + 1
    if len(ensembl_seq) != expected_len:
        raise RuntimeError(
            f"Expected Ensembl genomic window length {expected_len}, got {len(ensembl_seq)}"
        )
    if ensembl_seq != ucsc_seq:
        raise RuntimeError(
            f"Ensembl GRCh38 and UCSC hg38 sequences disagree at chr{chrom}:{genomic_start}-{genomic_end}"
        )

    coding_strand_wt = (
        ensembl_seq if gene_strand == 1 else reverse_complement(ensembl_seq)
    )
    if coding_strand_wt[spec.flank_bp] != spec.expected_ref_cds_base:
        raise RuntimeError(
            f"Expected coding-strand base {spec.expected_ref_cds_base} at index {spec.flank_bp}, "
            f"got {coding_strand_wt[spec.flank_bp]}"
        )
    coding_strand_mut = (
        coding_strand_wt[: spec.flank_bp]
        + spec.expected_alt_cds_base
        + coding_strand_wt[spec.flank_bp + 1 :]
    )
    genomic_plus_mut = (
        coding_strand_mut if gene_strand == 1 else reverse_complement(coding_strand_mut)
    )
    antisense_wt = reverse_complement(coding_strand_wt)
    antisense_mut = reverse_complement(coding_strand_mut)

    # Exon / CDS overlap identity check
    ov_start = max(genomic_start, exon_start)
    ov_end = min(genomic_end, exon_end)
    if gene_strand == 1:
        coding_ov_start = ov_start - genomic_start
        coding_ov_end = ov_end - genomic_start + 1
        cds_ov_start = cds_idx + (ov_start - pos)
    else:
        coding_ov_start = genomic_end - ov_end
        coding_ov_end = genomic_end - ov_start + 1
        cds_ov_start = cds_idx + (pos - ov_end)
    cds_ov_end = cds_ov_start + (ov_end - ov_start + 1)
    genomic_exon_slice = coding_strand_wt[coding_ov_start:coding_ov_end]
    cds_exon_slice = cds_wt[cds_ov_start:cds_ov_end]
    if genomic_exon_slice != cds_exon_slice:
        raise RuntimeError(
            f"Exon genomic slice ({len(genomic_exon_slice)} bp) does not match CDS slice"
        )

    # 6. Candidate ABE & Prime Editing audits
    abe_guides = _audit_abe_guides(
        antisense_mut=antisense_mut,
        cds_mut=cds_mut,
        cds_idx=cds_idx,
        pos=pos,
        gene_strand=gene_strand,
        exon_start=exon_start,
        exon_end=exon_end,
        flank_bp=spec.flank_bp,
    )
    pe_nicks = _audit_prime_editing_nicks(
        coding_strand_mut=coding_strand_mut,
        antisense_mut=antisense_mut,
        flank_bp=spec.flank_bp,
    )

    payload: dict[str, Any] = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "spec": asdict(spec),
        "locus": {
            "assembly": "GRCh38",
            "chrom": chrom,
            "pos": pos,
            "window_start_1based": genomic_start,
            "window_end_1based": genomic_end,
            "variant_index_0based": spec.flank_bp,
            "mapping_strand": mapping_strand,
            "gene_strand": gene_strand,
            "allele_string": mapping.get("allele_string"),
            "clinical_significance": variation.get("clinical_significance", []),
            "minor_allele": variation.get("minor_allele"),
            "MAF": variation.get("MAF"),
        },
        "transcript": {
            "gene_id": gene_id,
            "ensembl_transcript_id": transcript_id,
            "refseq_mrna": refseq_mrna,
            "is_mane_select": is_mane_select,
            "is_canonical": is_canonical,
            "total_exons": len(exons),
            "exon_number": exon_number,
            "exon_id": str(target_exon["id"]),
            "exon_start": exon_start,
            "exon_end": exon_end,
            "exon_length": exon_length,
            "dist_to_5p_exon_boundary": dist_to_5p,
            "dist_to_3p_exon_boundary": dist_to_3p,
            "cds_length": len(cds_wt),
            "other_refseq_isoforms": other_isoforms,
        },
        "protein": {
            "hgvsc": hgvsc,
            "hgvsp": hgvsp,
            "cds_pos_1based": spec.expected_cds_pos,
            "aa_pos_1based": spec.expected_aa_pos,
            "pos_in_codon": pos_in_codon,
            "wt_codon": wt_codon,
            "mut_codon": mut_codon,
            "wt_aa": wt_aa,
            "mut_aa": mut_aa,
            "peptide_window_range_1based": [win_start_aa + 1, win_end_aa],
            "wt_peptide_window": wt_peptide_window,
            "mut_peptide_window": mut_peptide_window,
        },
        "verification": {
            "ensembl_ucsc_exact_match": ensembl_seq == ucsc_seq,
            "coding_exon_cds_exact_match": genomic_exon_slice == cds_exon_slice,
            "vep_hgvs_match": vep_verified,
            "codon_translation_match": (
                wt_aa == spec.expected_wt_aa and mut_aa == spec.expected_mut_aa
            ),
            "coding_ref_base_match": coding_strand_wt[spec.flank_bp]
            == spec.expected_ref_cds_base,
        },
        "sequences": {
            "genomic_plus_wt": ensembl_seq,
            "genomic_plus_mut": genomic_plus_mut,
            "coding_strand_wt": coding_strand_wt,
            "coding_strand_mut": coding_strand_mut,
            "antisense_wt": antisense_wt,
            "antisense_mut": antisense_mut,
        },
        "abe_guides": abe_guides,
        "prime_editing_nick_sites": pe_nicks,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "aldh3a2_c943ct_target.json"
    wt_fa_path = output_dir / "aldh3a2_wt.fa"
    mut_fa_path = output_dir / "aldh3a2_mut_c943ct.fa"

    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    strand_sym = "+" if gene_strand == 1 else "-"
    wt_header = (
        f"{spec.gene}_WT|{refseq_mrna}|{transcript_id}|"
        f"GRCh38:chr{chrom}:{genomic_start}-{genomic_end}({strand_sym})|"
        f"exon{exon_number}|var_idx={spec.flank_bp}|base={spec.expected_ref_cds_base}"
    )
    mut_header = (
        f"{spec.gene}_c943CT_pPro315Ser|{spec.rsid}|{refseq_mrna}|{transcript_id}|"
        f"GRCh38:chr{chrom}:{genomic_start}-{genomic_end}({strand_sym})|"
        f"exon{exon_number}|var_idx={spec.flank_bp}|base={spec.expected_alt_cds_base}"
    )
    _write_fasta(wt_fa_path, wt_header, coding_strand_wt)
    _write_fasta(mut_fa_path, mut_header, coding_strand_mut)

    _print_summary(payload)
    print(f"\nSaved JSON : {json_path}")
    print(f"Saved FASTA: {wt_fa_path}")
    print(f"Saved FASTA: {mut_fa_path}")
    return payload


def main() -> None:
    fetch_and_verify_variant(LOCKED_TARGET, DEFAULT_OUTPUT_DIR)


if __name__ == "__main__":
    main()
