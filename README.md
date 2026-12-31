# Eleazar

**TxGNN-MLX** is a native Apple Silicon port of [TxGNN](https://github.com/mims-harvard/TxGNN) using **MLX** and **`mlx-graphs`** (no PyTorch or DGL). It ranks all `9,384` drugs in PrimeKG-Plus-RD for **Eleazar**—a fictional *Genshin Impact* disorder modeled here as a lipid-storage, fibrosis, and demyelinating peripheral neuropathy disease—and extracts GraphMask mechanistic paths.

## Data
- **Graph**: [PrimeKG-Plus-RD](https://doi.org/10.5281/zenodo.20796545) (2025 rebuild + rare lipid/neuro edges) — `129,208` nodes, `3.65M` train / `192k` val forward edges, cached as `.safetensors` under `data/eleazar_95_5_seed42/`.
- **Eleazar node (strict zero-shot)**: `16` `disease_protein` edges (`ALDH3A2`, `PHYH`, `PEX7`, `TGM1`, `ABCA12`, `ALOX12B`, `FBN1`, `TGFB1`, `TGFBR1`, `TGFBR2`, `SMAD3`, `CCN2`, `COL1A1`, `PMP22`, `MPZ`, `MFN2`), `14` `disease_phenotype_positive` edges, `0` drug edges, and `0` `disease_disease` edges.
- **Split**: undirected pairs are canonicalized and deduplicated before a stratified 95/5 split, with reverse edges mirrored inside each split to prevent leakage.

## Structure
- `TxGNN-MLX/dataset/` — Zenodo download, PrimeKG-Plus-RD `.safetensors` cache, and Eleazar node injection.
- `TxGNN-MLX/layers/` — `HeteroRGCNLayer`, `AttentionHeteroRGCNLayer`, `DistMultPredictor`, and `HeteroRGCN`.
- `TxGNN-MLX/model/` — `TxGNN` (pretrain, finetune, GraphMask, checkpointing, `12 GB` RAM cap) and `TxGNN_Eval`.
- `TxGNN-MLX/utilities/` — embedding init, negative samplers, evaluators, graph builders, and `TrainLogger`.
- `TxGNN-MLX/graph_mask_utils/` — MLX GraphMask modules (`HardConcrete`, `LagrangianOptimization`, `MILayerNorm`, etc.).
- `train_eleazar.py` — end-to-end strict zero-shot training, validation, and drug ranking CLI.
- `explain_eleazar.py` — `net_score` re-ranking, GraphMask training (`--skip-train` to reload), and path extraction.
- `prune_eleazar.py` — filters top-50 `net_score` / `off-label use` hits by contraindication, cross-disease promiscuity, and broad hub class.
- `extract_mechanistic_paths.py` — extracts GraphMask-gated (`> 0.5`) 2–3 hop paths hitting Eleazar's `FBN1/TGF-β`, lipid-clearance, or myelin targets.
- `docking/` — target-axis pocket manifest (`target_axes.py`), PubChem/RCSB/AlphaFold `PDBQT` prep (`fetch_structures.py`), local AutoDock Vina sweep (`run_vina.py`), and ChEMBL/openFDA/RDKit safety & delivery triage (`triage_admet.py`).
- `gene_editing/` — GRCh38/CDS variant verification (`fetch_variant_sequence.py`), CRISPR biophysics/epegRNA design (`crispr_scoring.py`), live `hg38` GGGenome + Ensembl ABE vs. Prime Editing head-to-head (`head_to_head.py`), and SpliceAI/Pangolin/MaxEntScan + `PE3` verification (`in_silico_splice_check.py`).

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt rich
python train_eleazar.py
python explain_eleazar.py   # add --skip-train to reuse saved GraphMask gates
python prune_eleazar.py
python extract_mechanistic_paths.py
python -m docking.target_axes
python -m docking.fetch_structures
python -m docking.run_vina
python -m docking.triage_admet
python -m gene_editing.fetch_variant_sequence
python -m gene_editing.head_to_head
python -m gene_editing.in_silico_splice_check
```

Outputs are written to `outputs/eleazar_zeroshot/` (including `graphmask/`, `docking/`, and `gene_editing/`).

## Results
- **Model performance**: Trained in `10m27s` on an Apple M3 Pro (`7.4 GB` peak RAM under the `12 GB` cap, `seed=42`). It reached **`0.906` Macro AUROC** (`0.885` AUPRC) on the 5% validation split and **`0.813` Macro AUROC** (`0.802` AUPRC) on strict zero-shot diseases with no known drug edges.
- **Real-disease sanity check**: On diseases it can actually be graded against, the model ranks known treatments near the top without collapsing onto high-degree hubs. Cold-start `scleroderma` hit **`0.997` AUROC** (`Aminobenzoic acid` #2, `Bosentan` #3), `Sjögren-Larsson syndrome` surfaced lipid-storage ERTs alongside spasticity and seizure therapies, and Eleazar shared `0.00` top-15 overlap with unrelated conditions (asthma, hypertension, psoriasis, rheumatoid arthritis).
- **From 90 hits down to 8 viable candidates**: Taking the union of the top 50 `net_score` and `off-label use` hits (`90` drugs), stripping promiscuous hubs and broad immunosuppressants left `23` core candidates. Requiring GraphMask-gated (`> 0.5`) mechanistic paths through Eleazar's gene targets (dropping shallow symptom-overlap and `ALB` carrier shortcuts) narrowed that to `10`. Docking those `10` across `34` `(drug, target)` pairs in `17` verified crystal/AlphaFold pockets (AutoDock Vina `v1.2.7`, `exhaustiveness=32`, `5m03s`) and running ChEMBL/openFDA safety triage left **8 practical drugs** (`3 PASS`, `5 CAUTION`; `Norepinephrine` and `Etidronic acid` failed delivery triage).

### Top 8 Ranked Candidates
Ordered by best AutoDock Vina binding affinity (`kcal/mol`; `LE = -affinity / heavy_atoms`):

| Rank | Drug | Best 3D Target | Affinity | Safety | Why It Stands Out / Caveats |
|---:|---|---|---:|:---:|---|
| 1 | `Isotretinoin` | `RARA` | `-10.07` (`LE 0.458`) | `CAUTION` | Strongest dock overall (positive-control retinoid pocket) with strong skin reach; FDA teratogenicity boxed warning and mucocutaneous dryness. |
| 2 | `Beraprost` | `TGFBR1` | `-9.95` (`LE 0.343`) | `CAUTION` | Strong multi-target antifibrotic dock (`TGFBR2 -8.57`, `CYP2C8 -8.53`) with peripheral vascular precedent; approved in East Asia (not US FDA), ~1h half-life. |
| 3 | `Sulfasalazine` | `TGFBR1` | `-9.07` (`LE 0.324`) | `CAUTION` | Highest TxGNN confidence (`0.956`, `Z=11.24`) and multi-target binding (`TGFBR2 -8.18`, `CHUK -7.80`, `PTGS2 -7.13`); colonic prodrug with rare sulfonamide SJS/neuropathy risk. |
| 4 | `Riboflavin` | `ALDH3A2` | `-7.83` (`LE 0.290`) | **`PASS`** | Directly docks the Sjögren-Larsson enzyme (`MAOA -6.45` as well); OTC vitamin B2 actively transported to skin and nerves via `RFVT1–3`, essentially non-toxic. |
| 5 | `Sulfadiazine` | `TGFBR1` | `-6.89` (`LE 0.405`) | `CAUTION` | Clean `TGFBR1`/`TGFBR2` (`-6.75`) binding with oral and topical formulations; carries sulfonamide SJS/TEN skin risk. |
| 6 | `Acyclovir` | `PCK2` | `-6.53` (`LE 0.408`) | `CAUTION` | Good skin and CSF penetration (`SMAD3 -4.53`); requires renal dosing to avoid rare `9-CMMG` neurotoxicity. |
| 7 | `Benzoic acid` | `TGFBR2` | `-5.86` (`LE 0.651`) | **`PASS`** | Highest ligand efficiency in the entire screen (`TGFBR1 -5.63`, `LE 0.626`), zero structural alerts, approved topical keratolytic and oral agent. |
| 8 | `Aminobenzoic acid` | `TGFBR1` | `-5.76` (`LE 0.576`) | **`PASS`** | High efficiency across `TGFBR1`/`TGFBR2` (`-5.34`, `LE 0.534`), strong dermal delivery, and historical antifibrotic skin use (`Potaba`); high pill burden/GI upset. |

*Top predicted contraindications: `Idoxuridine` (`0.880`), `Sodium phosphate P 32` (`0.793`), `Teceleukin` (`0.768`), `Methoxsalen` (`0.704`), and `Daptomycin` (`0.657`). Excluded at delivery triage (`FAIL`): `Norepinephrine` (IV-only acute vasopressor with extravasation necrosis) and `Etidronic acid` (bone-bound bisphosphonate with weak docking). Under rigid docking, the apo AlphaFold `ALOX12B` pocket (`AF-O75342`) also clashed sterically with bulky ligands (`Beraprost +1.81`, `Sulfasalazine +8.49 kcal/mol`).*

### Track 1: Gene Editing (`ALDH3A2 c.943C>T` — Verified In-Silico)
- **Locked target**: `ALDH3A2` `NM_000382.3:c.943C>T` (`p.Pro315Ser`, `rs72547571`), GRCh38 `chr17:19663335` (`+` strand), **Exon 7/10** — just **`2 bp` from the 5' splice acceptor** (Ensembl + UCSC verified, `CCA → TCA`).
- **ABE vs. Prime Editing head-to-head**: Canonical `SpCas9` **`PE2max + epegRNA`** decisively beat `SpRY-ABE8e` (**`55.4` vs. `18.5`** composite score). All four `SpRY-ABE8e` spacers hit the intronic poly-A/T flank, saturating GGGenome at `k = 3` with `20–111` active `≤ 2 mm` off-targets (`CFD 3.8–19.3`). By contrast, `PE2max` (`AACATCGGTAAGTACTGTTG`, `PAM = AGG`, nick `+4 nt`) had **`0`** `0–1 mm` hits, **`2`** intronic `2 mm` hits, **`1`** `3 mm` coding-exon overlap (`STXBP5`), **`MIT 86.5` / `CFD 46.9`**, and zero bystanders. Both `PE3` nicking candidates were rejected (`+90 nt`: `CFD 17.2`, `6` coding-exon hits; `-98 nt`: `CFD 1.8`, `9` coding-exon hits), locking **`PE2max` (single `epegRNA`)**.
- **In-silico splice safety (`SpliceAI` / `Pangolin` / `MaxEntScan`)**: The synonymous PAM-disrupting edit **`c.942C>A` (`p.Ala314=`, `AGG → GTG`, CFD `0.039`)** passed all three predictors cleanly (**`SpliceAI max Δ = 0.005`**, **`Pangolin max |Δ| = 0.008`**, **`MaxEntScan 8.78 → 9.02, +0.24`**, no cryptic `AG`). Pathogenic control `c.943C>T` also scored near-zero (`SpliceAI 0.050`, `Pangolin 0.019`, `MaxEntScan -0.29`), confirming pure missense pathology. (`c.942C>G` returned `CAUTION` at `MaxEntScan +1.06`; `c.942C>T` passed but retains `NAG` CFD `0.259`.)

| Mode | PBS / RTT | PBS `Tm` | Pred. Eff | `U6` Safe | 3' Extension (`RTT + PBS + linker + tevopreQ1`, 5'→3') | Role |
|---|---|---:|---:|:---:|---|---|
| **Silent PAM** (`c.943T>C` + `c.942C>A`, `AGG→GTG`) | `14 / 11 nt` (`CAGTACTTACCGAT` / `TTTAGCACCAA`) | `37.4 °C` | **`56.9`** | Y | `TTTAGCACCAACAGTACTTACCGATCTAGATCACGCGGTTCTATCTAGTTACGCGTTAAACCAACTAGAA` | **Locked primary** (splice `PASS`) |
| **Pure WT** (`c.943T>C` only) | `14 / 11 nt` (`CAGTACTTACCGAT` / `TTTAGCCCCAA`) | `37.4 °C` | `47.7` | Y | `TTTAGCCCCAACAGTACTTACCGATCTAGATCACGCGGTTCTATCTAGTTACGCGTTAAACCAACTAGAA` | Zero-extra-edit backup |

## Conclusion
Even without a single known Eleazar drug edge—and with zero `disease_disease` shortcuts—TxGNN-MLX paired with GraphMask, AutoDock Vina, and regulatory triage converges on a biologically coherent shortlist spanning both the metabolic/lipid and fibrotic halves of the disease:

- **Safest core pairing (`PASS`)**: **Riboflavin** (directly targets `ALDH3A2` with active skin/nerve transport and minimal toxicity) paired with **Benzoic acid** or **Aminobenzoic acid** (tiny, efficient `TGFBR1`/`TGFBR2` binders with established dermal/antifibrotic use).
- **Stronger antifibrotic options (`CAUTION`)**: **Beraprost** offers the strongest non-teratogenic `TGFBR1`/`TGFBR2` profile (though only regionally approved with a short half-life), while **Sulfasalazine** brings broad multi-target coverage and **Isotretinoin** leads raw binding affinity at the cost of a teratogenicity boxed warning and skin dryness.
- **Locked DNA-level candidate (Track 1)**: For `ALDH3A2 c.943C>T`, **`PE2max + epegRNA` (`Silent PAM c.942C>A`, `AGG → GTG`)** is locked over both `SpRY-ABE8e` and `PE3`—cleanly passing `SpliceAI` (`0.005`), `Pangolin` (`0.008`), and `MaxEntScan` (`+0.24`) while preserving `Pure WT` as a zero-extra-edit backup.

These rankings are computational hypotheses generated from a single-seed GNN and rigid-receptor docking—useful for prioritizing follow-up study, not clinical validation.
