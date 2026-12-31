# Eleazar

A native Apple Silicon computational therapeutic pipeline for **Eleazar**—combining **TxGNN-MLX** (a PyTorch/DGL-free port of [TxGNN](https://github.com/mims-harvard/TxGNN) built on **MLX** and **`mlx-graphs`**), **AutoDock Vina** 3D docking, regulatory/ADMET triage, **CRISPR Prime Editing** design, and native MLX **REINVENT4** de novo drug generation. It ranks all `9,384` drugs in PrimeKG-Plus-RD for repurposing, designs a single-guide DNA repair for a root-cause enzyme mutation, and generates brand-new `TGFBR1` antifibrotic leads.

## About Eleazar
In *Genshin Impact* (Sumeru), **Eleazar** is a chronic, progressive disorder marked by darkened, hardened, scaly patches of skin, stiffened joints, creeping numbness, severe fatigue, and eventual paralysis. To study it computationally with no known treatments, those symptoms are mapped onto three real-world biological axes:

- **Lipid clearance & skin barrier** (*Sjögren-Larsson / lamellar ichthyosis*): defective fatty-aldehyde and barrier-lipid metabolism (`ALDH3A2`, `PHYH`, `PEX7`, `TGM1`, `ABCA12`, `ALOX12B`) driving dark hyperkeratotic scaling and dry, thickened skin.
- **Cutaneous & connective-tissue fibrosis** (*systemic sclerosis / stiff-skin spectrum*): overactive TGF-β and collagen remodeling (`FBN1`, `TGFB1`, `TGFBR1`, `TGFBR2`, `SMAD3`, `CCN2`, `COL1A1`) driving skin hardening and loss of joint mobility.
- **Demyelinating peripheral neuropathy** (*Charcot-Marie-Tooth spectrum*): peripheral myelin and mitochondrial axonal degeneration (`PMP22`, `MPZ`, `MFN2`) driving hypoesthesia, distal muscle weakness, fatigue, and paralysis.

## Data
- **Graph**: [PrimeKG-Plus-RD](https://doi.org/10.5281/zenodo.20796545) (2025 rebuild + rare lipid/neuro edges) — `129,208` nodes, `3.65M` train / `192k` val forward edges, cached as `.safetensors` under `data/eleazar_95_5_seed42/`.
- **Eleazar node (strict zero-shot)**: `16` `disease_protein` edges spanning the three axes above, `14` `disease_phenotype_positive` edges, `0` drug edges, and `0` `disease_disease` edges.
- **Split**: undirected pairs are canonicalized and deduplicated before a stratified 95/5 split, with reverse edges mirrored inside each split to prevent leakage.

## Structure
```text
Eleazar/
|-- TxGNN-MLX/
|   |-- dataset/
|   |-- graph_mask_utils/
|   |-- layers/
|   |-- model/
|   `-- utilities/
|-- scripts/
|   |-- train_eleazar.py
|   |-- explain_eleazar.py
|   |-- prune_eleazar.py
|   `-- extract_mechanistic_paths.py
|-- docking/
|   |-- target_axes.py
|   |-- fetch_structures.py
|   |-- run_vina.py
|   `-- triage_admet.py
|-- gene_editing/
|   |-- fetch_variant_sequence.py
|   |-- crispr_scoring.py
|   |-- head_to_head.py
|   `-- in_silico_splice_check.py
`-- de_novo/
    |-- port_reinvent_prior.py
    |-- reinvent_mlx.py
    |-- prepare_corpus.py
    |-- scoring.py
    |-- mlx_smiles_rl.py
    `-- validate_candidates.py
```

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt rich
python scripts/train_eleazar.py
python scripts/explain_eleazar.py   # add --skip-train to reuse saved GraphMask gates
python scripts/prune_eleazar.py
python scripts/extract_mechanistic_paths.py
python -m docking.target_axes
python -m docking.fetch_structures
python -m docking.run_vina
python -m docking.triage_admet
python -m gene_editing.fetch_variant_sequence
python -m gene_editing.head_to_head
python -m gene_editing.in_silico_splice_check
python -m de_novo.port_reinvent_prior
python -m de_novo.prepare_corpus
python -m de_novo.mlx_smiles_rl
python -m de_novo.validate_candidates
```

Outputs are written to `outputs/eleazar_zeroshot/` (including `graphmask/`, `docking/`, `gene_editing/`, and `de_novo/`).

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

### Gene Editing (`ALDH3A2 c.943C>T`)
As a complement to small-molecule repurposing, the gene-editing pipeline designs a one-time DNA edit to fix **`ALDH3A2 c.943C>T` (`p.Pro315Ser`)**—a single-letter typo in the Sjögren-Larsson enzyme responsible for clearing toxic fatty aldehydes in skin and nerves. Because the typo sits just `2` letters inside Exon 7 next to a repetitive, T-rich intron boundary, choosing the right editor mattered more than usual:

- **Why Prime Editing (`PE2max`) beat Base Editing (`SpRY-ABE8e`)** (`55.4` vs. `18.5`): Base Editing had to reach into that repetitive DNA flank using a relaxed Cas9 variant (`SpRY`), causing its guides to match `20–111` unintended sites across the human genome (including coding genes like `WDFY3`) and saturating the genome search. Prime Editing uses a stricter, standard Cas9 enzyme aimed at unique coding DNA—yielding `0` close off-target matches (`0–1` mismatches), only `2` non-coding `2`-mismatch sites, and `1` distant `3`-mismatch coding overlap (`STXBP5`), with zero unintended neighboring edits. Both helper nicking guides (`PE3`) were dropped after hitting `6–9` other coding genes, keeping the design to a simpler single-guide **`PE2max`** system.
- **Why the extra silent edit passed safety checks**: Adding one silent letter change (`c.942C>A`) next to the repair keeps the exact same protein (`Ala314`) but hides the CRISPR landing site once the fix is written—stopping the editor from repeatedly re-cutting repaired DNA and lifting predicted efficiency from `47.7` to `56.9`. Because it sits `2` letters from an RNA splice boundary, three independent splice predictors (**SpliceAI `0.005`**, **Pangolin `0.008`**, **MaxEntScan `+0.24`**) checked whether it disrupts exon stitching; all three predicted virtually zero splicing risk.

| Design | What It Edits | Pred. Eff | Splice Risk | Role |
|---|---|---:|:---:|---|
| **Locked (`Silent PAM`)** | Fixes `c.943T>C` + silent `c.942C>A` to prevent re-cutting | **`56.9`** | Minimal (`PASS`) | Primary `PE2max` `epegRNA` |
| **Backup (`Pure WT`)** | Fixes `c.943T>C` only (no extra letter changed) | `47.7` | None | Conservative fallback |

*Full GRCh38 verification, genome-wide off-target tables, splice scores, and ready-to-order `epegRNA` sequences are saved in `outputs/eleazar_zeroshot/gene_editing/` (`in_silico_splice_check.json`).*

### De Novo Small Molecules (`TGFBR1` Kinase Pocket)
Rather than stopping at existing drugs, the `de_novo/` pipeline creates brand-new molecules aimed at the **`TGFBR1` kinase pocket** (`9J9D`, `1.34 Å` holo crystal) to shut down the fibrotic signaling driving Eleazar's skin hardening and joint stiffness. AstraZeneca's pretrained **REINVENT4** ChEMBL prior was ported directly to native MLX `.safetensors` (no PyTorch) and steered for `25` reinforcement-learning steps with AutoDock Vina, drug-likeness, synthetic ease, and strict novelty penalties—exploring **`628` clean candidates across `542` unique scaffolds** (plus bioisostere/BRICS analogs).

Re-docking the top `20` scaffolds at high precision (`exhaustiveness=32`) and checking public databases confirmed that **all `10/10` top leads are genuinely new**—absent from **PubChem, ChEMBL, and PrimeKG** (`max Tanimoto 0.21–0.36` vs. known `TGFBR1` actives), free of PAINS/Brenk alerts, synthetically straightforward (`SA 2.21–3.34`), and stronger-binding than both the co-crystallized ligand **`A1L30` (`-9.60 kcal/mol`)** and our top repurposing hit **`Beraprost` (`-9.95 kcal/mol`)**.

| Rank | `TGFBR1` / `TGFBR2` | `QED` / `SA` | `MaxTan` | Why It Stands Out |
|---:|---:|---:|---:|---|
| 1 | **`-11.64`** / `-10.88` | `0.57` / `2.67` | `0.33` | Strongest `TGFBR1` dock (`-2.04 kcal/mol` past `A1L30`), no `hERG` flag, open carbon exit site. |
| 6 | `-11.18` / `-11.38` | `0.54` / `2.66` | `0.24` | Best all-around inhibitor: anchors **both** `HIS283` and `SER280` hinge residues across `TGFBR1`/`TGFBR2`. |
| 2 | `-11.48` / `-10.42` | `0.54` / `2.61` | `0.23` | `HIS283` hinge binder with `+1.06 kcal/mol` selectivity for `TGFBR1` over `TGFBR2` (`cLogP 3.10`). |
| 8 | `-11.12` / **`-11.58`** | **`0.75`** / `2.68` | `0.23` | Most drug-like and efficient lead (`LE 0.445`) with the strongest `TGFBR2` dock. |

*As a PROTAC starting point, rank `#10` (`-11.02` / `-9.60 kcal/mol`, `+1.42` `TGFBR1`-selective) carries a fully solvent-exposed piperazine nitrogen (`1` burial contact) ready for linker attachment, though its basic amine flags mild `hERG` risk (`cLogP 4.28`). Full SMILES, PubChem/ChEMBL checks, and 3D `.pdbqt` poses for all `20` validated scaffolds are saved in `outputs/eleazar_zeroshot/de_novo/validated_denovo_candidates.json`.*

## Conclusion
Even without a single known Eleazar drug edge—and with zero `disease_disease` shortcuts—TxGNN-MLX paired with GraphMask, AutoDock Vina, and regulatory triage converges on a biologically coherent shortlist spanning both the metabolic/lipid and fibrotic halves of the disease:

- **Safest core pairing (`PASS`)**: **Riboflavin** (directly targets `ALDH3A2` with active skin/nerve transport and minimal toxicity) paired with **Benzoic acid** or **Aminobenzoic acid** (tiny, efficient `TGFBR1`/`TGFBR2` binders with established dermal/antifibrotic use).
- **Stronger antifibrotic options (`CAUTION`)**: **Beraprost** offers the strongest non-teratogenic `TGFBR1`/`TGFBR2` profile (though only regionally approved with a short half-life), while **Sulfasalazine** brings broad multi-target coverage and **Isotretinoin** leads raw binding affinity at the cost of a teratogenicity boxed warning and skin dryness.
- **Best DNA-repair design**: A single-guide **`PE2max` prime editor** carrying a splice-safe silent edit (`c.942C>A`) is the cleanest way to permanently fix `ALDH3A2 c.943C>T`—avoiding the genome-wide off-target risk of Base Editing and the extra coding hits of `PE3` helper guides, with a pure single-letter repair kept as backup.
- **Strongest new molecules**: Native MLX **REINVENT4** generated genuinely novel, easy-to-make `TGFBR1` kinase inhibitors (`#6` dual hinge binder, `#2` `TGFBR1`-selective, `#8` highest drug-likeness, `#10` PROTAC-ready exit handle) that out-dock both the `9J9D` crystal ligand and `Beraprost`—ready to prioritize for synthesis or wet-lab testing.

These rankings, editing designs, and de novo molecules are computational hypotheses generated from a single-seed GNN, rigid-receptor docking, and in-silico CRISPR/splicing/generative models—useful for prioritizing follow-up experiments, not clinical validation.
