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
```

Outputs are written to `outputs/eleazar_zeroshot/` (including `graphmask/` and `docking/`).

## Results
Single-seed run (`seed=42`, Apple M3 Pro, `626.5s`, `7.37 GB` peak RAM under `12 GB` cap).

- **Validation (95/5)**: `0.9060` Macro AUROC / `0.8850` AUPRC full; `0.8134` Macro AUROC / `0.8017` AUPRC strict zero-shot (`393` diseases, `0` train drug edges).
- **Top clinical `contraindication`**: `Idoxuridine` (`0.880`), `Sodium phosphate P 32` (`0.793`), `Teceleukin` (`0.768`), `Methoxsalen` (`0.704`), `Daptomycin` (`0.657`).
- **GraphMask (`indication`)**: masked `93.4%` L1 / `95.2%` L2 edges at `0.867` test AUROC (vs. `0.914` unmasked); strongest retained paths route through `scleroderma` (`Benzoic acid` `0.989`, `Aminobenzoic acid` `0.988`) and `acute intermittent porphyria` (`Hemin` `0.983`).
- **Sanity check**: held-out clinical `val_ind` mean AUROC `0.938` / R@25 `51.3%` (`176` diseases); cold-start `scleroderma` AUROC `0.997` (`Aminobenzoic acid` #2, `Bosentan` #3), `Sjögren-Larsson syndrome` surfaces lipid ERTs + spasticity/seizure drugs; no degree bias (`Spearman(score, deg_ind) = -0.12`, `0.00` top-15 overlap with unrelated diseases).

### Ranked Eleazar Candidates — Mechanistic + 3D Docking (8 / 90)
`90` top-50 union → `23` pruned core → `10` mechanistically validated → docked across `34` `(drug, target)` pairs (`17` verified receptors, AutoDock Vina `v1.2.7`, `exhaustiveness=32`, `5m03s`; **`9 strong`**, **`1 moderate`**; `LE = -affinity / heavy_atoms`) → ADMET/delivery triage (**`3 PASS`**, **`5 CAUTION`**; `2 FAIL` dropped):

| Rank | Drug | Best Dock (`kcal/mol`) | LE | Tier | Safety | TxGNN (Z) | Target Axes | Other Strong/Notable Pockets |
|---:|---|---|---:|:---:|---|---|---|---|
| 1 | `Isotretinoin` | `RARA` `-10.07` | `0.458` | `strong` | `CAUTION` *(BBW/xerosis)* | `0.615` (`4.44`) | `FBN1/TGF-β` | `SMAD3` `-5.67` |
| 2 | `Beraprost` | `TGFBR1` `-9.95` | `0.343` | `strong` | `CAUTION` *(non-US/t½)* | `0.264` (`3.68`) | `FBN1/TGF-β`, Lipid | `TGFBR2` `-8.57`, `CYP2C8` `-8.53` |
| 3 | `Sulfasalazine` | `TGFBR1` `-9.07` | `0.324` | `strong` | `CAUTION` *(prodrug/SJS)* | `0.956` (`11.24`) | `FBN1/TGF-β`, Lipid | `TGFBR2` `-8.18`, `CHUK` `-7.80`, `PTGS2` `-7.13` |
| 4 | `Riboflavin` | `ALDH3A2` `-7.83` | `0.290` | `strong` | **`PASS`** | `0.682` (`6.03`) | Lipid | `MAOA` `-6.45` |
| 5 | `Sulfadiazine` | `TGFBR1` `-6.89` | `0.405` | `strong` | `CAUTION` *(SJS risk)* | `0.959` (`5.60`) | `FBN1/TGF-β` | `TGFBR2` `-6.75` |
| 6 | `Acyclovir` | `PCK2` `-6.53` | `0.408` | `strong` | `CAUTION` *(renal neurotox)* | `0.498` (`3.03`) | `FBN1/TGF-β` | `SMAD3` `-4.53` |
| 7 | `Benzoic acid` | `TGFBR2` `-5.86` | `0.651` | `strong` | **`PASS`** | `0.784` (`7.84`) | `FBN1/TGF-β` | `TGFBR1` `-5.63` (`LE 0.626`) |
| 8 | `Aminobenzoic acid` | `TGFBR1` `-5.76` | `0.576` | `strong` | **`PASS`** | `0.807` (`5.18`) | `FBN1/TGF-β` | `TGFBR2` `-5.34` (`LE 0.534`) |

*Dropped (`FAIL`): `Norepinephrine` (IV-only vasopressor / extravasation necrosis), `Etidronic acid` (bone-bound bisphosphonate / weak docking). Apo AlphaFold `ALOX12B` (`AF-O75342`) also clashed sterically with bulky ligands (`Beraprost +1.81`, `Sulfasalazine +8.49 kcal/mol`) under rigid docking.*
