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

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt rich
python train_eleazar.py
python explain_eleazar.py   # add --skip-train to reuse saved GraphMask gates
```

Outputs are written to `outputs/eleazar_zeroshot/` (and `outputs/eleazar_zeroshot/graphmask/`).

## Results
Single-seed run (`seed=42`, Apple M3 Pro, `626.5s`, `7.37 GB` peak RAM under `12 GB` cap).

- **Validation (95/5)**: `0.9060` Macro AUROC / `0.8850` AUPRC full; `0.8134` Macro AUROC / `0.8017` AUPRC strict zero-shot (`393` diseases, `0` train drug edges).
- **Top clinical `net_score`** (`P(ind) × (1 − P(contra))`): `Lodoxamide` (`0.810`), `Aminobenzoic acid` (`0.807`), `Benzoic acid` (`0.784`), `Hemin` (`0.734`), `Cyclosporine` (`0.726`).
- **Top clinical `off-label use`**: `Sulfadiazine` (`0.969`), `Sulfasalazine` (`0.959`), `Auranofin` (`0.941`), `Penicillamine` (`0.912`), `Methotrexate` (`0.880`).
- **Top clinical `contraindication`**: `Idoxuridine` (`0.880`), `Sodium phosphate P 32` (`0.793`), `Teceleukin` (`0.768`), `Methoxsalen` (`0.704`), `Daptomycin` (`0.657`).
- **GraphMask (`indication`)**: masked `93.4%` L1 / `95.2%` L2 edges at `0.867` test AUROC (vs. `0.914` unmasked); strongest retained paths route through `scleroderma` (`Benzoic acid` `0.989`, `Aminobenzoic acid` `0.988`) and `acute intermittent porphyria` (`Hemin` `0.983`).
- **Sanity check**: held-out clinical `val_ind` mean AUROC `0.938` / R@25 `51.3%` (`176` diseases); cold-start `scleroderma` AUROC `0.997` (`Aminobenzoic acid` #2, `Bosentan` #3), `Sjögren-Larsson syndrome` surfaces lipid ERTs + spasticity/seizure drugs; no degree bias (`Spearman(score, deg_ind) = -0.12`, `0.00` top-15 overlap with unrelated diseases).
