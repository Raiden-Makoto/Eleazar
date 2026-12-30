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

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt rich
python train_eleazar.py
python explain_eleazar.py   # add --skip-train to reuse saved GraphMask gates
python prune_eleazar.py
python extract_mechanistic_paths.py
```

Outputs are written to `outputs/eleazar_zeroshot/` (and `outputs/eleazar_zeroshot/graphmask/`).

## Results
Single-seed run (`seed=42`, Apple M3 Pro, `626.5s`, `7.37 GB` peak RAM under `12 GB` cap).

- **Validation (95/5)**: `0.9060` Macro AUROC / `0.8850` AUPRC full; `0.8134` Macro AUROC / `0.8017` AUPRC strict zero-shot (`393` diseases, `0` train drug edges).
- **Top clinical `contraindication`**: `Idoxuridine` (`0.880`), `Sodium phosphate P 32` (`0.793`), `Teceleukin` (`0.768`), `Methoxsalen` (`0.704`), `Daptomycin` (`0.657`).
- **GraphMask (`indication`)**: masked `93.4%` L1 / `95.2%` L2 edges at `0.867` test AUROC (vs. `0.914` unmasked); strongest retained paths route through `scleroderma` (`Benzoic acid` `0.989`, `Aminobenzoic acid` `0.988`) and `acute intermittent porphyria` (`Hemin` `0.983`).
- **Sanity check**: held-out clinical `val_ind` mean AUROC `0.938` / R@25 `51.3%` (`176` diseases); cold-start `scleroderma` AUROC `0.997` (`Aminobenzoic acid` #2, `Bosentan` #3), `Sjögren-Larsson syndrome` surfaces lipid ERTs + spasticity/seizure drugs; no degree bias (`Spearman(score, deg_ind) = -0.12`, `0.00` top-15 overlap with unrelated diseases).

### Validated Eleazar Candidates (10 / 90)
Filtered `90` unique top-50 `net_score` / `off-label use` hits → `23` pruned core → **`10` mechanistically validated** (no `effect/phenotype` or `ALB` shortcuts; all gates `> 0.5` on `strict_3hop`, endpoints `> 0.5` on `endpoint_ppi`):

| Drug | Tier | Score | Z | Target Axes | Key Path |
|---|---|---:|---:|---|---|
| `Sulfasalazine` | `strict_3hop+ppi` | `0.956` | `11.24` | `FBN1/TGF-β`, Lipid | `TGFB1 → ulcerative colitis`; `SMAD3–RELA`, `ALOX12B–PTGS2` |
| `Norepinephrine` | `strict_3hop+ppi` | `0.265` | `3.90` | `FBN1/TGF-β`, Lipid, Myelin | `TGFBR2 → pulmonary emphysema`; `ALDH3A2–ADRB2`, `PMP22–SLC18A1` |
| `Beraprost` | `strict_3hop+ppi` | `0.264` | `3.68` | `FBN1/TGF-β`, Lipid | `TGFB1 → PAH`; `ALOX12B–CYP2C8` |
| `Sulfadiazine` | `strict_3hop` | `0.959` | `5.60` | `FBN1/TGF-β` | `TGFB1 → ulcerative colitis` |
| `Aminobenzoic acid` | `strict_3hop` | `0.807` | `5.18` | `FBN1/TGF-β` | `COL1A1 → Peyronie disease` |
| `Benzoic acid` | `strict_3hop` | `0.784` | `7.84` | `FBN1/TGF-β` | `COL1A1 → Peyronie disease` |
| `Riboflavin` | `endpoint_ppi` | `0.682` | `6.03` | Lipid | `ALDH3A2–MAOA` (`0.846`) |
| `Etidronic acid` | `endpoint_ppi` | `0.665` | `8.49` | `FBN1/TGF-β` | `TGFBR2–PTPRS` (`0.951`) |
| `Isotretinoin` | `endpoint_ppi` | `0.615` | `4.44` | `FBN1/TGF-β` | `SMAD3–RARA` (`0.738`) |
| `Acyclovir` | `endpoint_ppi` | `0.498` | `3.03` | `FBN1/TGF-β` | `SMAD3–PCK2` (`0.912`) |
