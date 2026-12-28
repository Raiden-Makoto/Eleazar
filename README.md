# Eleazar

## Introduction
Eleazar is a fictional chronic illness from Sumeru (*Genshin Impact*). It is a manifestation of *The Withering* (a type of hostile environment) on the human body which typically shows up as dark, hardened scales growing on a person's body, with slight numbness in the affected area. Patients experience fatigue and progressive nerve damage as the disease progresses, especially as the scales develop into ulcers and then necrose. Eventually they are no longer to control their own bodies and become immobile. In-game, it has no known cure but was eradicated when Irminsul (a mythical tree) was cleansed.

A real-world equivalent would be an environmentally triggered lipid-storage and fibrosis disorder—driven by a defective metabolic enzyme (like ALDH3A2 or PHYH) whose accumulating toxic byproduct simultaneously cross-links skin into dark scales, activates FBN1/TGF-β tissue hardening, and strips the myelin off peripheral nerves.

## About
**TxGNN-MLX** is a native Apple Silicon port of [TxGNN](https://github.com/mims-harvard/TxGNN) built with **MLX** and **`mlx-graphs`** (no PyTorch or DGL dependency). It ranks all **9,384** drugs in PrimeKG-Plus-RD as either indications (likely to help) or contraindications (likely to worsen Eleazar)—alongside GraphMask step-by-step biochemical path explanations.

## Data
- **Knowledge Graph**: [PrimeKG-Plus-RD](https://doi.org/10.5281/zenodo.20796545) (Zenodo archive), rebuilt from public biomedical databases updated through December 2025 plus 550 literature-curated edges for four rare neurological/lipid-storage disorders (Niemann-Pick type C, Batten, Canavan, and Tay-Sachs).
- **Scale (with Eleazar injected)**: **129,208** nodes across 10 node types and 30 relation types (`7,683,631` raw rows → `3,649,550` train / `192,080` val canonical forward edges):
  - `drug`: `9,384`
  - `disease`: `19,885` (including Eleazar)
  - `gene/protein`: `23,562`
  - `effect/phenotype`: `18,688`
  - Plus `biological_process` (`25,153`), `anatomy` (`14,607`), `molecular_function` (`10,143`), `cellular_component` (`4,058`), `pathway` (`2,848`), and `exposure` (`880`).
- **Eleazar Node (Strict Zero-Shot)**: Injected as a `disease` node (`ELEAZAR`) with **0** drug edges and **0** `disease_disease` edges—forcing predictions to generalize from shared mechanisms and phenotypes rather than disease-neighbor shortcuts:
  - **`disease_protein` (16)**: `ALDH3A2`, `PHYH`, `PEX7`, `TGM1`, `ABCA12`, `ALOX12B`, `FBN1`, `TGFB1`, `TGFBR1`, `TGFBR2`, `SMAD3`, `CCN2`, `COL1A1`, `PMP22`, `MPZ`, `MFN2`
  - **`disease_phenotype_positive` (14)**: `Ichthyosis` (*Generalized ichthyosis*), `Hyperkeratosis`, `Hyperpigmentation of the skin` (*Generalized hyperpigmentation*), `Dry skin`, `Thickened skin`, `Scleroderma` (*Proximal scleroderma*), `Flexion contracture`, `Limitation of joint mobility`, `Peripheral neuropathy`, `Demyelinating peripheral neuropathy`, `Hypoesthesia`, `Distal muscle weakness`, `Paralysis`, `Fatigue`
- **Pipeline & Caching**:
  1. Loads `kg.csv` with `x_id`/`y_id` preserved as strings.
  2. Canonicalizes forward edges (`drug -> disease`, `x_type < y_type`, `x_id <= y_id`) and deduplicates undirected pairs **before** splitting to eliminate reverse-edge train/val leakage.
  3. Injects Eleazar's 30 edges and pins 100% of them to `train`.
  4. Re-indexes unique `(type, id)` pairs to contiguous `0..N-1` `int32` per node type.
  5. Stratified 95/5 split per relation on forward edges.
  6. Mirrors reverse edges (`rev_*` / flipped homogeneous pairs) independently inside `train` and `val`.
  7. Caches `train_edges.safetensors` (~56 MB), `val_edges.safetensors` (~2.9 MB), and `mappings.json` (~8.4 MB) under `data/eleazar_95_5_seed42/` for ~0.05s reloads into `mlx_graphs.data.HeteroGraphData`.

## Project Structure
- `TxGNN-MLX/dataset/` — `DataLoader.py` (Zenodo download/extraction, PrimeKG-Plus-RD caching, `complex_disease` / `full_graph` / Eleazar 95/5 splits) and `eleazar.py` (Eleazar target node & entity resolution).
- `TxGNN-MLX/utilities/` — MLX ports of node embedding init, negative samplers (`FullGraphNegativeSampler`, `MinibatchNegativeSampler`), graph construction, KG preprocessing/splitting, cosine similarity, centered RMSprop optimizer, evaluators (`evaluate_fb`, `evaluate_graphmask`), and helpers.
- `TxGNN-MLX/graph_mask_utils/` — MLX ports of GraphMask components (`HardConcrete`, `SigmoidPenalty`, `LagrangianOptimization`, `MultipleInputLayerNorm`, `MovingAverage`).
- `TxGNN-MLX/layers/` — *(in progress)*
- `TxGNN-MLX/model/` — *(in progress)*

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```python
import sys
sys.path.insert(0, "TxGNN-MLX")

from dataset.DataLoader import DataLoader

dl = DataLoader("data", use_rd=True)
train_graph, val_edges, mappings = dl.prepare_eleazar_dataset(
    seed=42, val_frac=0.05, feature_dim=100
)
```
