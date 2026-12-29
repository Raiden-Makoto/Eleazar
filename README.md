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
- `TxGNN-MLX/utilities/` — MLX ports of node embedding init, negative samplers (`FullGraphNegativeSampler`, `MinibatchNegativeSampler`), graph construction, KG preprocessing/splitting, cosine similarity, centered RMSprop optimizer, evaluators (`evaluate_fb`, `evaluate_graphmask`), `TrainLogger` (`rich` + JSONL local logging), and helpers.
- `TxGNN-MLX/graph_mask_utils/` — MLX ports of GraphMask components (`HardConcrete`, `SigmoidPenalty`, `LagrangianOptimization`, `MultipleInputLayerNorm`, `MovingAverage`).
- `TxGNN-MLX/layers/` — `HeteroRGCNLayer.py`, `AttentionHeteroRGCNLayer.py`, `DistMultPredictor.py` (sparse disease-profile prototype aggregation), and `HeteroRGCN.py` (optional trainable node embeddings, dropout, GraphMask hooks).
- `TxGNN-MLX/model/` — `TxGNN.py` (pretraining, finetuning with DD message-passing dropout and hybrid negative sampling, GraphMask training, `.safetensors` checkpointing, 12 GB MLX memory cap) and `TxGNN_eval.py` (`TxGNN_Eval` disease-centric evaluation, clinical-drug filtering, and `net_score` / `indication − contraindication` margin ranking).
- `train_eleazar.py` — end-to-end CLI runner for Eleazar zero-shot training, strict zero-shot validation, and drug ranking.
- `explain_eleazar.py` — `net_score` re-ranking and GraphMask mechanistic path extraction (`2-hop`, `3-hop` PPI, and prototype-disease bridges).

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install rich
```

```python
import sys
sys.path.insert(0, "TxGNN-MLX")

from dataset.DataLoader import DataLoader

dl = DataLoader("data", use_rd=True)
train_graph, val_edges, mappings = dl.prepare_eleazar_dataset(
    seed=42, val_frac=0.05, feature_dim=128
)
```

## Training
Run the full Eleazar zero-shot training, strict zero-shot validation, and drug-ranking pipeline:

```bash
python train_eleazar.py
```

Key defaults (tuned for Apple M3 Pro with a 12 GB MLX memory cap):
- `--feature-dim 128` (`--n-hid 128`, `--n-out 128`, `--trainable-node-emb`, `--dropout 0.2`)
- `--sim-measure all_nodes_profile_more` (`--agg-measure rarity`, `--proto-num 5`)
- `--pretrain-epochs 5 --pretrain-steps 20 --pretrain-batch-size 40000 --pretrain-lr 2e-3`
- `--finetune-epochs 120 --finetune-lr 2e-3 --weight-decay 1e-3 --dd-mp-dropout 0.5`
- `--neg-sampling-mode hybrid` (`fix_dst` + uniform `corrupt_dst` + cross-relation indication↔contraindication hard negatives, class-balanced BCE)
- `--memory-limit-gb 12.0 --cache-limit-gb 2.0`

Outputs are written to `outputs/eleazar_zeroshot/` (`eleazar_predictions.json`, `eleazar_similar_diseases.json`, `val_metrics.json`, `train_log.jsonl`, and `checkpoint/{config.json,model.safetensors}`).

To re-rank candidates by `net_score = P(ind) × (1 − P(contra))` and train **GraphMask** for mechanistic gene/phenotype explanations:

```bash
python explain_eleazar.py
```

*(Pass `--skip-train` after the first run to reload `outputs/eleazar_zeroshot/graphmask/checkpoint` and regenerate explanations in ~10s.)*

## Preliminary Results (Eleazar Strict Zero-Shot)
> **Preliminary**: Single-seed run (`seed=42`) prior to hyperparameter sweeps, multi-seed ensembling, and GraphMask path validation. Eleazar is held strictly zero-shot with **0** drug edges and **0** `disease_disease` edges.

- **Hardware / Runtime**: Apple M3 Pro — `626.5s` (`10m27s`), **`7.37 GB`** peak RAM (capped at `12.0 GB`), `18,304,386` parameters (best checkpoint: epoch `100`).

### Validation Performance (95/5 Split)
| Evaluation | Macro AUROC | Macro AUPRC | Micro AUROC | Micro AUPRC |
|---|---:|---:|---:|---:|
| **Full 5% Validation** | `0.9060` | `0.8850` | `0.8797` | `0.8549` |
| **Strict Zero-Shot Validation** *(393 diseases, 0 train DD edges)* | `0.8134` | `0.8017` | `0.7876` | `0.7615` |

Per-relation full validation AUROC: `rev_off-label use` `0.9579`, `off-label use` `0.9424`, `rev_indication` `0.9147`, `indication` `0.9130`, `contraindication` `0.8786`, `rev_contraindication` `0.8296`.

### Closest Biological Neighbor Diseases (`all_nodes_profile_more`)
1. `pulmonary emphysema` (`0.1013`)
2. `scleroderma` (`0.0976`)
3. `pellagra` (`0.0913`)
4. `acute intermittent porphyria` (`0.0725`)
5. `vitamin A deficiency` (`0.0690`)
*(also includes `Lyme disease`, `cirrhosis of liver`, `shigellosis`, `Legionnaires' disease`, and `keloid` in the top 10)*

### Preliminary Top Clinical Drug Candidates
*(Zero overlap between top `indication` and `contraindication` candidates; filtered to drugs participating in clinical DD edges.)*

| Relation | Top Preliminary Candidates |
|---|---|
| **`indication`** | `Lodoxamide` (`0.8103`), `Aminobenzoic acid` (`0.8076`), `Epoetin beta` (`0.7909`), `Benzoic acid` (`0.7838`), `Hemin` (`0.7346`), `Cyclosporine` (`0.7265`), `Povidone-iodine` (`0.6883`), `Riboflavin` (`0.6816`) |
| **`off-label use`** | `Sulfadiazine` (`0.9690`), `Sulfasalazine` (`0.9586`), `Auranofin` (`0.9412`), `Aurothioglucose` (`0.9389`), `Penicillamine` (`0.9119`), `Sodium aurothiomalate` (`0.9117`), `Methotrexate` (`0.8796`), `Indomethacin` (`0.8657`), `Diclofenac` (`0.8383`), `Azathioprine` (`0.7631`) |
| **`contraindication`** | `Idoxuridine` (`0.8795`), `Sodium phosphate P 32` (`0.7929`), `Teceleukin` (`0.7682`), `Methoxsalen` (`0.7043`), `Daptomycin` (`0.6572`), `Arterolane` (`0.6431`), `Protamine sulfate` (`0.6244`), `Clortermine` (`0.5998`) |
| **`net_score` (`P(ind) × (1 − P(contra))`)** | `Lodoxamide` (`0.8101`), `Aminobenzoic acid` (`0.8067`), `Benzoic acid` (`0.7837`), `Hemin` (`0.7344`), `Cyclosporine` (`0.7257`), `Epoetin beta` (`0.7046`), `Riboflavin` (`0.6816`), `Hydroxyamphetamine` (`0.6812`), `Parathiazine` (`0.6222`), `Strontium ranelate` (`0.5741`) |

### Preliminary GraphMask Mechanistic Explanations (`indication`)
Trained GraphMask (`40` epochs/layer, `allowance=0.005`, `13.30 GB` peak during full L0+L1 benchmark, `2m54s` on Apple M3 Pro):
- **Sparsity vs. Fidelity**: masked **`93.44%`** of Layer-1 edges (`6,820,069`) and **`95.15%`** of Layer-2 edges (`6,945,415`) while retaining **`0.8665`** test AUROC (`0.9139` unmasked; val BCE improved `0.5981 → 0.5143`).
- **Top retained prototype-disease paths** (`gate ≈ 0.98–0.99`):
  - **`Benzoic acid`** → `scleroderma` (`gate=0.9887`, shared: `Thickened skin`, `Proximal scleroderma`) ~> `Eleazar`
  - **`Aminobenzoic acid`** → `scleroderma` (`gate=0.9882`, shared: `Thickened skin`, `Proximal scleroderma`) ~> `Eleazar`
  - **`Hemin`** → `acute intermittent porphyria` (`gate=0.9834`, shared: `Peripheral neuropathy`, `Distal muscle weakness`, `Paralysis`) ~> `Eleazar`
- **Highest-gated direct Eleazar inputs (L2 gate)**: `Paralysis` (`0.0113`), `Fatigue` (`0.0060`), `Flexion contracture` (`0.0035`), `Peripheral neuropathy` (`0.0035`), `Limitation of joint mobility` (`0.0029`), `Generalized ichthyosis` (`0.0026`), `Proximal scleroderma` (`0.0026`), and top gene **`TGFBR1`** (`0.0020`; all 16 Eleazar genes retain high L1 gates of `0.77–0.99`, led by `TGM1` `0.993`, `ABCA12` `0.991`, `ALOX12B` `0.988`, `MFN2` `0.986`, `PMP22` `0.982`, and `ALDH3A2` `0.981`).
- **Additional multi-hop paths**: `Cyclosporine` connects via `Fatigue`, `Peripheral neuropathy`, `Hyperkeratosis`, and `CYP2C19 → ALOX12B`; `Riboflavin` connects via `MAOA → ALDH3A2`.

*Outputs*: `outputs/eleazar_zeroshot/graphmask/{eleazar_net_score_ranking.json,eleazar_graphmask_explanations.json,graphmask_log.jsonl,checkpoint/}`.
