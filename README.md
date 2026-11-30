# 🧬 DTI-HGT-BioEmbed

**Drug–Target Interaction prediction on a heterogeneous knowledge graph, with a Heterogeneous Graph Transformer over pretrained bio-embeddings.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.3%2B-3C2179.svg)](https://pytorch-geometric.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> _Dự đoán tương tác Thuốc – Mục tiêu Sinh học trên Đồ thị Dị thể Tri thức bằng Heterogeneous Graph Transformer kết hợp Bio-Embeddings._

---

## Overview

Drug–target interaction (DTI) prediction is usually posed as link prediction. Modelling the
biomedical network as a _homogeneous_ graph throws away the distinction between entity and
relation types; this project keeps that typing and asks what it buys.

The graph has **9,932 drugs · 946 proteins · 1,707 diseases** plus side-effect nodes, with
`binds` (DTI), `interacts` (DDI), `interacts` (PPI) and `associated` (GDA) relations. Node
features come from frozen pretrained encoders — **ChemBERTa** + Morgan fingerprints for drugs,
**ESM-2** for proteins — so the GNN never back-propagates into a language model.

Two things make the evaluation here stricter than a plain random split:

- **Cold-start scenarios.** `S1` random, `S2` unseen drugs, `S3` unseen proteins.
- **No label leakage.** Every supervised positive pair is removed from the message-passing
  graph for that training step, and the decision threshold is chosen on _validation_ only.

What the numbers say, up front: on this graph a **feature-only MLP is a very strong
baseline**, and the typed attention of HGT does not beat it on S1/S2 (see
[Results](#results)). The ESM-2 ablation is where the signal clearly lives — removing protein
embeddings costs ~0.20–0.22 AUPRC. The phase-1 notebooks are the attempt to close that gap
with cross-modal alignment, 3D geometry and docking.

---

## Repository map

```text
dti-hgt-bioembed/
├── src/
│   ├── train.py                  # training entry point (HGT / relational-MLP / MLP)
│   ├── evaluate.py               # checkpoint evaluation across models × decoders × splits
│   ├── graph_builder.py          # leakage-safe message-passing graph
│   ├── evaluate_app_metrics.py   # regenerates the demo app's metric JSONs
│   ├── evaluate_xai.py           # XAI evaluation (attention, Integrated Gradients)
│   ├── xai_demo.py               # single-pair XAI case study
│   ├── data/
│   │   ├── dataset.py            # HeteroData construction, splits
│   │   ├── extractors.py         # ChemBERTa / ESM-2 feature extraction
│   │   ├── sampling.py           # negative sampling, cold-node splits
│   │   ├── diagnostics.py  graph_stats.py  create_dummy_data.py
│   ├── models/
│   │   ├── hgt.py                # HeteroGraphTransformer (proposed)
│   │   ├── gnn_baselines.py      # RGCN, HAN, GCN
│   │   ├── baselines.py          # PairMLP, RelationalMLP
│   │   └── decoder.py            # concat_mlp | dot | bilinear | hadamard_mlp
│   └── utils/                    # metrics, plots, xai*, molecular_sources, graph_viz
│
├── experiments/
│   ├── configs/baselines.yaml    # protocol v4: models, ablations, seeds, hyper-parameters
│   ├── baselines/run.py          # multi-seed baseline + ablation runner
│   └── baselines/metrics_*.{json,md}, figures_*/    # results per tag
│
├── notebooks/
│   ├── 01_data_extraction.ipynb  02_model_training.ipynb
│   ├── 03_evaluation_coldstart.ipynb  04_xai_visualization.ipynb
│   └── phase1/                   # cross-modal / 3D / docking line of work (see below)
│
├── app/app.py                    # Gradio demo (prediction + XAI + 3D viewer)
├── scripts/analyze_graph.py      # graph statistics report
├── checkpoints/                  # 24 tracked checkpoints: {hgt,mlp} × 3 splits × 4 decoders
└── requirements.txt  LICENSE  README.md
```

---

## Quick start

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

> For GPU training, install a PyTorch build matching your CUDA version first, then
> `pip install -r requirements.txt`.

### Data

\textit{Data and Code Availability:} Data is available at
\url{https://drive.google.com/drive/folders/1d4Ee9IAGk-4gVcXtU3JU89pYprDfseQ2}.

`data/processed/real_hetero_data.pt` (~35 MB) is the built graph; `entity_mappings.json`
and `entity_names.json` are tracked, the graph tensor is not (see `.gitignore`). Without it
you can still exercise the code paths on the synthetic graph:

```powershell
python src/data/create_dummy_data.py
```

---

## Running it

### 1. Demo app

```powershell
python app/app.py
```

Reads `data/processed/real_hetero_data.pt`, `entity_mappings.json`, `entity_names.json` and
`checkpoints/best_hgt_cold_drug_bilinear.pt` by default; override with the `DTI_DATA_PATH`,
`DTI_ENTITY_MAPPINGS`, `DTI_NAME_INDEX` and `DTI_CHECKPOINT_PATH` environment variables.
A public share link is opt-in: `DTI_SHARE=1`. The scorecards it shows come from the tracked
`data/processed/app_*_test_metrics.json`, regenerated with:

```powershell
python src/evaluate_app_metrics.py
```

### 2. Training

```powershell
python src/train.py --graph v3 --model hgt --decoder bilinear --split cold_drug --epochs 100
```

| Flag          | Values                                               | Default      |
| ------------- | ---------------------------------------------------- | ------------ |
| `--graph`     | `v1` (train DTI only) · `v2` / `v3` (+ DDI/PPI/GDA)  | `v3`         |
| `--model`     | `hgt` · `relational_mlp` (v2/v3) · `mlp` (v1 only)   | `hgt`        |
| `--decoder`   | `concat_mlp` · `dot` · `bilinear` · `hadamard_mlp`   | `concat_mlp` |
| `--split`     | `random` · `cold_drug` · `cold_protein`              | `random`     |
| `--imbalance` | `none` · `pos_weight` · `balanced`                   | `pos_weight` |
| `--sweep`     | all models × splits × decoders for one graph version | off          |

`--graph v3` reads `data/processed/v3/real_hetero_data.pt` and writes
`checkpoints/v3/best_{model}_{split}_{decoder}.pt`. The 24 checkpoints tracked at the root of
`checkpoints/` use the older flat layout and are what the app and `evaluate_app_metrics.py`
load; `src/evaluate.py` looks under `<checkpoint-dir>/<hidden_channels>/`, so point
`--checkpoint-dir` at the right folder for the checkpoints you actually have.

### 3. Baselines and ablations (protocol v4)

```powershell
python -m experiments.baselines.run --config experiments/configs/baselines.yaml
```

```powershell
python -m experiments.baselines.run --scenarios S1 S2 --models HGT MLP --seeds 42 43 44 --tag my_run
```

Each tag writes `metrics_<tag>.json` (per-seed runs, summary, ablation deltas, leakage-guard
log), `metrics_<tag>.md` (mean ± std tables) and `figures_<tag>/`. See
[`experiments/README.md`](experiments/README.md) for the protocol table and the list of
legacy result files that must **not** be cited.

---

## Phase-1 notebooks (`notebooks/phase1/`)

This is the experimental line that pushes past the baselines: cross-modal alignment, 3D
geometry, optimal transport and explicit docking. The notebooks are written for Colab GPU.

| Notebook                                                                  | What it is                                                  |
| ------------------------------------------------------------------------- | ----------------------------------------------------------- |
| `thebest.ipynb`                                                           | the best model, standalone: HGT + DualBoost + CMA, S1/S2/S3 |
| `whyitisthebest.ipynb`                                                    | the full comparison that selects it (32 model variants)     |
| `Finetuning & ablation on the best/05_full_stage1_benchmark_result.ipynb` | 10-seed Stage-1 benchmark + two-stage Phys-UOT              |
| `…/06_unified_3d_dti_result.ipynb`                                        | unified 3D + DTI joint training                             |
| `…/07_3D_global.ipynb`                                                    | 3D-primary architecture, geometric sub-entities             |
| `…/07_3Donly.ipynb`                                                       | ablation: **3D + chemistry only, no knowledge graph**       |
| `…/08_OT_aligned_HGT_v3 (1).ipynb`                                        | OT-aligned HGT against a frozen anchor (LoRA adapters)      |
| `…/08_3D_OT_Transformer_Anchor_FIXED (2).ipynb`                           | + anchor-transformer variant                                |

### The bundle — `colab_bundle.zip`

Everything the notebooks need is prebuilt inside `colab_bundle.zip` (1.1 GB, Git LFS):
SMILES and FASTA strings, AlphaFold protein 3D distance matrices, drug 3D conformers, the
10-seed splits, Stage-1 checkpoints, `real_hetero_data.pt`, and `package.zip` (the HGT
backbone). **Nothing is downloaded at runtime and nothing has to be uploaded by hand.**

Every notebook now resolves it in the same order, so it is found wherever you put it:

|     | Looks for                                                                        | Notes                                               |
| --- | -------------------------------------------------------------------------------- | --------------------------------------------------- |
| 1   | an already-extracted `data_v3/`                                                  | nothing to do                                       |
| 2   | `colab_bundle.zip` in `$DTI_BUNDLE`, `/content`, the current folder, `/mnt/data` | Colab: drag it into the Files panel                 |
| 3   | `colab_bundle.zip` on Google Drive                                               | Drive is mounted **only** if 1–2 found nothing      |
| 4   | —                                                                                | otherwise: one error naming every accepted location |

`package.zip` is discovered inside the extracted bundle too, so the "upload package.zip"
step is gone — the Colab picker remains only as a fallback. Results go to Drive when it
happens to be mounted (a disconnected runtime must not lose a 10-seed run), otherwise next
to the cache.

> **Lưu ý:** chỉ cần đặt `colab_bundle.zip` vào `/content` (hoặc Drive) là chạy được cả 8
> notebook — không cần sửa đường dẫn, không cần mount Drive nếu file đã nằm ở `/content`.

### Docking cache (`07_3Donly.ipynb`)

The 3D-only ablation docks from scratch and that is the slow path (hours of GPU). The second
archive, `kết quả chạy 3D only và checkpoint docking.zip`, holds the finished pocket/pose
banks and `benchmark_v3_explicit.csv`. Extract it so a `dti_v3_explicit_results/` folder sits
next to the notebook (or in your Drive root) — the notebook picks it up and `RESUME = True`
skips the docking entirely.

> Both archives are **Git LFS** objects. `git lfs install` then `git lfs pull` before using
> them; a plain clone gives you 130-byte pointer files.

---

## Results

### Baselines — protocol v4, 3 seeds, test set

From `experiments/baselines/metrics_masked_s1s2_3seeds.md` (graph v2, supervised positives
masked from message passing, threshold chosen on validation):

| Scenario         | Model      | AUROC           |               AUPRC |    F1 @ val-thr |
| ---------------- | ---------- | --------------- | ------------------: | --------------: |
| **S1** random    | MLP        | 0.8592 ± 0.0117 | **0.5374 ± 0.0116** | 0.5244 ± 0.0072 |
|                  | RGCN       | 0.8572 ± 0.0035 |     0.5342 ± 0.0242 | 0.5287 ± 0.0189 |
|                  | HAN        | 0.8496 ± 0.0007 |     0.5055 ± 0.0145 | 0.5180 ± 0.0119 |
|                  | HGT        | 0.8122 ± 0.0482 |     0.4434 ± 0.1071 | 0.4794 ± 0.0447 |
|                  | GCN        | 0.8276 ± 0.0080 |     0.4380 ± 0.0272 | 0.4733 ± 0.0066 |
|                  | HGT-noESM2 | 0.7073 ± 0.0123 |     0.2483 ± 0.0148 | 0.3282 ± 0.0110 |
| **S2** cold-drug | MLP        | 0.8360 ± 0.0247 | **0.5506 ± 0.0620** | 0.5371 ± 0.0340 |
|                  | HGT        | 0.8189 ± 0.0194 |     0.4856 ± 0.0507 | 0.4945 ± 0.0262 |
|                  | RGCN       | 0.8152 ± 0.0262 |     0.4541 ± 0.0398 | 0.4938 ± 0.0297 |
|                  | GCN        | 0.8083 ± 0.0128 |     0.4403 ± 0.0332 | 0.4957 ± 0.0213 |
|                  | HAN        | 0.8038 ± 0.0392 |     0.4370 ± 0.0566 | 0.4886 ± 0.0198 |
|                  | HGT-noESM2 | 0.6818 ± 0.0247 |     0.2624 ± 0.0445 | 0.3233 ± 0.0394 |

Ablations, paired by seed (Δ vs HGT):

| Scenario | Variant    |           ΔAUROC |           ΔAUPRC | seeds > HGT |
| -------- | ---------- | ---------------: | ---------------: | ----------: |
| S1       | HGT-noESM2 | −0.1049 ± 0.0383 | −0.1950 ± 0.0934 |         0/3 |
| S1       | GCN        | +0.0154 ± 0.0424 | −0.0054 ± 0.1267 |         1/3 |
| S2       | HGT-noESM2 | −0.1371 ± 0.0438 | −0.2232 ± 0.0202 |         0/3 |
| S2       | GCN        | −0.0106 ± 0.0070 | −0.0453 ± 0.0302 |         0/3 |

**Reading it honestly:** typed attention is not what carries this task at this graph size —
protein ESM-2 features are. HGT trails the MLP on both scenarios and has the widest seed
variance of any model.

### Phase-1 — best model, 3 seeds

`DualBoost_CMA_CrossModal_HGT_1to3`, from `notebooks/phase1/results_notebook_per_seed.csv`
(different protocol and split code than the table above — not directly comparable):

| Scenario        |           AUPRC |           AUROC |
| --------------- | --------------: | --------------: |
| S1 warm         | 0.7364 ± 0.0217 | 0.9259 ± 0.0069 |
| S2 cold-drug    | 0.7052 ± 0.0506 | 0.9022 ± 0.0091 |
| S3 cold-protein | 0.3519 ± 0.0931 | 0.7604 ± 0.0327 |

Best of 32 variants on S1 and S2. S3 (unseen proteins) stays the hard scenario — ~0.35 AUPRC
with a ±0.09 spread across three seeds, which is why the 3D/docking line of work exists.

---

## Evaluation protocol

| Item             | Rule                                                                                                                                                                                                  |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Splits           | dedup, then stratified 70/15/15 (S1) or cold-node 70/15/15 (S2 drug, S3 protein), with an exact-pair leakage check across splits                                                                      |
| Message passing  | train-positive DTI edges only (+ DDI/PPI/GDA for v2/v3); each step removes that step's supervised positives from **both** DTI directions; val/test pairs and observed negatives never enter the graph |
| Loss / selection | weighted BCE (`pos_weight = n_neg/n_pos`), best validation AUPRC, early stopping                                                                                                                      |
| Threshold        | max-F1 on **validation**, applied unchanged to test; `f1_oracle_test` is reporting-only, never a deployment number                                                                                    |
| Repeats          | seed drives split _and_ initialisation; report mean ± sample std                                                                                                                                      |

**S1** random edge split · **S2** drugs unseen in training · **S3** proteins unseen in
training. S2 asks whether molecular representations generalise to new compounds; S3 whether
sequence representations generalise to new targets.

---

## Explainable AI

```powershell
python src/xai_demo.py --drug-idx 0 --protein-idx 0 --graph-views --run-ig
python src/evaluate_xai.py --cases-per-group 5 --run-ig
```

Attention weights and Integrated Gradients are **model diagnostics** — they do not establish
causality or a validated binding site. The XAI workflow records checkpoint, graph, mapping
and source hashes so a held-out case study is reproducible. The app pairs this with a 3D
viewer that can overlay residue attribution on a fetched or local PDB structure.

---

## Known gaps

- `configs/config.yaml` is **empty**. The real configuration lives in `TRAIN_CONFIG` in
  `src/train.py` and in `experiments/configs/baselines.yaml`.
- Two checkpoint layouts coexist: the tracked flat `checkpoints/best_*.pt` (used by the app)
  and the versioned `checkpoints/<graph>/` that `src/train.py` writes.
- `src/data/extractors.py` has no CLI; feature extraction is driven from
  `notebooks/01_data_extraction.ipynb`.
- `experiments/baselines/metrics.*`, `metrics_2nodes.*` and `metrics_v2_96_4models.*` come
  from a runner that leaked test edges into message passing. Do not cite them.
- `notebooks/phase1/.../06_unified_3d_dti_result.ipynb` had a geometry branch that was
  constructed but never used by `forward` (and whose signature could not even parse); it has
  been removed rather than guessed at. The 3D work lives in the `07_*` / `08_*` notebooks.

---

## License

MIT — see [LICENSE](LICENSE).
