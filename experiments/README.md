# Experiments

All experiment scripts, configs, and results for the DTI-HGT project.

## Structure

Each experiment lives in its own subfolder with a `run.py` entry point.

```
experiments/
├── configs/baselines.yaml   # protocol v3: models, ablations, seeds, hyper-parameters
└── baselines/run.py         # baselines (MLP/RGCN/HAN/HGT) + ablations (HGT-noESM2, GCN)
```

## Run (from project root)

```bash
# graph: copy real_hetero_data.pt to data/processed/
python -m experiments.baselines.run --config experiments/configs/baselines.yaml

# subset / quick smoke test
python -m experiments.baselines.run --scenarios S1 --models HGT GCN HGT-noESM2 --seeds 42 43 44
python -m experiments.baselines.run --epochs 3 --seeds 42 43 --scenarios S1 --no-figures --tag smoke
```

Outputs (tag `protocol_v4` by default): `metrics_protocol_v4.json` (per-seed runs, summary,
ablation deltas, leakage-guard log), `metrics_protocol_v4.md` (mean ± std tables),
`figures_protocol_v4/` (ROC/PR, bars, heatmap, calibration, LaTeX `table_mean_std.tex`),
`checkpoints_protocol_v4/seed*/` (state dict + validation threshold).

## Protocol v4 (same rules as `src/train.py`)

| Item | Rule |
|---|---|
| Split | `train.build_split`: dedup, stratified 70/15/15 (S1) or cold-node 70/15/15 (S2 drug, S3 protein), exact-pair leak check |
| Message passing | `graph_builder.build_message_passing_graph`: only train-positive DTI edges (+ DDI/PPI/GDA for v2). Each training step removes the supervised positive pairs from both DTI directions; validation/test pairs and observed negatives never enter the graph |
| Loss / selection | weighted BCE (`pos_weight = n_neg/n_pos`), best val AUPRC, early stopping |
| Threshold | max-F1 on **validation**, applied unchanged to test (`f1_at_val_thr`); `f1_oracle_test` is reporting-only |
| Repeats | `training.seeds` (default 5); seed drives split **and** init; report mean ± sample std |
| Supervision | `training.sup_ratio` (default 0.30) samples positive/negative labels per epoch; every supervised positive is masked from that epoch's message-passing graph |

## Ablations (paired by seed, Δ = variant − HGT)

* **A1 `HGT-noESM2`** - protein ESM-2 features zeroed (`drop_features: [protein]`).
* **A2 `GCN`** - type-agnostic GCN on the homogeneous view, same projection / decoder / graph.

## Legacy results

`baselines/metrics.*`, `metrics_2nodes.*`, `metrics_v2_96_4models.*` and `figures_v2_96_4models/`
were produced by the old runner that fed `data.edge_index_dict` (all DTI edges, including
test) into message passing. **Do not cite them**; use protocol v4 outputs below.

## Re-run after masking supervised edges

The checked-in protocol-v4 config uses `sup_ratio: 0.30`. For a tagged run, the
runner writes metrics, plots, and checkpoints to separate tag-specific paths:

```powershell
python -m experiments.baselines.run --scenarios S1 S2 --seeds 42 43 44 --tag masked_s1s2_3seeds
```

The resulting S1/S2 report is `baselines/metrics_masked_s1s2_3seeds.md`; its
figures label each bar with its mean score. In this run HGT was the strongest
GNN on S2 AUPRC (0.486 ± 0.051), while MLP remained higher (0.551 ± 0.062).
HGT did not lead S1. These are results from three seeds and should not be
presented as evidence that HGT beats every baseline.
