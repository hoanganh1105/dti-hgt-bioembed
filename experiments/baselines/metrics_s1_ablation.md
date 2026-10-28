# Results - protocol v3 (mean ± std over seeds)

- seeds: [42, 43, 44]  (n = 3; seed controls split + init)
- message-passing graph: **v2** (train-positive DTI only for target relation)
- threshold for F1/precision/recall chosen on **validation**; `f1_oracle_test` is NOT a deployment metric


## S1 (random)

| Model | auroc | auprc | f1_at_val_thr | mrr | hits@10 |
|---|---|---|---|---|---|
| HGT | 0.7967 ± 0.0050 | 0.4098 ± 0.0010 | 0.4595 ± 0.0047 | 0.9465 ± 0.0071 | 0.9714 ± 0.0025 |
| HGT-noESM2 | 0.6239 ± 0.0192 | 0.2164 ± 0.0158 | 0.2706 ± 0.0085 | 0.9363 ± 0.0010 | 0.9650 ± 0.0094 |
| GCN | 0.8284 ± 0.0040 | 0.4280 ± 0.0233 | 0.4820 ± 0.0108 | 0.9594 ± 0.0022 | 0.9897 ± 0.0041 |

## Ablations (test, Δ = variant − HGT, paired by seed)

| Scenario | Variant | ΔAUROC | ΔAUPRC | seeds variant > HGT (AUPRC) |
|---|---|---|---|---|
| S1 | HGT-noESM2 | -0.1728 ± 0.0168 | -0.1933 ± 0.0148 | 0/3 |
| S1 | GCN | +0.0317 ± 0.0042 | +0.0183 ± 0.0224 | 2/3 |
