# Results - protocol v4 (mean ± std over seeds)

- seeds: [42, 43, 44]  (n = 3; seed controls split + init)
- message-passing graph: **v2**; each epoch's sampled positive supervision pairs are removed from both DTI directions
- supervision fraction: **0.30** per class per epoch; training metrics use a held-out masked subset
- threshold for F1/precision/recall chosen on **validation**; `f1_oracle_test` is NOT a deployment metric


## S1 (random)

| Model | auroc | auprc | f1_at_val_thr | mrr | hits@10 |
|---|---|---|---|---|---|
| MLP | 0.8592 ± 0.0117 | 0.5374 ± 0.0116 | 0.5244 ± 0.0072 | 0.9543 ± 0.0014 | 0.9887 ± 0.0032 |
| RGCN | 0.8572 ± 0.0035 | 0.5342 ± 0.0242 | 0.5287 ± 0.0189 | 0.9565 ± 0.0042 | 0.9876 ± 0.0052 |
| HAN | 0.8496 ± 0.0007 | 0.5055 ± 0.0145 | 0.5180 ± 0.0119 | 0.9524 ± 0.0030 | 0.9876 ± 0.0024 |
| HGT | 0.8122 ± 0.0482 | 0.4434 ± 0.1071 | 0.4794 ± 0.0447 | 0.9466 ± 0.0108 | 0.9800 ± 0.0080 |
| HGT-noESM2 | 0.7073 ± 0.0123 | 0.2483 ± 0.0148 | 0.3282 ± 0.0110 | 0.9349 ± 0.0014 | 0.9666 ± 0.0072 |
| GCN | 0.8276 ± 0.0080 | 0.4380 ± 0.0272 | 0.4733 ± 0.0066 | 0.9584 ± 0.0027 | 0.9892 ± 0.0041 |

## S2 (cold_drug)

| Model | auroc | auprc | f1_at_val_thr | mrr | hits@10 |
|---|---|---|---|---|---|
| MLP | 0.8360 ± 0.0247 | 0.5506 ± 0.0620 | 0.5371 ± 0.0340 | 0.9535 ± 0.0124 | 0.9966 ± 0.0023 |
| RGCN | 0.8152 ± 0.0262 | 0.4541 ± 0.0398 | 0.4938 ± 0.0297 | 0.9398 ± 0.0128 | 0.9912 ± 0.0030 |
| HAN | 0.8038 ± 0.0392 | 0.4370 ± 0.0566 | 0.4886 ± 0.0198 | 0.9389 ± 0.0090 | 0.9919 ± 0.0040 |
| HGT | 0.8189 ± 0.0194 | 0.4856 ± 0.0507 | 0.4945 ± 0.0262 | 0.9437 ± 0.0136 | 0.9913 ± 0.0045 |
| HGT-noESM2 | 0.6818 ± 0.0247 | 0.2624 ± 0.0445 | 0.3233 ± 0.0394 | 0.9345 ± 0.0201 | 0.9832 ± 0.0048 |
| GCN | 0.8083 ± 0.0128 | 0.4403 ± 0.0332 | 0.4957 ± 0.0213 | 0.9529 ± 0.0148 | 0.9973 ± 0.0030 |

## Ablations (test, Δ = variant − HGT, paired by seed)

| Scenario | Variant | ΔAUROC | ΔAUPRC | seeds variant > HGT (AUPRC) |
|---|---|---|---|---|
| S1 | HGT-noESM2 | -0.1049 ± 0.0383 | -0.1950 ± 0.0934 | 0/3 |
| S1 | GCN | +0.0154 ± 0.0424 | -0.0054 ± 0.1267 | 1/3 |
| S2 | HGT-noESM2 | -0.1371 ± 0.0438 | -0.2232 ± 0.0202 | 0/3 |
| S2 | GCN | -0.0106 ± 0.0070 | -0.0453 ± 0.0302 | 0/3 |
