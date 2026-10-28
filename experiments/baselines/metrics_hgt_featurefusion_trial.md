# Results - protocol v4 (mean ± std over seeds)

- seeds: [42, 43, 44]  (n = 3; seed controls split + init)
- message-passing graph: **v2**; each epoch's sampled positive supervision pairs are removed from both DTI directions
- supervision fraction: **0.30** per class per epoch; training metrics use a held-out masked subset
- threshold for F1/precision/recall chosen on **validation**; `f1_oracle_test` is NOT a deployment metric


## S1 (random)

| Model | auroc | auprc | f1_at_val_thr | mrr | hits@10 |
|---|---|---|---|---|---|
| HGT | 0.8598 ± 0.0006 | 0.5284 ± 0.0108 | 0.5249 ± 0.0064 | 0.9546 ± 0.0035 | 0.9887 ± 0.0032 |

## S2 (cold_drug)

| Model | auroc | auprc | f1_at_val_thr | mrr | hits@10 |
|---|---|---|---|---|---|
| HGT | 0.8340 ± 0.0135 | 0.5117 ± 0.0601 | 0.4952 ± 0.0233 | 0.9459 ± 0.0135 | 0.9973 ± 0.0030 |

## Ablations (test, Δ = variant − HGT, paired by seed)

| Scenario | Variant | ΔAUROC | ΔAUPRC | seeds variant > HGT (AUPRC) |
|---|---|---|---|---|
