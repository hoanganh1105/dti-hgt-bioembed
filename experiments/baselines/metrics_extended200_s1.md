# Results - protocol v4 (mean ± std over seeds)

- seeds: [42, 43, 44]  (n = 3; seed controls split + init)
- message-passing graph: **v2**; each epoch's sampled positive supervision pairs are removed from both DTI directions
- supervision fraction: **0.30** per class per epoch; training metrics use a held-out masked subset
- threshold for F1/precision/recall chosen on **validation**; `f1_oracle_test` is NOT a deployment metric


## S1 (random)

| Model | auroc | auprc | f1_at_val_thr | mrr | hits@10 |
|---|---|---|---|---|---|
| MLP | 0.8755 ± 0.0146 | 0.5720 ± 0.0130 | 0.5567 ± 0.0137 | 0.9582 ± 0.0011 | 0.9887 ± 0.0028 |
| HGT | 0.8963 ± 0.0034 | 0.6167 ± 0.0208 | 0.5749 ± 0.0154 | 0.9617 ± 0.0030 | 0.9925 ± 0.0024 |

## Ablations (test, Δ = variant − HGT, paired by seed)

| Scenario | Variant | ΔAUROC | ΔAUPRC | seeds variant > HGT (AUPRC) |
|---|---|---|---|---|
