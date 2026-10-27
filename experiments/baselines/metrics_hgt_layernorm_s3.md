# Results - protocol v4 (mean ± std over seeds)

- seeds: [42, 43, 44]  (n = 3; seed controls split + init)
- message-passing graph: **v2**; each epoch's sampled positive supervision pairs are removed from both DTI directions
- supervision fraction: **0.30** per class per epoch; training metrics use a held-out masked subset
- threshold for F1/precision/recall chosen on **validation**; `f1_oracle_test` is NOT a deployment metric


## S3 (cold_protein)

| Model | auroc | auprc | f1_at_val_thr | mrr | hits@10 |
|---|---|---|---|---|---|
| HGT | 0.7584 ± 0.0367 | 0.3401 ± 0.0939 | 0.4034 ± 0.0544 | 0.9488 ± 0.0058 | 0.9673 ± 0.0110 |

## Ablations (test, Δ = variant − HGT, paired by seed)

| Scenario | Variant | ΔAUROC | ΔAUPRC | seeds variant > HGT (AUPRC) |
|---|---|---|---|---|
