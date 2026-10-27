# Results - protocol v4 (mean ± std over seeds)

- seeds: [42, 43, 44]  (n = 3; seed controls split + init)
- message-passing graph: **v2**; each epoch's sampled positive supervision pairs are removed from both DTI directions
- supervision fraction: **0.30** per class per epoch; training metrics use a held-out masked subset
- threshold for F1/precision/recall chosen on **validation**; `f1_oracle_test` is NOT a deployment metric


## S2 (cold_drug)

| Model | auroc | auprc | f1_at_val_thr | mrr | hits@10 |
|---|---|---|---|---|---|
| HGT | 0.8517 ± 0.0154 | 0.5685 ± 0.0701 | 0.5563 ± 0.0490 | 0.9589 ± 0.0165 | 0.9973 ± 0.0030 |

## Ablations (test, Δ = variant − HGT, paired by seed)

| Scenario | Variant | ΔAUROC | ΔAUPRC | seeds variant > HGT (AUPRC) |
|---|---|---|---|---|
