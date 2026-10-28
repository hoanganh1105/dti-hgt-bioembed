# Results - protocol v4 (mean ± std over seeds)

- seeds: [42, 43, 44]  (n = 3; seed controls split + init)
- message-passing graph: **v2**; each epoch's sampled positive supervision pairs are removed from both DTI directions
- supervision fraction: **0.30** per class per epoch; training metrics use a held-out masked subset
- threshold for F1/precision/recall chosen on **validation**; `f1_oracle_test` is NOT a deployment metric


## S2 (cold_drug)

| Model | auroc | auprc | f1_at_val_thr | mrr | hits@10 |
|---|---|---|---|---|---|
| MLP | 0.8643 ± 0.0277 | 0.5987 ± 0.0645 | 0.5774 ± 0.0442 | 0.9560 ± 0.0162 | 0.9973 ± 0.0030 |
| HGT | 0.8496 ± 0.0164 | 0.5524 ± 0.0597 | 0.5441 ± 0.0409 | 0.9566 ± 0.0069 | 0.9973 ± 0.0030 |

## Ablations (test, Δ = variant − HGT, paired by seed)

| Scenario | Variant | ΔAUROC | ΔAUPRC | seeds variant > HGT (AUPRC) |
|---|---|---|---|---|
