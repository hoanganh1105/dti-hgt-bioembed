# HGT improved vs MLP (protocol v4; 3 seeds)

HGT changes: LayerNorm after each residual sum; learned per-channel gate between final graph representation and projected input features; input feature dropout set to 0.0 to match the feature-only MLP projection, which uses no input dropout. Both models use the same data splits, sampled labels, loss, decoder and validation-selected checkpoint protocol. Test metrics below are final comparisons, not model-selection criteria.

| Scenario | Model | Validation AUPRC | Test AUROC | Test AUPRC | Test wins vs paired MLP |
|---|---|---:|---:|---:|---:|
| S1 | HGT improved | 0.539 +/- 0.018 | 0.878 +/- 0.006 | 0.564 +/- 0.017 | 3 |
| S1 | MLP | 0.529 +/- 0.032 | 0.859 +/- 0.012 | 0.537 +/- 0.012 | - |
| S1 | Paired delta (HGT - MLP) | - | - | +0.027 +/- 0.023 | 3/3 |
| S2 | HGT improved | 0.504 +/- 0.020 | 0.846 +/- 0.013 | 0.541 +/- 0.065 | 0 |
| S2 | MLP | 0.510 +/- 0.033 | 0.836 +/- 0.025 | 0.551 +/- 0.062 | - |
| S2 | Paired delta (HGT - MLP) | - | - | -0.010 +/- 0.003 | 0/3 |
| S3 | HGT improved | 0.350 +/- 0.057 | 0.718 +/- 0.090 | 0.312 +/- 0.126 | 0 |
| S3 | MLP | 0.396 +/- 0.105 | 0.757 +/- 0.036 | 0.343 +/- 0.104 | - |
| S3 | Paired delta (HGT - MLP) | - | - | -0.031 +/- 0.050 | 0/3 |

## MLP input audit

- `PairMLPBaseline` reads only `x_dict["drug"]` and `x_dict["protein"]`: ChemBERTa (768 dimensions) and ESM-2 (480 dimensions). It does not receive `edge_index_dict`, disease features, DTI edge labels, or train/validation/test membership as node features.
- The processed graph stores node attributes as `x` only. DTI labels are stored separately on the `("drug", "binds", "protein")` edge store and are passed only as split supervision labels.
- Both MLP and HGT use the shared `PairwiseDecoder`, same pair labels/splits, class weighting, training supervision sampler, validation AUPRC early stopping and held-out test evaluation. No evidence of label leakage by the MLP was found in this code path.
- The previously found regularization mismatch (HGT input dropout 0.4 vs MLP input dropout 0.0) is aligned in the updated HGT config. This does not guarantee equal overall capacity or imply other baselines were hyperparameter-tuned.

## Interpretation

- HGT improves over the earlier HGT on all three seeds in S1 and reaches a higher mean test AUPRC than MLP on S1.
- HGT does not beat MLP on mean test AUPRC in S2 or S3. S2 is close with large seed variation; S3 remains difficult and noisy.
- Do not claim HGT is best overall. A fair next step is a validation-only tuning budget shared by HGT and all baselines, followed by a single held-out test comparison.

Per-seed source reports: `metrics_hgt_fairinput_trial.json`, `metrics_hgt_fairinput_s3.json`, and `metrics_mlp_masked_s3.json`.
