# HGT LayerNorm trial (protocol v4; 3 seeds)

LayerNorm is applied after the residual sum in each HGT layer. Checkpoints are selected by validation AUPRC; test metrics are reported only after selection. Other settings match protocol v4 (graph v2, per-epoch label-edge masking, seeds 42/43/44).

| Scenario | Model | Val AUROC | Val AUPRC | Test AUROC | Test AUPRC |
|---|---|---:|---:|---:|---:|
| S1 | HGT (before) | 0.814 ± 0.048 | 0.445 ± 0.095 | 0.812 ± 0.048 | 0.443 ± 0.107 |
| S1 | HGT + LayerNorm | 0.844 ± 0.013 | 0.494 ± 0.003 | 0.846 ± 0.009 | 0.507 ± 0.013 |
| S1 | MLP baseline | 0.855 ± 0.011 | 0.529 ± 0.032 | 0.859 ± 0.012 | 0.537 ± 0.012 |
| S2 | HGT (before) | 0.838 ± 0.013 | 0.454 ± 0.021 | 0.819 ± 0.019 | 0.486 ± 0.051 |
| S2 | HGT + LayerNorm | 0.842 ± 0.011 | 0.459 ± 0.017 | 0.823 ± 0.016 | 0.491 ± 0.057 |
| S2 | MLP baseline | 0.858 ± 0.014 | 0.510 ± 0.033 | 0.836 ± 0.025 | 0.551 ± 0.062 |
| S3 | HGT + LayerNorm | 0.754 ± 0.016 | 0.317 ± 0.031 | 0.758 ± 0.037 | 0.340 ± 0.094 |

## Conclusion

- S1 validation AUPRC increased from 0.445 ± 0.095 to 0.494 ± 0.003; HGT test AUPRC increased from 0.443 ± 0.107 to 0.507 ± 0.013.
- S2 validation AUPRC increased slightly from 0.454 ± 0.021 to 0.459 ± 0.017; test AUPRC changed from 0.486 ± 0.051 to 0.491 ± 0.057.
- LayerNorm reduced seed variation on S1, but HGT still does not beat MLP: test AUPRC is 0.537 ± 0.012 for MLP on S1 and 0.551 ± 0.062 on S2.
- S3 has HGT LayerNorm results only; no matching protocol-v4 baseline rerun is available. Test AUPRC is 0.340 ± 0.094, with high variation. Do not conclude HGT is best across models/scenarios.

Figures with numeric labels: `figures_hgt_layernorm_trial/comparison/auprc_hgt_layernorm.png` and `auroc_hgt_layernorm.png`. Per-seed results: `metrics_hgt_layernorm_trial.json` and `metrics_hgt_layernorm_s3.json`.
