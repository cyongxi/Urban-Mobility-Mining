# Multi-seed robustness check

Seeds: [671, 672, 673, 674, 675]; row bagging 0.8 every iteration; column fraction 1. Same seed for both models in each pair.

Per-seed paired MAE reduction:

| comparison | split | n_seeds | mean | sd | min | max | n_positive |
|---|---|---|---|---|---|---|---|
| M1->M2 | Test | 5 | 0.01252 | 0.00083 | 0.0117 | 0.01365 | 5 |
| M1->M2 | Validation | 5 | 0.00634 | 0.00259 | 0.0031 | 0.00974 | 5 |

Between-seed spread of each model's MAE:

| split | code | mean_MAE | sd_MAE |
|---|---|---|---|
| Test | m1 | 3.5606 | 0.00318 |
| Test | m2 | 3.548 | 0.00359 |
| Validation | m1 | 3.3063 | 0.0031 |
| Validation | m2 | 3.2999 | 0.00294 |

Seed-averaged ensemble (Test):

| model | MAE | RMSE | MAE_reduction_vs_prev_pct |
|---|---|---|---|
| M1 Temporal | 3.5455 | 10.108 |  |
| M2 + OD Strength | 3.5325 | 10.085 | 0.36667 |

Ensemble daily-block bootstrap:
- M1->M2: gain +0.0130, 95% CI [-0.0005, +0.0282], P(gain>0) = 0.969
