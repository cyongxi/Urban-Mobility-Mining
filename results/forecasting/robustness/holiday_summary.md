# Holiday-feature robustness check (Test, Nov–Dec 2025)

- M1 Temporal: MAE 3.5753, RMSE 10.2132
- M2 + OD Strength: MAE 3.5555, RMSE 10.2008
- M1 + Holiday: MAE 3.5955, RMSE 10.2976
- M2 + Holiday + OD Strength: MAE 3.5708, RMSE 10.2389

Paired daily-block bootstrap (positive = second model better):
- M1->M2: gain +0.0198, 95% CI [+0.0050, +0.0358], P(gain>0) = 0.996
- M1->M1H: gain -0.0202, 95% CI [-0.0762, +0.0388], P(gain>0) = 0.231
- M1H->M2H: gain +0.0247, 95% CI [+0.0073, +0.0453], P(gain>0) = 0.999
- M2->M2H: gain -0.0152, 95% CI [-0.0677, +0.0436], P(gain>0) = 0.286

**Key result:** with holiday features in both models, the OD-strength gain survives.

By holiday-affected vs regular Test days:

| comparison | group | n | abs_MAE_reduction | relative_MAE_reduction_pct |
|---|---|---|---|---|
| M1->M2 | Holiday-affected | 75744 | 0.0694 | 1.8372 |
| M1->M2 | Regular | 264841 | 0.0056 | 0.1591 |
| M1->M1H | Holiday-affected | 75744 | -0.0801 | -2.1191 |
| M1->M1H | Regular | 264841 | -0.003 | -0.0867 |
| M1H->M2H | Holiday-affected | 75744 | 0.0747 | 1.9349 |
| M1H->M2H | Regular | 264841 | 0.0104 | 0.2968 |
| M2->M2H | Holiday-affected | 75744 | -0.0749 | -2.0174 |
| M2->M2H | Regular | 264841 | 0.0018 | 0.0513 |

Airports:

| comparison | group | n | old_MAE | new_MAE | abs_MAE_reduction |
|---|---|---|---|---|---|
| M1->M2 | JFK Airport | 1295 | 35.753 | 36.559 | -0.8064 |
| M1->M2 | LaGuardia Airport | 1295 | 31.042 | 33.471 | -2.429 |
| M1->M2 | Newark Airport (EWR) | 1295 | 0.7731 | 0.7656 | 0.0075 |
| M1->M2 | Non-airport | 336700 | 3.3567 | 3.3243 | 0.0324 |
| M1->M1H | JFK Airport | 1295 | 35.753 | 36.476 | -0.7236 |
| M1->M1H | LaGuardia Airport | 1295 | 31.042 | 31.357 | -0.3153 |
| M1->M1H | Newark Airport (EWR) | 1295 | 0.7731 | 0.7802 | -0.0072 |
| M1->M1H | Non-airport | 336700 | 3.3567 | 3.3731 | -0.0164 |
| M1H->M2H | JFK Airport | 1295 | 36.476 | 36.866 | -0.3892 |
| M1H->M2H | LaGuardia Airport | 1295 | 31.357 | 32.826 | -1.4685 |
| M1H->M2H | Newark Airport (EWR) | 1295 | 0.7802 | 0.7784 | 0.0019 |
| M1H->M2H | Non-airport | 336700 | 3.3731 | 3.3409 | 0.0322 |
| M2->M2H | JFK Airport | 1295 | 36.559 | 36.866 | -0.3064 |
| M2->M2H | LaGuardia Airport | 1295 | 33.471 | 32.826 | 0.6451 |
| M2->M2H | Newark Airport (EWR) | 1295 | 0.7656 | 0.7784 | -0.0128 |
| M2->M2H | Non-airport | 336700 | 3.3243 | 3.3409 | -0.0167 |

Reproduction of notebook-09 MAE:

| split | code | MAE | saved_MAE | abs_diff | reproduced |
|---|---|---|---|---|---|
| Validation | m1 | 3.3147 | 3.3147 | 0 | True |
| Validation | m2 | 3.2991 | 3.2991 | 0 | True |
| Test | m1 | 3.5753 | 3.5753 | 0 | True |
| Test | m2 | 3.5555 | 3.5555 | 0 | True |
