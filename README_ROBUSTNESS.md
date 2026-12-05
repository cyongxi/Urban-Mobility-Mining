# RQ3 Robustness Checks — Holiday Features and Multi-Seed Training

Two follow-up checks on the notebook-09 result (M1′ → M2′ Test MAE −0.55%, 95% CI [0.005, 0.036]).
Both use **exactly the same rows** as notebook 09: `src/forecasting/panel.py` reproduces sections 1–4 of the notebook with the same row-count assertions.

## Why

1. **Holidays.** M1′ has no holiday information, and the Test period (Nov–Dec) contains Veterans Day, Thanksgiving and Christmas. The weekly-naive baseline degrades from MAE 5.05 (Validation) to 6.91 (Test), and 88% of the M1′→M2′ gain comes from December. Question: does the OD-strength gain survive when both models know about holidays, or was OD strength partly standing in for holiday effects?
2. **Training variability.** The daily-block bootstrap covers sampling uncertainty in the Test days, not model-training variability. With notebook-09 settings (no row/column subsampling) LightGBM is essentially deterministic, so changing `random_state` alone yields the same model. The seed experiment therefore turns on row bagging (0.8) and retrains under several seeds, pairing M1′ and M2′ on the same seed.

## Holiday features (`src/forecasting/calendar_features.py`)

All are functions of the calendar only (holidays are known in advance), so they do not leak future information.

| Feature | Meaning |
|---|---|
| `is_holiday` | Target hour falls on a US federal holiday |
| `is_holiday_eve` / `is_day_after_holiday` | Day before / after a holiday (covers Black Friday, Dec 24, Dec 31) |
| `days_to_next_holiday`, `days_since_last_holiday` | Distance in days, clipped at 14 |
| `lag24_is_holiday`, `lag168_is_holiday` | `lag_24` / `lag_168` point at a holiday, so the lag is atypical |

Only generic flags are used: a "Thanksgiving" or "Christmas" flag would be all zeros in the Jan–Aug training data and a tree model could never use it. The generic flags are learned from MLK Day, Presidents' Day, Memorial Day, Juneteenth and July 4.

Model codes: `m1h` = M1′ + holiday, `m2h` = M1′ + holiday + OD strength.

## Run

```bash
conda activate si671-urban
python -m pytest tests/test_calendar_features.py tests/test_robustness_pipeline.py -q

# 0) optional 2-minute plumbing check (numbers are NOT reportable)
python -m src.forecasting.robustness --experiment holiday --smoke

# 1) Holiday check: M1′, M2′ (reproduction), M1′+H, M2′+H — about 4 model fits
python -m src.forecasting.robustness --experiment holiday

# 2) Multi-seed check: 5 seeds × 2 models = 10 fits
python -m src.forecasting.robustness --experiment seeds --models m1 m2 --seeds 671 672 673 674 675

# 3) Optional: seeds on the holiday models, if the team adopts them
python -m src.forecasting.robustness --experiment seeds --models m1h m2h
```

Required local inputs are the same as for notebook 09. Each fit takes roughly as long as one model in notebook 09. Predictions are cached in `results/forecasting/robustness/preds/` (parquet, git-ignored), so an interrupted run resumes; `--fresh` ignores the cache. Use `--threads` to change LightGBM threads.

## Outputs (`results/forecasting/robustness/`)

| File | Content |
|---|---|
| `holiday_summary.md` | Key numbers and the M1′+H → M2′+H verdict |
| `holiday_reproduction_check.csv` | Retrained M1′/M2′ vs saved notebook-09 MAE (should match) |
| `holiday_metrics.csv`, `holiday_baselines.csv` | Validation/Test MAE and RMSE |
| `holiday_test_bootstrap.csv` | Daily-block bootstrap for M1→M2, M1→M1H, **M1H→M2H**, M2→M2H |
| `holiday_test_subgroups.csv` | By month, holiday-affected vs regular days, airports (EWR/JFK/LGA), demand tertile, borough |
| `seed_summary.md`, `seed_summary.csv` | Per-seed paired gain: mean, SD, min, max, number of seeds with gain > 0 |
| `seed_runs.csv`, `seed_pair_diffs.csv`, `seed_model_spread.csv` | Per-seed details |
| `seed_ensemble_*.csv` | Seed-averaged predictions scored with the daily-block bootstrap |

## How to read the results

- **Holiday:** if the `M1H->M2H` interval stays above zero, the OD-strength gain is not a holiday proxy. If it collapses, report that honestly: OD strength was mainly capturing holiday-period disruption.
- **Seeds:** if all seeds show a positive gain and the mean gain is clearly larger than the between-seed SD, the gain is robust to training perturbation. Note that the bagged models are a slightly different configuration from notebook 09; they test sensitivity, they do not replace the headline numbers.
- Nov–Dec was already inspected in earlier notebooks, so these are robustness checks, not a fresh holdout.
