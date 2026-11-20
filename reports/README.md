# reports/

Every result in the project, as CSV. Files are never edited by hand: each is
written by the script named below. Superseded results are kept, not deleted.

## How the CNN files are named

Each CNN run has a tag, and produces four files:

| File | Contents |
|---|---|
| `cnn_oos_5d_<tag>.csv` | the predicted probability for every test stock-day, per seed and averaged (about 11 MB) |
| `cnn_timings_<tag>.csv` | one row per training: rows used, epochs, best epoch, validation loss, seconds, settings |
| `eval_direction_<tag>.csv` | per-day AUC and its interval for each approach, overall and by year |
| `eval_paired_<tag>.csv` | paired daily differences between approaches |

The first two are written by `run_cnn.py`, the last two by `evaluate.py`.

## The runs

| Tag | What it is | Status |
|---|---|---|
| `purged` | CNN, published training recipe, with the purged fit and validation split | **the record** |
| `purged_novol` | the same with the volume bars blanked | **the record for the volume ablation** |
| `lr1e4`, `lr1e3` | learning rate 1e-4 and 1e-3 | recipe variant |
| `pat5` | early-stopping patience 5 | recipe variant |
| `refit` | retrained on the whole training window for the chosen epoch count | recipe variant |
| (no tag) | the first CNN run, before the validation split was purged | superseded, kept |
| `novol` | the first volume ablation run | superseded, kept |
| `step2_2020` | the first single-fold trial, evaluation tables only | superseded, kept |

## The trading simulation of the CNN

| File | Contents |
|---|---|
| `cnn_pit_phases.csv` | one row per simulation run: signal form, seed, start day, growth multiple, Sharpe ratio, drawdown |
| `cnn_pit_summary.csv` | medians per group of runs, beside the baselines and the index |

Written by `pit_cnn.py`.

## Baseline predictions

| File | Contents |
|---|---|
| `lgbm_oos_5d.csv` | LightGBM's out-of-sample probability for every test stock-day |
| `momentum_oos_5d.csv` | the momentum rank for every test stock-day |

Written once by `evaluate.py`, which checks their SHA-256 before every use.

## Inherited records and inputs

From the earlier research project; not produced by this course's code.

| File | Contents |
|---|---|
| `pit_phases.csv`, `pit_exclusions.csv`, `pit_coverage.csv` | the baselines' point-in-time trading simulation and its audit |
| `seed_sweep.csv` | the LightGBM simulation over six seeds and five start days |
| `walkforward_direction.csv`, `walkforward_direction_5d.csv`, `walkforward_direction_21d.csv`, `walkforward_volatility.csv` | the feature model's walk-forward skill at several horizons |
| `corporate_actions.csv`, `payouts_2025on.csv` | corporate-action and dividend inputs the harness reads |
| `announcements_history.csv` | company-announcement timestamps, for a planned extension |
