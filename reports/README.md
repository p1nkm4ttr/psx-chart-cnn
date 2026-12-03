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
| `paper` | the network with batch normalisation and a strided, dilated first layer (the paper's architecture as recalled, unverified) | architecture variant |
| (no tag) | the first CNN run, before the validation split was purged | superseded, kept |
| `novol` | the first volume ablation run | superseded, kept |
| `step2_2020` | the first single-fold trial, evaluation tables only | superseded, kept |

## The trading simulation of the CNN

| File | Contents |
|---|---|
| `cnn_pit_phases.csv` | one row per simulation run: signal form, seed, start day, growth multiple, Sharpe ratio, drawdown |
| `cnn_pit_summary.csv` | medians per group of runs, beside the baselines and the index |

Written by `pit_cnn.py`.

## Classical financial benchmarks

Three textbook forecasts scored on the same test stock-days as the record.
Written by `fin_benchmarks.py`.

| File | Contents |
|---|---|
| `fin_oos_5d_histmean.csv` | historical mean: each stock's past average five-day return |
| `fin_oos_5d_ar1.csv` | per-stock AR(1): forecast from the stock's own last five-day return |
| `fin_oos_5d_reversal.csv` | short-term reversal: last week's losers ranked highest |
| `fin_ar1_coefs.csv` | the fitted AR(1) coefficients per stock and fold |
| `eval_direction_fin.csv`, `eval_paired_fin.csv` | per-day AUC for all six approaches, and the CNN minus each |
| `eval_paired_fin_lgbm.csv` | LightGBM minus each of the three |
| `fin_rank_corr.csv` | how alike the six rankings are (mean within-day rank correlation) |

## Short-term reversal in the trading simulation

The reversal rule sent through the same point-in-time simulation as the
other approaches. Written by `pit_reversal.py`.

| File | Contents |
|---|---|
| `rev_pit_phases.csv` | one row per run: with costs, with zero costs, and the momentum rerun used as a check; growth multiple, Sharpe ratio, drawdown, traded value, costs, turnover |
| `rev_pit_summary.csv` | medians per group of runs, beside the CNN, the baselines and the index |
| `rev_pit_audit.csv` | per run: positions opened, how many followed a suspect price drop, and held names that sat through one |

## Combining the CNN, LightGBM and reversal

Equal-weight averages of within-day ranks, nothing fitted. Written by
`combine.py`.

| File | Contents |
|---|---|
| `combo_oos_5d.csv` | the combined scores per stock-day: all three, LightGBM + reversal, and all three with the second network |
| `eval_direction_combo.csv` | per-day AUC with interval for the inputs and the combinations, overall and by year |
| `eval_paired_combo.csv` | paired differences: each combination against LightGBM, and with against without the CNN |

## The volatility extension

Forecasts of each stock's volatility over the next five sessions, and how
well each ranks stocks by it.

| File | Contents | Written by |
|---|---|---|
| `cnn_oos_vol5d_vol.csv`, `cnn_vol_timings_vol.csv` | the CNN's forecasts per seed and averaged; one row per training | `run_cnn_vol.py` |
| `har_oos_vol5d.csv`, `har_coefs.csv` | HAR-RV forecasts and its fitted coefficients per fold | `har_rv.py` |
| `lgbm_oos_vol5d.csv` | the LightGBM regressor's forecasts | `evaluate_vol.py` |
| `eval_vol_vol.csv`, `eval_vol_paired_vol.csv` | per-day rank correlation for the four approaches, and paired differences | `evaluate_vol.py` |

## Price error against direction

| File | Contents |
|---|---|
| `persistence_demo.csv` | three forecasts of tomorrow's price ("same as yesterday", AR(5), LightGBM as a price): MAPE, R-squared, RMSE relative to persistence, direction accuracy, per-day AUC |

Written by `persistence_demo.py`. A demonstration of what price-level error
cannot show; no published model is reproduced.

## The one-day rundown

For the single test day chosen by rule (the day every model scored closest
to its own average). Written by `demo.py`. An illustration, not a result.

| File | Contents |
|---|---|
| `demo_day_scores.csv` | every stock that day: what it did next, and its score and rank under each of the six models |
| `demo_day_models.csv` | per model: its AUC that day, its average, its three favourites and three least liked |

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
