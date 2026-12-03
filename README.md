# Can a neural network read stock charts?

Testing a chart-image CNN against numerical features and momentum on the
Pakistan Stock Exchange (PSX).

Course project for CS/CE 351/363 Artificial Intelligence, Fall 2026, Group 15:
Hamna Munib, Ahmed Mujtaba, Jaweria Amer Chaudhry.

## The question

If a stock's last 20 trading days are drawn as a small image and shown to a
convolutional neural network, does the network predict the direction of the
next five days better than (a) a model that uses numerical features and
(b) a simple momentum rule?

The method follows Jiang, Kelly and Xiu, *(Re-)Imag(in)ing Price Trends*
(Journal of Finance, 2023), applied to a new market. All three approaches are
tested on identical stock-days, strictly forward in time, with confidence
intervals. Nothing here is traded: the project produces forecasts and
evaluations only, from a frozen offline copy of the data.

## Input and output

| | |
|---|---|
| Input | one 64 x 60 black-and-white image per stock per day: an open tick, a high-low bar and a close tick for each of the last 20 trading days, a 20-day moving-average line, and volume bars |
| Output | the probability that the stock's closing price five trading days later is higher than today's |
| Dataset | 113,898 labelled stock-days, 56 liquid PSX stocks, August 2017 to October 2026 |
| Test | seven walk-forward folds (test years 2020 to 2026), 87,423 test stock-days |

## Results so far

Per-day ranking AUC: on each test day, the probability that a stock which rose
was scored above one which fell, averaged over 1,650 test days. 0.5 is a coin
flip. Intervals are 95%, Newey-West with lag 4.

| Approach | Per-day AUC | 95% interval | Ranking skill |
|---|---|---|---|
| LightGBM on 28 numerical features | 0.521 | 0.513 to 0.530 | yes |
| Chart-image CNN | 0.503 | 0.495 to 0.512 | not distinguishable from 0.5 |
| 21-day momentum | 0.489 | 0.478 to 0.500 | below 0.5 |

- CNN minus LightGBM, paired by day: -0.018 (interval -0.030 to -0.006). The CNN is distinguishably worse.
- Removing the volume bars from the images: 0.501, a difference the test cannot detect.
- Four single-change variants of the training recipe (learning rate 1e-4 and 1e-3, patience 5, refit on the full training window): 0.504 to 0.507, none distinguishable from the record.
- A second network with batch normalisation and a strided, dilated first layer (the paper's architecture as we recall it, not yet checked against the paper): 0.508 (interval 0.501 to 0.515). Its own interval excludes 0.5, but it is not distinguishable from the simpler network (difference +0.005, interval -0.003 to +0.013), it is the fifth variant tried on the same test years, and it is still distinguishably below LightGBM. We report it as a lean, not a finding.
- Three classical financial forecasts on the same stock-days: short-term reversal (last week's losers ranked highest, no fitting) scores 0.520 (interval 0.510 to 0.531), indistinguishable from LightGBM and distinguishably better than the CNN; a per-stock AR(1) model (0.502) and each stock's historical mean return (0.504) show no ranking skill.
- Averaging the rankings of the CNN, LightGBM and reversal with equal weights and nothing fitted: 0.523 (interval 0.515 to 0.532), not distinguishable from LightGBM alone (+0.002, interval -0.005 to +0.008). LightGBM and reversal without the CNN: 0.526; the CNN's contribution to the average is -0.003 (interval -0.008 to +0.002). Combining does not rescue the image model, and it does not measurably improve on the best single model.
- Cost-aware trading simulation, April 2020 to October 2026, point-in-time index membership: the index grew 3.79x; the CNN's median over 25 runs was 1.84x, LightGBM 1.36x to 1.48x, momentum 2.05x, short-term reversal 1.89x. No run of any approach beat the index.
- Reversal is the one rule here with a clear ranking edge and no fitting, so it was put through the same simulation. Buying the three largest weekly losers replaces the whole portfolio about once a week; with trading costs removed its median would have been 3.13x, still under the index, and the result ranges from 0.60x to 2.01x on the choice of rebalance day alone. A ranking edge of this size does not survive a concentrated, cost-charged portfolio.

**Volatility (extension).** The same images, with the network trained to
predict how volatile each stock will be over the next five sessions. Score:
per-day rank correlation between forecast and outcome, 1,674 test days.

| Approach | Per-day rank correlation | 95% interval |
|---|---|---|
| LightGBM on 28 features | 0.453 | 0.438 to 0.469 |
| HAR-RV (Corsi 2009), written from scratch | 0.419 | 0.403 to 0.435 |
| Trailing 21-day volatility, no model | 0.398 | 0.381 to 0.415 |
| Chart-image CNN | 0.232 | 0.217 to 0.246 |

The network does find volatility in the pictures, in every test year, but
ranks it about half as well as last month's volatility alone. Each image is
scaled to its own price range, so the size of recent moves, which is most of
what predicts the size of the next ones, is not in the picture.

**Why we score ranking and not price error.** Three forecasts of tomorrow's
closing price on the same 87,902 test stock-days:

| Forecast | MAPE | R-squared | Direction right | Per-day AUC |
|---|---|---|---|---|
| Same price as yesterday, no model | 1.72% | 0.9968 | makes no call | none |
| AR(5) on prices | 1.75% | 0.9968 | 50.4% | 0.506 |
| LightGBM on 28 features, as a price | 1.73% | 0.9968 | 52.5% | 0.528 |

By price error the three are indistinguishable, and the one with a real
ranking edge is slightly worse than doing nothing. Price-level error
measures the size of the daily move, not a model's skill.

The expected result was written down before each experiment ran. The CNN came
in below the expectation, and the result is reported as it came out.

## What is in this repository

**Built for this course**

| File | Purpose |
|---|---|
| `render_images.py` | draws each stock-day as a 64 x 60 chart image |
| `cnn.py` | the network: three blocks of 5 x 3 convolution (64, 128, 256 filters), leaky ReLU and 2 x 1 max-pooling, then dropout and one linear layer; 861,570 parameters; no pretrained weights; also a second version with batch normalisation and a strided first layer (708,866 parameters) |
| `run_cnn.py` | walk-forward training: time-ordered fit and validation split with an embargo, early stopping, five seeds per fold |
| `evaluate.py` | per-day AUC with confidence intervals and paired differences for all approaches on identical stock-days |
| `pit_cnn.py` | the trading simulation for the CNN on the point-in-time universe |
| `fin_benchmarks.py` | three classical financial forecasts as further baselines: historical mean, per-stock AR(1), short-term reversal |
| `pit_reversal.py` | the trading simulation for short-term reversal, with a zero-cost run and an audit of buys that follow a suspect price drop |
| `combine.py` | equal-weight rank averages of the CNN, LightGBM and reversal, scored against their inputs |
| `har_rv.py`, `run_cnn_vol.py`, `evaluate_vol.py` | the volatility extension: HAR-RV from scratch, the CNN with a regression head, and the rank-correlation evaluation |
| `persistence_demo.py` | shows that price-level error (MAPE, R-squared) cannot tell a skilled forecast from "same price as yesterday" |
| `demo.py` | the one-trading-day rundown: for one test day, what each of the six models looked at, how it ranked the stocks, why, and what happened next |
| `test_render_images.py`, `test_cnn.py`, `test_fin_benchmarks.py`, `test_pit_reversal.py`, `test_combine.py`, `test_demo.py`, `test_vol.py`, `test_persistence_demo.py`, `test_snapshot.py` | checks for the renderer (including a no-lookahead test), the network and training rules, the financial benchmarks, the reversal simulation's signal and audit, the rank average, the demo's selection rules, the volatility extension, and the integrity of the frozen data |

**Inherited data and evaluation harness**

Built by one group member in a research project before this course, and used
here unchanged as the common test bench.

| File | Purpose |
|---|---|
| `config.py`, `data_loader.py` | stock list, sectors, paths; offline file readers |
| `clean.py`, `known_actions.csv` | price adjustment for 72 verified corporate actions (bonus shares, rights, splits) |
| `features.py` | the 28 numerical features and the labels, with leakage tests |
| `train.py` | walk-forward splitter with embargo and purge, LightGBM settings, per-day AUC |
| `backtest.py` | trading simulator: next-open execution, costs, liquidity and price-limit rules |
| `pit_backtest.py`, `pit_coverage.py`, `seed_sweep.py` | point-in-time simulation of the baselines and its audit |
| `robustness.py`, `benchmarks.py`, `dividends.py`, `tr_window.py`, `check_data.py`, `prespec_hash.py` | supporting analysis and record-keeping |
| `test_features_rules.py`, `test_backtest_bands.py`, `test_dividends.py`, `test_pit.py` | test suites for the harness |

**Results**

Every result is a CSV file in [`reports/`](reports/README.md), which has its
own index.

## Running it

Python 3.11 or later (developed on 3.14, Windows).

```
pip install -r requirements.txt
```

**The data is not in this repository.** Price files, the feature table,
rendered images and trained weights are large and are kept out of git. A fresh
clone can run only the parts that need no data:

```
python cnn.py                    # prints the network and its parameter count
python test_cnn.py               # 31 checks on the network and the training rules
python test_features_rules.py    # leakage rules on a synthetic panel
python test_dividends.py
```

With the data snapshot placed under `data/`, the full pipeline is:

```
python test_snapshot.py                 # the data is exactly the frozen copy
python render_images.py                 # 113,898 images, about 15 seconds
python test_render_images.py            # 15 checks, including the no-lookahead test
python run_cnn.py --tag purged          # 35 trainings, about 1.5 hours on a laptop GPU
python evaluate.py --extra cnn_e2=reports/cnn_oos_5d.csv    # the results table
python pit_cnn.py                       # the trading simulation, about 30 minutes
python fin_benchmarks.py                # three classical financial forecasts, a few seconds
python pit_reversal.py                  # reversal through the trading simulation, about 3 minutes
python combine.py                       # rank averages of the CNN, LightGBM and reversal, seconds
python demo.py                          # one trading day explained, model by model; writes an HTML page
python har_rv.py                        # HAR-RV volatility forecasts, seconds
python run_cnn_vol.py --tag vol         # the CNN volatility network, about 2 hours on a laptop GPU
python evaluate_vol.py --tag _vol       # the volatility table
python persistence_demo.py              # price error against direction, under a minute
```

The evaluation step alone needs no GPU: it reads the saved predictions in
`reports/` and reproduces the tables in a few seconds.

## Method notes

- **No shuffling.** Each fold trains on the past and tests on the following year, with a five-day gap so that no five-day label overlaps the test period.
- **No lookahead.** An image for day *t* is rendered twice, from the full history and from history cut at day *t*; the two must be identical byte for byte.
- **Same rows for every model.** All scores are computed on the intersection of stock-days carrying every model's prediction.
- **Uncertainty.** Five-day labels overlap their neighbours, so intervals use Newey-West standard errors. Models are compared through paired daily differences.
- **Seeds and phases.** Reported figures are medians or means over five random seeds and, in the simulation, over the five possible rebalance start days.

## References

- Jiang, J., Kelly, B. and Xiu, D. (2023). (Re-)Imag(in)ing Price Trends. *The Journal of Finance*.
- Gu, S., Kelly, B. and Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *The Review of Financial Studies*.
- Balouch et al. (2024). ICOSST, IEEE Xplore document 10871160.
