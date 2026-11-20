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
- Cost-aware trading simulation, April 2020 to October 2026, point-in-time index membership: the index grew 3.79x; the CNN's median over 25 runs was 1.84x, LightGBM 1.36x to 1.48x, momentum 2.05x. No run of any approach beat the index.

The expected result was written down before each experiment ran. The CNN came
in below the expectation, and the result is reported as it came out.

## What is in this repository

**Built for this course**

| File | Purpose |
|---|---|
| `render_images.py` | draws each stock-day as a 64 x 60 chart image |
| `cnn.py` | the network: three blocks of 5 x 3 convolution (64, 128, 256 filters), leaky ReLU and 2 x 1 max-pooling, then dropout and one linear layer; 861,570 parameters; no pretrained weights |
| `run_cnn.py` | walk-forward training: time-ordered fit and validation split with an embargo, early stopping, five seeds per fold |
| `evaluate.py` | per-day AUC with confidence intervals and paired differences for all approaches on identical stock-days |
| `pit_cnn.py` | the trading simulation for the CNN on the point-in-time universe |
| `test_render_images.py`, `test_cnn.py`, `test_snapshot.py` | checks for the renderer (including a no-lookahead test), the network and training rules, and the integrity of the frozen data |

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
