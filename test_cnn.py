"""Tests for cnn.py and the pure parts of run_cnn.py (NOTEBOOK.md, E2). No data,
no GPU needed, nothing written outside a temp dir. PASS/FAIL lines, exit 0/1."""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT = str(Path(__file__).resolve().parent); sys.path.insert(0, ROOT); os.chdir(ROOT)
import cnn
import run_cnn as RC

results = []
def check(ok, msg):
    results.append(bool(ok)); print(("PASS " if ok else "FAIL ") + msg)

# ---- architecture -----------------------------------------------------------------
net = cnn.JKXNet()
n = cnn.count_parameters(net)
check(n == cnn.EXPECTED_PARAMS == 861_570, f"parameter count {n:,} == 861,570")
convs = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
check([c.out_channels for c in convs] == [64, 128, 256] and all(c.kernel_size == (5, 3) and c.padding == (2, 1) for c in convs),
      "three conv 5x3 blocks with 64/128/256 filters, padding (2,1)")
check(sum(isinstance(m, torch.nn.MaxPool2d) and m.kernel_size == (2, 1) for m in net.modules()) == 3, "three 2x1 max-pools")
check(any(isinstance(m, torch.nn.Dropout) and m.p == 0.5 for m in net.modules()), "dropout 0.5")
lin = [m for m in net.modules() if isinstance(m, torch.nn.Linear)]
check(len(lin) == 1 and lin[0].in_features == 256 * 8 * 60 and lin[0].out_features == 2, "one linear layer 122,880 -> 2")
check(all(float(m.bias.abs().max()) == 0.0 for m in convs + lin), "biases start at zero (Xavier init on weights)")
x = torch.rand(7, 1, 64, 60)
out = net(x)
check(out.shape == (7, 2) and torch.isfinite(out).all(), f"forward on 7 images -> {tuple(out.shape)} finite logits")
RC.set_seed(3); a = cnn.JKXNet()(x); RC.set_seed(3); b = cnn.JKXNet()(x)
check(torch.allclose(a, b), "same seed -> identical initialisation and output (CPU)")
RC.set_seed(4); c = cnn.JKXNet()(x)
check(not torch.allclose(a, c), "different seed -> different initialisation")

# ---- date split (embargo + label-end purge, 2026-11-07) ---------------------------
days = pd.date_range("2020-01-01", periods=30, freq="B")
def toy(per_day, horizon=5, gaps=None):
    """rows per day; label end = the date `horizon` trading days on (last days: far future); gaps: {row: end}"""
    dates = np.repeat(days.to_numpy(), per_day)
    pos = np.repeat(np.arange(30), per_day)
    end = np.where(pos + horizon < 30, days.to_numpy()[np.minimum(pos + horizon, 29)], np.datetime64("2030-01-01"))
    for r, e in (gaps or {}).items():
        end[r] = e
    return dates, end
dates, end = toy([5] * 30)
fit, val = RC.date_split(dates, end, 0.70)
d = pd.Series(dates); e = pd.Series(end)
check(val.sum() == 45 and (d[val] > days[20]).all() and (d[~val] <= days[20]).all(), "validation = every row after the day where the cumulative share reaches 70% (days 22-30 of 30)")
v0 = d[val].min()
check(fit.sum() == 80 and d[fit].max() == days[15], "fit ends 5 trading days before the first validation day (embargo: days 17-21 in the gap)")
check((e[fit] < v0).all(), "no fit label ends on or after the first validation day")
check(not (fit & val).any() and (len(d) - fit.sum() - val.sum()) == 25, "fit and validation disjoint; the gap rows (5 days x 5) belong to neither")
dates_g, end_g = toy([5] * 30, gaps={60: days[23].to_datetime64()})   # a row on day 13 whose label (session gap) ends on day 24
fit_g, _ = RC.date_split(dates_g, end_g, 0.70)
check(fit.sum() - fit_g.sum() == 1 and not fit_g[60], "a fit-dated row whose label runs past the first validation day is purged")
dates2, end2 = toy([2, 10] + [1] * 28)
fit2, val2 = RC.date_split(dates2, end2, 0.70)
d2 = pd.Series(dates2)
check(d2[fit2].max() < d2[val2].min() and not set(d2[fit2]) & set(d2[val2]), "a day is never split")
shuf = np.random.default_rng(0).permutation(len(dates))
fit3, val3 = RC.date_split(dates[shuf], end[shuf], 0.70)
check((fit3 == fit[shuf]).all() and (val3 == val[shuf]).all(), "split depends on dates, not on row order")
try:
    RC.date_split(dates[:30], end[:30], 0.70); check(False, "short window raises")
except ValueError:
    check(True, "a window too short for the embargo raises instead of silently fitting")

# ---- early stopping ------------------------------------------------------------------
check(not RC.should_stop([0.70, 0.69]), "no stop while the sequence is shorter than patience+1")
check(not RC.should_stop([0.70, 0.69, 0.68]), "no stop while the last epoch is the best")
check(not RC.should_stop([0.70, 0.68, 0.69]), "one epoch without improvement: keep going")
check(RC.should_stop([0.70, 0.68, 0.69, 0.685]), "two epochs without improvement: stop")
check(RC.should_stop([0.70, 0.68, 0.69, 0.70, 0.71]), "stays stopped afterwards")
check(not RC.should_stop([0.70, 0.68, 0.69, 0.70, 0.71, 0.72], patience=5), "patience 5: four epochs without improvement keep going")
check(RC.should_stop([0.70, 0.68, 0.69, 0.70, 0.71, 0.72, 0.73], patience=5), "patience 5: five epochs without improvement stop")

# ---- E2b: refit mode and the epoch lookup -------------------------------------------
import tempfile
tim = pd.DataFrame({"year": [2020, 2020, 2021, 2021], "seed": [0, 1, 0, 1], "best_epoch": [1, 3, 2, 4]})
with tempfile.TemporaryDirectory() as td:
    tp = Path(td) / "t.csv"; tim.to_csv(tp, index=False)
    ep = RC.refit_epochs_from(tp, [2020, 2021], [0, 1])
    check(ep == {(2020, 0): 1, (2020, 1): 3, (2021, 0): 2, (2021, 1): 4}, "refit epochs read per (year, seed)")
    try:
        RC.refit_epochs_from(tp, [2020, 2021, 2022], [0, 1]); check(False, "missing fold raises")
    except ValueError:
        check(True, "a (year, seed) without a recorded best_epoch raises")
    pd.concat([tim, tim.iloc[:1]]).to_csv(tp, index=False)
    try:
        RC.refit_epochs_from(tp, [2020], [0]); check(False, "duplicate raises")
    except ValueError:
        check(True, "duplicate (year, seed) rows raise")
xr = torch.randint(0, 2, (16, 64, 60), dtype=torch.uint8) * 255
yr = torch.randint(0, 2, (16,))
seen = []
net_r, info_r = RC.train_one(xr, yr, np.arange(16), np.empty(0, dtype=int), 0, torch.device("cpu"), log=seen.append, epochs=3)
check(info_r["epochs_run"] == 3 and info_r["best_epoch"] == 3 and np.isnan(info_r["best_val_loss"]) and len(seen) == 3,
      "refit trains exactly the requested epochs with no validation")
net_a, _ = RC.train_one(xr, yr, np.arange(16), np.empty(0, dtype=int), 0, torch.device("cpu"), log=lambda m: None, epochs=3)
check(all(torch.equal(a, b) for a, b in zip(net_r.state_dict().values(), net_a.state_dict().values())), "refit is deterministic per seed")

# ---- E2d: the paper architecture as recalled ---------------------------------------------
pn = cnn.JKXPaperNet()
check(cnn.count_parameters(pn) == cnn.PAPER_EXPECTED_PARAMS == 708_866, f"paper network: {cnn.count_parameters(pn):,} parameters == 708,866")
xb = torch.rand(4, 1, 64, 60)
with torch.no_grad():
    shapes = []
    hcur = xb
    for layer in pn.features:
        hcur = layer(hcur)
        if isinstance(layer, torch.nn.MaxPool2d):
            shapes.append(tuple(hcur.shape[1:]))
check(shapes == [(64, 13, 60), (128, 6, 60), (256, 3, 60)], f"paper network block outputs {shapes}")
check(tuple(pn(xb).shape) == (4, 2), "paper network gives two logits per image")
check(sum(isinstance(m, torch.nn.BatchNorm2d) for m in pn.modules()) == 3 and not any(isinstance(m, torch.nn.BatchNorm2d) for m in cnn.JKXNet().modules()),
      "three batch-normalisation layers in the paper network, none in the record's")
c1 = pn.features[0]
check(c1.stride == (3, 1) and c1.dilation == (2, 1) and c1.padding == (12, 1) and pn.features[4].stride == (1, 1),
      "only the first convolution is strided and dilated")
check(isinstance(cnn.make_net("simple"), cnn.JKXNet) and isinstance(cnn.make_net("paper"), cnn.JKXPaperNet), "make_net selects the architecture")
xr2 = torch.randint(0, 2, (16, 64, 60), dtype=torch.uint8) * 255
yr2 = torch.randint(0, 2, (16,))
na, ia = RC.train_one(xr2, yr2, np.arange(16), np.empty(0, dtype=int), 0, torch.device("cpu"), log=lambda m: None, epochs=2, arch="paper")
nb, _ = RC.train_one(xr2, yr2, np.arange(16), np.empty(0, dtype=int), 0, torch.device("cpu"), log=lambda m: None, epochs=2, arch="paper")
check(isinstance(na, cnn.JKXPaperNet) and all(torch.equal(a, b) for a, b in zip(na.state_dict().values(), nb.state_dict().values())),
      "train_one builds the paper network on request, deterministically per seed")
pa = RC.predict(na, xr2, np.arange(16)); pb = RC.predict(na, xr2[:3], np.arange(3))
check(np.allclose(pa[:3], pb), "prediction uses running statistics: an image's probability does not depend on its batch")

# ---- predict / mean_loss on a tiny CPU batch ------------------------------------------
x_u8 = torch.randint(0, 2, (20, 64, 60), dtype=torch.uint8) * 255
y = torch.randint(0, 2, (20,))
p = RC.predict(net, x_u8, np.arange(20))
check(p.shape == (20,) and ((p >= 0) & (p <= 1)).all(), "predict returns P(up) in [0,1] for every row")
l = RC.mean_loss(net, x_u8, y, np.arange(20))
check(np.isfinite(l) and 0.3 < l < 2.0, f"mean cross-entropy finite ({l:.3f})")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
