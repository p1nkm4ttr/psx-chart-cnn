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

# ---- date split --------------------------------------------------------------------
dates = np.repeat(pd.date_range("2020-01-01", periods=10, freq="B").to_numpy(), [5, 5, 5, 5, 5, 5, 5, 5, 5, 5])
m = RC.date_split(dates, 0.70)
check(m.sum() == 35 and m[:35].all() and not m[35:].any(), "70/30 split on equal days: first 7 of 10 days are fit")
dates2 = np.repeat(pd.date_range("2020-01-01", periods=4, freq="B").to_numpy(), [10, 50, 10, 30])
m2 = RC.date_split(dates2, 0.70)
check(m2.sum() == 70 and m2[:70].all(), "a day is never split: cut lands on the first date whose cumulative share reaches 70%")
d = pd.Series(pd.to_datetime(dates2))
check(d[m2].max() < d[~m2].min(), "every fit date precedes every validation date")
shuf = np.random.default_rng(0).permutation(len(dates2))
m3 = RC.date_split(dates2[shuf], 0.70)
check((m3 == m2[shuf]).all(), "split depends on dates, not on row order")

# ---- early stopping ------------------------------------------------------------------
check(not RC.should_stop([0.70, 0.69]), "no stop while the sequence is shorter than patience+1")
check(not RC.should_stop([0.70, 0.69, 0.68]), "no stop while the last epoch is the best")
check(not RC.should_stop([0.70, 0.68, 0.69]), "one epoch without improvement: keep going")
check(RC.should_stop([0.70, 0.68, 0.69, 0.685]), "two epochs without improvement: stop")
check(RC.should_stop([0.70, 0.68, 0.69, 0.70, 0.71]), "stays stopped afterwards")

# ---- predict / mean_loss on a tiny CPU batch ------------------------------------------
x_u8 = torch.randint(0, 2, (20, 64, 60), dtype=torch.uint8) * 255
y = torch.randint(0, 2, (20,))
p = RC.predict(net, x_u8, np.arange(20))
check(p.shape == (20,) and ((p >= 0) & (p <= 1)).all(), "predict returns P(up) in [0,1] for every row")
l = RC.mean_loss(net, x_u8, y, np.arange(20))
check(np.isfinite(l) and 0.3 < l < 2.0, f"mean cross-entropy finite ({l:.3f})")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
