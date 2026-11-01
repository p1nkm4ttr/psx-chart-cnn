"""E1 tests for render_images.py (NOTEBOOK.md, 2026-11-01). Renders the whole
panel into a THROWAWAY directory and checks it; data/ and images/ are never
written. PASS/FAIL lines, exit 0/1.

  1. truncation: 200 random labelled (symbol, t) rendered from the clean
     panel cut at t are byte-identical to the full-panel images
  2. index: index20.parquet == the labelled rows of features.parquet
  3. pixel sanity on 1,000 random images
  4. a hand-built 20-day window reproduces an expected array written by hand
  5. determinism: the same 50 rows rendered twice are identical
  6. img20_novol == img20 with rows 52..63 zeroed
"""
import os, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = str(Path(__file__).resolve().parent); sys.path.insert(0, ROOT); os.chdir(ROOT)
import render_images as R
from clean import load_all_clean

results = []
def check(ok, msg):
    results.append(bool(ok)); print(("PASS " if ok else "FAIL ") + msg)

rng = np.random.default_rng(20261101)
tmp = Path(tempfile.mkdtemp(prefix="psx_e1_"))
try:
    panel = load_all_clean()
    rows = R.labelled_rows()
    t0 = time.perf_counter()
    p_img, p_nov, p_idx = R.build(tmp, panel=panel, rows=rows, verbose=False)
    dt = time.perf_counter() - t0
    img = np.load(p_img, mmap_mode="r"); nov = np.load(p_nov, mmap_mode="r"); idx = pd.read_parquet(p_idx)
    print(f"      rendered {len(idx):,} images into a throwaway dir in {dt:.1f}s")

    # ---- 1. truncation ---------------------------------------------------------------
    pick = rng.choice(len(idx), size=200, replace=False)
    bad = []
    for k in pick:
        d, s = idx.at[k, "date"], idx.at[k, "symbol"]
        cut = panel[(panel["symbol"] == s) & (panel["date"] <= d)]
        one = R.render_rows(cut, idx.iloc[[k]])[0]
        if not np.array_equal(one, img[k]):
            bad.append((s, str(pd.Timestamp(d).date())))
    check(not bad, f"truncation: 200 random stock-days rendered from a panel cut at t are byte-identical ({len(bad)} differ{': ' + str(bad[:3]) if bad else ''})")
    # and a cut that drops the day itself must refuse, never render something else
    d, s = idx.at[int(pick[0]), "date"], idx.at[int(pick[0]), "symbol"]
    try:
        R.render_rows(panel[(panel["symbol"] == s) & (panel["date"] < d)], idx.iloc[[int(pick[0])]]); check(False, "a panel without day t raises")
    except KeyError:
        check(True, "a panel without day t raises KeyError (never renders a neighbour)")

    # ---- 2. index --------------------------------------------------------------------
    f = pd.read_parquet("data/features.parquet", columns=["date", "symbol"] + R.LABEL_COLS)
    f = f[f["y_dir_5d"].notna()].reset_index(drop=True)
    same = (len(idx) == len(f) == 113_898 and (idx["row"].to_numpy() == np.arange(len(f))).all()
            and idx["date"].equals(f["date"]) and (idx["symbol"].to_numpy() == f["symbol"].to_numpy()).all()
            and all(np.allclose(idx[c].astype(float), f[c].astype(float), equal_nan=True) for c in ["y_dir_5d", "y_ret_5d", "y_vol_5d"])
            and idx["end_5d"].equals(f["end_5d"]) and not idx.duplicated(["date", "symbol"]).any())
    check(same, f"index20.parquet == labelled rows of features.parquet, N = {len(idx):,} (expected 113,898), no duplicates")
    check(img.shape == (len(idx), 64, 60) and img.dtype == np.uint8, f"image array shape {img.shape}, dtype {img.dtype}")

    # ---- 3. pixel sanity ---------------------------------------------------------------
    pick = rng.choice(len(idx), size=1000, replace=False)
    fails = {"values": 0, "open": 0, "close": 0, "bar": 0, "row51": 0, "vol_mono": 0, "vol_max": 0}
    cols = 3 * np.arange(20)
    for k in pick:
        a = np.asarray(img[k]); price = a[:51]; vol = a[52:]
        if not np.isin(a, (0, 255)).all(): fails["values"] += 1
        if not (price[:, cols].sum(axis=0) == 255).all(): fails["open"] += 1
        if not (price[:, cols + 2].sum(axis=0) == 255).all(): fails["close"] += 1
        for i in range(20):
            bar = np.flatnonzero(price[:, cols[i] + 1])
            ro = int(np.flatnonzero(price[:, cols[i]])[0]); rc = int(np.flatnonzero(price[:, cols[i] + 2])[0])
            # the bar column also carries the MA line, so test: contiguous run covering open and close rows exists
            if not (bar.min() <= min(ro, rc) and bar.max() >= max(ro, rc)):
                fails["bar"] += 1; break
        if a[51].any(): fails["row51"] += 1
        hts = vol[:, cols + 1].sum(axis=0) // 255
        # recompute the window's volumes to test monotonicity
        d, s = idx.at[k, "date"], idx.at[k, "symbol"]
        g = panel[panel["symbol"] == s].sort_values("date")
        v = g.loc[g["date"] <= d, "volume"].to_numpy()[-20:]
        order = np.argsort(v, kind="stable")
        if not (np.diff(hts[order]) >= 0).all(): fails["vol_mono"] += 1
        if v.max() > 0 and hts[int(np.argmax(v))] != 11: fails["vol_max"] += 1
    for name, n in fails.items():
        check(n == 0, f"pixel sanity ({name}) on 1,000 random images: {n} failures")

    # ---- 4. hand-built window ----------------------------------------------------------
    # 39 sessions: 19 prior closes of 100, then 20 window days. All prices 100 except
    # day 0 low = 50 (sets the scale: 100 -> row 0, 50 -> row 50) and day 5 close = low = 75
    # (row 25). MA = 100 (row 0) for days 0-4; from day 5 the 20-day mean is
    # (19*100 + 75)/20 = 98.75 -> row (100-98.75)/50*50 = 1.25 -> 1. Volume = i+1.
    o = np.full(20, 100.0); h = np.full(20, 100.0); l = np.full(20, 100.0); c = np.full(20, 100.0)
    l[0] = 50.0; c[5] = 75.0; l[5] = 75.0
    v = np.arange(1, 21, dtype=float)
    closes = np.concatenate([np.full(19, 100.0), c])
    ma = pd.Series(closes).rolling(20).mean().to_numpy()[19:]
    got = R.render_window(o, h, l, c, v, ma)
    exp = np.zeros((64, 60), dtype=np.uint8)
    for i in range(20):
        exp[0, 3 * i] = 255                                   # open tick row 0
        exp[0 if i != 5 else 25, 3 * i + 2] = 255             # close tick
        exp[0, 3 * i + 1] = 255                               # bar top (high = 100)
    exp[0:51, 1] = 255                                        # day 0 bar: 100 down to 50
    exp[0:26, 16] = 255                                       # day 5 bar: 100 down to 75
    for i in range(5, 20):
        exp[1, 3 * i + 1] = 255                               # MA row 1 from day 5 on (connection 0..1 at day 5)
    heights = [1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11]   # round((i+1)/20*11), half to even
    for i, ht in enumerate(heights):
        exp[64 - ht:64, 3 * i + 1] = 255
    diff = np.argwhere(got != exp)
    check(len(diff) == 0, f"hand-built window reproduces the expected array ({len(diff)} pixels differ{': ' + str(diff[:4].tolist()) if len(diff) else ''})")
    flat = R.render_window(np.full(20, 7.0), np.full(20, 7.0), np.full(20, 7.0), np.full(20, 7.0), np.zeros(20), np.full(20, 7.0))
    check((np.flatnonzero(flat[:51].any(axis=1)) == [25]).all() and not flat[52:].any(), "flat window: every price at row 25, zero volume draws nothing")

    # ---- 5. determinism ------------------------------------------------------------------
    pick = rng.choice(len(idx), size=50, replace=False)
    a1 = R.render_rows(panel, idx.iloc[pick]); a2 = R.render_rows(panel, idx.iloc[pick])
    check(np.array_equal(a1, a2) and np.array_equal(a1, img[np.sort(pick)] if False else np.stack([img[k] for k in pick])),
          "determinism: 50 rows rendered twice are identical and equal the stored images")

    # ---- 6. ablation file -----------------------------------------------------------------
    pick = rng.choice(len(idx), size=2000, replace=False)
    a = np.stack([img[k] for k in pick]).copy(); b = np.stack([nov[k] for k in pick])
    a[:, 52:, :] = 0
    check(np.array_equal(a, b) and not b[:, 52:, :].any(), "img20_novol == img20 with rows 52..63 zeroed (2,000 random images)")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
