"""
E1: render every labelled stock-day as a JKX 20-day chart image.

    python render_images.py              # -> images/img20.npy, img20_novol.npy, index20.parquet
    python render_images.py --out DIR    # elsewhere (tests use a throwaway dir)

Specification (NOTEBOOK.md, E1, 2026-11-01; every number below is fixed there):
  window   = the symbol's own 20 sessions ending at day t (rows t-19..t of the
             clean panel), so only data at or before t is used
  canvas   = 64 rows x 60 columns, uint8, 0 = black, 255 = white
  day i    = columns 3i (open tick), 3i+1 (high-low bar, MA line, volume bar),
             3i+2 (close tick)
  prices   = rows 0..50; lo/hi = min/max over the window's open, high, low,
             close and its 20 moving-average values; row(p) =
             round((hi - p) / (hi - lo) * 50); hi == lo -> row 25
  MA_i     = mean of the 20 closes ending at day i (sessions t-38..t); drawn at
             (row(MA_i), 3i+1), with column 3i+1 filled between row(MA_{i-1})
             and row(MA_i) so the line is connected
  row 51   = always blank
  volume   = rows 52..63; h_i = round(v_i / vmax * 11); pixels in column 3i+1
             from row 63-h_i+1 to 63 when h_i > 0; vmax == 0 -> none
  rounding = round half to even on float64 (numpy.rint, identical to Python's
             round on floats)

Outputs: img20.npy (N x 64 x 60 uint8, memory-mapped), img20_novol.npy (the
same with rows 52..63 zero, for E3), index20.parquet (row, date, symbol,
y_dir_5d, y_ret_5d, y_vol_5d, end_5d) in the features file's own row order.

Nothing here reads the network or writes under data/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config
from clean import load_all_clean

H, W = 64, 60
WINDOW = 20
PRICE_ROWS = 51          # rows 0..50
VOL_TOP, VOL_ROWS = 52, 12   # rows 52..63
LABEL_COLS = ["y_dir_5d", "y_ret_5d", "y_vol_5d", "end_5d"]
OUT_DIR = config.PROJECT_DIR / "images"


def price_rows(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Map prices to canvas rows (0 = top) with the E1 scale."""
    if hi == lo:
        return np.full(values.shape, 25, dtype=np.int64)
    return np.rint((hi - values) / (hi - lo) * (PRICE_ROWS - 1)).astype(np.int64)


def render_window(o, h, l, c, v, ma) -> np.ndarray:
    """One image from six length-20 float64 arrays (open, high, low, close,
    volume, 20-day moving average at each of the 20 days)."""
    o, h, l, c, v, ma = (np.asarray(x, dtype=np.float64) for x in (o, h, l, c, v, ma))
    if not all(len(x) == WINDOW for x in (o, h, l, c, v, ma)):
        raise ValueError("render_window needs six arrays of length 20")
    if not np.isfinite(np.concatenate([o, h, l, c, v, ma])).all():
        raise ValueError("non-finite value in the window")
    img = np.zeros((H, W), dtype=np.uint8)
    lo = min(o.min(), h.min(), l.min(), c.min(), ma.min())
    hi = max(o.max(), h.max(), l.max(), c.max(), ma.max())
    ro, rh, rl, rc, rm = (price_rows(x, lo, hi) for x in (o, h, l, c, ma))
    cols = 3 * np.arange(WINDOW)
    img[ro, cols] = 255                      # open ticks
    img[rc, cols + 2] = 255                  # close ticks
    for i in range(WINDOW):                  # high-low bars
        img[rh[i]:rl[i] + 1, cols[i] + 1] = 255
    img[rm[0], 1] = 255                      # moving-average line, connected
    for i in range(1, WINDOW):
        a, b = sorted((rm[i - 1], rm[i]))
        img[a:b + 1, cols[i] + 1] = 255
    vmax = v.max()
    if vmax > 0:
        hts = np.rint(v / vmax * (VOL_ROWS - 1)).astype(np.int64)
        for i in range(WINDOW):
            if hts[i] > 0:
                img[H - hts[i]:H, cols[i] + 1] = 255
    return img


def symbol_arrays(df: pd.DataFrame) -> dict:
    """Date-sorted float64 columns of one symbol's clean panel plus its 20-day MA."""
    df = df.sort_values("date").reset_index(drop=True)
    out = {k: df[k].to_numpy(dtype=np.float64) for k in ("open", "high", "low", "close", "volume")}
    out["ma"] = pd.Series(out["close"]).rolling(WINDOW).mean().to_numpy()
    out["date"] = df["date"].to_numpy()
    return out


def render_rows(panel: pd.DataFrame, rows: pd.DataFrame, novol: bool = False) -> np.ndarray:
    """Images for the (date, symbol) rows given, from the panel given, in
    the rows' order. Used by the full build and by the truncation test
    (which passes a panel cut at day t)."""
    imgs = np.zeros((len(rows), H, W), dtype=np.uint8)
    by_symbol = {s: symbol_arrays(g) for s, g in panel.groupby("symbol", sort=False)}
    for k, (d, s) in enumerate(zip(rows["date"].to_numpy(), rows["symbol"].to_numpy())):
        a = by_symbol[s]
        pos = np.searchsorted(a["date"], d)
        if pos >= len(a["date"]) or a["date"][pos] != d:
            raise KeyError(f"{s} {pd.Timestamp(d).date()} not in the panel")
        if pos < 2 * WINDOW - 1:
            raise ValueError(f"{s} {pd.Timestamp(d).date()}: only {pos} prior sessions, need {2 * WINDOW - 1}")
        sl = slice(pos - WINDOW + 1, pos + 1)
        imgs[k] = render_window(a["open"][sl], a["high"][sl], a["low"][sl], a["close"][sl],
                                a["volume"][sl], a["ma"][sl])
    if novol:
        imgs[:, VOL_TOP:, :] = 0
    return imgs


def labelled_rows(features_path=None) -> pd.DataFrame:
    """The rows to render: every features row with a non-null y_dir_5d, in file order."""
    path = features_path or (config.DATA_DIR / "features.parquet")
    f = pd.read_parquet(path, columns=["date", "symbol"] + LABEL_COLS)
    f = f[f["y_dir_5d"].notna()].reset_index(drop=True)
    f.insert(0, "row", np.arange(len(f)))
    return f


def build(out_dir: Path, panel: pd.DataFrame | None = None, rows: pd.DataFrame | None = None,
          chunk: int = 5000, verbose: bool = True) -> tuple[Path, Path, Path]:
    """Render every labelled row into out_dir (memory-mapped, chunked)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    panel = load_all_clean() if panel is None else panel
    rows = labelled_rows() if rows is None else rows
    n = len(rows)
    p_img, p_nov, p_idx = out_dir / "img20.npy", out_dir / "img20_novol.npy", out_dir / "index20.parquet"
    img = np.lib.format.open_memmap(p_img, mode="w+", dtype=np.uint8, shape=(n, H, W))
    nov = np.lib.format.open_memmap(p_nov, mode="w+", dtype=np.uint8, shape=(n, H, W))
    for start in range(0, n, chunk):
        block = render_rows(panel, rows.iloc[start:start + chunk])
        img[start:start + len(block)] = block
        block[:, VOL_TOP:, :] = 0
        nov[start:start + len(block)] = block
        if verbose and (start // chunk) % 5 == 0:
            print(f"  {start + len(block):>7,}/{n:,} images  {time.perf_counter() - t0:6.1f}s", flush=True)
    img.flush(); nov.flush()
    del img, nov
    rows.to_parquet(p_idx, index=False)
    dt = time.perf_counter() - t0
    if verbose:
        mb = p_img.stat().st_size / 2**20
        print(f"rendered {n:,} images in {dt:.1f}s -> {p_img} ({mb:.0f} MB), {p_nov.name} ({mb:.0f} MB), {p_idx.name}")
    return p_img, p_nov, p_idx


def load_images(out_dir: Path = OUT_DIR, novol: bool = False) -> tuple[np.ndarray, pd.DataFrame]:
    """Memory-mapped images and their index, for the training driver."""
    name = "img20_novol.npy" if novol else "img20.npy"
    return np.load(Path(out_dir) / name, mmap_mode="r"), pd.read_parquet(Path(out_dir) / "index20.parquet")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT_DIR), help="output directory (default images/)")
    args = ap.parse_args(argv)
    print(f"E1 render: 20-day JKX images for every labelled row of {config.DATA_DIR / 'features.parquet'}")
    build(Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
