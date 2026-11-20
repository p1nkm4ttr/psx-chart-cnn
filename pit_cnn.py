"""
E4: the record CNN in the point-in-time backtest (NOTEBOOK.md, 2026-11-09).

    python pit_cnn.py

Steps, each timed: (1) the PIT panel and features through pit_backtest's
own functions; (2) every feature row rendered as a 20-day JKX image into
images/pit/ (render_images.build) and hashed; (3) consistency check, the
PIT image of every (date, symbol) also in images/index20.parquet must
equal the E1 image byte for byte; (4) each test year's rows scored by that
fold's five models/cnn/y{year}_s{seed}_purged.pt networks, per-seed P(up)
and their mean saved to reports/cnn_pit_probs.parquet; (5) second
consistency check, those probabilities must equal cnn_oos_5d_purged.csv
to 1e-6 on the shared rows; (6) 60 backtest.simulate runs with the
record's settings (top 3, gate 0.50, keep_rank 8, rebalance every 5
sessions at offsets 0-4): two signal forms (rank = within-day percentile
of the CNN score, primary; raw = the probability as it comes) x (seeds 0-4
singly, the seed-mean ensemble) x 5 offsets; (7) tables and figure.

Nothing is retrained or retuned. The inherited baseline numbers are read
from reports/pit_phases.csv and reports/seed_sweep.csv, whose hashes are
pinned below; a differing file stops the run. Either consistency check
failing stops the run before any simulation.
"""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config
import data_loader
import pit_backtest as PB
import render_images as R
import run_cnn as RC
from backtest import index_multiple, perf, simulate
from cnn import JKXNet
from train import walk_forward_splits

IMG_DIR = config.PROJECT_DIR / "images" / "pit"
PROBS_OUT = config.REPORT_DIR / "cnn_pit_probs.parquet"
PHASES_OUT = config.REPORT_DIR / "cnn_pit_phases.csv"
SUMMARY_OUT = config.REPORT_DIR / "cnn_pit_summary.csv"
HOLDINGS_OUT = config.REPORT_DIR / "cnn_pit_holdings.csv"
FIG_OUT = config.PROJECT_DIR / "docs" / "figures" / "e4_equity_pit.png"
E1_DIR = config.PROJECT_DIR / "images"
RECORD_PROBS = config.REPORT_DIR / "cnn_oos_5d_purged.csv"
WEIGHTS_TAG = "_purged"
SEEDS = (0, 1, 2, 3, 4)
OFFSETS = range(5)
FORMS = ("rank", "raw")          # rank is primary
SIM = dict(keep_rank=8, rebalance_every=5)   # the record's settings; top_n, prob_min, costs are simulate's defaults
# Inherited records as they stood on 2026-11-09 (SHA-256, NOTEBOOK.md E4 block).
RECORDS = {
    "pit_phases.csv": "4af5fe1fe85420b4ae218297e7449496b7114b4b35481dfef625ec3d451bda72",
    "seed_sweep.csv": "f14ab2f7886e7ae368fee409f1e27c60d7520cae70c6d25a6fef306c4c39fa7b",
}


def sha256_file(path: Path, n: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()[:n] if n else h.hexdigest()


def check_records() -> None:
    for name, want in RECORDS.items():
        got = sha256_file(config.REPORT_DIR / name)
        if got != want:
            raise ValueError(f"{name}: SHA-256 {got[:16]} differs from the pinned {want[:16]}; the inherited record changed; stopping")


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter(); self.marks = []

    def mark(self, label: str) -> None:
        t = time.perf_counter(); self.marks.append((label, t - self.t0)); self.t0 = t
        print(f"[{label}: {self.marks[-1][1]:.1f}s]", flush=True)


# ---------------------------------------------------------------- 1. panel and features
def pit_inputs():
    syms, members = PB.pit_symbols()
    panel = PB.clean_panel(syms)
    feat = PB.build_features(panel)
    raw_close = data_loader.load_all(syms).pivot(index="date", columns="symbol", values="close")
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    elig = PB.eligibility(members, dates, sorted(panel["symbol"].unique()))
    print(f"PIT panel: {panel['symbol'].nunique()} symbols, {len(panel):,} rows; features {feat['symbol'].nunique()} symbols, "
          f"{len(feat):,} rows, {feat['date'].min().date()}..{feat['date'].max().date()}; excluded {len(PB.EXCLUDED)}")
    return panel, feat, raw_close, elig


# ---------------------------------------------------------------- 2. images
def renderable_rows(panel: pd.DataFrame, feat: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Feature rows with at least 2*WINDOW-1 prior sessions in the panel (the renderer's requirement)."""
    pos = panel.sort_values(["symbol", "date"]).assign(pos=lambda d: d.groupby("symbol").cumcount())[["symbol", "date", "pos"]]
    rows = feat[["date", "symbol"] + R.LABEL_COLS].merge(pos, on=["symbol", "date"], how="left")
    ok = rows["pos"] >= 2 * R.WINDOW - 1
    dropped = int((~ok).sum())
    rows = rows[ok].drop(columns="pos").reset_index(drop=True)
    rows.insert(0, "row", np.arange(len(rows)))
    return rows, dropped


def render(panel: pd.DataFrame, rows: pd.DataFrame) -> tuple[np.ndarray, str]:
    p_img, _, _ = R.build(IMG_DIR, panel=panel, rows=rows, verbose=True)
    h = sha256_file(p_img, 16)
    print(f"images/pit/img20.npy sha256 {h}")
    return np.load(p_img, mmap_mode="r"), h


# ---------------------------------------------------------------- 3. consistency: images
def check_images(pit_imgs: np.ndarray, pit_rows: pd.DataFrame) -> int:
    e1_imgs, e1_idx = R.load_images(E1_DIR)
    m = pit_rows[["row", "date", "symbol"]].merge(e1_idx[["row", "date", "symbol"]], on=["date", "symbol"], suffixes=("_pit", "_e1"))
    if m.empty:
        raise ValueError("no (date, symbol) shared between the PIT index and images/index20.parquet; cannot check")
    bad = 0
    for s in range(0, len(m), 5000):
        a = pit_imgs[m["row_pit"].to_numpy()[s:s + 5000]]
        b = e1_imgs[m["row_e1"].to_numpy()[s:s + 5000]]
        bad += int((a != b).reshape(len(a), -1).any(axis=1).sum())
    if bad:
        raise ValueError(f"image consistency: {bad:,} of {len(m):,} shared stock-days differ between the PIT and E1 images; stopping")
    print(f"image consistency: {len(m):,} shared stock-days identical byte for byte")
    return len(m)


# ---------------------------------------------------------------- 4. scoring
@torch.no_grad()
def score(pit_imgs: np.ndarray, rows: pd.DataFrame, device, img_hash: str) -> pd.DataFrame:
    x_u8 = torch.from_numpy(np.array(pit_imgs)).to(device)
    out = rows[["row", "date", "symbol"]].copy()
    for s in SEEDS:
        out[f"prob_s{s}"] = np.nan
    out["year"] = np.nan
    n_scored = 0
    for year, _, te in walk_forward_splits(rows["date"], rows["end_5d"]):
        te_idx = np.flatnonzero(te.to_numpy())
        for s in SEEDS:
            path = config.PROJECT_DIR / "models" / "cnn" / f"y{year}_s{s}{WEIGHTS_TAG}.pt"
            net = JKXNet().to(device)
            net.load_state_dict(torch.load(path, map_location=device))
            out.iloc[te_idx, out.columns.get_loc(f"prob_s{s}")] = RC.predict(net, x_u8, te_idx)
        out.iloc[te_idx, out.columns.get_loc("year")] = year
        n_scored += len(te_idx)
        print(f"  {year}: scored {len(te_idx):,} rows with 5 seeds", flush=True)
    out = out[out["year"].notna()].reset_index(drop=True)
    out["year"] = out["year"].astype(int)
    out["prob_cnn"] = out[[f"prob_s{s}" for s in SEEDS]].mean(axis=1)
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415
    t = pa.Table.from_pandas(out, preserve_index=False)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}), b"img20_sha256_16": img_hash.encode(), b"weights": WEIGHTS_TAG.encode()})
    pq.write_table(t, PROBS_OUT)
    print(f"scored {n_scored:,} rows -> {PROBS_OUT.name}")
    return out


# ---------------------------------------------------------------- 5. consistency: probabilities
def check_probs(scored: pd.DataFrame) -> int:
    rec = pd.read_csv(RECORD_PROBS, parse_dates=["date"])
    m = scored.merge(rec, on=["date", "symbol"], suffixes=("", "_rec"))
    if len(m) != len(rec):
        # The inherited PIT feature builder drops ex-date rows (pit_backtest.build_features), so the
        # incumbent never scores them either; the E2 record (from data/features.parquet) kept them.
        # Those, and only those, may be absent here (first launch 2026-11-09: 48 such rows).
        ex = pd.read_parquet(config.DATA_DIR / "features.parquet", columns=["date", "symbol", "ex_date"])
        absent = rec.merge(m[["date", "symbol"]], on=["date", "symbol"], how="left", indicator=True)
        absent = absent[absent["_merge"] == "left_only"][["date", "symbol"]].merge(ex, on=["date", "symbol"], how="left")
        not_ex = int((absent["ex_date"] != True).sum())  # noqa: E712
        if not_ex:
            raise ValueError(f"probability consistency: {len(absent):,} record stock-days absent from the PIT scoring, "
                             f"{not_ex:,} of them not ex-date rows; stopping")
        print(f"probability consistency: {len(absent):,} record stock-days absent, all ex-date rows the PIT builder drops (as for LightGBM)")
    worst = max(float((m[f"prob_s{s}"] - m[f"prob_s{s}_rec"]).abs().max()) for s in SEEDS)
    if worst > 1e-6:
        raise ValueError(f"probability consistency: max |PIT - record| = {worst:.2e} > 1e-6; stopping")
    print(f"probability consistency: {len(m):,} shared stock-days, max |difference| {worst:.1e}")
    return len(m)


# ---------------------------------------------------------------- 6. signals and simulations
def signal(scored: pd.DataFrame, form: str, col: str) -> pd.DataFrame:
    d = scored.loc[scored["date"].dt.year >= 2020, ["date", "symbol", col]].rename(columns={col: "prob_up"}).copy()
    if form == "rank":
        d["prob_up"] = d.groupby("date")["prob_up"].rank(pct=True)
    return d


def empty_share(probs: pd.DataFrame, elig: pd.DataFrame, start, gate: float = 0.5) -> float:
    """Share of sessions from `start` with no eligible name above the gate."""
    p = probs.pivot(index="date", columns="symbol", values="prob_up")
    p = p.loc[p.index >= start]
    e = elig.reindex(index=p.index, columns=p.columns).fillna(False).astype(bool)
    return float(((p > gate) & e).sum(axis=1).eq(0).mean())


def dd_float(s: str) -> float:
    return float(str(s).rstrip("%")) / 100.0


def label(median: float, beat: int, spread: float, idx: float) -> str:
    return "FRAGILE" if spread >= 3 else ("ROBUST" if median > idx and spread < 2 else "MIXED")


def run_all(panel, raw_close, elig, scored, pr_start):
    rows, curves, logs = [], {}, {}
    pr_index = tr_index = None
    for form in FORMS:
        for seed in list(SEEDS) + ["ens"]:
            col = "prob_cnn" if seed == "ens" else f"prob_s{seed}"
            probs = signal(scored, form, col)
            empty = empty_share(probs, elig, pr_start)
            mults = []
            for off in OFFSETS:
                log: list[dict] = []
                c, _ = simulate(panel, probs, rebalance_offset=off, raw_close=raw_close, eligible=elig, holdings_log=log, **SIM)
                w = c.loc[c.index >= pr_start, "equity"]
                if pr_index is None:
                    pr_index = index_multiple(w.index, "KSE100PR"); tr_index = index_multiple(w.index, "KSE100")
                pr = float(w.iloc[-1] / w.iloc[0]); mults.append(pr)
                p = perf(c["equity"], f"{form}/{seed}/{off}")
                rows.append({"form": form, "seed": seed, "offset": off,
                             "multiple_full": float(c["equity"].iloc[-1] / c["equity"].iloc[0]), "pr_multiple": pr,
                             "sharpe": p["sharpe_rf0"], "max_dd": p["max_drawdown"], "empty_signal_days": round(empty, 4),
                             "pr_index": round(pr_index, 3), "tr_index": round(tr_index, 3),
                             "window_start": w.index[0].date(), "window_end": w.index[-1].date()})
                if form == "rank" and seed != "ens":
                    curves[(seed, off)] = w / w.iloc[0]
                    logs[(seed, off)] = (pr, log)
            print(f"  {form:4s} seed {str(seed):3s}: phases {' / '.join(f'{m:.2f}' for m in mults)}  median {np.median(mults):.2f}x  "
                  f"empty {empty:.1%}", flush=True)
    return pd.DataFrame(rows), curves, logs, pr_index, tr_index


def summarise(ph: pd.DataFrame, pr_index: float) -> pd.DataFrame:
    out = []
    for form in FORMS:
        for seedset, sub in [("seeds 0-4 x 5 phases", ph[(ph.form == form) & (ph.seed != "ens")]),
                             ("ensemble x 5 phases", ph[(ph.form == form) & (ph.seed == "ens")])]:
            m = sub["pr_multiple"]; spread = float(m.max() / m.min())
            out.append({"approach": f"CNN {form}", "runs": seedset, "n_runs": len(sub), "median_multiple": float(m.median()),
                        "beat_index": int((m > pr_index).sum()), "min_multiple": float(m.min()), "max_multiple": float(m.max()),
                        "spread": spread, "label": label(float(m.median()), int((m > pr_index).sum()), spread, pr_index),
                        "sharpe_median": float(sub["sharpe"].median()), "max_dd_median": float(sub["max_dd"].map(dd_float).median()),
                        "empty_signal_days_median": float(sub["empty_signal_days"].median()), "pr_index": pr_index})
    pp = pd.read_csv(config.REPORT_DIR / "pit_phases.csv")
    for name, g in pp.groupby("variant"):
        m = g["pr_multiple"]; spread = float(m.max() / m.min())
        out.append({"approach": name, "runs": "default seed x 5 phases", "n_runs": len(g), "median_multiple": float(m.median()),
                    "beat_index": int((m > g["pr_index"].iloc[0]).sum()), "min_multiple": float(m.min()), "max_multiple": float(m.max()),
                    "spread": spread, "label": label(float(m.median()), 0, spread, float(g["pr_index"].iloc[0])),
                    "sharpe_median": float(g["sharpe"].median()), "max_dd_median": float(g["max_dd"].map(dd_float).median()),
                    "empty_signal_days_median": np.nan, "pr_index": float(g["pr_index"].iloc[0])})
    ss = pd.read_csv(config.REPORT_DIR / "seed_sweep.csv"); g = ss[ss.universe == "PIT"]
    m = g["pr_multiple"]; spread = float(m.max() / m.min())
    out.append({"approach": "PIT incumbent 5d+hyst", "runs": "6 seeds x 5 phases", "n_runs": len(g), "median_multiple": float(m.median()),
                "beat_index": int((m > g["pr_index"].iloc[0]).sum()), "min_multiple": float(m.min()), "max_multiple": float(m.max()),
                "spread": spread, "label": label(float(m.median()), 0, spread, float(g["pr_index"].iloc[0])),
                "sharpe_median": np.nan, "max_dd_median": np.nan, "empty_signal_days_median": np.nan, "pr_index": float(g["pr_index"].iloc[0])})
    return pd.DataFrame(out)


def figure(curves: dict, pr_start, pr_index: float) -> None:
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    order = sorted(curves, key=lambda k: (curves[k].iloc[-1], str(k)))
    med = order[(len(order) - 1) // 2]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, w in curves.items():
        ax.plot(w.index, w.to_numpy(), lw=0.6, alpha=0.35, color="tab:blue")
    ax.plot(curves[med].index, curves[med].to_numpy(), lw=2, color="tab:blue", label=f"CNN rank, median run (seed {med[0]}, phase {med[1]}): {curves[med].iloc[-1]:.2f}x")
    k = data_loader.load_index("KSE100PR").set_index("date")["close"]
    k = k.reindex(curves[med].index).ffill(); k = k / k.iloc[0]
    ax.plot(k.index, k.to_numpy(), lw=1.5, color="black", label=f"KSE100PR: {pr_index:.2f}x")
    ax.set_yscale("log"); ax.set_ylabel("equity multiple (log)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("E4: 25 CNN rank-signal runs (seeds 0-4 x phases 0-4), point-in-time universe", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG_OUT, dpi=160); plt.close(fig)


def write_holdings(logs: dict) -> tuple:
    order = sorted(logs, key=lambda k: (logs[k][0], str(k)))
    key = order[(len(order) - 1) // 2]
    pr, log = logs[key]
    h = pd.DataFrame(log, columns=["date", "symbol", "weight"])
    h.insert(0, "form", "rank"); h.insert(1, "seed", key[0]); h.insert(2, "offset", key[1]); h["pr_multiple"] = pr
    tmp = str(HOLDINGS_OUT) + ".tmp"; h.to_csv(tmp, index=False)
    import os  # noqa: PLC0415
    os.replace(tmp, HOLDINGS_OUT)
    return key, pr, len(h)


def main(argv=None) -> int:
    T = Timer()
    check_records()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"E4: record CNN ({WEIGHTS_TAG} weights) in the point-in-time backtest; device {device}", flush=True)

    panel, feat, raw_close, elig = pit_inputs(); T.mark("panel+features")
    rows, dropped = renderable_rows(panel, feat)
    print(f"rows to render: {len(rows):,} ({dropped} refused for fewer than {2 * R.WINDOW - 1} prior sessions)")
    pit_imgs, img_hash = render(panel, rows); T.mark("render")
    n_img = check_images(pit_imgs, rows); T.mark("image check")
    scored = score(pit_imgs, rows, device, img_hash); T.mark("scoring")
    n_prob = check_probs(scored); T.mark("probability check")
    del pit_imgs

    pr_start = data_loader.load_index("KSE100PR")["date"].min()
    ph, curves, logs, pr_index, tr_index = run_all(panel, raw_close, elig, scored, pr_start); T.mark("60 simulations")
    ph.to_csv(PHASES_OUT, index=False)
    summ = summarise(ph, pr_index); summ.to_csv(SUMMARY_OUT, index=False)
    figure(curves, pr_start, pr_index)
    key, pr, n_h = write_holdings(logs); T.mark("tables+figure")

    print(f"\nKSE100PR over {ph['window_start'].iloc[0]}..{ph['window_end'].iloc[0]}: {pr_index:.2f}x (KSE100 TR {tr_index:.2f}x)")
    pd.set_option("display.width", 200)
    print(summ[["approach", "runs", "n_runs", "median_multiple", "beat_index", "min_multiple", "max_multiple", "spread", "label",
                "sharpe_median", "max_dd_median", "empty_signal_days_median"]].round(3).to_string(index=False))
    print(f"\nprimary median run: rank, seed {key[0]}, phase {key[1]}, {pr:.2f}x; {n_h:,} position-sessions -> {HOLDINGS_OUT.name}")
    print(f"consistency: {n_img:,} images identical, {n_prob:,} probabilities within 1e-6; images sha256 {img_hash}")
    print("timings: " + ", ".join(f"{l} {t:.0f}s" for l, t in T.marks) + f"; total {sum(t for _, t in T.marks):.0f}s")
    print(f"written: {PHASES_OUT.name}, {SUMMARY_OUT.name}, {HOLDINGS_OUT.name}, {PROBS_OUT.name}, {FIG_OUT.relative_to(config.PROJECT_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
