"""
D1: the one-trading-day rundown (NOTEBOOK.md, 2026-11-30). Offline; under a minute.

    python demo.py                      # the day chosen by the prespecified rule
    python demo.py --date 2024-03-14    # any other test day, on request

For one test day this shows what each of the six approaches looked at, how
it ranked that day's stocks, why, and what the stocks did over the next five
sessions. It is an illustration: one day decides nothing, and no result of
the project depends on it.

The day (no --date): among scorable test days with at least 50 stocks
carrying all six scores, the one on which every model's AUC was closest to
its own average (smallest sum of squared standardised day-AUCs; earliest on
ties). The example stocks: each model's top pick, the stock where the CNN
and LightGBM disagree most, and the day's largest riser and faller.

Two checks stop the script: the CNN probabilities recomputed here from the
_purged weights must equal the record to 1e-6, and the refitted LightGBM
must reproduce its cached probabilities on that fold to 1e-6.

Writes docs/demo/rundown_<date>.html (self-contained) and, for the rule's
day only, reports/demo_day_scores.csv and reports/demo_day_models.csv.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import sys
import time

import numpy as np
import pandas as pd
import torch

import config
import data_loader
import evaluate
import fin_benchmarks as FB
import render_images as R
import run_cnn as RC
from clean import load_all_clean
from cnn import JKXNet
from features import FEATURES
from train import LGBM_PARAMS, day_auc, walk_forward_splits

MIN_NAMES = 50
SEEDS = (0, 1, 2, 3, 4)
WEIGHTS_TAG = "_purged"
OUT_DIR = config.PROJECT_DIR / "docs" / "demo"
SCORES_OUT = config.REPORT_DIR / "demo_day_scores.csv"
MODELS_OUT = config.REPORT_DIR / "demo_day_models.csv"
MODELS = list(FB.SCORES)     # cnn, lgbm, momentum, histmean, ar1, reversal
INFO = {
    "cnn": ("Chart-image CNN", "a 64 x 60 picture of the stock's last 20 trading days"),
    "lgbm": ("LightGBM", "28 numbers: past returns, volatility, volume, 52-week position, comparison with other stocks, calendar"),
    "momentum": ("21-day momentum", "the return over the last 21 days; recent winners ranked first"),
    "reversal": ("Short-term reversal", "the return over the last 5 days; the week's losers ranked first"),
    "histmean": ("Historical mean", "the stock's own average 5-day return over the training years"),
    "ar1": ("AR(1) per stock", "the last 5-day return, through a slope fitted on the stock's own history"),
}
FAMILIES = {"momentum": FEATURES[0:10], "volatility": FEATURES[10:14], "volume": FEATURES[14:16],
            "structure": FEATURES[16:20], "cross-sectional": FEATURES[20:24], "calendar": FEATURES[24:28]}
OCCLUSIONS = {"no volume": (slice(R.VOL_TOP, R.H), slice(0, R.W)),
              "older 10 days blanked": (slice(0, R.H), slice(0, R.W // 2)),
              "recent 10 days blanked": (slice(0, R.H), slice(R.W // 2, R.W))}


# ------------------------------------------------------------------ the day, by rule
def day_table(df: pd.DataFrame, min_names: int = MIN_NAMES) -> pd.DataFrame:
    """Per-day AUC of every model on days with at least min_names stocks and both classes."""
    rows = []
    for d, g in df.groupby("date"):
        if len(g) < min_names or g["y"].nunique() < 2:
            continue
        rows.append({"date": d, **{m: day_auc(g["y"], g[m]) for m in MODELS}})
    return pd.DataFrame(rows).set_index("date").sort_index()


def typical_day(table: pd.DataFrame) -> tuple[pd.Timestamp, pd.Series]:
    """The day whose six AUCs are jointly closest to the models' own averages; earliest on ties."""
    z = (table - table.mean()) / table.std(ddof=1)
    dist = (z ** 2).sum(axis=1)
    return dist.idxmin(), dist


def ranks(day: pd.DataFrame) -> pd.DataFrame:
    """Rank 1 = the model's favourite that day."""
    return day[MODELS].rank(ascending=False, method="min").astype(int)


def example_stocks(day: pd.DataFrame, rk: pd.DataFrame) -> list[tuple[str, str]]:
    """[(symbol, reason)] by the prespecified rule, duplicates merged in order."""
    picks: dict[str, list[str]] = {}
    for m in MODELS:
        picks.setdefault(day.loc[rk[m].idxmin(), "symbol"], []).append(f"{INFO[m][0]}'s top pick")
    gap = (rk["cnn"] - rk["lgbm"]).abs()
    picks.setdefault(day.loc[gap.idxmax(), "symbol"], []).append("where the CNN and LightGBM disagree most")
    picks.setdefault(day.loc[day["y_ret_5d"].idxmax(), "symbol"], []).append("the day's largest riser")
    picks.setdefault(day.loc[day["y_ret_5d"].idxmin(), "symbol"], []).append("the day's largest faller")
    return [(s, "; ".join(r)) for s, r in picks.items()]


# ------------------------------------------------------------------ the CNN, recomputed
@torch.no_grad()
def cnn_day(date: pd.Timestamp, symbols: list[str], device) -> tuple[np.ndarray, pd.DataFrame]:
    """(images n x 64 x 60, frame of mean P(up) on the full image and on each occluded copy)."""
    imgs, idx = R.load_images()
    rows = idx[idx["date"] == date].set_index("symbol").loc[symbols, "row"].to_numpy()
    full = np.array(imgs[np.sort(rows)])[np.argsort(np.argsort(rows))]
    variants = {"full": full}
    for name, (rs, cs) in OCCLUSIONS.items():
        v = full.copy(); v[:, rs, cs] = 0
        variants[name] = v
    x = torch.from_numpy(np.concatenate(list(variants.values()))).to(device)
    acc = np.zeros(len(x))
    for s in SEEDS:
        net = JKXNet().to(device)
        net.load_state_dict(torch.load(config.PROJECT_DIR / "models" / "cnn" / f"y{date.year}_s{s}{WEIGHTS_TAG}.pt", map_location=device))
        acc += RC.predict(net, x, np.arange(len(x)))
    acc /= len(SEEDS)
    n = len(full)
    return full, pd.DataFrame({name: acc[i * n:(i + 1) * n] for i, name in enumerate(variants)}, index=symbols)


# ------------------------------------------------------------------ LightGBM, refitted for its contributions
def lgbm_day(feat: pd.DataFrame, date: pd.Timestamp, symbols: list[str]) -> tuple[pd.Series, pd.DataFrame, float]:
    """(P(up) for the day, per-feature contributions relative to the day's average stock, max |refit - cache| on the fold)."""
    from lightgbm import LGBMClassifier  # noqa: PLC0415
    for year, tr, te in walk_forward_splits(feat["date"], feat["end_5d"]):
        if year == date.year:
            break
    else:
        raise ValueError(f"{date.date()} is not in a test year")
    train = feat.loc[tr].dropna(subset=["y_dir_5d"])
    model = LGBMClassifier(**LGBM_PARAMS).fit(train[FEATURES], train["y_dir_5d"].astype(int))
    test = feat[te]
    p = pd.DataFrame({"date": test["date"].to_numpy(), "symbol": test["symbol"].to_numpy(),
                      "refit": model.predict_proba(test[FEATURES])[:, 1]})
    m = p.merge(evaluate.lgbm_probs(feat), on=["date", "symbol"])
    worst = float((m["refit"] - m["prob_lgbm"]).abs().max()) if len(m) == len(p) else float("inf")
    X = feat[feat["date"] == date].set_index("symbol").loc[symbols, FEATURES]
    contrib = pd.DataFrame(model.predict(X, pred_contrib=True)[:, :-1], index=symbols, columns=FEATURES)
    return pd.Series(model.predict_proba(X)[:, 1], index=symbols), contrib - contrib.mean(), worst


# ------------------------------------------------------------------ pictures
def png_b64(fig=None, arr: np.ndarray | None = None, scale: int = 4) -> str:
    buf = io.BytesIO()
    if arr is not None:
        from PIL import Image  # noqa: PLC0415
        Image.fromarray(arr).resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.NEAREST).save(buf, format="PNG")
    else:
        import matplotlib.pyplot as plt  # noqa: PLC0415
        fig.savefig(buf, format="png", dpi=110); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def price_chart(panel: pd.DataFrame, symbol: str, date: pd.Timestamp) -> str:
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    g = panel[(panel["symbol"] == symbol) & (panel["date"] <= date)].sort_values("date")
    ma = g["close"].rolling(R.WINDOW).mean().iloc[-R.WINDOW:].to_numpy()
    w = g.iloc[-R.WINDOW:]
    x = np.arange(len(w))
    fig, ax = plt.subplots(figsize=(4.2, 2.5))
    ax.vlines(x, w["low"], w["high"], color="black", lw=1)
    ax.hlines(w["open"], x - 0.3, x, color="tab:green", lw=1.4)
    ax.hlines(w["close"], x, x + 0.3, color="tab:red", lw=1.4)
    ax.plot(x, ma, color="tab:blue", lw=1, ls="--")
    ax.set_xticks([0, len(w) - 1]); ax.set_xticklabels([w["date"].iloc[0].strftime("%d %b"), w["date"].iloc[-1].strftime("%d %b %Y")], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"{symbol}: the same 20 days as prices (PKR)", fontsize=8)
    fig.tight_layout()
    return png_b64(fig=fig)


# ------------------------------------------------------------------ the page
CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;line-height:1.5;color:#1f2328;max-width:1000px;margin:0 auto;padding:18px 16px 60px;font-size:15px}
h1{font-size:1.7em;border-bottom:2px solid #d0d7de;padding-bottom:.3em}
h2{font-size:1.3em;border-bottom:1px solid #d0d7de;padding-bottom:.2em;margin-top:1.8em}
h3{font-size:1.08em;margin:0 0 .3em}
table{border-collapse:collapse;font-size:.88em;margin:.6em 0}
th,td{border:1px solid #d0d7de;padding:4px 8px;text-align:left;vertical-align:top}
th{background:#f3f5f7}
td.n{text-align:right;font-variant-numeric:tabular-nums}
.up{color:#116329;font-weight:600}.dn{color:#a40e26;font-weight:600}
.g{background:#e6f4ea}.r{background:#fde7e9}
.note{background:#f3f8ff;border-left:4px solid #0969da;padding:.5em 1em;margin:1em 0}
.card{border:1px solid #d0d7de;border-radius:6px;padding:12px 14px;margin:14px 0;break-inside:avoid}
.pics{display:flex;gap:18px;align-items:flex-start;flex-wrap:nowrap;margin:6px 0}
.pics img{border:1px solid #d0d7de;display:block} .pics .chart{max-width:100%;width:400px;height:auto}
.why td.n{white-space:nowrap}
.why td:first-child{white-space:nowrap;font-weight:600}
.tw{overflow-x:auto}
code{font-family:Consolas,monospace;background:#eff1f3;padding:.1em .3em;border-radius:3px;font-size:.92em}
@media print{.card,tr{break-inside:avoid} h2{break-after:avoid}} @page{margin:12mm}
"""


def pct(v: float, digits: int = 1) -> str:
    return f"{v:+.{digits}%}"


def outcome(v: float) -> str:
    return f'<span class="{"up" if v > 0 else "dn"}">{pct(v)}</span>'


def build_page(date, day, rk, table, dist, cnn_p, lgbm_p, rel, imgs, panel, coefs, feat_day, examples, market, by_rule: bool) -> str:
    n = len(day)
    e = html.escape
    H = [f"<h1>One trading day, six models: {date.date()}</h1>"]
    H.append('<div class="note"><b>This page is an illustration, not a result.</b> A single day\'s score over about 50 stocks swings by '
             'roughly 0.12 from luck alone. Every claim the project makes comes from 1,650 test days, not from this one.</div>')
    how = ("chosen by a rule fixed in advance: the test day on which all six models scored closest to their own averages"
           if by_rule else "chosen by hand with <code>--date</code>, so it is not the project's prespecified demo day")
    H.append(f"<p><b>The day.</b> {date.strftime('%A %d %B %Y')}, {how}. {n} stocks. The models saw data up to that day's close. "
             f"Over the next five trading sessions {market['up']} of the {n} rose and {n - market['up']} did not; the average stock moved "
             f"{pct(market['mean'])}"
             + (f" and the KSE-100 price index moved {pct(market['index'])}" if market.get("index") is not None else "") + ".</p>")

    H.append("<h2>1. The day at a glance</h2><p>AUC is the chance that a stock which rose was ranked above one that did not. 0.5 is a coin flip.</p>")
    H.append('<div class="tw"><table><tr><th>Model</th><th>What it looks at</th><th>AUC this day</th><th>Its average (days with 50+ stocks)</th>'
             "<th>Its three favourites, and what they did</th><th>Its three least liked, and what they did</th></tr>")
    for m in MODELS:
        o = day.assign(r=rk[m]).sort_values("r")
        top = ", ".join(f"{s} {outcome(v)}" for s, v in zip(o["symbol"].head(3), o["y_ret_5d"].head(3)))
        bot = ", ".join(f"{s} {outcome(v)}" for s, v in zip(o["symbol"].tail(3)[::-1], o["y_ret_5d"].tail(3)[::-1]))
        H.append(f"<tr><td><b>{e(INFO[m][0])}</b></td><td>{e(INFO[m][1])}</td><td class='n'>{table.loc[date, m]:.3f}</td>"
                 f"<td class='n'>{table[m].mean():.3f}</td><td>{top}</td><td>{bot}</td></tr>")
    H.append("</table></div>")

    H.append("<h2>2. How alike were the six rankings?</h2><p>Rank correlation between each pair of models on this day. "
             "+1 means the same order, 0 unrelated, -1 the opposite order.</p><div class='tw'><table><tr><th></th>"
             + "".join(f"<th>{e(INFO[m][0])}</th>" for m in MODELS) + "</tr>")
    corr = day[MODELS].rank().corr()
    for a in MODELS:
        H.append(f"<tr><th>{e(INFO[a][0])}</th>" + "".join(
            f"<td class='n {'g' if a != b and corr.loc[a, b] > 0.3 else 'r' if corr.loc[a, b] < -0.3 else ''}'>{corr.loc[a, b]:+.2f}</td>" for b in MODELS) + "</tr>")
    H.append("</table></div>")

    H.append("<h2>3. Stock by stock: what each model saw and why it ranked it there</h2>"
             "<p>The stocks below were picked by rule: every model's top pick, the stock where the CNN and LightGBM disagree most, "
             "and the day's largest riser and faller. LightGBM's \"why\" is measured against the day's average stock, in log-odds: "
             "a positive number pushed this stock's score above the others. The CNN's \"why\" shows how its output moves when parts of "
             "the picture are blanked. The CNN shows no ranking skill overall, so that describes what moves its output, not what predicts returns.</p>")
    sym_ix = {s: i for i, s in enumerate(day["symbol"])}
    for sym, reason in examples:
        i = sym_ix[sym]; row = day.iloc[i]; f = feat_day.loc[sym]; c = coefs.loc[sym]
        H.append(f'<div class="card"><h3>{e(sym)} <span style="font-weight:400">({e(reason)})</span></h3>'
                 f"<p>What happened: {outcome(row['y_ret_5d'])} over the next five sessions.</p><div class='pics'>"
                 f"<div><img src='{png_b64(arr=imgs[i])}' width='210' height='224' alt='chart image'><br><small>what the CNN sees (64 x 60 pixels, enlarged)</small></div>"
                 f"<div><img src='{price_chart(panel, sym, date)}' class='chart' alt='price chart'></div></div>")
        up = rel.loc[sym].sort_values(ascending=False)
        ups = ", ".join(f"<code>{k}</code> = {f[k]:.3g} ({v:+.2f})" for k, v in up.head(3).items())
        dns = ", ".join(f"<code>{k}</code> = {f[k]:.3g} ({v:+.2f})" for k, v in up.tail(3)[::-1].items())
        fam = ", ".join(f"{k} {rel.loc[sym, v].sum():+.2f}" for k, v in FAMILIES.items())
        cp = cnn_p.loc[sym]
        why = {
            "cnn": f"P(up) {cp['full']:.3f} on the full picture. " + "; ".join(
                f"{cp[k]:.3f} with {k} ({cp[k] - cp['full']:+.3f})" for k in OCCLUSIONS) + ".",
            "lgbm": f"P(up) {lgbm_p[sym]:.3f}. Pushed up by {ups}. Pushed down by {dns}. By family: {fam}.",
            "momentum": f"21-day return {pct(f['ret_21d'])}.",
            "reversal": f"5-day return {pct(f['ret_5d'])}; the larger the recent fall, the higher the rank.",
            "histmean": f"average 5-day return over its {int(c['n_train'])} training days: {pct(c['mean'], 2)}"
                        + (" (too little own history: the all-stock average is used)" if c["pooled"] else "") + ".",
            "ar1": f"forecast = {c['a']:+.4f} + ({c['b']:+.3f} x {pct(f['ret_5d'])}) = {pct(row['ar1'], 2)}"
                   + (" (all-stock coefficients)" if c["pooled"] else "") + ".",
        }
        H.append("<table class='why'><tr><th>Model</th><th>Rank</th><th>Why</th></tr>")
        for m in MODELS:
            r = int(rk.loc[day.index[i], m])
            cls = "g" if r <= n / 3 else "r" if r > 2 * n / 3 else ""
            H.append(f"<tr><td>{e(INFO[m][0])}</td><td class='n {cls}'>{r} of {n}</td><td>{why[m]}</td></tr>")
        H.append("</table></div>")

    H.append(f"<h2>4. Every stock that day</h2><p>Ordered by what each did over the next five sessions. The numbers are ranks: 1 is that "
             f"model's favourite, {n} its least liked. Green is a model's top third, red its bottom third. A model with skill would "
             "show green near the top of the table and red near the bottom.</p><div class='tw'><table><tr><th>Stock</th><th>Next 5 days</th>"
             + "".join(f"<th>{e(INFO[m][0])}</th>" for m in MODELS) + "</tr>")
    order = day.assign(**{f"r_{m}": rk[m] for m in MODELS}).sort_values("y_ret_5d", ascending=False)
    for _, r in order.iterrows():
        cells = "".join(f"<td class='n {'g' if r[f'r_{m}'] <= n / 3 else 'r' if r[f'r_{m}'] > 2 * n / 3 else ''}'>{int(r[f'r_{m}'])}</td>" for m in MODELS)
        H.append(f"<tr><td>{e(r['symbol'])}</td><td class='n'>{outcome(r['y_ret_5d'])}</td>{cells}</tr>")
    H.append("</table></div>")
    H.append("<h2>5. How to read this page</h2><ul>"
             "<li>The six models look at different things, so on any one day they mostly pick different stocks. Section 2 shows how different.</li>"
             "<li>Momentum and reversal rank on nearly opposite information, a 21-day and a 5-day return, so their orders tend to oppose each other.</li>"
             "<li>The CNN sees only the shape of 20 days with the price level removed. LightGBM also sees a year of history, the comparison with other stocks and the calendar.</li>"
             "<li>Whether a model was right on this day is mostly luck. Over all 1,650 test days, LightGBM (0.521) and reversal (0.520) rank better than a coin flip; "
             "the CNN (0.503), the historical mean (0.504) and AR(1) (0.502) do not; momentum (0.489) ranks slightly backwards.</li></ul>")
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>One trading day, six models: {date.date()}</title><style>{CSS}</style></head><body>" + "\n".join(H) + "</body></html>")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", default=None, help="a test day, YYYY-MM-DD; default is the day chosen by the prespecified rule")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    feat = evaluate.labelled_features()
    df = FB.joined_scores(feat).merge(feat[["date", "symbol", "y_ret_5d"]], on=["date", "symbol"])
    table = day_table(df)
    rule_day, dist = typical_day(table)
    by_rule = args.date is None
    date = rule_day if by_rule else pd.Timestamp(args.date)
    if date not in table.index:
        print(f"{date.date()} is not a scorable test day with at least {MIN_NAMES} stocks"); return 2
    print(f"rule's day: {rule_day.date()} (distance {dist[rule_day]:.4f}; {len(table):,} candidate days); showing {date.date()}")

    day = df[df["date"] == date].sort_values("symbol").reset_index(drop=True)
    symbols = day["symbol"].tolist()
    rk = ranks(day)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    imgs, cnn_p = cnn_day(date, symbols, device)
    d_cnn = float(np.abs(cnn_p["full"].to_numpy() - day["cnn"].to_numpy()).max())
    if d_cnn > 1e-6:
        raise ValueError(f"CNN check: recomputed probabilities differ from the record by {d_cnn:.2e} (> 1e-6); stopping")
    lgbm_p, rel, d_lgbm = lgbm_day(feat, date, symbols)
    if d_lgbm > 1e-6:
        raise ValueError(f"LightGBM check: the refitted model differs from the cached probabilities by {d_lgbm:.2e} (> 1e-6); stopping")
    print(f"checks: CNN recomputed vs record max |diff| {d_cnn:.1e}; LightGBM refit vs cache max |diff| on the fold {d_lgbm:.1e}")

    coefs = pd.read_csv(FB.COEFS_OUT); coefs = coefs[coefs["year"] == date.year].set_index("symbol")
    feat_day = feat[feat["date"] == date].set_index("symbol")
    market = {"up": int(day["y"].sum()), "mean": float(day["y_ret_5d"].mean()), "index": None}
    try:
        k = data_loader.load_index("KSE100PR").sort_values("date").reset_index(drop=True)
        pos = int(np.flatnonzero(k["date"].to_numpy() == np.datetime64(date))[0])
        market["index"] = float(k["close"].iloc[pos + 5] / k["close"].iloc[pos] - 1)
    except (IndexError, FileNotFoundError):
        pass
    examples = example_stocks(day, rk)
    page = build_page(date, day, rk, table, dist, cnn_p, lgbm_p, rel, imgs, load_all_clean(), coefs, feat_day, examples, market, by_rule)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"rundown_{date.date()}.html"
    out.write_text(page, encoding="utf-8", newline="\n")

    summ = []
    for m in MODELS:
        o = day.assign(r=rk[m]).sort_values("r")
        summ.append({"date": date.date(), "model": m, "day_auc": table.loc[date, m], "mean_auc": table[m].mean(), "sd_auc": table[m].std(ddof=1),
                     "top3": " ".join(o["symbol"].head(3)), "top3_mean_ret": o["y_ret_5d"].head(3).mean(),
                     "bottom3": " ".join(o["symbol"].tail(3)[::-1]), "bottom3_mean_ret": o["y_ret_5d"].tail(3).mean()})
    summ = pd.DataFrame(summ)
    if by_rule:
        sc = day[["date", "symbol", "y_ret_5d", "y", *MODELS]].copy()
        for m in MODELS:
            sc[f"rank_{m}"] = rk[m].to_numpy()
        sc.to_csv(SCORES_OUT, index=False); summ.to_csv(MODELS_OUT, index=False)
    pd.set_option("display.width", 200)
    print(f"\n{date.date()}: {len(day)} stocks, {market['up']} rose over the next five sessions, average move {market['mean']:+.2%}")
    print(summ[["model", "day_auc", "mean_auc", "top3", "top3_mean_ret", "bottom3", "bottom3_mean_ret"]].round(3).to_string(index=False))
    print("\nexample stocks: " + "; ".join(f"{s} ({r})" for s, r in examples))
    print(f"\nwritten: {out.relative_to(config.PROJECT_DIR)}" + (f", {SCORES_OUT.name}, {MODELS_OUT.name}" if by_rule else "")
          + f"; {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
