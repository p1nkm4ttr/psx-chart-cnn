"""backtest.py circuit-band fixes (review 2026-10-12, finding 3), on synthetic panels plus
read-only looks at the real clean parquet: the band estimate is causal (truncating the price
history never changes an earlier threshold), CIRCUIT_RULES dates return the verified rule,
a cash-dividend ex-date lowers the limit reference (and the simulator then sells into an
ex-date open that only LOOKS limit-down), and no_chase_caps reproduces the notebook's POL
case (Friday close 764.29, Rs 72.50 ex next session -> 691.79, 10% -> 760.96 / 622.62) -- first
with a mocked cash_on, then (section 4b, second pass 2026-10-12) against the REAL dividends
module with the book closure past the cached calendar, which is the live T+1 case the bare
helper used to get wrong (840.71).

Third pass (2026-10-12): section 6 proves simulate(holdings_log=...) is pure observation (curve
and stats bit-identical, one log row per held position per session, frozen names included);
section 7 the verifier's limit_reference finding (without a raw panel the dividend is scaled by
clean/raw from the archive, a cell with no archive row is left unadjusted and counted, and
simulate() passes None through rather than calling the clean panel "raw"); section 8 the
band_regime_series finding (a panel whose first months have nothing above Rs 50 no longer
KeyErrors or picks a later regime, and later days are unchanged).

Run:
    python test_backtest_bands.py

Pattern as test_straggler.py: throwaway tempdir, monkeypatched dividends lookups in sections
3-4 and the real payouts file read-only in 4b (no network, nothing written under the project),
PASS/FAIL lines, exit code 0/1."""
import os, shutil, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = str(Path(__file__).resolve().parent); sys.path.insert(0, ROOT); os.chdir(ROOT)
import backtest as B
import dividends as DV

results = []
def check(ok, name, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  [{detail}]"))

tmp = Path(tempfile.mkdtemp(prefix="psx_bands_"))
orig_cash_on, orig_ex_dates = DV.cash_on, DV.ex_dates
try:
    # ------------------------------------------------------------------ synthetic panel
    # Three names priced well above Rs 50 (the estimator ignores cheaper ones), 2019-2021,
    # with a monthly "largest move" that steps 5% -> 7.5% -> 10% so the regime estimate has
    # something to detect. Seeded, so the test is reproducible.
    rng = np.random.default_rng(7)
    cal = pd.bdate_range("2019-01-01", "2021-12-31")
    rows = []
    for sym in ["AAA", "BBB", "CCC"]:
        px = 200.0
        for d in cal:
            r = rng.normal(0, 0.01)
            if d.day == 15:                        # one near-band move a month
                r = (0.049 if d < pd.Timestamp("2020-01-01") else 0.074 if d < pd.Timestamp("2021-01-01") else 0.099) * rng.choice([-1, 1])
            px *= 1 + r
            rows.append({"date": d, "symbol": sym, "open": px * (1 + rng.normal(0, 0.002)),
                         "high": px * 1.01, "low": px * 0.99, "close": px, "volume": 50_000})
    panel = pd.DataFrame(rows)

    # ---- 1. causality: truncating the panel never changes an earlier threshold
    full = B.limit_gap_series(panel)
    ok_all, worst = True, ""
    for cut in ["2019-09-10", "2020-02-14", "2020-07-01", "2021-03-22", "2021-11-30"]:
        tr = B.limit_gap_series(panel[panel["date"] < cut])
        if not full.reindex(tr.index).equals(tr):
            ok_all = False
            moved = (full.reindex(tr.index) != tr)
            worst = f"cut {cut}: {int(moved.sum())} earlier dates moved, first {tr.index[moved][0].date()}"
            break
    check(ok_all, "truncating the synthetic panel leaves every earlier threshold unchanged", worst)
    regs = (full + B.LOCK_MARGIN).round(3)
    changes = regs[regs.ne(regs.shift())]
    check(list(changes.round(3)) == [0.05, 0.075, 0.10],
          f"estimate detects the 5% -> 7.5% -> 10% steps, in order ({list(changes.round(3))})")
    check(changes.index[1] > pd.Timestamp("2020-01-31") and changes.index[2] > pd.Timestamp("2021-01-31"),
          f"each step is detected AFTER it happened, never before ({[d.date() for d in changes.index]})")
    check(set(np.round(regs.unique(), 3)) <= {0.05, 0.075, 0.10}, "regimes snap to {5%, 7.5%, 10%} only")

    # the review's two dates, on the real clean parquet (read-only): the old centred median
    # moved Feb-2020 7.4% -> 4.9% and Jul-2024 9.9% -> 7.4% when the history was truncated
    from clean import load_all_clean
    real = load_all_clean()
    full_real = B.limit_gap_series(real)
    ok_real, det = True, ""
    for cut, probe in [("2020-03-01", "2020-02-14"), ("2024-08-01", "2024-07-15")]:
        tr = B.limit_gap_series(real[real["date"] < cut])
        if not full_real.reindex(tr.index).equals(tr):
            ok_real, det = False, f"cut {cut} moved earlier thresholds"
            break
        if abs(tr.asof(pd.Timestamp(probe)) - full_real.asof(pd.Timestamp(probe))) > 1e-12:
            ok_real, det = False, f"{probe}: {tr.asof(pd.Timestamp(probe))} vs {full_real.asof(pd.Timestamp(probe))}"
            break
    check(ok_real, "real panel: Feb-2020 and Jul-2024 thresholds identical with and without later history", det)
    check(B.band_regimes is B.limit_gap_series, "band_regimes alias still points at the (now causal) estimator")

    # ---- 2. verified rules
    check(B.band_pct("2026-10-12", panel) == (0.10, "verified"), "2026-10-12 -> (0.10, verified)")
    check(B.band_pct("2026-09-28", panel) == (0.10, "verified"), "rule applies from its own date (2026-09-28)")
    check(B.band_pct("2026-09-01", panel) == (0.095, "verified"), "between the two rules the 9.5% rule is carried (2026-09-01)")
    check(B.band_pct("2026-08-13", panel) == (0.095, "verified"), "first rule applies from its own date (2026-08-13)")
    pre = B.band_pct("2026-08-12", panel)
    check(pre[1] == "estimated" and pre[0] in (0.05, 0.075, 0.10), f"the day before the first rule is estimated ({pre})")
    mid = B.band_pct("2020-06-15", panel)
    check(mid == (0.05, "estimated"), f"synthetic 2020-06-15 is the 5% estimate, lagging the Jan-2020 step ({mid})")
    lim, src = B.limit_gap_by_day(real)
    check((src[src.index >= "2026-09-28"] == "verified").all() and np.allclose(lim[lim.index >= "2026-09-28"], 0.10 - B.LOCK_MARGIN),
          "simulator series: every session from 2026-09-28 is verified 10% - margin")
    check((src[src.index < "2026-08-13"] == "estimated").all(), "simulator series: every session before 2026-08-13 is estimated")
    check(B.CIRCUIT_MIN_RS is None, "CIRCUIT_MIN_RS is None (rupee floor unverified, not implemented)")
    check(len(B.CIRCUIT_RULES) == 2, "CIRCUIT_RULES holds only the two verified entries")

    # ---- 3. a synthetic dividend ex-date lowers the reference
    ex = pd.Timestamp("2020-03-10")
    table = pd.DataFrame([{"symbol": "AAA", "ex_date": ex, "cash": 10.0, "pct": 100.0,
                           "book_closure": ex + pd.Timedelta(days=2), "announced": pd.NaT, "status": "resolved"},
                          {"symbol": "BBB", "ex_date": pd.NaT, "cash": 5.0, "pct": 50.0,
                           "book_closure": pd.Timestamp("2030-01-01"), "announced": pd.NaT, "status": "unresolved"}])
    DV.cash_on = lambda s, d: 10.0 if (s == "AAA" and pd.Timestamp(d) == ex) else 0.0
    DV.ex_dates = lambda calendar=None, payouts=None: table
    close_px = panel.pivot(index="date", columns="symbol", values="close")
    prev = close_px.ffill().shift(1)
    # raw == clean (factor 1) for a synthetic panel with no corporate action; the no-raw-panel
    # path reads the archive and is tested in section 7
    ref = B.limit_reference(close_px.ffill(), close_px, table)
    check(abs(ref.at[ex, "AAA"] - (prev.at[ex, "AAA"] - 10.0)) < 1e-9,
          f"AAA reference on the ex-date = previous close - Rs 10 ({prev.at[ex, 'AAA']:.2f} -> {ref.at[ex, 'AAA']:.2f})")
    others = (ref - prev).abs().drop(index=ex)
    check(float(others.fillna(0).max().max()) < 1e-9 and abs(ref.at[ex, "BBB"] - prev.at[ex, "BBB"]) < 1e-9,
          "no other cell moves; the unresolved row is never applied")
    # back-adjusted panel: clean = raw / 2 before a later 1:1 bonus, so the Rs 10 raw dividend
    # is Rs 5 per adjusted share (same basis as tr_window.dividends_panel)
    raw_px = close_px * 2.0
    ref2 = B.limit_reference(close_px.ffill(), raw_px, table)
    check(abs(ref2.at[ex, "AAA"] - (prev.at[ex, "AAA"] - 5.0)) < 1e-9,
          f"with clean = raw/2 the reference drops by Rs 5 per adjusted share ({ref2.at[ex, 'AAA']:.2f})")

    # the simulator: hold AAA, then on the ex-date it opens 9.6% below the previous close but
    # only 0.6% below the adjusted reference -- the old code refused the sell as limit-down
    sim = panel.copy()
    sim["open"] = sim["close"]
    sim.loc[(sim["symbol"] == "AAA") & (sim["date"] > "2020-02-01") & (sim["date"] < ex), "close"] = 100.0
    sim.loc[(sim["symbol"] == "AAA") & (sim["date"] > "2020-02-01") & (sim["date"] < ex), "open"] = 100.0
    sim.loc[(sim["symbol"] == "AAA") & (sim["date"] == ex), ["open", "close"]] = 90.4   # -9.6% vs 100, -0.44% vs 90.4 reference
    sim["volume"] = 10_000_000
    DV.cash_on = lambda s, d: 9.6 if (s == "AAA" and pd.Timestamp(d) == ex) else 0.0
    days = pd.DatetimeIndex(sorted(sim["date"].unique()))
    sig_days = days[(days >= "2020-02-03") & (days <= "2020-03-20")]
    probs = pd.DataFrame([{"date": d, "symbol": s, "prob_up": (0.9 if d < ex - pd.Timedelta(days=1) else 0.1) if s == "AAA" else 0.2}
                          for d in sig_days for s in ["AAA", "BBB", "CCC"]])
    sim_raw = sim.pivot(index="date", columns="symbol", values="close")   # raw == clean here
    curve, _ = B.simulate(sim, probs, top_n=1, keep_rank=1, raw_close=sim_raw)
    held_after = curve.loc[ex, "n_held"]
    check(held_after == 0, f"simulate() sells AAA into the ex-date open once the reference is dividend-adjusted (n_held {held_after})")
    DV.cash_on = lambda s, d: 0.0   # same open against the UNADJUSTED reference reads as limit-down
    curve0, _ = B.simulate(sim, probs, top_n=1, keep_rank=1, raw_close=sim_raw)
    check(curve0.loc[ex, "n_held"] == 1, f"without the dividend the same open is refused as limit-down (n_held {curve0.loc[ex, 'n_held']})")

    # ---- 4. no_chase_caps: the notebook's POL case
    DV.cash_on = lambda s, d: 72.5 if (s == "POL" and pd.Timestamp(d) == pd.Timestamp("2026-10-12")) else 0.0
    caps = B.no_chase_caps("POL", 764.29, "2026-10-09", next_date="2026-10-12")
    check(caps == (760.96, 622.62), f"POL: 764.29 close, Rs 72.50 ex Monday, 10% -> (760.96, 622.62) got {caps}")
    caps_default = B.no_chase_caps("POL", 764.29, "2026-10-09")
    check(caps_default == caps, f"next session resolved from the holiday file = Monday 2026-10-12 ({caps_default})")
    DV.cash_on = lambda s, d: 0.0
    plain = B.no_chase_caps("POL", 764.29, "2026-10-09", next_date="2026-10-12")
    check(plain == (840.71, 687.87), f"no dividend: floor/ceil 2dp of +/-10% on 764.29 -> (840.71, 687.87) got {plain}")
    import math
    pct = 0.095  # the 9.5% rule, predict_daily's convention since 2026-08-13: floor upper, ceil lower
    exp = (math.floor(587.90 * (1 + pct) * 100) / 100, math.ceil(587.90 * (1 - pct) * 100) / 100)
    check(B.no_chase_caps("MEBL", 587.90, "2026-08-13", next_date="2026-08-14") == exp,
          f"a 9.5%-rule date reproduces predict_daily's floor/ceil rounding ({exp})")

    # ---- 4b. the LIVE case against the REAL dividends module (second pass, 2026-10-12): the
    # closure lies past the cached calendar, so DV.ex_dates() leaves the row 'unresolved' and
    # DV.cash_on() is 0 -- the bare helper used to return 840.71 here and only predict_daily's
    # pre-subtraction rescued the sheet. Real payouts file, real ex_dates(), real calendar cut
    # at Friday 2026-10-09 so the test does not change once 10-12/10-13 are cached.
    DV.cash_on, DV.ex_dates = orig_cash_on, orig_ex_dates
    real_cal = pd.DatetimeIndex(sorted(real["date"].unique()))
    cut_cal = real_cal[real_cal <= "2026-10-09"]
    DV.ex_dates = lambda calendar=None, payouts=None: orig_ex_dates(calendar=cut_cal, payouts=payouts)
    saved_cache = dict(DV._CACHE); DV._CACHE.clear(); B._FWD_XD_CACHE.clear()
    try:
        t = DV.ex_dates()
        pol = t[(t["symbol"] == "POL") & (t["book_closure"] == pd.Timestamp("2026-10-13"))]
        check(len(pol) == 1 and pol["status"].iloc[0] == "unresolved" and DV.cash_on("POL", "2026-10-12") == 0.0,
              "setup: POL Rs 72.50 (closure 2026-10-13) is unresolved on the cut calendar, cash_on = 0",
              (pol.to_dict("records"), DV.cash_on("POL", "2026-10-12")))
        fwd = B.forward_xd_cash("2026-10-12")
        check(fwd == {"ATRL": 15.0, "HUBC": 5.0, "POL": 72.5},
              f"forward_xd_cash(2026-10-12) projects the three 10-13 closures one session back (T+1) ({fwd})")
        check(B.forward_xd_cash("2026-10-13") == {} and B.forward_xd_cash("2026-10-14") == {},
              "nothing projected onto 10-13 or 10-14 (the closures' own day and after)")
        check(B.forward_xd_cash("2026-10-16") == {} and B.forward_xd_cash("2026-10-19") == {"DGKC": 1.0, "MTL": 11.0},
              f"closures on Tue 2026-10-20 land on Mon 10-19, not Fri 10-16 ({B.forward_xd_cash('2026-10-19')})")
        typo = t[(t["status"] == "unresolved") & (t["book_closure"] < t["announced"].dt.normalize())]
        check(len(typo) >= 1 and not any(s in B.forward_xd_cash(d) for s, d in zip(typo["symbol"], typo["book_closure"])),
              f"typo rows (closure before its own announcement, {len(typo)} in the file) are never projected")
        live = B.no_chase_caps("POL", 764.29, "2026-10-09", next_date="2026-10-12")
        check(live == (760.96, 622.62), f"REAL module, closure past the calendar: bare no_chase_caps -> (760.96, 622.62) got {live}")
        live_d = B.no_chase_caps("POL", 764.29, "2026-10-09")
        check(live_d == live, f"same with next_date resolved from the holiday file ({live_d})")
        check(B.xd_cash_on("POL", "2026-10-12") == 72.5 and B.xd_cash_on("UBL", "2026-10-12") == 0.0,
              "xd_cash_on: forward amount for POL, 0 for a name with nothing going ex")
        # the resolved path (closure inside the calendar) still goes through DV.cash_on, never twice
        res = B.no_chase_caps("POL", 650.0, "2025-10-16", next_date="2025-10-17")
        check(DV.cash_on("POL", "2025-10-17") == 50.0 and B.xd_cash_on("POL", "2025-10-17") == 50.0 and res == (660.0, 540.0),
              f"resolved POL Rs 50 ex 2025-10-17: reference 600, 10% -> (660.00, 540.00) got {res}")
        # explicit cash: a caller that already took the dividend off the close passes 0.0
        check(B.no_chase_caps("POL", 764.29, "2026-10-09", next_date="2026-10-12", cash=0.0) == (840.71, 687.87),
              "cash=0.0 overrides the lookup (no subtraction)")
        check(B.no_chase_caps("POL", 764.29 - 72.5, "2026-10-09", next_date="2026-10-12", cash=0.0) == (760.96, 622.62),
              "pre-subtracted close + cash=0.0 reproduces the live caps once, not twice")
        check(B.no_chase_caps("UBL", 416.91, "2026-10-09", next_date="2026-10-12", cash=11.0) == (446.5, 365.32),
              "cash=11.0 on a name with nothing going ex is honoured as given (405.91 -> 446.50 / 365.32)")
    finally:
        DV.cash_on, DV.ex_dates = orig_cash_on, orig_ex_dates
        DV._CACHE.clear(); DV._CACHE.update(saved_cache); B._FWD_XD_CACHE.clear()

    # ---- 6. holdings_log (review 2026-10-12, finding 5): pure observation -- one row per held
    # position per session, frozen names included. Liquid synthetic panel (Rs ~200 x 1m shares
    # clears the Rs 25m gate), seeded random probabilities, three configurations covering the
    # non-trade-day branch, the explicit-target rebalance branch and a name whose data ends.
    import contextlib, io
    DV.cash_on = lambda s, d: 0.0
    DV.ex_dates = lambda calendar=None, payouts=None: table.iloc[0:0]
    liq_panel = panel.copy(); liq_panel["volume"] = 1_000_000
    lrng = np.random.default_rng(11)
    pdays = pd.DatetimeIndex(sorted(liq_panel["date"].unique()))
    pdays = pdays[pdays >= "2019-02-01"]
    rprobs = pd.DataFrame([{"date": d, "symbol": s, "prob_up": lrng.uniform(0.3, 0.9)}
                           for d in pdays for s in ["AAA", "BBB", "CCC"]])
    frozen = liq_panel[~((liq_panel["symbol"] == "CCC") & (liq_panel["date"] > "2021-06-30"))]
    fprobs = rprobs[~((rprobs["symbol"] == "CCC") & (rprobs["date"] > "2021-06-30"))].copy()
    fprobs.loc[(fprobs["symbol"] == "CCC") & (fprobs["date"] >= "2021-05-01"), "prob_up"] = 0.99   # held into the data gap
    configs = [("drift 5d offset 2", liq_panel, rprobs, dict(top_n=2, keep_rank=2, rebalance_every=5, rebalance_offset=2)),
               ("equal-weight rebalance", liq_panel, rprobs, dict(top_n=2, weight_mode="equal")),
               ("frozen name", frozen, fprobs, dict(top_n=2, keep_rank=2))]
    for label, pnl, pr, kw in configs:
        raw_pnl = pnl.pivot(index="date", columns="symbol", values="close")
        c1, s1 = B.simulate(pnl, pr, raw_close=raw_pnl, **kw)
        log = []
        c2, s2 = B.simulate(pnl, pr, raw_close=raw_pnl, holdings_log=log, **kw)
        c3, s3 = B.simulate(pnl, pr, raw_close=raw_pnl, holdings_log=None, **kw)
        check(c1.equals(c2) and s1 == s2 and c1.equals(c3) and s1 == s3,
              f"{label}: curve and stats identical with and without holdings_log")
        check(s1["total_traded"] > 0 and (c1["n_held"].diff().fillna(0) < 0).any(),
              f"{label}: the run actually buys and sells (traded {s1['total_traded']:,.0f})")
        check(len(log) > 0 and all(set(r) == {"date", "symbol", "weight"} for r in log),
              f"{label}: every log row is date/symbol/weight ({len(log)} rows)")
        ldf = pd.DataFrame(log)
        per_day = ldf.groupby("date").size().reindex(c2.index, fill_value=0)
        check((per_day.to_numpy() == c2["n_held"].to_numpy()).all() and c2.index[0] not in set(ldf["date"]),
              f"{label}: one row per held position per session (log counts == n_held on every curve date; none on the first)")
        wsum = ldf.groupby("date")["weight"].sum()
        exp_w = (1 - c2["cash"] / c2["equity"]).reindex(wsum.index)
        check(float((wsum - exp_w).abs().max()) < 1e-9 and bool((ldf["weight"] > 0).all()) and bool((ldf["weight"] <= 1 + 1e-12).all()),
              f"{label}: weights sum to 1 - cash/equity each session, all in (0, 1]")
        if label == "frozen name":
            last = ldf[ldf["date"] == c2.index[-1]]
            check("CCC" in set(last["symbol"]) and int(c2["n_held"].iloc[-1]) == len(last)
                  and ldf.loc[ldf["symbol"] == "CCC", "date"].max() == c2.index[-1]
                  and raw_pnl["CCC"].last_valid_index() < c2.index[-1],
                  f"frozen CCC (data ends 2021-06-30) stays in the log at its last close through {c2.index[-1].date()}")

    # ---- 7. limit_reference WITHOUT a raw panel (verifier 2026-10-12): the raw dividend is
    # scaled by clean/raw read from the archive; a cell with no archive row is left unadjusted
    # and counted; simulate() passes None through instead of calling the clean panel "raw".
    import config, data_loader
    saved_raw_dir = config.RAW_DIR
    config.RAW_DIR = tmp / "raw"; config.RAW_DIR.mkdir()
    try:
        arch = panel[panel["symbol"] == "AAA"].drop(columns="symbol").copy()
        for col in ["open", "high", "low", "close"]:
            arch[col] = arch[col] * 2.0          # raw = 2 x clean, as before a later 1:1 bonus
        arch.to_parquet(config.RAW_DIR / "AAA.parquet", index=False)
        check(data_loader.load_cached("AAA") is not None and data_loader.load_cached("CCC") is None,
              "throwaway archive under a redirected RAW_DIR: AAA cached, CCC not")
        table7 = pd.concat([table, pd.DataFrame([{"symbol": "CCC", "ex_date": ex, "cash": 3.0, "pct": 30.0,
                                                  "book_closure": ex + pd.Timedelta(days=2), "announced": pd.NaT,
                                                  "status": "resolved"}])], ignore_index=True)
        DV.cash_on = lambda s, d: (10.0 if s == "AAA" else 3.0 if s == "CCC" else 0.0) if pd.Timestamp(d) == ex else 0.0
        DV.ex_dates = lambda calendar=None, payouts=None: table7
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ref7 = B.limit_reference(close_px.ffill(), None, table7)
        check(abs(ref7.at[ex, "AAA"] - (prev.at[ex, "AAA"] - 5.0)) < 1e-9,
              f"no raw panel: AAA's Rs 10 is scaled by clean/raw = 0.5 from the archive ({prev.at[ex, 'AAA']:.2f} -> {ref7.at[ex, 'AAA']:.2f})")
        check(abs(ref7.at[ex, "CCC"] - prev.at[ex, "CCC"]) < 1e-9 and "1 cash-dividend cell(s) left unadjusted" in buf.getvalue(),
              f"no archive for CCC: cell left unadjusted (never raw rupees off an adjusted price) and counted in the note ({buf.getvalue().strip()!r})")
        others7 = (ref7 - prev).abs().drop(index=ex)
        check(float(others7.fillna(0).max().max()) < 1e-9, "no other cell moves on the no-raw-panel path")
        # simulate() without raw_close: with an archive equal to the sim panel (raw == clean) the
        # ex-date sell goes through; with the archive removed the cell is skipped and the open is
        # refused as limit-down -- the old code substituted the clean panel and would have sold.
        sim[sim["symbol"] == "AAA"].drop(columns="symbol").to_parquet(config.RAW_DIR / "AAA.parquet", index=False)
        DV.cash_on = lambda s, d: 9.6 if (s == "AAA" and pd.Timestamp(d) == ex) else 0.0
        DV.ex_dates = lambda calendar=None, payouts=None: table
        with contextlib.redirect_stdout(io.StringIO()):
            c_arch, _ = B.simulate(sim, probs, top_n=1, keep_rank=1)
        os.remove(config.RAW_DIR / "AAA.parquet")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            c_none, _ = B.simulate(sim, probs, top_n=1, keep_rank=1)
        check(c_arch.loc[ex, "n_held"] == 0 and c_none.loc[ex, "n_held"] == 1 and "left unadjusted" in buf.getvalue(),
              f"simulate() without raw_close: sells with the archive (n_held {c_arch.loc[ex, 'n_held']}), skips the cell and refuses the open without it (n_held {c_none.loc[ex, 'n_held']}), note printed")
        check(c_arch.equals(curve), "with the archive the no-raw_close run equals the explicit raw_close run of section 3")
    finally:
        config.RAW_DIR = saved_raw_dir
        DV.cash_on = lambda s, d: 0.0

    # ---- 8. band_regime_series on a panel whose first months have nothing above Rs 50
    # (verifier 2026-10-12): no KeyError, early days take the first qualifying month's own
    # value, every later day unchanged; a panel with nothing above Rs 50 at all gets the widest
    # regime, still labelled estimated.
    # a fourth, Rs 10 name that trades only in the three months BEFORE the others list, so the
    # panel's first months have no row above Rs 50 and no name has a manufactured jump
    prefix = pd.DataFrame({"date": pd.bdate_range("2018-10-01", "2018-12-31")})
    prefix = prefix.assign(symbol="DDD", open=10.0, high=10.1, low=9.9, close=10.0, volume=50_000)
    cheap = pd.concat([prefix, panel], ignore_index=True)
    try:
        cs = B.band_regime_series(cheap); base = B.band_regime_series(panel)
        check(cs.index[0] == prefix["date"].min() and float(cs.iloc[0]) == float(base.iloc[0]),
              f"cheap first months take the first qualifying month's value ({float(cs.iloc[0])}) instead of a KeyError")
        check(cs.reindex(base.index).equals(base), "every day from the first qualifying month on is unchanged by the cheap prefix")
    except KeyError as e:
        check(False, "cheap-prefix panel: band_regime_series must not KeyError", repr(e))
    allcheap = cheap.copy()
    for col in ["open", "high", "low", "close"]:
        allcheap[col] = 10.0
    ac = B.band_regime_series(allcheap)
    check(set(ac.unique()) == {float(B.BAND_REGIMES.max())} and B.band_pct("2020-06-15", allcheap) == (float(B.BAND_REGIMES.max()), "estimated"),
          "a panel with nothing above Rs 50 gets the widest regime, labelled estimated")

    # ---- 5. downstream scripts still import against the same simulate() signature
    import importlib
    for name in ["robustness", "pit_backtest", "tr_window", "seed_sweep"]:
        try:
            importlib.import_module(name)
            check(True, f"{name}.py imports against the changed backtest.py")
        except Exception as e:  # noqa: BLE001
            check(False, f"{name}.py imports against the changed backtest.py", repr(e))
finally:
    DV.cash_on, DV.ex_dates = orig_cash_on, orig_ex_dates
    shutil.rmtree(tmp, ignore_errors=True)

n_fail = results.count(False)
print(f"\n{results.count(True)} passed, {n_fail} failed")
sys.exit(0 if n_fail == 0 else 1)
