"""dividends.py / tr_window.dividends_panel on a synthetic calendar and payouts file (throwaway copy):
boundary book closures are 'unresolved', never mapped; T+2 before 2026-02-09, T+1 from it; duplicates
collapse; a (D) row without the (F)/(i) qualifier parses and a malformed (D) row is listed 'unparsed' (follow-up
2026-10-12: OGDC 40.50% / NATF 360%i) were silently dropped); dividends are credited on the back-adjusted share basis (the review's Rs 200-for-Rs 100 case);
POL's 2026-10-13 closure on the real clean calendar (read-only) is unresolved today and 2026-10-12 once
the calendar reaches the closure. Review 2026-10-12, finding 1."""
import os, shutil, sys, tempfile
from pathlib import Path
import pandas as pd
ROOT = str(Path(__file__).resolve().parent); sys.path.insert(0, ROOT); os.chdir(ROOT)
import dividends as DV
import tr_window as TW

results = []
def check(ok, name, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  [{detail}]"))

tmp = Path(tempfile.mkdtemp(prefix="psx_div_"))
try:
    # --- synthetic calendar: weekdays 2026-01-05 .. 2026-03-31, Kashmir Day 2026-02-05 removed
    cal = pd.bdate_range("2026-01-05", "2026-03-31")
    cal = cal[cal != pd.Timestamp("2026-02-05")]
    hdr = "Symbol,Company,Sector,Dividend Announcement,Date / Time of Announcement,Book Closure Date,symbol\n"
    def row(sym, ann, bc, when="January 10, 2026 4:00 PM"):
        return f'{sym},{sym} Ltd,SECTOR,{ann},"{when}",{bc},{sym}\n'
    payouts = tmp / "payouts.csv"
    payouts.write_text(hdr
        + row("AAA", "40%(F) (D)", "20/01/2026 - 25/01/2026")   # pre-T1: Tue 01-20 -> 2 sessions before = Fri 01-16
        + row("BBB", "50%(F) (D)", "03/03/2026 - 09/03/2026")   # post-T1: Tue 03-03 -> 1 session before = Mon 03-02
        + row("CCC", "10%(i) (D)", "15/04/2026 - 20/04/2026")   # after the calendar end -> unresolved
        + row("DDD", "10%(i) (D)", "02/01/2026 - 03/01/2026")   # before the calendar start -> unresolved
        + row("EEE", "25%(F) (D)", "10/02/2026 - 12/02/2026")   # duplicated row ...
        + row("EEE", "25%(F) (D)", "10/02/2026 - 12/02/2026")   # ... identical (symbol, book_closure, pct)
        + row("FFF", "20%(F) (B)", "10/02/2026 - 12/02/2026")   # a bonus, not a cash dividend
        + row("GGG", "30%(F) (D)", "07/03/2026 - 09/03/2026")   # Saturday closure, post-T1 -> Fri 03-06
        + row("HHH", "30%(F) (D)", "31/03/2026 - 02/04/2026")   # closure ON the last session -> Mon 03-30
        + row("III", "30%(F) (D)", "01/04/2026 - 02/04/2026")   # one day past the end -> unresolved (old code: second-last)
        + row("KEL", "100%(F) (D)", "16/02/2026 - 18/02/2026")  # face value 3.5
        + row("JJJ", "10%(i) (D)", "09/03/2026 - 11/03/2026", when="March 20, 2026 2:00 PM")  # closure before announcement
        + row("KKK", "40.50% (D)", "11/03/2026 - 13/03/2026")   # no (F)/(i) qualifier (OGDC's real row) -> post-T1: Wed 03-11 -> Tue 03-10
        + row("LLL", "360%i) (D)", "-")                         # malformed amount, no closure (NATF's real row) -> unparsed
        + row("LLL", "360%i) (D)", "-")                         # ... duplicated: one unparsed row, not two
        + row("MMM", "20%(F) (D)", "-")                         # amount parses, closure does not -> unparsed, pct kept
        , encoding="utf-8")
    DV.PAYOUTS = payouts

    t = DV.ex_dates(cal)
    by = {s: t[t.symbol == s] for s in t.symbol.unique()}
    def ex(s): return by[s].iloc[0]["ex_date"]
    def st(s): return by[s].iloc[0]["status"]

    check(DV.settlement_days("2026-02-08") == 2 and DV.settlement_days("2026-02-09") == 1
          and DV.settlement_days("2025-06-01") == 2 and DV.settlement_days("2026-10-13") == 1,
          "settlement_days: T+2 before 2026-02-09, T+1 from it")
    check(st("AAA") == "resolved" and ex("AAA") == pd.Timestamp("2026-01-16"), "T+2 ex-date before the transition",
          f"{st('AAA')} {ex('AAA')}")
    check(st("BBB") == "resolved" and ex("BBB") == pd.Timestamp("2026-03-02"), "T+1 ex-date after the transition",
          f"{st('BBB')} {ex('BBB')}")
    check(st("GGG") == "resolved" and ex("GGG") == pd.Timestamp("2026-03-06"),
          "weekend closure counts sessions before it", f"{st('GGG')} {ex('GGG')}")
    check(st("HHH") == "resolved" and ex("HHH") == pd.Timestamp("2026-03-30"),
          "closure on the last session resolves", f"{st('HHH')} {ex('HHH')}")
    check(st("CCC") == "unresolved" and pd.isna(ex("CCC")), "closure after the calendar end -> unresolved",
          f"{st('CCC')} {ex('CCC')}")
    check(st("III") == "unresolved" and pd.isna(ex("III")),
          "closure one day past the end -> unresolved, not the second-last session", f"{st('III')} {ex('III')}")
    check(st("DDD") == "unresolved" and pd.isna(ex("DDD")), "closure before the calendar start -> unresolved",
          f"{st('DDD')} {ex('DDD')}")
    check(not (t["ex_date"].isin([cal[-1], cal[-2], cal[0]]) & t.symbol.isin(["CCC", "DDD", "III"])).any(),
          "no unresolved row mapped to a boundary session")
    check(len(by["EEE"]) == 1 and len(t[t.symbol == "EEE"]) == 1, "identical duplicate rows collapse to one",
          f"{len(by['EEE'])}")
    check("FFF" not in by, "bonus (B) rows are not dividends")
    check(st("JJJ") == "unresolved" and pd.isna(ex("JJJ")), "closure dated before its announcement -> unresolved",
          f"{st('JJJ')} {ex('JJJ')}")
    check(abs(by["KEL"].iloc[0]["cash"] - 3.5) < 1e-9 and abs(by["AAA"].iloc[0]["cash"] - 4.0) < 1e-9,
          "cash = pct/100 x face value (KEL 3.5, default 10)")
    check(st("KKK") == "resolved" and ex("KKK") == pd.Timestamp("2026-03-10") and abs(by["KKK"].iloc[0]["cash"] - 4.05) < 1e-9,
          "'40.50% (D)' without a qualifier parses: Rs 4.05, ex-date T+1", f"{st('KKK')} {ex('KKK')}")
    check("LLL" in by and len(by["LLL"]) == 1 and st("LLL") == "unparsed" and pd.isna(ex("LLL"))
          and pd.isna(by["LLL"].iloc[0]["cash"]) and pd.isna(by["LLL"].iloc[0]["book_closure"]),
          "malformed '360%i) (D)' with closure '-' -> one 'unparsed' row, NaT/NaN, never dropped silently",
          f"{by.get('LLL')}")
    check(st("MMM") == "unparsed" and abs(by["MMM"].iloc[0]["pct"] - 20.0) < 1e-9 and pd.isna(by["MMM"].iloc[0]["cash"]),
          "parsable amount with unparsable closure -> 'unparsed', pct kept, cash NaN", f"{by.get('MMM')}")
    n_d = sum("(D)" in ln for ln in payouts.read_text(encoding="utf-8").splitlines())
    check(len(t) == n_d - 1 - 1, "every (D) row is accounted for: output = (D) rows less the two duplicates",
          f"{len(t)} vs {n_d}")
    check(set(t.columns) == {"symbol", "ex_date", "cash", "pct", "book_closure", "announced", "status"}
          and t["announced"].notna().all(), "interface columns incl. announced")

    # cash_on / adjusted_reference against the synthetic table
    DV._CACHE["table"] = t[t.status == "resolved"].reset_index(drop=True)
    check(DV.cash_on("AAA", "2026-01-16") == 4.0 and DV.cash_on("AAA", "2026-01-15") == 0.0
          and DV.cash_on("CCC", "2026-03-31") == 0.0, "cash_on: amount on the ex-date, 0 otherwise / unresolved")
    check(DV.adjusted_reference("AAA", 100.0, "2026-01-16") == 96.0
          and DV.adjusted_reference("AAA", 100.0, "2026-01-19") == 100.0, "adjusted_reference = prev_close - cash")

    # --- adjusted basis: Rs 10/raw share going ex 2026-02-02; a 1:1 bonus goes ex 2026-02-16 (after it)
    # raw: 100 before the bonus, 50 after (the bonus halves the price). clean: history before the bonus
    # divided by F=2 -> flat 50. Rs 1,000 buys 10 raw shares (entitled to Rs 100) = 20 adjusted shares.
    payouts2 = tmp / "payouts2.csv"
    payouts2.write_text(hdr + row("XYZ", "100%(F) (D)", "03/02/2026 - 05/02/2026")      # pre-T1 -> 2 before Tue 02-03 = Fri 01-30
                        + row("PRE", "100%(F) (D)", "03/03/2026 - 05/03/2026"), encoding="utf-8")  # ex 03-02, after the bonus
    DV.PAYOUTS = payouts2
    raw = pd.DataFrame({"XYZ": [100.0 if d < pd.Timestamp("2026-02-16") else 50.0 for d in cal],
                        "PRE": [100.0 if d < pd.Timestamp("2026-02-16") else 50.0 for d in cal]}, index=cal)
    clean = pd.DataFrame({"XYZ": 50.0, "PRE": 50.0}, index=cal)
    panel, table, unres = TW.dividends_panel(cal, clean, raw)
    exd = pd.Timestamp("2026-01-30")
    adj_shares = 1000.0 / clean.at[exd, "XYZ"]            # 20 adjusted shares = 10 raw shares
    raw_shares = 1000.0 / raw.at[exd, "XYZ"]              # 10
    paid = adj_shares * panel.at[exd, "XYZ"]
    check(abs(panel.at[exd, "XYZ"] - 5.0) < 1e-9, "1:1 bonus after the ex-date halves the per-adjusted-share cash",
          f"{panel.at[exd, 'XYZ']}")
    check(abs(paid - raw_shares * 10.0) < 1e-9 and abs(paid - 100.0) < 1e-9,
          "adjusted shares x adjusted cash = the raw entitlement once (Rs 100, not Rs 200)", f"{paid}")
    pre = pd.Timestamp("2026-03-02")
    check(abs(panel.at[pre, "PRE"] - 10.0) < 1e-9, "ex-date after the last action: factor 1, raw cash unchanged",
          f"{panel.at[pre, 'PRE']}")
    check(abs(float(panel.sum().sum()) - 15.0) < 1e-9, "panel holds only the two resolved payouts")
    check(len(unres) == 0 and {"adj_factor", "cash_adj", "status"} <= set(table.columns),
          "table carries status, adj_factor, cash_adj")
    panel_na, _, _ = TW.dividends_panel(cal)
    check(abs(panel_na.at[exd, "XYZ"] - 10.0) < 1e-9, "without price panels the factor is 1 (raw cash)")

    # --- the review's case on the REAL clean calendar (read-only) and the real payouts file
    DV.PAYOUTS = Path(ROOT) / "reports" / "payouts_2025on.csv"
    DV._CACHE.clear()
    try:
        real_cal = DV.price_calendar()
        real = DV.ex_dates(real_cal)
        pol = real[(real.symbol == "POL") & (real.book_closure == pd.Timestamp("2026-10-13"))]
        check(len(pol) == 1 and abs(pol.iloc[0]["cash"] - 72.5) < 1e-9, "POL 725% = Rs 72.50 parsed once from the real file",
              f"{len(pol)}")
        if real_cal[-1] < pd.Timestamp("2026-10-13"):
            check(pol.iloc[0]["status"] == "unresolved" and pd.isna(pol.iloc[0]["ex_date"]),
                  f"real calendar ends {real_cal[-1].date()}: POL 2026-10-13 closure is unresolved, not mapped",
                  f"{pol.iloc[0]['status']} {pol.iloc[0]['ex_date']}")
            # extend the calendar with the two sessions it is missing (Mon 10-12, Tue 10-13; neither a listed holiday)
            ext = real_cal.union(pd.DatetimeIndex(["2026-10-12", "2026-10-13"]))
        else:
            ext = real_cal
        real2 = DV.ex_dates(ext)
        pol2 = real2[(real2.symbol == "POL") & (real2.book_closure == pd.Timestamp("2026-10-13"))].iloc[0]
        check(pol2["status"] == "resolved" and pol2["ex_date"] == pd.Timestamp("2026-10-12"),
              "POL closure 2026-10-13 -> ex-date 2026-10-12 (T+1), matches the exchange's XD on Monday",
              f"{pol2['status']} {pol2['ex_date']}")
        chcc = real[(real.symbol == "CHCC") & (real.book_closure == pd.Timestamp("2026-10-06"))]
        check(len(chcc) == 1, "CHCC's duplicated 40% announcement counted once", f"{len(chcc)}")
        n_boundary = int(((real.status == "resolved") & real.ex_date.isin([real_cal[-1], real_cal[-2]])
                          & (real.book_closure > real_cal[-1])).sum())
        typo = real[(real.symbol == "POL") & (real.book_closure == pd.Timestamp("2025-03-09"))]
        check(len(typo) == 1 and typo.iloc[0]["status"] == "unresolved",
              "POL closure typed 2025 on a 2026 announcement -> unresolved, not credited in 2025",
              f"{len(typo)} {typo['status'].tolist()}")
        check(n_boundary == 0, "no future book closure lands on the last two real sessions", f"{n_boundary}")
        ogdc = real[(real.symbol == "OGDC") & (real.book_closure == pd.Timestamp("2025-03-12"))]
        check(len(ogdc) == 1 and ogdc.iloc[0]["status"] == "resolved" and abs(ogdc.iloc[0]["cash"] - 4.05) < 1e-9
              and ogdc.iloc[0]["ex_date"] == pd.Timestamp("2025-03-10"),
              "OGDC '40.50% (D)' (no qualifier) from the real file: Rs 4.05, ex 2025-03-10 (T+2)",
              f"{ogdc.to_dict('records')}")
        natf = real[(real.symbol == "NATF") & (real.status == "unparsed")]
        check(len(natf) == 1 and pd.isna(natf.iloc[0]["cash"]) and pd.isna(natf.iloc[0]["ex_date"]),
              "NATF '360%i) (D)' from the real file is listed as 'unparsed', not dropped", f"{len(natf)}")
        n_d_real = int(pd.read_csv(DV.PAYOUTS)["Dividend Announcement"].astype(str).str.contains(r"\(D\)", regex=True).sum())
        check(len(real) == n_d_real - 1, "real file: every (D) row accounted for (164 rows -> 163 after the CHCC duplicate)",
              f"{len(real)} vs {n_d_real}")
        check(real.loc[real.status == "unparsed", "cash"].isna().all() and DV.cash_on("NATF", "2025-10-20") == 0.0
              and real.loc[real.status == "resolved", "cash"].notna().all(),
              "unparsed row has no cash and is never credited; every resolved row has a cash amount")
        unres_real = real[real.status == "unresolved"]
        print(f"      info: real calendar {real_cal[0].date()} -> {real_cal[-1].date()}, "
              f"{int((real.status == 'resolved').sum())} resolved, {len(unres_real)} unresolved: "
              f"{sorted(unres_real.symbol.unique())}, "
              f"{int((real.status == 'unparsed').sum())} unparsed: {sorted(real[real.status == 'unparsed'].symbol.unique())}")
    except FileNotFoundError as exc:
        print(f"SKIP real-calendar checks (no clean data): {exc}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

n_pass, n_fail = sum(results), len(results) - sum(results)
print(f"\n{n_pass} passed, {n_fail} failed")
sys.exit(0 if n_fail == 0 else 1)
