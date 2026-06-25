#!/usr/bin/env python3
"""
Screen candidate onion markets and pick the best 2 to complete a panel
anchored on FIXED markets (default: Lasalgaon + Agra).

For every candidate it builds a per-year dominant-variety daily modal series
(the only variety rule that survives AGMARKNET relabeling) and scores it on
the exact failure modes seen with Bargarh and Hubli:

  ARTIFACT SCREEN (lower = cleaner)
    - stale_frac    : fraction of obs inside a run of >=STALE_RUN identical modals
                      (the Bargarh flat-plateau signature)
    - floor_frac    : fraction of obs at a suspicious low floor (modal<=FLOOR)
    - jump_frac     : fraction of all weekly obs where candidate had a jump
                      > JUMP_THRESH *not* mirrored by the anchor (idiosyncratic)
                      -> local data spikes, the Hubli signature
    - chaos         : std of weekly log-returns AFTER removing shared moves
                      (how noisy the series is beyond common market dynamics)

  INTEGRATION SCREEN (higher = better, this is what earns a slot)
    - corr_anchor   : avg corr of log levels with the fixed anchor markets
    - johansen_ok   : bivariate Johansen (candidate vs Lasalgaon) finds rank>=1
    - n_join        : balanced-panel obs if this candidate is added

Usage:
    python market_candidates.py data/raw \
        --top 12          # screen the 12 cleanest-by-profile candidates

Requires: pandas, numpy, statsmodels
"""

import argparse, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

USECOLS = ["State", "Market", "Commodity", "Variety", "Grade",
           "Arrival_Date", "Min_Price", "Max_Price", "Modal_Price"]

# ---- screening thresholds ----
STALE_RUN   = 5      # >=5 identical consecutive modals = stale plateau
FLOOR       = 100    # modal <= this (with Max_Price well above) = floor artifact
JUMP_THRESH = 0.40   # |log return| above this is a "jump" candidate
RESAMPLE    = "W"    # weekly alignment for shared-shock detection


def load_market_series(files, market, start, end):
    """Stream year files, build a per-year dominant-variety daily modal series."""
    pieces = []
    for f in files:
        try:
            yr = int(Path(f).stem)
        except ValueError:
            yr = None
        if yr is not None and not (start <= yr <= end):
            continue
        if Path(f).suffix.lower() in (".xlsx", ".xls"):
            df = pd.read_excel(f, usecols=lambda c: c in USECOLS)
        elif Path(f).suffix.lower() == ".parquet":
            df = pd.read_parquet(f)
            df = df[[c for c in USECOLS if c in df.columns]]
        else:
            df = pd.read_csv(f, usecols=lambda c: c.strip() in USECOLS,
                             low_memory=False)
        df.columns = df.columns.str.strip()
        df = df[(df["Commodity"].astype(str).str.contains("nion", case=False, na=False)) &
                (df["Market"] == market)]
        if not len(df):
            continue
        df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"], errors="coerce")
        df = df.dropna(subset=["Arrival_Date"])
        df["Modal_Price"] = pd.to_numeric(df["Modal_Price"], errors="coerce")
        df = df[(df["Grade"].astype(str).str.upper() == "FAQ")]
        if start <= end and yr is None:
            df = df[(df["Arrival_Date"].dt.year >= start) &
                    (df["Arrival_Date"].dt.year <= end)]
        pieces.append(df)
    if not pieces:
        return pd.Series(dtype=float, name=market)

    o = pd.concat(pieces, ignore_index=True)
    o["yr"] = o["Arrival_Date"].dt.year

    # per-year dominant variety, then collapse multi-row days by mean of dom variety
    daily = {}
    for yr, sub in o.groupby("yr"):
        vc = sub.groupby("Variety")["Arrival_Date"].nunique().sort_values(ascending=False)
        if not len(vc):
            continue
        dom = vc.index[0]
        s = sub[sub["Variety"] == dom].groupby("Arrival_Date")["Modal_Price"].mean()
        for d, v in s.items():
            daily[d] = v
    ser = pd.Series(daily, name=market).sort_index()
    ser = ser[(ser.index.year >= start) & (ser.index.year <= end)]
    return ser


def stale_fraction(s):
    if len(s) < 2:
        return np.nan
    vals = s.values
    run, runs = 1, []
    for i in range(1, len(vals)):
        if vals[i] == vals[i-1]:
            run += 1
        else:
            runs.append(run); run = 1
    runs.append(run)
    stale = sum(r for r in runs if r >= STALE_RUN)
    return stale / len(vals)


def floor_fraction(s):
    if not len(s):
        return np.nan
    return float((s <= FLOOR).mean())


def chaos_and_jumps(cand_log, anchor_log_df):
    """
    chaos: std of candidate weekly log-returns after regressing out the
           mean anchor weekly return (residual idiosyncratic volatility).
    jump_frac: fraction of ALL weekly obs where candidate had an idiosyncratic
               jump (|Δlog| > JUMP_THRESH, not matched by anchor same sign).
               Denominator is total weeks, not just large-jump weeks.
    """
    cw = cand_log.resample(RESAMPLE).last().dropna()
    aw = anchor_log_df.resample(RESAMPLE).last().mean(axis=1).reindex(cw.index)
    df = pd.concat([cw.rename("c"), aw.rename("a")], axis=1).dropna()
    if len(df) < 20:
        return np.nan, np.nan
    rc = df["c"].diff().dropna()
    ra = df["a"].diff().reindex(rc.index)
    # residual after removing shared (anchor) component via OLS slope
    b = np.cov(rc, ra, ddof=0)[0, 1] / (np.var(ra, ddof=0) + 1e-12)
    resid = rc - b * ra
    chaos = float(resid.std())
    big = rc[rc.abs() > JUMP_THRESH]
    if not len(big):
        return chaos, 0.0
    # idiosyncratic if anchor didn't also move big same-sign that week
    idio = 0
    for d, v in big.items():
        av = ra.get(d, 0.0)
        if not (abs(av) > JUMP_THRESH/2 and np.sign(av) == np.sign(v)):
            idio += 1
    return chaos, idio / len(rc)


def bivariate_johansen_ok(cand_log, anchor_log):
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    df = pd.concat([cand_log, anchor_log], axis=1).dropna()
    if len(df) < 50:
        return False, len(df)
    try:
        r = coint_johansen(df.values, det_order=0, k_ar_diff=1)
        # trace test for rank>=1 at 5%
        rank1 = r.lr1[0] > r.cvt[0, 1]
        return bool(rank1), len(df)
    except Exception:
        return False, len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--profile", default="data/market reports/onion_market_profile.csv")
    ap.add_argument("--pattern", default="*.parquet")
    ap.add_argument("--start", type=int, default=2017)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--fixed", nargs="+", default=["Lasalgaon", "Agra"])
    ap.add_argument("--top", type=int, default=12,
                    help="screen the N cleanest-by-profile candidates")
    ap.add_argument("--out", default="data/market reports/market_screen_results.csv")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    folder = Path(args.folder)
    files = sorted(folder.glob(args.pattern)) + sorted(folder.glob("*.xlsx"))
    if not files:
        print(f"No files in {folder}", file=sys.stderr); sys.exit(1)

    # ---- derive candidate shortlist from the profile (clean + covered) ----
    p = pd.read_csv(args.profile)
    w = p[(p["Year"] >= args.start) & (p["Year"] <= args.end)]
    ny = w["Year"].nunique()
    g = (w.groupby("Market")
           .agg(state=("State", "first"), yrs=("Year", "nunique"),
                min_days=("trading_days", "min"),
                worst_multi=("multi_row_rate", "max"),
                min_faq=("faq_share", "min"),
                bad=("bad_modal", "sum"), floor=("floor_le50", "sum"))
           .reset_index())
    clean = g[(g["yrs"] == ny) & (g["min_days"] >= 200) &
              (g["worst_multi"] <= 0.05) & (g["min_faq"] >= 0.95) &
              (g["bad"] <= 5) & (g["floor"] == 0)]
    clean = clean[~clean["Market"].isin(args.fixed)]
    # diversify: keep top candidates but spread across states
    clean = clean.sort_values(["min_days"], ascending=False)
    # take up to `top`, but no more than 2 per state to force regional spread
    picked, per_state = [], {}
    for _, row in clean.iterrows():
        st = row["state"]
        if per_state.get(st, 0) >= 2:
            continue
        picked.append(row["Market"]); per_state[st] = per_state.get(st, 0) + 1
        if len(picked) >= args.top:
            break
    candidates = picked
    print(f"Anchors (fixed): {args.fixed}")
    print(f"Screening {len(candidates)} candidates: {candidates}\n")

    # ---- build anchor series ----
    print("Building anchor series...")
    anchor_ser = {}
    for m in args.fixed:
        anchor_ser[m] = load_market_series(files, m, args.start, args.end)
        print(f"  {m}: {len(anchor_ser[m])} obs")
    anchor_log = pd.concat({m: np.log(s) for m, s in anchor_ser.items()}, axis=1)
    lasal_log = np.log(anchor_ser.get("Lasalgaon",
                                      list(anchor_ser.values())[0]))

    # ---- screen each candidate ----
    rows = []
    for m in candidates:
        s = load_market_series(files, m, args.start, args.end)
        if len(s) < 100:
            print(f"  {m}: too few obs ({len(s)}), skip"); continue
        clog = np.log(s)
        stale = stale_fraction(s)
        floorf = floor_fraction(s)
        chaos, jump = chaos_and_jumps(clog, anchor_log)
        corr = pd.concat([clog, anchor_log], axis=1).dropna().corr().iloc[0, 1:].mean()
        joh_ok, njoin_pair = bivariate_johansen_ok(clog, lasal_log)
        rows.append({
            "Market": m,
            "state": g.set_index("Market").loc[m, "state"],
            "n_obs": len(s),
            "stale_frac": round(stale, 3),
            "floor_frac": round(floorf, 3),
            "jump_frac": round(jump, 3),
            "chaos": round(chaos, 4),
            "corr_anchor": round(float(corr), 3),
            "johansen_rank1": joh_ok,
            "n_join_pair": njoin_pair,
        })
        print(f"  screened {m}")

    res = pd.DataFrame(rows)
    if not len(res):
        print("No candidates screened."); sys.exit(1)

    # ---- composite score: reward integration, penalize artifacts ----
    # normalize each component 0..1
    def norm(x, invert=False):
        x = res[x].astype(float)
        lo, hi = x.min(), x.max()
        z = (x - lo) / (hi - lo + 1e-12)
        return 1 - z if invert else z
    res["score"] = (
        0.30 * norm("corr_anchor") +
        0.20 * res["johansen_rank1"].astype(float) +
        0.20 * norm("stale_frac", invert=True) +
        0.15 * norm("jump_frac",  invert=True) +
        0.10 * norm("chaos",      invert=True) +
        0.05 * norm("floor_frac", invert=True)
    ).round(3)

    res = res.sort_values("score", ascending=False).reset_index(drop=True)
    res.to_csv(args.out, index=False)

    print("\n" + "=" * 90)
    print("CANDIDATE SCREEN  (sorted by composite score; higher = better)")
    print("=" * 90)
    print("Artifact cols (lower=cleaner): stale_frac, floor_frac, jump_frac, chaos")
    print("Integration cols (higher=better): corr_anchor, johansen_rank1\n")
    print(res.to_string(index=False))

    # recommend best 2 that pass a minimum cleanliness bar
    ok = res[(res["stale_frac"] <= 0.10) & (res["jump_frac"] <= 0.05) &
             (res["johansen_rank1"])]
    best2 = ok.head(2)["Market"].tolist() if len(ok) >= 2 else res.head(2)["Market"].tolist()
    print("\n" + "-" * 90)
    print(f"RECOMMENDED PANEL: {args.fixed + best2}")
    print(f"(fixed anchors {args.fixed} + screened {best2})")
    print("-" * 90)
    print("Verify: plot the two chosen series before finalizing. The screen flags")
    print("artifacts statistically but a 2-minute eyeball is the last gate.")


if __name__ == "__main__":
    main()
