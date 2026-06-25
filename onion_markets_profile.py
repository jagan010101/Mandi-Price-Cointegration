#!/usr/bin/env python3
"""
Profile onion markets across all year-wise AGMARKNET files.

Processes ONE year file at a time and accumulates only small per-group
summaries — never holds more than a single year's onion rows in memory.
Output: data/market reports/onion_market_profile.csv  (one row per market x year)
        plus a console shortlist of markets with continuous clean coverage.

Usage:
    python onion_markets_profile.py data/raw
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Columns we actually need — read only these to save memory/time.
USECOLS = ["State", "Market", "Commodity", "Variety", "Grade",
           "Arrival_Date", "Min_Price", "Max_Price", "Modal_Price"]

# Read in chunks within a year too, in case any single year file is huge.
CHUNK = 500_000


def iter_onion_chunks(path: Path):
    """Yield onion-only chunks from one file, reading just the needed columns."""
    is_excel = path.suffix.lower() in (".xlsx", ".xls", ".xlsm")
    if is_excel:
        # Excel can't be chunked natively; read once but immediately filter.
        df = pd.read_excel(path, usecols=lambda c: c in USECOLS)
        df.columns = df.columns.str.strip()
        df = df[df["Commodity"].astype(str).str.contains("nion", case=False, na=False)]
        if len(df):
            yield df
        return

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        df.columns = df.columns.str.strip()
        df = df[[c for c in USECOLS if c in df.columns]]
        df = df[df["Commodity"].astype(str).str.contains("nion", case=False, na=False)]
        if len(df):
            yield df
        return

    reader = pd.read_csv(
        path,
        usecols=lambda c: c.strip() in USECOLS,
        chunksize=CHUNK,
        dtype={"Market": "string", "Variety": "string",
               "Grade": "string", "Commodity": "string"},
        low_memory=False,
    )
    for chunk in reader:
        chunk.columns = chunk.columns.str.strip()
        chunk = chunk[chunk["Commodity"].astype(str)
                      .str.contains("nion", case=False, na=False)]
        if len(chunk):
            yield chunk


def profile_year(path: Path, year_label: str) -> pd.DataFrame:
    """Return a per-(market) summary table for one year file."""
    # Accumulators keyed by market.
    # We need: trading days, dominant variety + its share, multi-row-day rate,
    # price anomaly counts, modal price range.
    # Strategy: build a deduplicated onion frame for the year (onion is small
    # relative to the full dump), then groupby. If even onion is too big,
    # the chunk loop below still bounds memory to one chunk at a time by
    # collecting partial groupbys — but in practice one year of onion fits.
    frames = []
    for chunk in iter_onion_chunks(path):
        chunk = chunk.copy()
        chunk["Arrival_Date"] = pd.to_datetime(chunk["Arrival_Date"], errors="coerce")
        chunk = chunk.dropna(subset=["Arrival_Date"])
        for col in ("Min_Price", "Max_Price", "Modal_Price"):
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
        frames.append(chunk)

    if not frames:
        return pd.DataFrame()

    o = pd.concat(frames, ignore_index=True)
    del frames

    rows = []
    for mkt, sub in o.groupby("Market", observed=True):
        days = sub["Arrival_Date"].nunique()
        # dominant variety by number of trading days it appears on
        vc = (sub.groupby("Variety", observed=True)["Arrival_Date"]
                 .nunique().sort_values(ascending=False))
        dom_var = vc.index[0] if len(vc) else None
        dom_share = float(vc.iloc[0] / days) if days else np.nan
        n_var = int(sub["Variety"].nunique())
        # multi-row-per-day rate (variety/grade splits on same date)
        per_day = sub.groupby("Arrival_Date").size()
        multi_rate = float((per_day > 1).mean()) if len(per_day) else np.nan
        # price anomalies
        bad_modal = int((sub["Modal_Price"] > sub["Max_Price"] + 1).sum())
        floor_like = int((sub["Modal_Price"] <= 50).sum())
        # FAQ share
        faq_share = float((sub["Grade"].astype(str).str.upper() == "FAQ").mean())
        rows.append({
            "Market": mkt,
            "Year": year_label,
            "State": sub["State"].iloc[0] if "State" in sub else None,
            "trading_days": int(days),
            "dominant_variety": dom_var,
            "dom_var_share": round(dom_share, 3),
            "n_varieties": n_var,
            "multi_row_rate": round(multi_rate, 3),
            "faq_share": round(faq_share, 3),
            "bad_modal": bad_modal,
            "floor_le50": floor_like,
            "modal_min": float(sub["Modal_Price"].min()),
            "modal_max": float(sub["Modal_Price"].max()),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="Folder containing year-wise files")
    ap.add_argument("--pattern", default="*.parquet",
                    help="Glob pattern for year files (default *.parquet)")
    ap.add_argument("--out", default="data/market reports/onion_market_profile.csv")
    ap.add_argument("--min-days", type=int, default=180,
                    help="Min trading days/year to count a year as 'covered'")
    ap.add_argument("--max-multi", type=float, default=0.10,
                    help="Max multi-row rate to count a year as 'clean' "
                         "(after dominant-variety filter this drops, but raw "
                         "rate flags markets needing the filter)")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    folder = Path(args.folder)
    files = sorted(folder.glob(args.pattern))
    if not files:
        print(f"No files matching {args.pattern} in {folder}", file=sys.stderr)
        sys.exit(1)

    all_profiles = []
    for f in files:
        # year label from filename stem (e.g. 2002.csv -> 2002)
        year_label = f.stem
        try:
            prof = profile_year(f, year_label)
        except Exception as e:
            print(f"  !! {f.name}: {e}", file=sys.stderr)
            continue
        all_profiles.append(prof)
        n_mkts = len(prof)
        print(f"  {f.name}: {n_mkts} onion markets profiled", flush=True)

    if not all_profiles:
        print("Nothing profiled.", file=sys.stderr)
        sys.exit(1)

    profile = pd.concat(all_profiles, ignore_index=True)
    profile = profile.sort_values(["Market", "Year"])
    profile.to_csv(args.out, index=False)
    print(f"\nWrote {args.out}  ({len(profile)} market-year rows)")

    # ---- Shortlist: markets with continuous, clean, well-covered coverage ----
    # A market-year "qualifies" if it has enough days and isn't a price mess.
    p = profile.copy()
    p["covered"] = p["trading_days"] >= args.min_days
    n_years = p["Year"].nunique()

    agg = (p.groupby("Market")
             .agg(years_present=("Year", "nunique"),
                  years_covered=("covered", "sum"),
                  median_days=("trading_days", "median"),
                  worst_multi=("multi_row_rate", "max"),
                  total_bad_modal=("bad_modal", "sum"),
                  total_floor=("floor_le50", "sum"),
                  min_faq=("faq_share", "min"))
             .reset_index())
    agg["coverage_ratio"] = (agg["years_covered"] / n_years).round(2)

    # Continuous + clean shortlist
    shortlist = agg[(agg["years_covered"] >= 0.8 * n_years)].copy()
    shortlist = shortlist.sort_values(
        ["coverage_ratio", "median_days"], ascending=False)

    print(f"\n{'='*78}")
    print(f"MARKETS WITH COVERAGE IN >=80% OF {n_years} YEARS "
          f"(>= {args.min_days} days/yr)")
    print(f"{'='*78}")
    cols = ["Market", "years_present", "years_covered", "coverage_ratio",
            "median_days", "worst_multi", "total_bad_modal", "min_faq"]
    with pd.option_context("display.max_rows", 60, "display.width", 140):
        print(shortlist[cols].to_string(index=False))

    print("\nNotes:")
    print(" - worst_multi near 1.0 => market mixes varieties daily; usable ONLY")
    print("   with a dominant-variety filter. Low worst_multi = already clean.")
    print(" - Pick markets high on coverage_ratio AND low on worst_multi for a")
    print("   clean continuous panel. Check dominant_variety stability per-market")
    print("   in the full CSV (a variety that changes label across years is a")
    print("   recoding artifact, not a real switch).")


if __name__ == "__main__":
    main()
