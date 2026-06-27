"""In-jurisdiction politician buy performance vs S&P 500.

Produces a per-politician table showing their BUYS on stocks within their
committee oversight vs S&P returns at 3 / 6 / 9 / 12 / 15 / 24-month horizons.

Usage:
    python pol_compare.py                        # in-jurisdiction buys, all pols
    python pol_compare.py --all                  # remove jurisdiction filter
    python pol_compare.py --min-trades 3         # lower threshold
    python pol_compare.py --fetch                # refresh SPY + missing tickers first
    python pol_compare.py --csv out.csv          # dump per-trade data
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn, init_schema
from _fetch_data import fetch_one_ticker
from politician_backtest import (
    POLITICIAN_COMMITTEES,
    COMMITTEE_SECTORS,
    normalize_ticker,
    classify_pol_trade,
    trade_sector,
)

# 3 / 6 / 9 / 12 / 15 / 24 months expressed as calendar days
HORIZONS   = [90, 180, 270, 365, 455, 730]
HORIZON_LB = ["3mo", "6mo", "9mo", "12mo", "15mo", "24mo"]

# Name aliases: DB name → canonical name in POLITICIAN_COMMITTEES
NAME_ALIASES = {
    "Rohit Khanna":     "Ro Khanna",
    "Thomas Tuberville":"Tommy Tuberville",
    "Tim Moore":        "Timothy Moore",
    "Josh Gottheimer":  "Joshua Gottheimer",
    "Greg Stanton":     "Gregory Stanton",
    "Chuck Fleischmann":"Charles Fleischmann",
    "Bill Keating":     "William Keating",
    "Richard McCormick":"Rich McCormick",
    "Valerie Hoyle":    "Val Hoyle",
    "Daniel Meuser":    "Dan Meuser",
}


def canonical(name: str) -> str:
    return NAME_ALIASES.get(name, name)


def jurisdiction_sectors(politician: str) -> set[str]:
    key = canonical(politician)
    comms = POLITICIAN_COMMITTEES.get(key, set())
    sectors: set[str] = set()
    for c in comms:
        sectors |= COMMITTEE_SECTORS.get(c, set())
    return sectors


def load_price_panel(conn) -> dict[str, pd.Series]:
    panel: dict[str, pd.Series] = {}
    tickers = [r[0] for r in conn.execute(
        "SELECT DISTINCT ticker FROM prices").fetchall()]
    for t in tickers:
        df = pd.read_sql(
            "SELECT date, close FROM prices WHERE ticker=? ORDER BY date",
            conn, params=(t,))
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["date"])
        panel[t] = df.set_index("date")["close"].sort_index()
    return panel


def lookup_price(series: pd.Series, target: pd.Timestamp) -> float | None:
    if target in series.index:
        return float(series.loc[target])
    window = series.loc[target: target + pd.Timedelta(days=5)]
    return float(window.iloc[0]) if not window.empty else None


def fetch_spy_if_needed(conn):
    spy_max = conn.execute(
        "SELECT MAX(date) FROM prices WHERE ticker='SPY'"
    ).fetchone()[0]
    if spy_max:
        print(f"  SPY cached through {spy_max} — refreshing to today...")
    else:
        print("  SPY not found — fetching...")
    fetch_one_ticker(conn, "SPY", years=4, skip_news=True, skip_fundamentals=True)


def run_backtest(conn, jurisdiction_only: bool = True) -> pd.DataFrame:
    panel = load_price_panel(conn)
    if "SPY" not in panel:
        sys.exit("SPY missing. Run with --fetch first.")
    spy = panel["SPY"]
    print(f"  SPY: {spy.index.min().date()} → {spy.index.max().date()}")

    rows = conn.execute("""
        SELECT trade_id, politician, party, chamber, state,
               ticker, transaction_date, disclosure_date,
               transaction_type, asset_desc, raw_json
        FROM political_trades
        WHERE ticker != '' AND transaction_date IS NOT NULL
    """).fetchall()
    print(f"  {len(rows):,} total trades with tickers")

    results = []
    skip = {"not_buy": 0, "no_price": 0, "out_jurisdiction": 0}

    for (tid, pol, party, chamber, state, tk, td, dd, tt, asset, raw) in rows:
        action = classify_pol_trade(tt, raw)
        if action != "buy":
            skip["not_buy"] += 1
            continue

        jur = jurisdiction_sectors(pol)
        sector = trade_sector(raw)
        in_jur = bool(jur) and sector in jur

        if jurisdiction_only and not in_jur:
            skip["out_jurisdiction"] += 1
            continue

        yf_t = normalize_ticker(tk)
        series = panel.get(yf_t) if panel.get(yf_t) is not None else panel.get(tk)
        if series is None:
            skip["no_price"] += 1
            continue

        try:
            entry_date = pd.to_datetime(td)
        except Exception:
            skip["no_price"] += 1
            continue

        p0 = lookup_price(series, entry_date)
        s0 = lookup_price(spy, entry_date)
        if p0 is None or s0 is None:
            skip["no_price"] += 1
            continue

        row: dict = {
            "trade_id": tid,
            "politician": pol,
            "party": party,
            "chamber": chamber,
            "state": state,
            "ticker": tk,
            "sector": sector,
            "tx_date": entry_date,
            "in_jurisdiction": in_jur,
        }
        for h, label in zip(HORIZONS, HORIZON_LB):
            exit_date = entry_date + pd.Timedelta(days=h)
            p1 = lookup_price(series, exit_date)
            s1 = lookup_price(spy, exit_date)
            if p1 is not None and s1 is not None:
                pol_ret  = p1 / p0 - 1
                spy_ret  = s1 / s0 - 1
                alpha    = pol_ret - spy_ret
                row[f"ret_{label}"]   = pol_ret
                row[f"spy_{label}"]   = spy_ret
                row[f"alpha_{label}"] = alpha
            else:
                row[f"ret_{label}"] = row[f"spy_{label}"] = row[f"alpha_{label}"] = np.nan
        results.append(row)

    print(f"  {len(results):,} in-jurisdiction buy trades built")
    print(f"  skipped → not_buy: {skip['not_buy']:,}  "
          f"out_jurisdiction: {skip['out_jurisdiction']:,}  "
          f"no_price: {skip['no_price']:,}")
    return pd.DataFrame(results)


def print_politician_table(df: pd.DataFrame, min_trades: int = 3):
    header = (
        f"\n{'POLITICIAN':<26} {'CH':<6} {'P':<3} {'N':>4}  "
        + "  ".join(f"{lb:>8}" for lb in HORIZON_LB)
    )
    divider = "-" * (26 + 6 + 3 + 4 + 4 + len(HORIZON_LB) * 10)

    def section(title: str, col_prefix: str, sign: int = 1):
        print(f"\n{'='*len(divider)}")
        print(f"  {title}")
        print(f"  (positive = {'pol outperformed SPY' if sign == 1 else 'SPY outperformed pol'})")
        print(f"{'='*len(divider)}")
        print(header)
        print(divider)

        rows_out = []
        for pol, g in df.groupby("politician"):
            cols = [f"{col_prefix}_{lb}" for lb in HORIZON_LB]
            vals = [g[c].dropna().mean() if c in g else np.nan for c in cols]
            n = len(g)
            if n < min_trades:
                continue
            ch = str(g["chamber"].iloc[0])[:5]
            pa = str(g["party"].iloc[0])[:1].upper()
            rows_out.append((pol, ch, pa, n, vals))

        if not rows_out:
            print("  (no politicians meet the minimum trade threshold)")
            return

        rows_out.sort(key=lambda r: next(
            (v for v in r[4] if not np.isnan(v)), -99), reverse=True)

        for pol, ch, pa, n, vals in rows_out:
            val_str = "  ".join(
                f"{sign*v:>+7.1%}" if not np.isnan(v) else f"{'—':>8}"
                for v in vals
            )
            print(f"  {pol:<26} {ch:<6} {pa:<3} {n:>4}  {val_str}")

        # Combined "portfolio" row — equal-weight across all trades
        print(divider)
        combined_vals = []
        for lb in HORIZON_LB:
            c = f"{col_prefix}_{lb}"
            if c in df.columns:
                combined_vals.append(df[c].dropna().mean())
            else:
                combined_vals.append(np.nan)
        val_str = "  ".join(
            f"{sign*v:>+7.1%}" if not np.isnan(v) else f"{'—':>8}"
            for v in combined_vals
        )
        print(f"  {'ALL IN-JURISDICTION (equal-wt)':<26} {'':6} {'':3} {len(df):>4}  {val_str}")

        # SPY for reference
        spy_vals = [df[f"spy_{lb}"].dropna().mean() if f"spy_{lb}" in df.columns
                    else np.nan for lb in HORIZON_LB]
        spy_str = "  ".join(
            f"{v:>+7.1%}" if not np.isnan(v) else f"{'—':>8}"
            for v in spy_vals
        )
        print(f"  {'S&P 500 (same-period avg)':<26} {'':6} {'':3} {'':>4}  {spy_str}")

    section("POLITICIAN RETURN  (avg stock return on in-jurisdiction buys)", "ret")
    section("ALPHA vs S&P 500  (politician return  −  S&P same window)", "alpha")


def print_horizon_sample_counts(df: pd.DataFrame):
    print("\n  Trade count with a completed exit at each horizon:")
    header = "  " + "  ".join(f"{lb:>6}" for lb in HORIZON_LB)
    print(header)
    counts = [f"{df[f'ret_{lb}'].notna().sum():>6}" for lb in HORIZON_LB]
    print("  " + "  ".join(counts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="Include out-of-jurisdiction trades too")
    ap.add_argument("--min-trades", type=int, default=3,
                    help="Min in-jurisdiction buys to show a politician (default 3)")
    ap.add_argument("--fetch", action="store_true",
                    help="Refresh SPY prices before running")
    ap.add_argument("--csv", metavar="PATH",
                    help="Save per-trade DataFrame to CSV")
    args = ap.parse_args()

    init_schema()
    conn = get_conn()

    if args.fetch:
        print("Refreshing SPY...")
        fetch_spy_if_needed(conn)

    jurisdiction_only = not args.all
    label = "IN-JURISDICTION" if jurisdiction_only else "ALL"
    print(f"\nRunning backtest — {label} buys...")
    df = run_backtest(conn, jurisdiction_only=jurisdiction_only)

    if df.empty:
        sys.exit("No trades matched. Check politician name mappings or DB data.")

    print_horizon_sample_counts(df)
    print_politician_table(df, min_trades=args.min_trades)

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"\nSaved per-trade data to {args.csv}")

    conn.close()


if __name__ == "__main__":
    main()
