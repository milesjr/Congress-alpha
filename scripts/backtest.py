"""Cross-ticker backtest of technical setups -> forward returns at 3/6/9/12mo.

Methodology:
  1. Pull 5 years of daily OHLCV for a universe (~80 tickers, S&P-style large caps).
  2. At every month-end, compute features:
       RSI(14), distance from 50d MA, distance from 200d MA,
       52-week range position, 1m/3m/6m momentum, 20d realized volatility,
       drawdown from 52w high
  3. Look forward 63 / 126 / 189 / 252 trading days and record the return.
  4. Bucket entries by feature, compute per-bucket mean/median return + win rate.
  5. Surface patterns where one bucket dramatically beats the universe baseline.

Outputs:
  - per-feature bucket tables for each hold horizon
  - flag patterns with N >= 50 AND Sharpe-ish > universe baseline AND win rate > 55%

Caveats:
  - Survivorship bias — universe is "what's tradeable today" so failed tickers
    aren't in the test
  - 5-year sample = limited regime coverage (mostly post-COVID)
  - Single-ticker features only (no cross-sectional ranking)
  - Past performance NOT predictive (this is descriptive analytics)

Usage:
    python backtest.py
    python backtest.py --no-fetch     # use cached prices only
    python backtest.py --years 5
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn, init_schema  # noqa: E402
from _fetch_data import fetch_one_ticker     # noqa: E402


# Curated baseline list (always included even if Wikipedia fetch fails)
CURATED_UNIVERSE = [
    # Tech
    "AAPL","MSFT","NVDA","GOOGL","META","AMZN","TSLA","AVGO","ORCL","CRM",
    "ADBE","NFLX","CSCO","ACN","INTC","AMD","IBM","QCOM","TXN","INTU",
    # Financials
    "JPM","BAC","WFC","GS","MS","BLK","V","MA","AXP","SPGI",
    "BX","C","SCHW","COF",
    # Healthcare
    "UNH","JNJ","LLY","PFE","ABBV","MRK","TMO","ABT","DHR","BMY","AMGN",
    # Consumer
    "WMT","COST","KO","PEP","PG","HD","MCD","NKE","SBUX","TGT","DIS","LOW",
    # Industrials
    "CAT","DE","HON","UNP","UPS","RTX","BA","GE","ETN","LMT","MMM",
    # Energy
    "XOM","CVX","COP","SLB","EOG",
    # Materials / Real Estate / Utilities
    "LIN","SHW","FCX","PLD","AMT","NEE","DUK",
    # Communication / Media
    "T","VZ","CMCSA",
    # International ADRs we want exposure to
    "GRAB","SE","BABA","MELI","PYPL","NVO","TSM",
    # Mid-cap tech / growth
    "VRT","ANET","NET","CRWD","PANW","FTNT","SHOP","UBER","PLTR","SNOW","DDOG",
]


def get_sp500_tickers() -> list[str]:
    """Pull current S&P 500 constituents from a maintained GitHub CSV.
    Wikipedia returns 403 from server-side requests; the datasets/ org keeps
    a clean CSV synced from official sources."""
    import csv, io
    import requests
    try:
        url = ("https://raw.githubusercontent.com/datasets/"
                "s-and-p-500-companies/master/data/constituents.csv")
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        rows = list(csv.DictReader(io.StringIO(r.text)))
        # Symbol column. Convert dot to dash for yfinance compatibility (BRK.B -> BRK-B)
        return [row["Symbol"].replace(".", "-").strip().upper() for row in rows]
    except Exception as e:
        print(f"  S&P 500 fetch failed: {e}")
        return []


def build_universe() -> list[str]:
    """Combine curated list + S&P 500 from Wikipedia, deduped."""
    sp500 = get_sp500_tickers()
    print(f"  S&P 500 from Wikipedia: {len(sp500)} tickers")
    combined = list(dict.fromkeys(CURATED_UNIVERSE + sp500))  # preserve order, dedupe
    print(f"  Combined universe (curated + S&P 500): {len(combined)} unique tickers")
    return combined


UNIVERSE = build_universe()


def fetch_universe(conn, years: float = 5.0):
    """Fetch price history for every universe ticker. Skips fundamentals + news
    so we can scale to ~500 tickers at speed (only OHLCV needed for backtest)."""
    print(f"Fetching {len(UNIVERSE)} tickers, {years}y of prices...")
    failures = []
    for i, t in enumerate(UNIVERSE, 1):
        try:
            fetch_one_ticker(conn, t, years=years, skip_news=True,
                              skip_fundamentals=True)
        except Exception as e:
            failures.append((t, str(e)[:50]))
        if i % 25 == 0:
            print(f"  [{i}/{len(UNIVERSE)}] ... ({len(failures)} failed so far)")
        time.sleep(0.10)
    print(f"Done. {len(UNIVERSE) - len(failures)} ok, {len(failures)} failed.")
    if failures and len(failures) < 20:
        for t, e in failures:
            print(f"    failed: {t} ({e})")


def compute_rsi(closes: pd.Series, period: int = 14) -> pd.Series:
    delta = closes.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_entries_for_ticker(conn, ticker: str) -> pd.DataFrame:
    """For one ticker, build a per-month-end entry table with features +
    forward returns at multiple horizons."""
    df = pd.read_sql("""SELECT date, close FROM prices
                          WHERE ticker = ? ORDER BY date""",
                      conn, params=(ticker,))
    if df.empty: return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    if len(df) < 252:  # need at least 1y for 52w-range features
        return pd.DataFrame()

    # ─── Features ───
    df["ma50"]   = df["close"].rolling(50).mean()
    df["ma200"]  = df["close"].rolling(200).mean()
    df["rsi14"]  = compute_rsi(df["close"], 14)
    df["high_52w"] = df["close"].rolling(252).max()
    df["low_52w"]  = df["close"].rolling(252).min()
    df["range_pos"] = ((df["close"] - df["low_52w"]) /
                        (df["high_52w"] - df["low_52w"]))
    df["dist_50ma"]   = (df["close"] / df["ma50"]) - 1
    df["dist_200ma"]  = (df["close"] / df["ma200"]) - 1
    df["dd_52w_high"] = (df["close"] / df["high_52w"]) - 1
    df["mom_1m"] = df["close"].pct_change(21)
    df["mom_3m"] = df["close"].pct_change(63)
    df["mom_6m"] = df["close"].pct_change(126)
    df["vol_20d"] = df["close"].pct_change().rolling(20).std() * np.sqrt(252)

    # ─── Forward returns ───
    df["fwd_3m"]  = df["close"].shift(-63)  / df["close"] - 1
    df["fwd_6m"]  = df["close"].shift(-126) / df["close"] - 1
    df["fwd_9m"]  = df["close"].shift(-189) / df["close"] - 1
    df["fwd_12m"] = df["close"].shift(-252) / df["close"] - 1

    # Sample at month-ends only (avoids autocorrelation from daily entries)
    df["ym"] = df["date"].dt.to_period("M")
    last_per_month = df.groupby("ym").tail(1).copy()
    last_per_month["ticker"] = ticker
    return last_per_month


def bucket_summary(entries: pd.DataFrame, feature: str, bins: list,
                     horizon: str, labels: list | None = None) -> pd.DataFrame:
    """For one feature + one forward-return horizon, group entries into buckets
    and report N, mean / median return, and win rate."""
    sub = entries.dropna(subset=[feature, horizon])
    if sub.empty: return pd.DataFrame()
    sub = sub.copy()
    sub["bucket"] = pd.cut(sub[feature], bins=bins, labels=labels, include_lowest=True)
    grouped = sub.groupby("bucket", observed=True)[horizon].agg(
        n="count", mean="mean", median="median",
        win_rate=lambda s: (s > 0).mean(),
    ).reset_index()
    grouped["mean"] = grouped["mean"].round(4)
    grouped["median"] = grouped["median"].round(4)
    grouped["win_rate"] = grouped["win_rate"].round(3)
    return grouped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--years", type=float, default=5.0)
    args = ap.parse_args()

    init_schema()
    conn = get_conn()
    if not args.no_fetch:
        fetch_universe(conn, years=args.years)

    print("\nBuilding feature table across universe...")
    all_entries = []
    for t in UNIVERSE:
        df = build_entries_for_ticker(conn, t)
        if not df.empty:
            all_entries.append(df)
    if not all_entries:
        sys.exit("No data to backtest.")
    entries = pd.concat(all_entries, ignore_index=True)
    print(f"  {len(entries):,} ticker-month entries")
    print(f"  date range: {entries['date'].min().date()} -> {entries['date'].max().date()}")

    # Universe baseline: average forward return at each horizon
    print("\n" + "=" * 78)
    print("  UNIVERSE BASELINE — average forward return across all entries")
    print("=" * 78)
    for h in ["fwd_3m","fwd_6m","fwd_9m","fwd_12m"]:
        s = entries.dropna(subset=[h])[h]
        print(f"  {h:<8}  N={len(s):>5}  mean={s.mean():>+.2%}  "
               f"median={s.median():>+.2%}  win_rate={ (s>0).mean():>.2%}")

    # Pattern definitions — features + bucket boundaries + labels
    patterns = [
        ("rsi14", [0, 30, 40, 55, 70, 100],
         ["oversold (<30)", "weak (30-40)", "neutral (40-55)", "strong (55-70)", "overbought (70+)"]),
        ("range_pos", [0, 0.10, 0.30, 0.55, 0.80, 1.01],
         ["bottom-decile", "low (10-30%)", "mid (30-55%)", "high (55-80%)", "near-high (80%+)"]),
        ("dist_200ma", [-1, -0.20, -0.05, 0.05, 0.20, 1],
         ["deep below (-20%+)", "below (-5 to -20%)", "near (-5 to +5%)", "above (5-20%)", "extended (20%+)"]),
        ("mom_3m", [-1, -0.15, -0.05, 0.05, 0.20, 1],
         ["3m down >15%", "3m down (5-15%)", "3m flat (-5 to +5%)", "3m up (5-20%)", "3m up >20%"]),
        ("mom_6m", [-1, -0.20, 0.0, 0.15, 0.40, 2],
         ["6m down >20%", "6m down (0-20%)", "6m up (0-15%)", "6m up (15-40%)", "6m up >40%"]),
        ("dd_52w_high", [-1, -0.30, -0.15, -0.05, 0],
         ["down 30%+ from 52w hi", "down 15-30%", "down 5-15%", "near 52w hi"]),
        ("vol_20d", [0, 0.20, 0.30, 0.45, 0.70, 5],
         ["very low vol (<20%)", "low vol (20-30%)", "mid vol (30-45%)", "high vol (45-70%)", "extreme vol (>70%)"]),
    ]

    for feature, bins, labels in patterns:
        print()
        print("=" * 78)
        print(f"  PATTERN: {feature}")
        print("=" * 78)
        for h, hname in [("fwd_3m","3-MONTH"),("fwd_6m","6-MONTH"),
                          ("fwd_9m","9-MONTH"),("fwd_12m","12-MONTH")]:
            df = bucket_summary(entries, feature, bins, h, labels)
            if df.empty: continue
            print(f"\n  --- {hname} HOLD forward return by {feature} bucket ---")
            print(f"  {'bucket':<28} {'N':>6} {'mean':>9} {'median':>9} {'win%':>7}")
            for _, r in df.iterrows():
                bucket_name = str(r["bucket"]) if r["bucket"] is not None else "?"
                print(f"  {bucket_name:<28} {r['n']:>6}  "
                       f"{r['mean']:>+8.2%}  {r['median']:>+8.2%}  {r['win_rate']:>6.1%}")

    # ─── Combination patterns: 2-feature joint buckets ───
    print("\n" + "=" * 78)
    print("  COMBO PATTERN: oversold (RSI<30) + drawdown from 52w high")
    print("=" * 78)
    sub = entries[(entries["rsi14"] < 30) & entries["dd_52w_high"].notna()].copy()
    print(f"  N = {len(sub)} (across all universe-months when RSI<30)")
    for h, hname in [("fwd_3m","3m"),("fwd_6m","6m"),("fwd_9m","9m"),("fwd_12m","12m")]:
        s = sub.dropna(subset=[h])[h]
        if len(s) > 5:
            print(f"  {hname:>3} forward: N={len(s):<3}  mean={s.mean():>+.2%}  "
                   f"median={s.median():>+.2%}  win={ (s>0).mean():>.2%}")

    print("\n" + "=" * 78)
    print("  COMBO PATTERN: bottom-decile of 52w range + RSI 30-50")
    print("=" * 78)
    sub = entries[(entries["range_pos"] < 0.10) & (entries["rsi14"].between(30, 50))].copy()
    print(f"  N = {len(sub)}")
    for h, hname in [("fwd_3m","3m"),("fwd_6m","6m"),("fwd_9m","9m"),("fwd_12m","12m")]:
        s = sub.dropna(subset=[h])[h]
        if len(s) > 5:
            print(f"  {hname:>3} forward: N={len(s):<3}  mean={s.mean():>+.2%}  "
                   f"median={s.median():>+.2%}  win={ (s>0).mean():>.2%}")

    print("\n" + "=" * 78)
    print("  COMBO PATTERN: 6m momentum > 25% + above 200d MA (trend continuation)")
    print("=" * 78)
    sub = entries[(entries["mom_6m"] > 0.25) & (entries["dist_200ma"] > 0.05)].copy()
    print(f"  N = {len(sub)}")
    for h, hname in [("fwd_3m","3m"),("fwd_6m","6m"),("fwd_9m","9m"),("fwd_12m","12m")]:
        s = sub.dropna(subset=[h])[h]
        if len(s) > 5:
            print(f"  {hname:>3} forward: N={len(s):<3}  mean={s.mean():>+.2%}  "
                   f"median={s.median():>+.2%}  win={ (s>0).mean():>.2%}")

    print("\n" + "=" * 78)
    print("  COMBO PATTERN: 3m down > 15% (sharp drop) + RSI 30-50 (not extreme)")
    print("=" * 78)
    sub = entries[(entries["mom_3m"] < -0.15) & (entries["rsi14"].between(30, 50))].copy()
    print(f"  N = {len(sub)}")
    for h, hname in [("fwd_3m","3m"),("fwd_6m","6m"),("fwd_9m","9m"),("fwd_12m","12m")]:
        s = sub.dropna(subset=[h])[h]
        if len(s) > 5:
            print(f"  {hname:>3} forward: N={len(s):<3}  mean={s.mean():>+.2%}  "
                   f"median={s.median():>+.2%}  win={ (s>0).mean():>.2%}")


if __name__ == "__main__":
    main()
