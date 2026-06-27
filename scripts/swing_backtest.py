"""Swing-trading backtest — 2-12 week holds, weekly entries.

Tests three classic swing setups against the universe of cached prices, then
reports realistic edge net of a per-trade cost assumption.

Setups:
  PULLBACK  — uptrend (above 200d MA, positive 6m momentum), pulled back to
              between -5% and -15% from 52w high, RSI < 45.
  BREAKOUT  — near 52w high (range_pos > 0.93) with positive 3m momentum and
              non-extreme volatility.
  REVERSAL  — deep oversold (RSI < 25) without freefall (above -30% from 200d MA,
              6m mom > -25%).

For each setup:
  - per-week entry across the universe
  - forward returns at 10d / 20d / 30d / 42d / 60d
  - report N, mean, median, win rate, Sharpe-ish, vs the universe baseline
  - apply round-trip cost assumption (default 30 bps total)

Usage:
    python swing_backtest.py
    python swing_backtest.py --cost-bps 50      # higher cost assumption
    python swing_backtest.py --top-tickers      # also show best/worst tickers
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn  # noqa: E402

HORIZONS = [("fwd_2w", 10), ("fwd_4w", 20), ("fwd_6w", 30),
            ("fwd_8w", 42), ("fwd_12w", 60)]
HORIZON_NAMES = {"fwd_2w": "2-week", "fwd_4w": "4-week", "fwd_6w": "6-week",
                 "fwd_8w": "8-week", "fwd_12w": "12-week"}


def compute_rsi(closes: pd.Series, period: int = 14) -> pd.Series:
    delta = closes.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True)
    df["ma50"]   = df["close"].rolling(50).mean()
    df["ma200"]  = df["close"].rolling(200).mean()
    df["rsi14"]  = compute_rsi(df["close"], 14)
    df["high_52w"] = df["close"].rolling(252).max()
    df["low_52w"]  = df["close"].rolling(252).min()
    df["range_pos"]  = ((df["close"] - df["low_52w"]) /
                         (df["high_52w"] - df["low_52w"]))
    df["dist_50ma"]   = (df["close"] / df["ma50"]) - 1
    df["dist_200ma"]  = (df["close"] / df["ma200"]) - 1
    df["dd_52w_high"] = (df["close"] / df["high_52w"]) - 1
    df["mom_1m"] = df["close"].pct_change(21)
    df["mom_3m"] = df["close"].pct_change(63)
    df["mom_6m"] = df["close"].pct_change(126)
    df["vol_20d"] = df["close"].pct_change().rolling(20).std() * np.sqrt(252)

    for col, n in HORIZONS:
        df[col] = df["close"].shift(-n) / df["close"] - 1
    return df


def build_universe_table(conn) -> pd.DataFrame:
    """Pull every ticker's full price history and build features."""
    tickers = [r[0] for r in conn.execute(
        "SELECT DISTINCT ticker FROM prices").fetchall()]
    print(f"  building features for {len(tickers)} tickers...")
    frames = []
    for i, t in enumerate(tickers, 1):
        df = pd.read_sql("""SELECT date, close FROM prices WHERE ticker=?
                              ORDER BY date""", conn, params=(t,))
        if df.empty or len(df) < 260:
            continue
        df["date"] = pd.to_datetime(df["date"])
        df = build_features(df)
        df["ticker"] = t
        # Sample weekly — use Friday close (or the last trading day of the week)
        df["dow"] = df["date"].dt.dayofweek
        df["week"] = df["date"].dt.to_period("W")
        weekly = df.groupby("week", as_index=False).tail(1)
        frames.append(weekly)
        if i % 50 == 0:
            print(f"    [{i}/{len(tickers)}]")
    if not frames:
        sys.exit("No price data found. Run `backtest.py` first to populate prices.")
    out = pd.concat(frames, ignore_index=True)
    print(f"  total weekly entries: {len(out):,}")
    print(f"  date range: {out['date'].min().date()} -> {out['date'].max().date()}")
    return out


# ─────────────────────────────────────────────────────────────────
# Setup definitions
# ─────────────────────────────────────────────────────────────────
def pullback_mask(df: pd.DataFrame) -> pd.Series:
    return (
        (df["dist_200ma"] > 0) &              # in uptrend
        (df["mom_6m"] > 0.05) &                # 6m momentum > +5%
        (df["dd_52w_high"].between(-0.15, -0.05)) &  # mild pullback
        (df["rsi14"] < 45)                      # oversold-ish but not crashing
    )


def breakout_mask(df: pd.DataFrame) -> pd.Series:
    return (
        (df["range_pos"] > 0.93) &              # near 52w high
        (df["mom_3m"] > 0.05) &                  # 3m momentum positive
        (df["vol_20d"] < 0.50) &                  # not in vol blowout
        (df["dist_200ma"] > 0.0)                  # above 200d MA
    )


def reversal_mask(df: pd.DataFrame) -> pd.Series:
    return (
        (df["rsi14"] < 25) &                     # deep oversold
        (df["dist_200ma"] > -0.30) &              # not in death spiral
        (df["mom_6m"] > -0.25)                    # not freefall
    )


SETUPS = {
    "PULLBACK":  pullback_mask,
    "BREAKOUT":  breakout_mask,
    "REVERSAL":  reversal_mask,
}


# ─────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────
def report_setup(name: str, entries: pd.DataFrame, mask: pd.Series,
                 baseline: pd.DataFrame, cost_bps: float):
    sub = entries[mask].copy()
    print()
    print("=" * 78)
    print(f"  SETUP: {name}     N entries = {len(sub):,}")
    print("=" * 78)
    if sub.empty:
        print("  (no entries matched)")
        return
    cost = cost_bps / 10000.0  # round-trip
    print(f"  {'HORIZON':<10} {'N':>6} {'MEAN':>10} {'MEDIAN':>10} {'WIN%':>7} "
          f"{'NET-COST':>10} {'EXCESS':>10} {'SHARPE':>9}")
    for col, _ in HORIZONS:
        s = sub.dropna(subset=[col])[col]
        base = baseline.dropna(subset=[col])[col]
        if len(s) < 10:
            continue
        mean_ret = s.mean()
        net = mean_ret - cost
        excess = net - base.mean()
        sharpe = (s.mean() / s.std()) if s.std() > 0 else 0
        print(f"  {HORIZON_NAMES[col]:<10} {len(s):>6}  "
              f"{mean_ret:>+9.2%}  {s.median():>+9.2%}  {(s>0).mean():>6.1%}  "
              f"{net:>+9.2%}  {excess:>+9.2%}  {sharpe:>9.2f}")


def report_baseline(entries: pd.DataFrame):
    print()
    print("=" * 78)
    print(f"  UNIVERSE BASELINE — average weekly-sampled entry, no filter")
    print("=" * 78)
    print(f"  {'HORIZON':<10} {'N':>7} {'MEAN':>10} {'MEDIAN':>10} {'WIN%':>7} {'STD':>10}")
    for col, _ in HORIZONS:
        s = entries.dropna(subset=[col])[col]
        print(f"  {HORIZON_NAMES[col]:<10} {len(s):>7}  "
              f"{s.mean():>+9.2%}  {s.median():>+9.2%}  {(s>0).mean():>6.1%}  "
              f"{s.std():>9.2%}")


def report_top_tickers(name: str, entries: pd.DataFrame, mask: pd.Series,
                        horizon: str = "fwd_4w"):
    """Best and worst tickers within this setup."""
    sub = entries[mask].dropna(subset=[horizon]).copy()
    if sub.empty:
        return
    by_ticker = sub.groupby("ticker")[horizon].agg(
        n="count", mean="mean", win=lambda s: (s > 0).mean()
    ).query("n >= 5")
    if by_ticker.empty:
        return
    print(f"\n  {name} — top 8 tickers by 4w mean (N>=5):")
    for t, r in by_ticker.sort_values("mean", ascending=False).head(8).iterrows():
        print(f"    {t:<6}  N={int(r['n']):>3}  mean={r['mean']:>+.2%}  win={r['win']:>.1%}")
    print(f"  {name} — bottom 5:")
    for t, r in by_ticker.sort_values("mean", ascending=True).head(5).iterrows():
        print(f"    {t:<6}  N={int(r['n']):>3}  mean={r['mean']:>+.2%}  win={r['win']:>.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost-bps", type=float, default=30,
                    help="Round-trip cost in bps (default 30 = 0.30%)")
    ap.add_argument("--top-tickers", action="store_true",
                    help="Also show best/worst tickers per setup")
    args = ap.parse_args()

    conn = get_conn()
    print("Building feature matrix...")
    entries = build_universe_table(conn)

    report_baseline(entries)
    for name, mask_fn in SETUPS.items():
        mask = mask_fn(entries)
        report_setup(name, entries, mask, entries, args.cost_bps)
        if args.top_tickers:
            report_top_tickers(name, entries, mask)

    # Combined setup: any of the three
    any_mask = (pullback_mask(entries) | breakout_mask(entries)
                | reversal_mask(entries))
    report_setup("ANY-OF-3", entries, any_mask, entries, args.cost_bps)

    conn.close()
    print("\nDone. Use these results to decide which setup to deploy.")


if __name__ == "__main__":
    main()
