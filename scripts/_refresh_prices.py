"""Batch-refresh price data for all tickers in political_trades.

Uses yfinance batch download (much faster than one-at-a-time).
Only pulls the last 6 months of data to fill the gap quickly.

Usage:
    python _refresh_prices.py
    python _refresh_prices.py --period 2y   # pull more history
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import DB_PATH, init_schema

BATCH = 100   # yfinance handles ~100 tickers per call comfortably


def get_conn():
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def upsert_prices(conn, ticker: str, df: pd.DataFrame):
    """Insert or replace price rows for a single ticker."""
    if df.empty:
        return 0
    rows = []
    for date, row in df.iterrows():
        close = row.get("Close") if "Close" in row else row.get("close")
        if close is None or pd.isna(close):
            continue
        rows.append((ticker, str(date.date()), float(close)))
    if rows:
        conn.executemany(
            "INSERT OR REPLACE INTO prices (ticker, date, close) VALUES (?,?,?)",
            rows,
        )
        conn.commit()
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="1y",
                    help="yfinance period string (default: 1y)")
    args = ap.parse_args()

    init_schema()
    conn = get_conn()

    tickers = [r[0] for r in conn.execute(
        "SELECT DISTINCT ticker FROM political_trades WHERE ticker != ''"
    ).fetchall()]
    print(f"Refreshing {len(tickers)} political-trade tickers "
          f"(period={args.period}, batch={BATCH})...")

    total_rows = 0
    failed = []
    batches = [tickers[i:i+BATCH] for i in range(0, len(tickers), BATCH)]

    for b_idx, batch in enumerate(batches, 1):
        print(f"  batch {b_idx}/{len(batches)}  ({len(batch)} tickers)...", end=" ", flush=True)
        try:
            raw = yf.download(
                batch,
                period=args.period,
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if raw.empty:
                print("empty — skipping")
                failed.extend(batch)
                continue

            # yfinance multi-ticker returns MultiIndex columns: (field, ticker)
            if isinstance(raw.columns, pd.MultiIndex):
                close_df = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw["close"]
            else:
                # single-ticker fallback
                close_df = raw[["Close"]].rename(columns={"Close": batch[0]})

            n = 0
            for tk in close_df.columns:
                series = close_df[tk].dropna()
                if series.empty:
                    failed.append(tk)
                    continue
                df_tk = series.to_frame(name="Close")
                n += upsert_prices(conn, tk, df_tk)
            total_rows += n
            print(f"{n} rows saved")
        except Exception as e:
            print(f"ERROR: {e}")
            failed.extend(batch)
        time.sleep(0.5)

    print(f"\nDone. {total_rows:,} price rows upserted.")
    if failed:
        print(f"Failed tickers ({len(failed)}): {', '.join(failed[:20])}"
              + ("..." if len(failed) > 20 else ""))
    conn.close()


if __name__ == "__main__":
    main()
