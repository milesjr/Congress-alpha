"""Side-by-side comparison of two or more tickers.

Pulls fundamentals, growth, quality, and technical signals into one table
so you can spot relative-value setups (e.g. cheaper, better margins, but
similar growth rate -> better risk/reward).

Usage:
    python compare_tickers.py GRAB SE
    python compare_tickers.py GRAB SE BABA --no-fetch
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn, init_schema  # noqa: E402
from _fetch_data import fetch_one_ticker  # noqa: E402


def fmt_b(v):
    if v is None or pd.isna(v): return "-"
    if abs(v) >= 1e12: return f"${v/1e12:.2f}T"
    if abs(v) >= 1e9:  return f"${v/1e9:.2f}B"
    if abs(v) >= 1e6:  return f"${v/1e6:.0f}M"
    return f"${v:,.0f}"


def fmt_pct(v, sign: bool = False):
    if v is None or pd.isna(v): return "-"
    return f"{v*100:+.1f}%" if sign else f"{v*100:.1f}%"


def fmt(v, places=2):
    if v is None or pd.isna(v): return "-"
    return f"{v:.{places}f}"


def calc_rsi(closes: pd.Series, period: int = 14):
    if len(closes) < period + 1: return None
    delta = closes.diff()
    gain = (delta.where(delta > 0, 0)).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    if loss.iloc[-1] in (0, None): return None
    rs = gain.iloc[-1] / loss.iloc[-1]
    return 100 - (100 / (1 + rs))


def collect(conn, ticker: str) -> dict:
    """Pull cached metadata + fundamentals + price snapshot into a dict."""
    t_row = conn.execute("SELECT name, sector, industry, exchange, currency "
                          "FROM tickers WHERE ticker = ?", (ticker,)).fetchone()
    f = pd.read_sql("""SELECT * FROM fundamentals WHERE ticker = ?
                        ORDER BY snapshot_date DESC LIMIT 1""",
                     conn, params=(ticker,))
    if f.empty: return {}
    f = f.iloc[0]
    prices = pd.read_sql("""SELECT date, close FROM prices WHERE ticker = ?
                              ORDER BY date""", conn, params=(ticker,))
    rsi = calc_rsi(prices["close"]) if not prices.empty else None
    last_n = prices["close"].tolist()
    ret_30 = (last_n[-1] / last_n[-21] - 1) if len(last_n) >= 21 else None
    ret_90 = (last_n[-1] / last_n[-63] - 1) if len(last_n) >= 63 else None
    ret_1y = (last_n[-1] / last_n[-252] - 1) if len(last_n) >= 252 else None

    # Beat record from earnings table
    eb = pd.read_sql("""SELECT beat_pct FROM earnings WHERE ticker = ?
                         AND actual_eps IS NOT NULL ORDER BY period_end DESC LIMIT 8""",
                      conn, params=(ticker,))
    n_beats = (eb["beat_pct"] > 0).sum() if not eb.empty else 0
    n_total = len(eb)
    avg_beat = eb["beat_pct"].mean() if not eb.empty else None

    range_pos = None
    if (f["fifty_two_week_high"] and f["fifty_two_week_low"] and
        f["fifty_two_week_high"] > f["fifty_two_week_low"]):
        range_pos = ((f["current_price"] - f["fifty_two_week_low"]) /
                      (f["fifty_two_week_high"] - f["fifty_two_week_low"]))

    upside = ((f["target_mean_price"] / f["current_price"] - 1)
                if f["target_mean_price"] and f["current_price"] else None)

    return {
        "ticker":        ticker,
        "name":          t_row[0] if t_row else ticker,
        "sector":        t_row[1] if t_row else "",
        "industry":      t_row[2] if t_row else "",
        "price":         f["current_price"],
        "market_cap":    f["market_cap"],
        "enterprise":    f["enterprise_value"],
        "fwd_pe":        f["forward_pe"],
        "trailing_pe":   f["trailing_pe"],
        "peg":           f["peg_ratio"],
        "pb":            f["price_to_book"],
        "ps":            f["price_to_sales"],
        "ev_ebitda":     f["ev_to_ebitda"],
        "div_yield":     f["dividend_yield"],
        "beta":          f["beta"],
        "rev_growth":    f["revenue_growth"],
        "eps_growth":    f["earnings_growth"],
        "profit_margin": f["profit_margins"],
        "op_margin":     f["operating_margins"],
        "roe":           f["return_on_equity"],
        "roa":           f["return_on_assets"],
        "fcf":           f["free_cash_flow"],
        "debt_eq":       f["debt_to_equity"],
        "current_ratio": f["current_ratio"],
        "high_52w":      f["fifty_two_week_high"],
        "low_52w":       f["fifty_two_week_low"],
        "range_pos":     range_pos,
        "rsi14":         rsi,
        "ret_30":        ret_30,
        "ret_90":        ret_90,
        "ret_1y":        ret_1y,
        "analyst_mean":  f["analyst_mean"],
        "analyst_n":     f["analyst_count"],
        "target_mean":   f["target_mean_price"],
        "upside":        upside,
        "beats":         f"{n_beats}/{n_total}",
        "avg_beat":      avg_beat,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()

    init_schema()
    conn = get_conn()

    if not args.no_fetch:
        for t in args.tickers:
            try:
                fetch_one_ticker(conn, t.upper(), years=3.0, skip_news=True)
            except Exception as e:
                print(f"  fetch failed for {t}: {e}")

    rows = [collect(conn, t.upper()) for t in args.tickers]
    rows = [r for r in rows if r]
    if not rows:
        sys.exit("No data found.")

    # Group rows for the printable table
    groups = [
        ("MARKET", [
            ("Name",            lambda r: r["name"][:24]),
            ("Sector",          lambda r: (r["sector"] or "")[:18]),
            ("Industry",        lambda r: (r["industry"] or "")[:24]),
        ]),
        ("PRICE / SIZE", [
            ("Price",           lambda r: f"${fmt(r['price'])}"),
            ("Market cap",      lambda r: fmt_b(r["market_cap"])),
            ("Enterprise val",  lambda r: fmt_b(r["enterprise"])),
            ("52w pos",         lambda r: fmt_pct(r["range_pos"])),
            ("RSI(14)",         lambda r: fmt(r["rsi14"], 1)),
        ]),
        ("VALUATION", [
            ("Trailing P/E",    lambda r: fmt(r["trailing_pe"], 1)),
            ("Forward P/E",     lambda r: fmt(r["fwd_pe"], 1)),
            ("PEG",             lambda r: fmt(r["peg"], 2)),
            ("P/B",             lambda r: fmt(r["pb"], 1)),
            ("P/S",             lambda r: fmt(r["ps"], 1)),
            ("EV / EBITDA",     lambda r: fmt(r["ev_ebitda"], 1)),
            ("Div yield",       lambda r: fmt_pct(r["div_yield"])),
            ("Beta",            lambda r: fmt(r["beta"], 2)),
        ]),
        ("GROWTH", [
            ("Revenue growth",  lambda r: fmt_pct(r["rev_growth"], sign=True)),
            ("Earnings growth", lambda r: fmt_pct(r["eps_growth"], sign=True)),
            ("Profit margin",   lambda r: fmt_pct(r["profit_margin"])),
            ("Operating margin",lambda r: fmt_pct(r["op_margin"])),
        ]),
        ("QUALITY / BALANCE SHEET", [
            ("ROE",             lambda r: fmt_pct(r["roe"])),
            ("ROA",             lambda r: fmt_pct(r["roa"])),
            ("Free cash flow",  lambda r: fmt_b(r["fcf"])),
            ("Debt/Equity",     lambda r: fmt(r["debt_eq"], 1)),
            ("Current ratio",   lambda r: fmt(r["current_ratio"], 2)),
        ]),
        ("MOMENTUM", [
            ("30-day return",   lambda r: fmt_pct(r["ret_30"], sign=True)),
            ("90-day return",   lambda r: fmt_pct(r["ret_90"], sign=True)),
            ("1-year return",   lambda r: fmt_pct(r["ret_1y"], sign=True)),
        ]),
        ("SELL-SIDE", [
            ("Analyst rating",  lambda r: f"{fmt(r['analyst_mean'], 2)} (n={r['analyst_n']})"),
            ("Target mean",     lambda r: f"${fmt(r['target_mean'])}"),
            ("Upside vs target",lambda r: fmt_pct(r["upside"], sign=True)),
        ]),
        ("EARNINGS", [
            ("Beat record",     lambda r: r["beats"]),
            ("Avg beat %",      lambda r: fmt(r["avg_beat"], 1) + "%" if r["avg_beat"] is not None else "-"),
        ]),
    ]

    # Print header
    col_w = 22
    header = f"{'Metric':<22} | " + " | ".join(f"{r['ticker']:^{col_w}}" for r in rows)
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for group_name, metrics in groups:
        print(f"\n--- {group_name} " + "-" * (len(header) - len(group_name) - 5))
        for label, getter in metrics:
            vals = " | ".join(f"{getter(r):^{col_w}}" for r in rows)
            print(f"{label:<22} | {vals}")
    print()


if __name__ == "__main__":
    main()
