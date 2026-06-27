"""Per-ticker deep-dive: pull live data + cached data and emit a readable analysis.

Surfaces:
  - Snapshot: price, market cap, sector, where it trades vs 52w range
  - Valuation: P/E, fwd P/E, PEG, P/B, EV/EBITDA, P/S — flag rich/cheap
  - Growth: revenue, earnings, free cash flow trends
  - Quality: ROE, ROA, margins, debt-to-equity, current ratio
  - Earnings history: last 8 quarters of est vs actual + trend
  - Analyst: rating mean, price target, implied upside
  - Technical: trend vs 50d/200d MA, RSI(14), distance from 52w high/low
  - Recent news (top 8 headlines)

Usage:
    python analyze_ticker.py GRAB
    python analyze_ticker.py GRAB --years 3
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn, init_schema  # noqa: E402
from _fetch_data import fetch_one_ticker  # noqa: E402


def section(title: str):
    bar = "-" * 70
    print(f"\n{bar}\n  {title}\n{bar}")


def fmt_b(v):
    if v is None or pd.isna(v): return "—"
    if abs(v) >= 1e12: return f"${v/1e12:.2f}T"
    if abs(v) >= 1e9:  return f"${v/1e9:.2f}B"
    if abs(v) >= 1e6:  return f"${v/1e6:.0f}M"
    return f"${v:,.0f}"


def fmt_pct(v, sign: bool = False):
    if v is None or pd.isna(v): return "—"
    return f"{v*100:+.1f}%" if sign else f"{v*100:.1f}%"


def fmt(v, places=2):
    if v is None or pd.isna(v): return "—"
    return f"{v:.{places}f}"


def calc_rsi(closes: pd.Series, period: int = 14) -> float | None:
    if len(closes) < period + 1:
        return None
    delta = closes.diff()
    gain = (delta.where(delta > 0, 0)).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain.iloc[-1] / loss.iloc[-1] if loss.iloc[-1] not in (0, None) else None
    if rs is None: return None
    return 100 - (100 / (1 + rs))


def valuation_verdict(f: pd.Series, sector_medians: dict | None = None) -> str:
    """Quick interpretation of valuation given the values."""
    pe = f.get("trailing_pe")
    fwd = f.get("forward_pe")
    peg = f.get("peg_ratio")
    pb = f.get("price_to_book")
    bullets = []
    if pe is not None and not pd.isna(pe):
        if pe < 0: bullets.append(f"P/E negative ({pe:.1f}) → unprofitable trailing year")
        elif pe < 15: bullets.append(f"P/E low ({pe:.1f}) — value or distress signal")
        elif pe < 25: bullets.append(f"P/E moderate ({pe:.1f})")
        elif pe < 50: bullets.append(f"P/E elevated ({pe:.1f}) — growth premium priced in")
        else:        bullets.append(f"P/E very high ({pe:.1f}) — extreme growth expectations")
    if fwd is not None and not pd.isna(fwd) and pe and not pd.isna(pe) and fwd < pe:
        bullets.append(f"Forward P/E ({fwd:.1f}) < trailing — earnings expected to grow")
    if peg is not None and not pd.isna(peg) and peg > 0:
        if peg < 1.0: bullets.append(f"PEG < 1 ({peg:.2f}) — growth not fully priced in")
        elif peg > 2.0: bullets.append(f"PEG > 2 ({peg:.2f}) — paying a lot per unit of growth")
    if pb is not None and not pd.isna(pb):
        if pb < 1.5: bullets.append(f"P/B low ({pb:.1f}) — book-cheap but check ROE quality")
        elif pb > 8: bullets.append(f"P/B very high ({pb:.1f}) — asset-light or premium brand")
    return "  - " + "\n  - ".join(bullets) if bullets else "  (no clear signal)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker")
    ap.add_argument("--years", type=float, default=3.0,
                    help="Years of price history to fetch")
    ap.add_argument("--no-fetch", action="store_true",
                    help="Use cached data only, don't hit yfinance")
    args = ap.parse_args()

    init_schema()
    conn = get_conn()
    ticker = args.ticker.upper()

    if not args.no_fetch:
        print(f"Fetching live data for {ticker}...")
        try:
            r = fetch_one_ticker(conn, ticker, years=args.years, skip_news=False)
            print(f"  ok — prices+{r['prices']}, earnings+{r['earnings']}, news+{r['news']}")
        except Exception as e:
            print(f"  fetch failed: {e}\n  (falling back to cached data if any)")

    # ─── Pull cached data ───
    t_row = conn.execute("SELECT * FROM tickers WHERE ticker = ?",
                          (ticker,)).fetchone()
    if not t_row:
        sys.exit(f"No data found for {ticker}.")
    t_cols = [d[0] for d in conn.execute("PRAGMA table_info(tickers)").fetchall()]
    t = dict(zip([c[1] for c in conn.execute("PRAGMA table_info(tickers)").fetchall()], t_row))

    f = pd.read_sql("""SELECT * FROM fundamentals WHERE ticker = ?
                        ORDER BY snapshot_date DESC LIMIT 1""", conn,
                     params=(ticker,)).iloc[0]
    prices = pd.read_sql("""SELECT date, open, high, low, close, volume
                              FROM prices WHERE ticker = ? ORDER BY date""",
                          conn, params=(ticker,))
    prices["date"] = pd.to_datetime(prices["date"])
    earnings = pd.read_sql("""SELECT period_end, est_eps, actual_eps, beat_pct, revenue
                                 FROM earnings WHERE ticker = ?
                                 ORDER BY period_end DESC LIMIT 12""",
                            conn, params=(ticker,))
    news = pd.read_sql("""SELECT published, title, publisher
                              FROM news WHERE ticker = ?
                              ORDER BY published DESC LIMIT 8""",
                       conn, params=(ticker,))

    # ─── HEADER ───
    print("\n" + "=" * 70)
    print(f"  {t['name']}  ({ticker})")
    print(f"  {t['sector']} | {t['industry']} | {t['exchange']} | {t['currency']}")
    print("=" * 70)

    # ─── SNAPSHOT ───
    section("SNAPSHOT")
    cur = f["current_price"]
    high52 = f["fifty_two_week_high"]
    low52  = f["fifty_two_week_low"]
    range_pos = ((cur - low52) / (high52 - low52)) if (high52 and low52 and high52 > low52) else None
    print(f"  Price:           ${fmt(cur)}")
    print(f"  Market cap:      {fmt_b(f['market_cap'])}")
    print(f"  Enterprise val:  {fmt_b(f['enterprise_value'])}")
    print(f"  52w range:       ${fmt(low52)} -> ${fmt(high52)}  (at {fmt_pct(range_pos)} of range)")
    if f["fifty_day_avg"] is not None and f["two_hundred_day_avg"] is not None:
        vs50  = (cur / f["fifty_day_avg"] - 1) if cur and f["fifty_day_avg"] else None
        vs200 = (cur / f["two_hundred_day_avg"] - 1) if cur and f["two_hundred_day_avg"] else None
        print(f"  vs 50-day MA:    {fmt(f['fifty_day_avg'])}  ({fmt_pct(vs50, sign=True)})")
        print(f"  vs 200-day MA:   {fmt(f['two_hundred_day_avg'])}  ({fmt_pct(vs200, sign=True)})")
    print(f"  Avg volume:      {fmt(f['average_volume'], 0)}")
    print(f"  Beta:            {fmt(f['beta'], 2)}")

    # ─── VALUATION ───
    section("VALUATION")
    print(f"  Trailing P/E:    {fmt(f['trailing_pe'], 1)}")
    print(f"  Forward P/E:     {fmt(f['forward_pe'], 1)}")
    print(f"  PEG:             {fmt(f['peg_ratio'], 2)}")
    print(f"  P/B:             {fmt(f['price_to_book'], 1)}")
    print(f"  P/S:             {fmt(f['price_to_sales'], 1)}")
    print(f"  EV/EBITDA:       {fmt(f['ev_to_ebitda'], 1)}")
    print(f"  Dividend yield:  {fmt_pct(f['dividend_yield'])}")
    print()
    print("  Read:")
    print(valuation_verdict(f))

    # ─── GROWTH ───
    section("GROWTH & PROFITABILITY")
    print(f"  Revenue growth (YoY): {fmt_pct(f['revenue_growth'], sign=True)}")
    print(f"  Earnings growth:      {fmt_pct(f['earnings_growth'], sign=True)}")
    print(f"  Profit margin:        {fmt_pct(f['profit_margins'])}")
    print(f"  Operating margin:     {fmt_pct(f['operating_margins'])}")
    print(f"  Return on equity:     {fmt_pct(f['return_on_equity'])}")
    print(f"  Return on assets:     {fmt_pct(f['return_on_assets'])}")
    print(f"  Free cash flow:       {fmt_b(f['free_cash_flow'])}")
    print(f"  Debt/Equity:          {fmt(f['debt_to_equity'], 1)}")
    print(f"  Current ratio:        {fmt(f['current_ratio'], 2)}")

    # ─── EARNINGS HISTORY ───
    section("EARNINGS HISTORY (last 8 quarters)")
    if not earnings.empty:
        for _, r in earnings.head(8).iterrows():
            beat = (f"{r['beat_pct']:+.1f}%" if pd.notna(r['beat_pct']) else "—")
            est  = fmt(r["est_eps"], 2) if pd.notna(r["est_eps"]) else "—"
            act  = fmt(r["actual_eps"], 2) if pd.notna(r["actual_eps"]) else "(future)"
            print(f"  {r['period_end']}   est ${est:<6}  actual ${act:<6}  beat {beat}")
        n_beats   = sum(1 for _, r in earnings.iterrows()
                          if pd.notna(r["beat_pct"]) and r["beat_pct"] > 0)
        n_reports = earnings["actual_eps"].notna().sum()
        print(f"\n  Beat record (last {n_reports}): {n_beats}/{n_reports}")
    else:
        print("  No earnings data.")

    # ─── ANALYSTS ───
    section("ANALYST CONSENSUS")
    am = f["analyst_mean"]
    target = f["target_mean_price"]
    upside = (target / cur - 1) if (target and cur) else None
    rating_label = ("Strong Buy" if am and am < 1.7 else
                     "Buy" if am and am < 2.5 else
                     "Hold" if am and am < 3.5 else
                     "Sell" if am and am else "—")
    print(f"  # of analysts:     {f['analyst_count']}")
    print(f"  Mean rating:       {fmt(am, 2)}  ({rating_label}, 1=Buy 5=Sell)")
    print(f"  Mean target:       ${fmt(target)}    (upside {fmt_pct(upside, sign=True)})")
    print(f"  High / Low target: ${fmt(f['target_high_price'])} / ${fmt(f['target_low_price'])}")

    # ─── TECHNICAL ───
    section("TECHNICALS")
    if not prices.empty:
        rsi = calc_rsi(prices["close"], 14)
        recent = prices.tail(252)  # ~1 year of trading days
        ret_30  = (recent["close"].iloc[-1] / recent["close"].iloc[-21] - 1) if len(recent) >= 21 else None
        ret_90  = (recent["close"].iloc[-1] / recent["close"].iloc[-63] - 1) if len(recent) >= 63 else None
        ret_ytd = (recent["close"].iloc[-1] / recent["close"].iloc[0] - 1)   if len(recent) > 5 else None
        print(f"  RSI(14):              {fmt(rsi, 1)}  "
               + ("(overbought, >70)" if rsi and rsi > 70 else
                   "(oversold, <30)" if rsi and rsi < 30 else "(neutral)"))
        print(f"  30-day return:        {fmt_pct(ret_30, sign=True)}")
        print(f"  90-day return:        {fmt_pct(ret_90, sign=True)}")
        print(f"  ~YTD return:          {fmt_pct(ret_ytd, sign=True)}")

    # ─── NEWS ───
    section(f"RECENT NEWS ({len(news)} headlines)")
    for _, n in news.iterrows():
        pub = (n["publisher"] or "")[:18]
        date = (n["published"] or "")[:10]
        print(f"  {date}  [{pub:<18}]  {n['title'][:90]}")

    print()
    conn.close()


if __name__ == "__main__":
    main()
