"""Score a curated candidate list on the same criteria we used for GRAB.

For each ticker, computes:
  - VALUE   score (forward P/E, PEG, EV/EBITDA — lower is better)
  - GROWTH  score (revenue + earnings growth)
  - QUALITY score (ROE, profit margin, FCF)
  - SETUP   score (52w range position, RSI, distance from 200d MA)
  - SELL-SIDE conviction (analyst rating + n analysts + upside)
  - EARNINGS momentum (recent beat record)

Total composite is a weighted blend. Higher = more interesting setup.

Usage:
    python screener.py            # default candidate list, fetches all live
    python screener.py --no-fetch  # use cached data
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn, init_schema  # noqa: E402
from _fetch_data import fetch_one_ticker  # noqa: E402


# Curated list — themes we'd want exposure to in 2026
CANDIDATES = {
    # AI infrastructure / picks & shovels
    "VRT":  "AI Infra (data-center cooling)",
    "ANET": "AI Infra (networking)",
    "AVGO": "AI Infra (chips)",
    "TSM":  "AI Infra (foundry)",
    "MU":   "AI Infra (memory)",
    # Mega-cap quality compounders
    "META": "Mega-cap quality",
    "GOOGL":"Mega-cap quality",
    "AMZN": "Mega-cap quality",
    "MSFT": "Mega-cap quality",
    "NVDA": "AI hyperscaler",
    # Cybersecurity
    "CRWD": "Cybersecurity leader",
    "PANW": "Cybersecurity quality",
    "FTNT": "Cybersecurity value",
    "NET":  "Cybersecurity / edge",
    # Healthcare / pharma
    "LLY":  "Pharma (GLP-1)",
    "VRTX": "Pharma quality",
    "NVO":  "Pharma (GLP-1)",
    "ABBV": "Pharma value",
    # Industrial / reshoring
    "ETN":  "Electrical infrastructure",
    "CAT":  "Heavy machinery",
    "TT":   "HVAC / climate",
    "PWR":  "Utility construction",
    # Financials / quality
    "V":    "Payments compounder",
    "MA":   "Payments compounder",
    "JPM":  "Bank quality",
    "BX":   "Alt-asset manager",
    # International / EM (likely setups)
    "SE":   "SE Asia tech",
    "MELI": "LatAm e-commerce",
    "BABA": "China tech value",
    # Beaten-down quality
    "PYPL": "Fintech turnaround",
    "NKE":  "Consumer brand turnaround",
    "DIS":  "Media / parks turnaround",
    "EL":   "Beauty turnaround",
}


def collect_metrics(conn, ticker: str) -> dict | None:
    f = pd.read_sql("""SELECT * FROM fundamentals WHERE ticker = ?
                        ORDER BY snapshot_date DESC LIMIT 1""",
                     conn, params=(ticker,))
    if f.empty: return None
    f = f.iloc[0]
    t_row = conn.execute("SELECT name, sector FROM tickers WHERE ticker = ?",
                          (ticker,)).fetchone()
    prices = pd.read_sql("""SELECT close FROM prices WHERE ticker = ?
                              ORDER BY date""", conn, params=(ticker,))
    closes = prices["close"].tolist() if not prices.empty else []
    rsi = None
    if len(closes) >= 15:
        cs = pd.Series(closes)
        delta = cs.diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        if loss.iloc[-1] not in (0, None):
            rs = gain.iloc[-1] / loss.iloc[-1]
            rsi = 100 - (100 / (1 + rs))

    range_pos = None
    if (f["fifty_two_week_high"] and f["fifty_two_week_low"] and
        f["fifty_two_week_high"] > f["fifty_two_week_low"]):
        range_pos = ((f["current_price"] - f["fifty_two_week_low"]) /
                      (f["fifty_two_week_high"] - f["fifty_two_week_low"]))

    upside = ((f["target_mean_price"] / f["current_price"] - 1)
                if f["target_mean_price"] and f["current_price"] else None)

    eb = pd.read_sql("""SELECT beat_pct FROM earnings WHERE ticker = ?
                         AND actual_eps IS NOT NULL ORDER BY period_end DESC LIMIT 8""",
                      conn, params=(ticker,))
    n_beats = (eb["beat_pct"] > 0).sum() if not eb.empty else 0
    n_total = len(eb)

    return {
        "ticker":        ticker,
        "name":          (t_row[0] if t_row else ticker)[:25],
        "sector":        (t_row[1] if t_row else "")[:14],
        "price":         f["current_price"],
        "market_cap":    f["market_cap"],
        "fwd_pe":        f["forward_pe"],
        "trailing_pe":   f["trailing_pe"],
        "peg":           f["peg_ratio"],
        "ps":            f["price_to_sales"],
        "ev_ebitda":     f["ev_to_ebitda"],
        "rev_growth":    f["revenue_growth"],
        "eps_growth":    f["earnings_growth"],
        "profit_margin": f["profit_margins"],
        "roe":           f["return_on_equity"],
        "fcf":           f["free_cash_flow"],
        "range_pos":     range_pos,
        "rsi":           rsi,
        "analyst_mean":  f["analyst_mean"],
        "analyst_n":     f["analyst_count"],
        "upside":        upside,
        "n_beats":       n_beats,
        "n_total":       n_total,
    }


def score_setup(m: dict) -> dict:
    """Returns sub-scores 0-100 each + composite. Higher = better setup."""
    def s_value():
        # Lower fwd_pe + lower peg = better, capped to keep noise out
        s = 50
        if m["fwd_pe"] and m["fwd_pe"] > 0:
            s += max(-25, min(25, (25 - m["fwd_pe"])))   # 25 fwd P/E = neutral
        if m["peg"] and m["peg"] > 0:
            s += max(-15, min(15, (1.5 - m["peg"]) * 10))
        return max(0, min(100, s))

    def s_growth():
        rev = m["rev_growth"] or 0
        eps = m["eps_growth"] or 0
        return max(0, min(100, 50 + rev * 100 + eps * 50))

    def s_quality():
        s = 50
        if m["roe"]:           s += max(-25, min(30, (m["roe"] - 0.10) * 100))
        if m["profit_margin"]: s += max(-10, min(15, (m["profit_margin"] - 0.10) * 50))
        if m["fcf"] and m["fcf"] > 0: s += 5
        return max(0, min(100, s))

    def s_setup():
        # Reward being in the lower half of 52w range + neutral RSI
        s = 50
        if m["range_pos"] is not None:
            s += max(-20, min(20, (0.5 - m["range_pos"]) * 40))   # lower half = up to +20
        if m["rsi"] is not None:
            if 30 < m["rsi"] < 65: s += 10                          # not overbought
            if m["rsi"] < 30:      s += 15                          # oversold bounce
            if m["rsi"] > 75:      s -= 15                          # overbought
        return max(0, min(100, s))

    def s_sellside():
        s = 50
        if m["analyst_mean"]:
            s += max(-20, min(25, (3.0 - m["analyst_mean"]) * 15))  # 1.0=Buy is highest
        if m["analyst_n"] and m["analyst_n"] >= 10: s += 5
        if m["upside"]:        s += max(-10, min(15, m["upside"] * 30))
        return max(0, min(100, s))

    def s_earnings():
        if m["n_total"] == 0: return 50
        rate = m["n_beats"] / m["n_total"]
        return max(0, min(100, 30 + rate * 70))

    sv = s_value(); sg = s_growth(); sq = s_quality()
    ss = s_setup(); sl = s_sellside(); se = s_earnings()
    composite = (0.20*sv + 0.20*sg + 0.20*sq + 0.15*ss + 0.15*sl + 0.10*se)
    return {"value": round(sv,1), "growth": round(sg,1), "quality": round(sq,1),
             "setup": round(ss,1), "sellside": round(sl,1), "earnings": round(se,1),
             "composite": round(composite,1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    init_schema()
    conn = get_conn()

    if not args.no_fetch:
        print(f"Fetching {len(CANDIDATES)} tickers...")
        for i, t in enumerate(CANDIDATES, 1):
            try:
                fetch_one_ticker(conn, t, years=3.0, skip_news=True)
                print(f"  [{i}/{len(CANDIDATES)}] {t}")
            except Exception as e:
                print(f"  [{i}/{len(CANDIDATES)}] {t}  FAILED: {e}")
            time.sleep(0.2)
    else:
        print("Using cached data only.")

    rows = []
    for t in CANDIDATES:
        m = collect_metrics(conn, t)
        if not m: continue
        m["theme"] = CANDIDATES[t]
        m["scores"] = score_setup(m)
        rows.append(m)

    rows.sort(key=lambda r: -r["scores"]["composite"])

    print(f"\n{'rank':>4}  {'ticker':<6} {'name':<26}{'theme':<26}{'price':>8}  "
           f"{'fwd P/E':>8}  {'PEG':>5}  {'rev gr':>7}  {'ROE':>6}  {'rng%':>6}  "
           f"{'rsi':>5}  {'targ+':>6}  {'beats':>6}  {'V':>4}{'G':>4}{'Q':>4}{'S':>4}{'A':>4}{'E':>4}  {'comp':>6}")
    print("-" * 180)
    for i, r in enumerate(rows[:args.top], 1):
        s = r["scores"]
        print(f"{i:>4}  {r['ticker']:<6} {r['name']:<26}{r['theme'][:25]:<26}"
               f"{r['price']:>8.2f}  "
               f"{r['fwd_pe'] or 0:>8.1f}  "
               f"{r['peg'] or 0:>5.2f}  "
               f"{(r['rev_growth'] or 0)*100:>+6.1f}%  "
               f"{(r['roe'] or 0)*100:>+5.1f}%  "
               f"{(r['range_pos'] or 0)*100:>5.1f}%  "
               f"{r['rsi'] or 0:>5.1f}  "
               f"{(r['upside'] or 0)*100:>+5.1f}%  "
               f"{r['n_beats']}/{r['n_total']:<3} "
               f"{s['value']:>4.0f}{s['growth']:>4.0f}{s['quality']:>4.0f}{s['setup']:>4.0f}{s['sellside']:>4.0f}{s['earnings']:>4.0f}  "
               f"{s['composite']:>6.1f}")
    print()


if __name__ == "__main__":
    main()
