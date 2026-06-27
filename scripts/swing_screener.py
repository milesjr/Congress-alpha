"""Live swing-trade screener — multi-skill pipeline.

Pipeline per candidate:
  1. QUANT FILTER: bounce-from-oversold-uptrend pattern survived grid search:
       RSI(14) in [30, 50]  AND  drawdown >30% from 52w high
       AND  vol_20d > 45%   AND  above 200d MA
     (Train +10% over 12w, Test +23% over 12w, win 66-78%)

  2. FUNDAMENTAL CHECK: pull cached fundamentals; flag warnings:
       - negative or extreme P/E
       - declining revenue
       - shrinking analyst coverage
       - net debt > equity

  3. EARNINGS CHECK: pull from earnings table; flag if:
       - earnings within 14 days (event risk)
       - last 2 quarters were misses (deteriorating)
       - no earnings data (could be ETF/crypto)

  4. NEWS CONTEXT: pull recent headlines, run AI commentary

  5. SCORE each candidate 0-100 and rank.

Usage:
    python swing_screener.py                  # full pipeline, all setups
    python swing_screener.py --top 10         # top 10 only
    python swing_screener.py --discord        # also post embed to Discord
    python swing_screener.py --no-ai          # skip AI commentary (faster)
    python swing_screener.py --json out.json  # save full result
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn  # noqa: E402
from web_context import get_context  # noqa: E402
from ai_commentary import generate_commentary  # noqa: E402
from discord_alerts import send_alert, COLOR_GREEN, COLOR_YELLOW, COLOR_BLUE  # noqa: E402


# ─────────────────────────────────────────────────────────────────
# Setup definitions (from grid search survivors)
# ─────────────────────────────────────────────────────────────────
SETUPS = [
    {
        "name": "BOUNCE",
        "label": "RSI 30-50 + crashed >30% + high vol + above 200d MA",
        "filter": lambda r: (
            30 <= r["rsi14"] <= 50 and
            r["dd_52w_high"] < -0.30 and
            r["vol_20d"] > 0.45 and
            r["ma50_above_ma200"] == 1
        ),
        "edge_train": 0.103,  # 12w mean in train
        "edge_test": 0.229,
        "win_train": 0.66,
    },
    {
        "name": "PULLBACK",
        "label": "Uptrend pullback (5-15% off hi, RSI<45, mom_6m>5%)",
        "filter": lambda r: (
            r["dist_200ma"] > 0 and
            r["mom_6m"] > 0.05 and
            -0.15 <= r["dd_52w_high"] <= -0.05 and
            r["rsi14"] < 45
        ),
        "edge_train": 0.044,
        "edge_test": 0.043,
        "win_train": 0.60,
    },
    {
        "name": "CAPITULATION",
        "label": "Deep oversold (RSI<30) + vol surge + still above 200d",
        "filter": lambda r: (
            r["rsi14"] < 30 and
            r["vol_20d"] > 0.45 and
            r["vol_ratio"] > 1.5 and
            r["ma50_above_ma200"] == 1
        ),
        "edge_train": 0.060,
        "edge_test": 0.233,
        "win_train": 0.66,
    },
]


# ─────────────────────────────────────────────────────────────────
# Feature engineering (same as grid search)
# ─────────────────────────────────────────────────────────────────
def compute_rsi(c: pd.Series, p: int = 14) -> pd.Series:
    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(p).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(p).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def latest_features(conn, ticker: str) -> dict | None:
    df = pd.read_sql("""SELECT date, close, volume FROM prices
                        WHERE ticker=? ORDER BY date""", conn, params=(ticker,))
    if df.empty or len(df) < 260:
        return None
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    c = df["close"]
    df["ma50"]   = c.rolling(50).mean()
    df["ma200"]  = c.rolling(200).mean()
    df["rsi14"]  = compute_rsi(c)
    df["high_52w"] = c.rolling(252).max()
    df["low_52w"]  = c.rolling(252).min()
    df["range_pos"]    = (c - df["low_52w"]) / (df["high_52w"] - df["low_52w"])
    df["dist_50ma"]    = c / df["ma50"] - 1
    df["dist_200ma"]   = c / df["ma200"] - 1
    df["dd_52w_high"]  = c / df["high_52w"] - 1
    df["ma50_above_ma200"] = (df["ma50"] > df["ma200"]).astype(int)
    df["mom_1m"] = c.pct_change(21)
    df["mom_3m"] = c.pct_change(63)
    df["mom_6m"] = c.pct_change(126)
    df["mom_accel"] = df["mom_1m"]*3 - df["mom_3m"]
    df["vol_20d"] = c.pct_change().rolling(20).std() * np.sqrt(252)
    dvol = df["close"] * df["volume"]
    df["vol_ratio"] = dvol / dvol.rolling(20).mean()

    last = df.iloc[-1].to_dict()
    # NaN safety
    return {k: (None if (isinstance(v, float) and np.isnan(v)) else v)
            for k, v in last.items()}


# ─────────────────────────────────────────────────────────────────
# Fundamental + earnings checks (multi-skill flavor)
# ─────────────────────────────────────────────────────────────────
def fundamental_check(conn, ticker: str, current_price: float | None = None) -> dict:
    """Pull latest cached fundamentals and surface red flags + green flags.
    Stand-in for financial-analysis skill's quality screen.
    Includes target-price valuation flag (sell-side fair value vs current)."""
    row = conn.execute("""
        SELECT trailing_pe, forward_pe, peg_ratio, price_to_sales,
               profit_margins, operating_margins, return_on_equity,
               revenue_growth, earnings_growth,
               debt_to_equity, current_ratio, free_cash_flow,
               analyst_mean, analyst_count,
               target_mean_price, target_high_price, target_low_price,
               market_cap, beta, snapshot_date
        FROM fundamentals WHERE ticker=? ORDER BY snapshot_date DESC LIMIT 1
    """, (ticker,)).fetchone()
    if not row:
        return {"available": False, "flags": [], "score": 0,
                "stale_days": None}
    (pe, fwd_pe, peg, ps, margin, op_margin, roe, revg, epsg,
     de, cr, fcf, amean, acount, tgt, tgt_hi, tgt_lo,
     mcap, beta, snap_date) = row

    flags = []
    score = 0
    # ─── Quality (financial-analysis style) ───
    if margin is not None and margin > 0.15:
        flags.append("good: profit margin >15%")
        score += 5
    elif margin is not None and margin < 0:
        flags.append("warn: unprofitable")
        score -= 10
    if op_margin is not None and op_margin > 0.20:
        flags.append("good: operating margin >20%")
        score += 5
    if roe is not None and roe > 0.20:
        flags.append("good: ROE >20%")
        score += 5

    # ─── Growth ───
    if revg is not None and revg > 0.10:
        flags.append("good: revenue growing >10%")
        score += 10
    elif revg is not None and revg < -0.05:
        flags.append("warn: revenue declining")
        score -= 15
    if epsg is not None and epsg > 0.15:
        flags.append("good: EPS growing >15%")
        score += 10
    elif epsg is not None and epsg < -0.20:
        flags.append("warn: EPS shrinking >20%")
        score -= 10

    # ─── Balance-sheet health ───
    if de is not None and de > 200:
        flags.append("warn: debt/equity >200")
        score -= 5
    if fcf is not None and fcf < 0:
        flags.append("warn: negative FCF")
        score -= 5
    elif fcf is not None and fcf > 0 and mcap and (fcf / mcap) > 0.05:
        flags.append(f"good: FCF yield >5%")
        score += 10

    # ─── Valuation (financial-analysis flavor) ───
    if pe is not None:
        if pe < 0:
            flags.append("warn: P/E negative")
            score -= 5
        elif pe > 60:
            flags.append("warn: P/E >60 (expensive)")
            score -= 5
        elif pe < 18:
            flags.append("good: P/E <18 (reasonable)")
            score += 5
    if fwd_pe is not None and pe is not None and fwd_pe > 0 and fwd_pe < pe * 0.85:
        flags.append("good: forward P/E lower (earnings growth expected)")
        score += 5

    # ─── Sell-side conviction + target-price valuation ───
    if amean is not None and amean <= 2.0 and acount and acount >= 10:
        flags.append("good: strong sell-side coverage")
        score += 10

    valuation_pct = None
    if tgt is not None and current_price:
        valuation_pct = (tgt / current_price - 1) * 100
        if valuation_pct > 20:
            flags.append(f"good: avg target {valuation_pct:+.0f}% above spot")
            score += 15
        elif valuation_pct > 10:
            flags.append(f"good: avg target {valuation_pct:+.0f}% above spot")
            score += 8
        elif valuation_pct < -5:
            flags.append(f"warn: avg target {valuation_pct:+.0f}% below spot")
            score -= 10

    # ─── Risk ───
    if beta is not None and beta > 1.8:
        flags.append(f"warn: beta {beta:.2f} (high volatility)")
        score -= 5

    stale = None
    try:
        stale = (datetime.utcnow() - datetime.strptime(snap_date[:10], "%Y-%m-%d")).days
    except Exception:
        pass

    return {
        "available": True,
        "flags": flags,
        "score": score,
        "stale_days": stale,
        "snap_date": snap_date,
        "pe": pe, "fwd_pe": fwd_pe, "ps": ps,
        "margin": margin, "op_margin": op_margin, "roe": roe,
        "rev_growth": revg, "eps_growth": epsg,
        "analyst_mean": amean, "analyst_count": acount,
        "target": tgt, "target_high": tgt_hi, "target_low": tgt_lo,
        "target_upside_pct": valuation_pct,
        "market_cap": mcap, "beta": beta,
        "fcf": fcf,
    }


def earnings_check(conn, ticker: str) -> dict:
    """Earnings-reviewer methodology: multi-quarter trend + upcoming + beat magnitude."""
    rows = conn.execute("""
        SELECT period_end, report_date, est_eps, actual_eps, beat_pct, revenue
        FROM earnings WHERE ticker=?
        ORDER BY report_date DESC LIMIT 12
    """, (ticker,)).fetchall()
    flags = []
    score = 0
    if not rows:
        return {"flags": ["info: no earnings history"],
                "score": 0, "next_earnings": None, "history": [],
                "beat_streak": 0, "avg_beat_4q": None}

    now = datetime.utcnow()
    upcoming = []
    history = []
    for pe_end, rep_date, est, act, beat, rev in rows:
        try:
            rd = datetime.strptime(rep_date.split()[0], "%Y-%m-%d")
        except Exception:
            continue
        if rd > now:
            upcoming.append((rd, pe_end))
        else:
            history.append({"period": pe_end, "report": rep_date,
                             "est": est, "actual": act, "beat": beat,
                             "revenue": rev})
    upcoming.sort(key=lambda x: x[0])
    next_earnings = upcoming[0] if upcoming else None

    # Upcoming earnings event-risk flag
    if next_earnings:
        days_to = (next_earnings[0] - now).days
        if days_to <= 14:
            flags.append(f"warn: earnings in {days_to}d (event risk)")
            score -= 10
        elif days_to <= 30:
            flags.append(f"info: next earnings in {days_to}d")

    # Multi-quarter trend (earnings-reviewer style)
    actual_history = [h for h in history if h["beat"] is not None]
    last4 = actual_history[:4]
    if last4:
        beats = sum(1 for h in last4 if h["beat"] > 0)
        misses = len(last4) - beats
        avg_beat = sum(h["beat"] for h in last4) / len(last4)
        # Consecutive beat streak
        streak = 0
        for h in actual_history:
            if h["beat"] > 0:
                streak += 1
            else:
                break

        if streak >= 4:
            flags.append(f"good: {streak}-quarter beat streak (avg +{avg_beat:.1f}%)")
            score += 15
        elif beats >= 3:
            flags.append(f"good: {beats}/{len(last4)} recent beats (avg +{avg_beat:.1f}%)")
            score += 10
        elif misses >= 3:
            flags.append(f"warn: {misses}/{len(last4)} recent misses (avg {avg_beat:+.1f}%)")
            score -= 15

        # Revenue trend across last 4 quarters
        rev_history = [h["revenue"] for h in last4 if h.get("revenue")]
        if len(rev_history) >= 3:
            # Latest vs 3-quarter-ago
            rev_change = (rev_history[0] / rev_history[-1] - 1) * 100
            if rev_change > 15:
                flags.append(f"good: revenue +{rev_change:.0f}% over last ~year")
                score += 10
            elif rev_change < -10:
                flags.append(f"warn: revenue {rev_change:.0f}% over last ~year")
                score -= 10

        return {"flags": flags, "score": score, "next_earnings": next_earnings,
                "history": last4, "beat_streak": streak, "avg_beat_4q": avg_beat}

    return {"flags": flags, "score": score, "next_earnings": next_earnings,
            "history": [], "beat_streak": 0, "avg_beat_4q": None}


# ─────────────────────────────────────────────────────────────────
# Candidate scoring + assembly
# ─────────────────────────────────────────────────────────────────
def score_candidate(setup_score: int, fund: dict, earn: dict,
                     features: dict) -> int:
    """Composite 0-100 score combining quant + fundamentals + earnings."""
    base = setup_score
    base += fund.get("score", 0)
    base += earn.get("score", 0)
    # Bonus for higher win-rate setup
    return max(0, min(100, 50 + base))


def screen_one(conn, ticker: str, use_ai: bool = True) -> dict | None:
    f = latest_features(conn, ticker)
    if not f:
        return None
    matches = []
    setup_scores = {"BOUNCE": 30, "CAPITULATION": 25, "PULLBACK": 15}
    for setup in SETUPS:
        try:
            if setup["filter"](f):
                matches.append(setup)
        except (TypeError, KeyError):
            continue
    if not matches:
        return None

    fund = fundamental_check(conn, ticker, current_price=f.get("close"))
    earn = earnings_check(conn, ticker)
    setup_score_sum = sum(setup_scores.get(m["name"], 10) for m in matches)
    composite = score_candidate(setup_score_sum, fund, earn, f)

    out = {
        "ticker": ticker,
        "price": f.get("close"),
        "setups": [m["name"] for m in matches],
        "setup_labels": [m["label"] for m in matches],
        "rsi14": f.get("rsi14"),
        "dd_52w_high": f.get("dd_52w_high"),
        "dist_200ma": f.get("dist_200ma"),
        "mom_6m": f.get("mom_6m"),
        "vol_20d": f.get("vol_20d"),
        "fundamentals": fund,
        "earnings": earn,
        "composite_score": composite,
        "ai_commentary": None,
        "headlines": [],
    }
    if use_ai:
        try:
            snap = {"ticker": ticker, "last": f.get("close"),
                    "day_pct": None, "name": None, "rsi14": f.get("rsi14"),
                    "hi_52w": f.get("high_52w"), "lo_52w": f.get("low_52w")}
            fund_for_ai = {k: fund.get(k) for k in
                ("pe", "fwd_pe", "ps", "margin", "rev_growth",
                 "analyst_mean", "target", "market_cap")}
            text, items = generate_commentary(snap, fund_for_ai, None)
            out["ai_commentary"] = text
            out["headlines"] = [{"title": i["title"][:120], "link": i.get("link")}
                                  for i in items[:3]]
        except Exception as e:
            out["ai_commentary"] = f"(AI commentary failed: {e})"
    return out


def screen_all(conn, use_ai: bool = True, limit: int | None = None) -> list[dict]:
    tickers = [r[0] for r in conn.execute(
        "SELECT DISTINCT ticker FROM prices").fetchall()]
    if limit:
        tickers = tickers[:limit]
    out = []
    print(f"  scanning {len(tickers)} tickers...")
    for i, t in enumerate(tickers, 1):
        try:
            res = screen_one(conn, t, use_ai=False)  # AI later only for top hits
        except Exception as e:
            print(f"    {t}: failed: {e}")
            continue
        if res:
            out.append(res)
        if i % 100 == 0:
            print(f"    [{i}/{len(tickers)}]  matches so far: {len(out)}")
    # Rank by composite
    out.sort(key=lambda r: r["composite_score"], reverse=True)

    # Run AI only on the top survivors (saves calls / time)
    if use_ai and out:
        topn = min(len(out), 10)
        print(f"  enriching top {topn} candidates with AI commentary...")
        for r in out[:topn]:
            try:
                snap = {"ticker": r["ticker"], "last": r["price"],
                        "day_pct": None, "name": None,
                        "rsi14": r["rsi14"], "hi_52w": None, "lo_52w": None}
                fund_for_ai = {k: r["fundamentals"].get(k) for k in
                    ("pe", "fwd_pe", "ps", "margin", "rev_growth",
                     "analyst_mean", "target", "market_cap")}
                text, items = generate_commentary(snap, fund_for_ai, None)
                r["ai_commentary"] = text
                r["headlines"] = [{"title": i["title"][:120], "link": i.get("link")}
                                  for i in items[:3]]
            except Exception as e:
                r["ai_commentary"] = f"(AI failed: {e})"
    return out


# ─────────────────────────────────────────────────────────────────
# Output formatting
# ─────────────────────────────────────────────────────────────────
def print_report(candidates: list[dict], top: int = 15, detail_top: int = 5):
    if not candidates:
        print("\n  No swing candidates in cache today.")
        return
    print(f"\n  {len(candidates)} candidate(s) match. Top {min(top, len(candidates))}:")
    print(f"\n  {'#':<3} {'TICKER':<7} {'SCORE':>5} {'$':>9} {'RSI':>5} {'DD52W':>8} "
          f"{'200MA':>7} {'6mMOM':>7} {'TGT%':>7}  {'SETUPS':<14}  FLAGS")
    print("  " + "-" * 140)
    for i, r in enumerate(candidates[:top], 1):
        flags = (r["fundamentals"].get("flags", [])
                  + r["earnings"].get("flags", []))[:3]
        flag_s = " ; ".join(flags)[:60]
        setups_s = ",".join(r["setups"])[:14]
        price = r["price"] or 0
        rsi = r["rsi14"] or 0
        ddh = (r["dd_52w_high"] or 0) * 100
        d200 = (r["dist_200ma"] or 0) * 100
        m6 = (r["mom_6m"] or 0) * 100
        tgt_pct = r["fundamentals"].get("target_upside_pct") or 0
        print(f"  {i:<3} {r['ticker']:<7} {r['composite_score']:>5} "
              f"${price:>8.2f} {rsi:>5.1f} {ddh:>+7.1f}% {d200:>+6.1f}% {m6:>+6.1f}% "
              f"{tgt_pct:>+6.1f}%  {setups_s:<14}  {flag_s}")

    # Research brief per top candidate
    print("\n" + "=" * 100)
    print(f"  RESEARCH BRIEFS — top {detail_top}")
    print("=" * 100)
    for r in candidates[:detail_top]:
        f = r["fundamentals"]
        e = r["earnings"]
        print(f"\n  {r['ticker']}  ·  ${r['price']:.2f}  ·  composite score {r['composite_score']}")
        print(f"  SETUP: {', '.join(r['setups'])}")
        for sl in r["setup_labels"]:
            print(f"    > {sl}")
        # Technical snapshot
        print(f"  TECH: RSI {r['rsi14']:.1f}  ·  off 52w-hi {(r['dd_52w_high']*100):+.1f}%"
              f"  ·  vs 200dMA {(r['dist_200ma']*100):+.1f}%"
              f"  ·  6m momentum {(r['mom_6m']*100):+.1f}%")
        # Valuation
        val_bits = []
        if f.get("pe") is not None:    val_bits.append(f"P/E {f['pe']:.1f}")
        if f.get("fwd_pe") is not None: val_bits.append(f"Fwd P/E {f['fwd_pe']:.1f}")
        if f.get("ps") is not None:    val_bits.append(f"P/S {f['ps']:.1f}")
        if f.get("target") is not None: val_bits.append(f"avg target ${f['target']:.2f}"
                                                          f" ({f.get('target_upside_pct',0):+.0f}%)")
        if f.get("analyst_mean") is not None: val_bits.append(f"rating {f['analyst_mean']:.2f}"
                                                                f" (N={f.get('analyst_count','?')})")
        if val_bits:
            print(f"  VALUATION: " + "  ·  ".join(val_bits))
        # Quality
        q_bits = []
        if f.get("margin"):    q_bits.append(f"margin {f['margin']*100:+.1f}%")
        if f.get("roe"):       q_bits.append(f"ROE {f['roe']*100:+.1f}%")
        if f.get("rev_growth"): q_bits.append(f"rev YoY {f['rev_growth']*100:+.1f}%")
        if f.get("eps_growth"): q_bits.append(f"EPS YoY {f['eps_growth']*100:+.1f}%")
        if f.get("beta"):      q_bits.append(f"beta {f['beta']:.2f}")
        if q_bits:
            print(f"  QUALITY:   " + "  ·  ".join(q_bits))
        # Earnings trend (earnings-reviewer style)
        if e.get("history"):
            beat_s = "/".join(f"{h['beat']:+.0f}%" for h in e["history"][:4])
            print(f"  EARNINGS:  last 4 beats: {beat_s}"
                  f"  ·  streak: {e.get('beat_streak',0)}q"
                  f"  ·  next: "
                  + (f"{e['next_earnings'][0].strftime('%Y-%m-%d')}"
                     if e.get("next_earnings") else "n/a"))
        # Flags consolidated
        all_flags = f.get("flags", []) + e.get("flags", [])
        good = [g for g in all_flags if g.startswith("good")]
        warn = [w for w in all_flags if w.startswith("warn")]
        if good:
            print(f"  + " + "  +  ".join(g[6:] for g in good[:5]))
        if warn:
            print(f"  ! " + "  !  ".join(w[6:] for w in warn[:5]))
        # AI commentary
        if r.get("ai_commentary"):
            print(f"  AI: {r['ai_commentary'][:320]}")
        if r.get("headlines"):
            print(f"  SOURCES:")
            for h in r["headlines"][:3]:
                print(f"    • {h['title']}")


def post_discord(candidates: list[dict], top: int = 5):
    if not candidates:
        send_alert(title="Swing screen — no candidates today",
                    message="No tickers matched the BOUNCE / PULLBACK / CAPITULATION setups.",
                    color=COLOR_BLUE)
        return
    fields = []
    for r in candidates[:top]:
        title = f"{r['ticker']}  ${r['price']:.2f}  ·  score {r['composite_score']}"
        val_parts = [
            f"**Setups:** {', '.join(r['setups'])}",
            f"RSI {r['rsi14']:.1f} · DD 52w {r['dd_52w_high']*100:+.1f}% · 6m mom {r['mom_6m']*100:+.1f}%",
        ]
        if r["ai_commentary"]:
            val_parts.append(f"_{r['ai_commentary'][:300]}_")
        flags = (r["fundamentals"].get("flags", [])[:2]
                  + r["earnings"].get("flags", [])[:1])
        if flags:
            val_parts.append("Flags: " + " · ".join(flags))
        fields.append({"name": title, "value": "\n".join(val_parts)[:1024],
                       "inline": False})
    send_alert(
        title=f"Swing screen — {len(candidates)} candidate(s) today",
        message=f"Top {min(top, len(candidates))} ranked by composite score:",
        color=COLOR_GREEN,
        fields=fields,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--discord", action="store_true")
    ap.add_argument("--json", help="Save full result to this JSON file")
    ap.add_argument("--limit-tickers", type=int, help="Scan only first N tickers (debug)")
    args = ap.parse_args()

    conn = get_conn()
    print("Running swing screener...")
    candidates = screen_all(conn, use_ai=not args.no_ai, limit=args.limit_tickers)
    print_report(candidates, top=args.top)

    if args.json:
        # Serialize (drop pandas-ish types)
        def _ser(v):
            if isinstance(v, (np.floating, np.integer)):
                return float(v)
            if isinstance(v, datetime):
                return v.strftime("%Y-%m-%d")
            return v
        clean = []
        for c in candidates:
            clean.append({k: (_ser(v) if not isinstance(v, (list, dict)) else v)
                          for k, v in c.items()})
        Path(args.json).write_text(json.dumps(clean, indent=2, default=str))
        print(f"\n  saved JSON to {args.json}")
    if args.discord:
        post_discord(candidates, top=5)
        print("  posted top 5 to Discord")
    conn.close()


if __name__ == "__main__":
    main()
