"""Portfolio monitor — polls live data and fires Discord alerts when rules trigger.

Run modes:
  python monitor.py --once                       # single pass, useful for cron / Task Scheduler
  python monitor.py --loop --interval 300        # poll every 5 minutes
  python monitor.py --once --dry-run             # don't actually POST to Discord
  python monitor.py --summary                    # always-send daily summary embed
  python monitor.py --rules-default              # seed sensible default rules (idempotent)

Alert kinds supported:
  price_pct_day    — daily % change vs prior close  (threshold = %, direction='above'/'below')
  pnl_pct          — running P/L %                  (threshold = %, direction='above'/'below')
  hi_52w / lo_52w  — touched 52-week high/low
  rsi_low / rsi_high — RSI extreme touched (default 14d, thresholds default 30/70)
  earnings_beat / earnings_miss — new earnings row vs estimate
  earnings_today   — scheduled earnings within next 24h

Rules can be ticker-specific or '*' to apply to every portfolio holding.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn, init_schema  # noqa: E402
from discord_alerts import (  # noqa: E402
    send_alert, COLOR_GREEN, COLOR_RED, COLOR_BLUE, COLOR_YELLOW, COLOR_PURPLE
)
from ai_commentary import generate_commentary  # noqa: E402
from politicians import get_new_portfolio_trades_since  # noqa: E402
from politician_backtest import (  # noqa: E402
    POLITICIAN_COMMITTEES, COMMITTEE_SECTORS,
    jurisdiction_sectors, trade_sector,
    classify_pol_trade,
)
from portfolio import add as portfolio_add, remove as portfolio_remove  # noqa: E402

import yfinance as yf  # noqa: E402

# ─────────────────────────────────────────────────────────────────
# Default rule presets
# ─────────────────────────────────────────────────────────────────
DEFAULT_RULES = [
    # ticker, kind, threshold, direction, cooldown_min, notes
    ("*", "price_pct_day", 5.0,  "above", 240, "Up >=5% intraday"),
    ("*", "price_pct_day", -5.0, "below", 240, "Down <=-5% intraday"),
    ("*", "pnl_pct",       25.0, "above", 1440, "Position up 25%+"),
    ("*", "pnl_pct",      -15.0, "below", 1440, "Position down 15%+"),
    ("*", "hi_52w",        None, None,    1440, "Touched 52-week high"),
    ("*", "lo_52w",        None, None,    1440, "Touched 52-week low"),
    ("*", "rsi_low",       30.0, "below", 720,  "RSI(14) oversold"),
    ("*", "rsi_high",      70.0, "above", 720,  "RSI(14) overbought"),
    ("*", "earnings_beat", 0.0,  "above", 1440, "Reported EPS beat estimate"),
    ("*", "earnings_miss", 0.0,  "below", 1440, "Reported EPS missed estimate"),
    ("*", "earnings_today", None, None,   1440, "Earnings scheduled within 24h"),
    ("*", "politician_trade", None, None, 60,   "Politician traded a portfolio ticker"),
    ("*", "pol_committee_buy", None, None, 60,
     "Tracked politician BOUGHT a stock in their committee oversight sector "
     "(bullish — includes call options & sold puts)"),
    ("*", "pol_committee_sell", None, None, 60,
     "Tracked politician SOLD a stock they oversee "
     "(profit-taking / risk-off — includes sold calls)"),
    ("*", "pol_committee_short", None, None, 60,
     "Tracked politician SHORTED a stock they oversee "
     "(bearish bet — includes bought puts)"),
]


def seed_default_rules(conn):
    inserted = 0
    for tk, kind, thr, dirn, cd, note in DEFAULT_RULES:
        # avoid duplicate seeds: only insert if no rule with same (ticker, kind, threshold, direction)
        existing = conn.execute("""
            SELECT 1 FROM alert_rules
            WHERE ticker=? AND kind=? AND IFNULL(threshold,-9999)=IFNULL(?,-9999)
              AND IFNULL(direction,'')=IFNULL(?,'')
            LIMIT 1
        """, (tk, kind, thr, dirn)).fetchone()
        if existing:
            continue
        conn.execute("""
            INSERT INTO alert_rules (ticker, kind, threshold, direction, cooldown_min, notes)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (tk, kind, thr, dirn, cd, note))
        inserted += 1
    conn.commit()
    print(f"  seeded {inserted} new default rule(s)")


# ─────────────────────────────────────────────────────────────────
# Live data fetch (lightweight — separate from the heavy _fetch_data.py)
# ─────────────────────────────────────────────────────────────────
FUNDAMENTAL_KEYS = [
    "trailingPE", "forwardPE", "pegRatio", "priceToBook",
    "priceToSalesTrailing12Months", "enterpriseToEbitda", "marketCap",
    "profitMargins", "operatingMargins", "returnOnEquity",
    "revenueGrowth", "earningsGrowth", "beta",
    "recommendationMean", "numberOfAnalystOpinions",
    "targetMeanPrice", "targetHighPrice", "targetLowPrice",
    "dividendYield", "freeCashflow",
]


def fetch_snapshot(ticker: str) -> dict:
    """Quick live snapshot. Falls back gracefully if any field missing."""
    t = yf.Ticker(ticker)
    info = {}
    try:
        info = t.fast_info or {}
        info = dict(info)  # FastInfo -> dict-like
    except Exception:
        pass
    try:
        full = t.info or {}
    except Exception:
        full = {}

    # Get last 30 trading days for RSI / 52-week context
    hist = pd.DataFrame()
    try:
        hist = t.history(period="60d", auto_adjust=False)
    except Exception:
        pass

    last_close = info.get("last_price") or info.get("lastPrice") or full.get("currentPrice")
    prev_close = info.get("previous_close") or info.get("previousClose") or full.get("previousClose")
    hi_52 = info.get("year_high") or full.get("fiftyTwoWeekHigh")
    lo_52 = info.get("year_low") or full.get("fiftyTwoWeekLow")

    rsi = None
    if not hist.empty and len(hist) >= 15:
        delta = hist["Close"].diff()
        up = delta.clip(lower=0).rolling(14).mean()
        dn = (-delta.clip(upper=0)).rolling(14).mean()
        rs = up / dn.replace(0, 1e-9)
        rsi = float(100 - 100 / (1 + rs.iloc[-1]))

    fundamentals = {}
    # snake_case mapping for our DB-style keys used downstream
    key_map = {
        "trailingPE": "trailing_pe", "forwardPE": "forward_pe",
        "pegRatio": "peg_ratio", "priceToBook": "price_to_book",
        "priceToSalesTrailing12Months": "price_to_sales",
        "enterpriseToEbitda": "ev_to_ebitda", "marketCap": "market_cap",
        "profitMargins": "profit_margins", "operatingMargins": "operating_margins",
        "returnOnEquity": "return_on_equity",
        "revenueGrowth": "revenue_growth", "earningsGrowth": "earnings_growth",
        "beta": "beta", "recommendationMean": "analyst_mean",
        "numberOfAnalystOpinions": "analyst_count",
        "targetMeanPrice": "target_mean_price",
        "targetHighPrice": "target_high_price",
        "targetLowPrice": "target_low_price",
        "dividendYield": "dividend_yield", "freeCashflow": "free_cash_flow",
    }
    for k in FUNDAMENTAL_KEYS:
        v = full.get(k)
        if v is not None:
            fundamentals[key_map[k]] = v

    return {
        "ticker": ticker,
        "last": float(last_close) if last_close else None,
        "prev_close": float(prev_close) if prev_close else None,
        "day_pct": ((last_close / prev_close - 1) * 100) if (last_close and prev_close) else None,
        "hi_52w": float(hi_52) if hi_52 else None,
        "lo_52w": float(lo_52) if lo_52 else None,
        "rsi14": rsi,
        "name": full.get("shortName") or full.get("longName"),
        "fundamentals": fundamentals,
    }


def fundamentals_summary_fields(fund: dict) -> list[dict]:
    """Compact set of valuation/quality fields for every Discord embed."""
    out = []
    if not fund:
        return out
    if (mc := fund.get("market_cap")) is not None:
        out.append({"name": "Mkt cap",
                    "value": f"${mc/1e9:.1f}B" if mc < 1e12 else f"${mc/1e12:.2f}T",
                    "inline": True})
    for key, label, fmt in [
        ("trailing_pe", "P/E",       "{:.1f}"),
        ("forward_pe",  "Fwd P/E",   "{:.1f}"),
        ("price_to_sales", "P/S",    "{:.1f}"),
        ("ev_to_ebitda", "EV/EBITDA", "{:.1f}"),
        ("beta", "Beta",             "{:.2f}"),
        ("revenue_growth", "Rev YoY", "{:+.1%}"),
        ("earnings_growth", "EPS YoY","{:+.1%}"),
        ("target_mean_price", "Avg target", "${:.2f}"),
        ("analyst_mean", "Rating (1=buy)", "{:.2f}"),
    ]:
        v = fund.get(key)
        if v is None:
            continue
        try:
            out.append({"name": label, "value": fmt.format(v), "inline": True})
        except Exception:
            continue
    return out


def fetch_earnings_dates(ticker: str) -> pd.DataFrame | None:
    try:
        ed = yf.Ticker(ticker).earnings_dates
        if ed is not None and not ed.empty:
            return ed
    except Exception:
        return None
    return None


# ─────────────────────────────────────────────────────────────────
# Dedup
# ─────────────────────────────────────────────────────────────────
def recently_fired(conn, rule_id, ticker, kind, cooldown_min) -> bool:
    cutoff = datetime.utcnow() - timedelta(minutes=cooldown_min or 0)
    row = conn.execute("""
        SELECT 1 FROM alerts_sent
        WHERE ticker=? AND kind=? AND fired_at >= ?
        LIMIT 1
    """, (ticker, kind, cutoff.strftime("%Y-%m-%d %H:%M:%S"))).fetchone()
    return row is not None


def record_fire(conn, rule_id, ticker, kind, payload: dict):
    conn.execute("""
        INSERT INTO alerts_sent (rule_id, ticker, kind, payload)
        VALUES (?, ?, ?, ?)
    """, (rule_id, ticker, kind, json.dumps(payload)))
    conn.commit()


# ─────────────────────────────────────────────────────────────────
# Rule evaluators — return (should_fire, title, message, color, fields) or None
# ─────────────────────────────────────────────────────────────────
def eval_price_pct_day(snap, pos, rule):
    pct = snap.get("day_pct")
    if pct is None:
        return None
    thr, dirn = rule["threshold"], rule["direction"]
    hit = (dirn == "above" and pct >= thr) or (dirn == "below" and pct <= thr)
    if not hit:
        return None
    color = COLOR_GREEN if pct > 0 else COLOR_RED
    return {
        "title": f"{snap['ticker']} — intraday {pct:+.2f}%",
        "message": f"{snap.get('name') or snap['ticker']} is "
                   f"{'up' if pct > 0 else 'down'} {abs(pct):.2f}% today.",
        "color": color,
        "fields": [
            {"name": "Last", "value": f"${snap['last']:.2f}", "inline": True},
            {"name": "Prev close", "value": f"${snap['prev_close']:.2f}", "inline": True},
            {"name": "Day %", "value": f"{pct:+.2f}%", "inline": True},
        ],
    }


def eval_pnl_pct(snap, pos, rule):
    if not pos or not pos.get("cost_basis"):
        return None
    pct = (snap["last"] / pos["cost_basis"] - 1) * 100
    thr, dirn = rule["threshold"], rule["direction"]
    hit = (dirn == "above" and pct >= thr) or (dirn == "below" and pct <= thr)
    if not hit:
        return None
    mkt = pos["shares"] * snap["last"]
    pl = mkt - (pos["cost_total"] or pos["shares"] * pos["cost_basis"])
    color = COLOR_GREEN if pct > 0 else COLOR_RED
    return {
        "title": f"{snap['ticker']} position P/L {pct:+.1f}%",
        "message": f"Your {pos['shares']:.2f} shares are {'up' if pct > 0 else 'down'} {abs(pct):.1f}%.",
        "color": color,
        "fields": [
            {"name": "Cost", "value": f"${pos['cost_basis']:.2f}", "inline": True},
            {"name": "Last", "value": f"${snap['last']:.2f}", "inline": True},
            {"name": "Mkt value", "value": f"${mkt:,.2f}", "inline": True},
            {"name": "P/L $", "value": f"${pl:,.2f}", "inline": True},
            {"name": "P/L %", "value": f"{pct:+.1f}%", "inline": True},
        ],
    }


def eval_hi_52w(snap, pos, rule):
    if snap.get("last") is None or snap.get("hi_52w") is None:
        return None
    if snap["last"] >= snap["hi_52w"] * 0.999:  # within 0.1% counts
        return {
            "title": f"{snap['ticker']} hit a new 52-week high",
            "message": f"{snap['ticker']} touched ${snap['hi_52w']:.2f}.",
            "color": COLOR_GREEN,
            "fields": [
                {"name": "Last", "value": f"${snap['last']:.2f}", "inline": True},
                {"name": "52w high", "value": f"${snap['hi_52w']:.2f}", "inline": True},
            ],
        }
    return None


def eval_lo_52w(snap, pos, rule):
    if snap.get("last") is None or snap.get("lo_52w") is None:
        return None
    if snap["last"] <= snap["lo_52w"] * 1.001:
        return {
            "title": f"{snap['ticker']} hit a new 52-week low",
            "message": f"{snap['ticker']} broke down to ${snap['lo_52w']:.2f}.",
            "color": COLOR_RED,
            "fields": [
                {"name": "Last", "value": f"${snap['last']:.2f}", "inline": True},
                {"name": "52w low", "value": f"${snap['lo_52w']:.2f}", "inline": True},
            ],
        }
    return None


def eval_rsi_low(snap, pos, rule):
    if snap.get("rsi14") is None:
        return None
    if snap["rsi14"] <= (rule["threshold"] or 30):
        return {
            "title": f"{snap['ticker']} RSI(14) oversold",
            "message": f"RSI(14) = {snap['rsi14']:.1f}.",
            "color": COLOR_YELLOW,
            "fields": [{"name": "RSI(14)", "value": f"{snap['rsi14']:.1f}", "inline": True}],
        }
    return None


def eval_rsi_high(snap, pos, rule):
    if snap.get("rsi14") is None:
        return None
    if snap["rsi14"] >= (rule["threshold"] or 70):
        return {
            "title": f"{snap['ticker']} RSI(14) overbought",
            "message": f"RSI(14) = {snap['rsi14']:.1f}.",
            "color": COLOR_YELLOW,
            "fields": [{"name": "RSI(14)", "value": f"{snap['rsi14']:.1f}", "inline": True}],
        }
    return None


def eval_earnings_beat(snap, pos, rule, conn):
    """Look at most recent earnings row with a non-null actual & estimate."""
    row = conn.execute("""
        SELECT period_end, report_date, est_eps, actual_eps, beat_pct, revenue
        FROM earnings WHERE ticker=? AND actual_eps IS NOT NULL AND est_eps IS NOT NULL
        ORDER BY report_date DESC LIMIT 1
    """, (snap["ticker"],)).fetchone()
    if not row:
        return None
    period_end, report_date, est, act, beat, rev = row
    # only fire if report is within last 3 days
    try:
        rd = datetime.strptime(report_date.split()[0], "%Y-%m-%d")
        if (datetime.utcnow() - rd).days > 3:
            return None
    except Exception:
        return None
    if beat is None or beat <= 0:
        return None
    return {
        "title": f"{snap['ticker']} earnings BEAT  (+{beat:.1f}%)",
        "message": f"Reported EPS ${act:.2f} vs estimate ${est:.2f}.",
        "color": COLOR_PURPLE,
        "fields": [
            {"name": "Period", "value": period_end, "inline": True},
            {"name": "EPS est", "value": f"${est:.2f}", "inline": True},
            {"name": "EPS actual", "value": f"${act:.2f}", "inline": True},
            {"name": "Surprise", "value": f"+{beat:.1f}%", "inline": True},
            {"name": "Revenue", "value": f"${(rev or 0)/1e9:.2f}B" if rev else "n/a", "inline": True},
        ],
    }


def eval_earnings_miss(snap, pos, rule, conn):
    row = conn.execute("""
        SELECT period_end, report_date, est_eps, actual_eps, beat_pct, revenue
        FROM earnings WHERE ticker=? AND actual_eps IS NOT NULL AND est_eps IS NOT NULL
        ORDER BY report_date DESC LIMIT 1
    """, (snap["ticker"],)).fetchone()
    if not row:
        return None
    period_end, report_date, est, act, beat, rev = row
    try:
        rd = datetime.strptime(report_date.split()[0], "%Y-%m-%d")
        if (datetime.utcnow() - rd).days > 3:
            return None
    except Exception:
        return None
    if beat is None or beat >= 0:
        return None
    return {
        "title": f"{snap['ticker']} earnings MISS  ({beat:.1f}%)",
        "message": f"Reported EPS ${act:.2f} vs estimate ${est:.2f}.",
        "color": COLOR_RED,
        "fields": [
            {"name": "Period", "value": period_end, "inline": True},
            {"name": "EPS est", "value": f"${est:.2f}", "inline": True},
            {"name": "EPS actual", "value": f"${act:.2f}", "inline": True},
            {"name": "Surprise", "value": f"{beat:.1f}%", "inline": True},
            {"name": "Revenue", "value": f"${(rev or 0)/1e9:.2f}B" if rev else "n/a", "inline": True},
        ],
    }


def eval_earnings_today(snap, pos, rule):
    ed = fetch_earnings_dates(snap["ticker"])
    if ed is None or ed.empty:
        return None
    # Match tz-awareness of the index
    idx_tz = getattr(ed.index, "tz", None)
    now = pd.Timestamp.now(tz=idx_tz) if idx_tz is not None else pd.Timestamp.utcnow()
    end = now + pd.Timedelta(days=1)
    upcoming = ed[(ed.index >= now) & (ed.index <= end)]
    if upcoming.empty:
        return None
    next_dt = upcoming.index[0]
    return {
        "title": f"{snap['ticker']} earnings within 24h",
        "message": f"Scheduled report: {next_dt.strftime('%Y-%m-%d %H:%M %Z')}.",
        "color": COLOR_YELLOW,
        "fields": [
            {"name": "Last", "value": f"${snap['last']:.2f}" if snap.get('last') else 'n/a', "inline": True},
        ],
    }


EVALUATORS = {
    "price_pct_day":  eval_price_pct_day,
    "pnl_pct":        eval_pnl_pct,
    "hi_52w":         eval_hi_52w,
    "lo_52w":         eval_lo_52w,
    "rsi_low":        eval_rsi_low,
    "rsi_high":       eval_rsi_high,
    "earnings_today": eval_earnings_today,
}
EARNINGS_EVALUATORS = {  # need a db conn
    "earnings_beat":  eval_earnings_beat,
    "earnings_miss":  eval_earnings_miss,
}


# ─────────────────────────────────────────────────────────────────
# Main pass
# ─────────────────────────────────────────────────────────────────
def get_active_rules(conn):
    return [dict(zip([c[0] for c in cur.description], row))
            for cur in [conn.execute("SELECT * FROM alert_rules WHERE enabled=1")]
            for row in cur.fetchall()]


# Action → (alert kind, title verb, color)
_POL_ACTION_META = {
    "buy":   ("pol_committee_buy",
              "COMMITTEE BUY",
              "BOUGHT (bullish — opens/adds long, or call option, or sold put)",
              COLOR_GREEN),
    "sell":  ("pol_committee_sell",
              "COMMITTEE SELL",
              "SOLD (closes long, profit-taking — includes sold calls)",
              COLOR_YELLOW),
    "short": ("pol_committee_short",
              "COMMITTEE SHORT",
              "SHORTED (bearish bet — short sale or bought put)",
              COLOR_RED),
}


POL_COPY_TAG = "pol_copy"
POL_COPY_SHARES = 1.0   # symbolic unit — P/L % is what matters, not dollar size


def _is_pol_copy_position(conn, ticker: str) -> bool:
    """True if this portfolio row was auto-added by the copy-politician system."""
    row = conn.execute(
        "SELECT notes FROM portfolio WHERE ticker=?", (ticker.upper(),)
    ).fetchone()
    return bool(row and row[0] and row[0].startswith(POL_COPY_TAG))


def run_pol_committee_pass(conn, dry_run: bool = False,
                           auto_portfolio: bool = False) -> int:
    """Scan political_trades for NEW disclosures where a tracked politician
    traded a stock in their committee oversight sector. Emits one of three
    alert kinds depending on directional intent (buy / sell / short).

    When auto_portfolio=True, BUY disclosures auto-add the ticker to the
    portfolio (at spot price, tagged pol_copy) and SELL/SHORT disclosures
    auto-remove it — but only if it was added by this system."""
    # Which kinds are enabled?
    enabled = {row[0] for row in conn.execute("""
        SELECT kind FROM alert_rules
        WHERE enabled=1 AND kind LIKE 'pol_committee%'
    """).fetchall()}
    if not enabled:
        return 0

    # Per-kind last-acked disclosure date so each kind has independent cadence
    last_acks: dict[str, str] = {}
    for kind in enabled:
        row = conn.execute("""
            SELECT MAX(json_extract(payload, '$.disclosure_date'))
            FROM alerts_sent WHERE kind=?""", (kind,)).fetchone()
        last_acks[kind] = row[0] or (datetime.utcnow() - timedelta(days=14)
                                       ).strftime("%Y-%m-%d")
    earliest = min(last_acks.values())

    rows = conn.execute("""
        SELECT trade_id, transaction_date, disclosure_date, chamber,
               politician, party, ticker, transaction_type,
               amount_min, amount_max, raw_json
        FROM political_trades
        WHERE disclosure_date > ?
          AND ticker IS NOT NULL AND ticker != ''
        ORDER BY disclosure_date DESC
    """, (earliest,)).fetchall()

    fired = 0
    for (tid, td, dd, chamber, pol, party, tk, tt, amin, amax, raw) in rows:
        action = classify_pol_trade(tt, raw)
        if action == "other":
            continue
        meta = _POL_ACTION_META.get(action)
        if not meta:
            continue
        kind, title_verb, sub_text, color = meta
        if kind not in enabled:
            continue
        # Per-kind freshness check (disclosure_date strictly newer than this kind's ack)
        if dd is None or dd <= last_acks[kind]:
            continue

        jur = jurisdiction_sectors(pol)
        if not jur:
            continue
        sector = trade_sector(raw)
        if sector not in jur:
            continue

        price_row = conn.execute(
            "SELECT close FROM prices WHERE ticker=? ORDER BY date DESC LIMIT 1",
            (tk,)).fetchone()
        spot = price_row[0] if price_row else None

        comms = POLITICIAN_COMMITTEES.get(pol, set())
        comm_str = ", ".join(sorted(comms)).replace("_", " ").title()
        amt = f"${(amin or 0):,.0f}-${(amax or 0):,.0f}"

        # For SELL / SHORT alerts: look back at prior BUY signals on this
        # ticker so the user can match the exit signal to an entry.
        prior_buys = []
        if action in ("sell", "short"):
            prior = conn.execute("""
                SELECT json_extract(payload, '$.politician'),
                       json_extract(payload, '$.disclosure_date'),
                       fired_at
                FROM alerts_sent
                WHERE ticker=? AND kind='pol_committee_buy'
                ORDER BY fired_at DESC LIMIT 5
            """, (tk,)).fetchall()
            prior_buys = [(p or "?", d or "?", f or "?") for p, d, f in prior]

        fields = [
            {"name": "Ticker", "value": tk, "inline": True},
            {"name": "Sector",
             "value": (sector.replace("-", " ").title() if sector else "?"),
             "inline": True},
            {"name": "Amount", "value": amt, "inline": True},
            {"name": "Politician", "value": f"{pol} ({party or '?'})",
             "inline": True},
            {"name": "Chamber", "value": (chamber or "?").title(),
             "inline": True},
            {"name": "Committee(s)", "value": comm_str or "?", "inline": True},
            {"name": "Tx date", "value": td or "?", "inline": True},
            {"name": "Disclosed", "value": dd or "?", "inline": True},
            {"name": "Trade type", "value": (tt or "?"), "inline": True},
        ]
        if spot:
            fields.append({"name": "Spot", "value": f"${spot:.2f}",
                           "inline": True})

        # Surface matching entry-signal history on exit alerts
        if prior_buys:
            lines = [f"• {p} disclosed buy {d}" for (p, d, _) in prior_buys[:3]]
            fields.append({
                "name": ("⚠ Possible EXIT for prior entries" if action == "sell"
                          else "⚠ SHORTING something tracked politicians had bought"),
                "value": "\n".join(lines)[:1024],
                "inline": False,
            })

        title = f"{title_verb}: {pol} → {tk}"
        msg = (f"{pol} ({party or '?'}, {(chamber or '').title()}) "
               f"{sub_text} {tk}  ·  {sector or 'sector ?'} sector "
               f"(overseen via {comm_str})  ·  {amt}  ·  "
               f"tx {td}, disclosed {dd}.")

        # Auto-portfolio management (runs even on dry_run so user sees intent)
        port_note = ""
        if auto_portfolio:
            if action == "buy":
                already_in = conn.execute(
                    "SELECT 1 FROM portfolio WHERE ticker=?", (tk.upper(),)
                ).fetchone()
                if not already_in:
                    cost = spot or 0.0
                    port_note = f"Auto-added to portfolio at ${cost:.2f}/sh"
                    if not dry_run:
                        portfolio_add(
                            conn, tk, POL_COPY_SHARES,
                            cost_basis=cost,
                            opened_at=dd,
                            notes=f"{POL_COPY_TAG}:{pol}:{dd}",
                        )
                    print(f"    portfolio: added {tk} @ ${cost:.2f} (pol_copy)")
                else:
                    port_note = "Already in portfolio — position held"
            elif action in ("sell", "short"):
                if _is_pol_copy_position(conn, tk):
                    port_note = "Auto-removed from portfolio (pol_copy exit)"
                    if not dry_run:
                        portfolio_remove(conn, tk)
                    print(f"    portfolio: removed {tk} (pol_copy exit on {action})")
                else:
                    port_note = "Not in pol_copy portfolio — no action taken"

        if port_note:
            fields.append({"name": "Portfolio action", "value": port_note,
                           "inline": False})

        ok = send_alert(title=title, message=msg, color=color, fields=fields,
                        url=f"https://www.capitoltrades.com/issuers/{tk}",
                        dry_run=dry_run)
        if ok:
            fired += 1
            if not dry_run:    # don't poison cooldowns with dry-run hits
                record_fire(conn, None, tk, kind, {
                    "trade_id": tid, "disclosure_date": dd,
                    "politician": pol, "sector": sector, "ticker": tk,
                    "action": action,
                })
            print(f"    fired {kind}: {title}")
    return fired


def run_politician_pass(conn, dry_run: bool = False) -> int:
    """Scan political_trades for new disclosures on portfolio tickers and alert."""
    # Find what "since" we last acked from alerts_sent
    last_ack = conn.execute("""
        SELECT MAX(json_extract(payload, '$.disclosure_date'))
        FROM alerts_sent WHERE kind='politician_trade'
    """).fetchone()[0]
    if not last_ack:
        # First run: only flag disclosures from last 7 days to avoid flooding
        last_ack = (datetime.utcnow() - timedelta(days=7)).strftime("%Y-%m-%d")

    new_trades = get_new_portfolio_trades_since(conn, last_ack)
    if not new_trades:
        return 0

    # Group by (ticker, politician, transaction_date, transaction_type) to compact noise
    fired = 0
    for tr in new_trades:
        is_buy = "purchase" in (tr["transaction_type"] or "").lower() \
                  or (tr["transaction_type"] or "").lower().startswith("p")
        is_sale = "sale" in (tr["transaction_type"] or "").lower() \
                   or "sell" in (tr["transaction_type"] or "").lower()
        color = COLOR_GREEN if is_buy else (COLOR_RED if is_sale else COLOR_BLUE)
        amt = f"${(tr['amount_min'] or 0):,.0f}–${(tr['amount_max'] or 0):,.0f}"

        fields = [
            {"name": "Ticker", "value": tr["ticker"], "inline": True},
            {"name": "Type", "value": tr["transaction_type"] or "?", "inline": True},
            {"name": "Amount", "value": amt, "inline": True},
            {"name": "Tx date", "value": tr["transaction_date"] or "?", "inline": True},
            {"name": "Disclosed", "value": tr["disclosure_date"] or "?", "inline": True},
            {"name": "Chamber", "value": tr["chamber"], "inline": True},
        ]
        if tr.get("party"):
            fields.append({"name": "Party", "value": tr["party"], "inline": True})

        title = f"{tr['politician']} {('BOUGHT' if is_buy else 'SOLD' if is_sale else 'traded')} {tr['ticker']}"
        msg = (f"{tr['politician']} ({tr.get('party','?')}, {tr['chamber']}) disclosed a "
               f"{tr['transaction_type'] or 'trade'} of {tr['ticker']} for {amt}. "
               f"Transaction date: {tr['transaction_date']}; disclosed: {tr['disclosure_date']}.")

        ok = send_alert(title=title, message=msg, color=color, fields=fields,
                        url="https://www.capitoltrades.com/", dry_run=dry_run)
        if ok:
            fired += 1
            record_fire(conn, None, tr["ticker"], "politician_trade", {
                "trade_id": tr["trade_id"],
                "disclosure_date": tr["disclosure_date"],
                "politician": tr["politician"],
                "type": tr["transaction_type"],
            })
            print(f"    fired politician trade: {title}")
    return fired


def run_once(conn, dry_run: bool = False, auto_portfolio: bool = False) -> int:
    positions = {r[0]: {"shares": r[1], "cost_basis": r[2], "cost_total": r[3]}
                 for r in conn.execute(
                     "SELECT ticker, shares, cost_basis, cost_total FROM portfolio")}
    if not positions:
        print("  portfolio is empty — add holdings with `portfolio.py add`.")
        return 0

    rules = get_active_rules(conn)
    if not rules:
        print("  no alert rules — seed them with `monitor.py --rules-default`.")
        return 0

    fired = 0
    for ticker, pos in positions.items():
        try:
            snap = fetch_snapshot(ticker)
        except Exception as e:
            print(f"  {ticker}: snapshot failed: {e}")
            continue
        if snap.get("last") is None:
            print(f"  {ticker}: no live price")
            continue
        print(f"  {ticker}: ${snap['last']:.2f}  ({snap.get('day_pct') or 0:+.2f}% day)  "
              f"RSI {snap.get('rsi14') or 0:.1f}")

        for rule in rules:
            if rule["ticker"] not in (ticker, "*"):
                continue
            kind = rule["kind"]
            if recently_fired(conn, rule["rule_id"], ticker, kind, rule["cooldown_min"]):
                continue

            res = None
            try:
                if kind in EVALUATORS:
                    res = EVALUATORS[kind](snap, pos, rule)
                elif kind in EARNINGS_EVALUATORS:
                    res = EARNINGS_EVALUATORS[kind](snap, pos, rule, conn)
            except Exception as e:
                print(f"    rule {kind} for {ticker} failed: {e}")
                continue

            if res:
                # Enrich with AI commentary + fundamentals + sources
                commentary, headlines = generate_commentary(
                    snap, snap.get("fundamentals"), snap.get("name"))
                fields = list(res.get("fields") or [])
                fields += fundamentals_summary_fields(snap.get("fundamentals", {}))
                # Top 3 headlines as a single field
                if headlines:
                    src_lines = []
                    for h in headlines[:3]:
                        title_short = h["title"][:90]
                        if h.get("link"):
                            src_lines.append(f"• [{title_short}]({h['link']})")
                        else:
                            src_lines.append(f"• {title_short}")
                    fields.append({"name": "Recent headlines",
                                   "value": "\n".join(src_lines)[:1024],
                                   "inline": False})

                # Combine the rule message + AI narrative into description
                description = res["message"]
                if commentary:
                    description += f"\n\n**What's happening and why:** {commentary}"

                ok = send_alert(
                    title=res["title"],
                    message=description,
                    color=res.get("color", COLOR_BLUE),
                    fields=fields,
                    dry_run=dry_run,
                )
                if ok:
                    fired += 1
                    record_fire(conn, rule["rule_id"], ticker, kind, {
                        "snap": {k: v for k, v in snap.items() if k not in ("name", "fundamentals")},
                        "title": res["title"],
                    })
                    print(f"    fired: {res['title']}")

    # Politician trades pass — only if rule enabled
    has_pol_rule = any(r["kind"] == "politician_trade" for r in rules)
    if has_pol_rule:
        fired += run_politician_pass(conn, dry_run=dry_run)

    # Committee-filtered political alerts (buy / sell / short) — highest-signal
    has_cmt_rule = any(r["kind"].startswith("pol_committee") for r in rules)
    if has_cmt_rule:
        fired += run_pol_committee_pass(conn, dry_run=dry_run,
                                        auto_portfolio=auto_portfolio)

    return fired


def send_daily_summary(conn, dry_run: bool = False):
    rows = conn.execute("""
        SELECT p.ticker, p.shares, p.cost_basis, p.cost_total,
               (SELECT close FROM prices WHERE ticker=p.ticker ORDER BY date DESC LIMIT 1) AS last
        FROM portfolio p ORDER BY p.ticker
    """).fetchall()
    if not rows:
        return
    fields, tot_cost, tot_val = [], 0.0, 0.0
    for t, sh, cb, ct, last in rows:
        if last is None:
            continue
        mkt = sh * last
        cost = ct or (sh * (cb or 0))
        pl = mkt - cost
        plpct = (pl / cost * 100) if cost else 0
        tot_cost += cost
        tot_val += mkt
        fields.append({
            "name": t,
            "value": f"${last:.2f}  •  P/L ${pl:,.0f} ({plpct:+.1f}%)",
            "inline": True,
        })
    pl_tot = tot_val - tot_cost
    plpct_tot = (pl_tot / tot_cost * 100) if tot_cost else 0
    color = COLOR_GREEN if pl_tot >= 0 else COLOR_RED
    send_alert(
        title=f"Portfolio summary — {datetime.now():%Y-%m-%d}",
        message=f"Mkt value ${tot_val:,.0f} • Cost ${tot_cost:,.0f} • "
                f"P/L ${pl_tot:,.0f} ({plpct_tot:+.1f}%)",
        color=color,
        fields=fields,
        dry_run=dry_run,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true")
    p.add_argument("--loop", action="store_true")
    p.add_argument("--interval", type=int, default=300, help="Loop seconds (default 300)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary", action="store_true", help="Send daily summary embed and exit")
    p.add_argument("--rules-default", action="store_true",
                   help="Seed default alert rules and exit")
    p.add_argument("--solo-jurisdiction", action="store_true",
                   help="Disable ALL alert rules except pol_committee_buy "
                        "(committee-filtered politician buys are the only "
                        "notifications you'll receive on Discord). Idempotent.")
    p.add_argument("--auto-portfolio", action="store_true",
                   help="Auto-add to portfolio on in-jurisdiction BUY disclosure; "
                        "auto-remove on SELL/SHORT. Only manages positions tagged "
                        "pol_copy — manual holdings are never touched.")
    args = p.parse_args()

    init_schema()
    conn = get_conn()
    # rows-as-dicts helper
    conn.row_factory = None

    if args.rules_default:
        seed_default_rules(conn)
        conn.close(); return

    if args.solo_jurisdiction:
        # Make sure all three committee rules exist, then disable everything else
        seed_default_rules(conn)
        conn.execute("""
            UPDATE alert_rules
            SET enabled = CASE WHEN kind LIKE 'pol_committee%' THEN 1 ELSE 0 END
        """)
        # Confirm
        n_on = conn.execute(
            "SELECT COUNT(*) FROM alert_rules WHERE enabled=1").fetchone()[0]
        n_off = conn.execute(
            "SELECT COUNT(*) FROM alert_rules WHERE enabled=0").fetchone()[0]
        conn.commit()
        print(f"  solo mode: {n_on} rule(s) enabled, {n_off} disabled.")
        print("  only committee-filtered politician buys will alert.")
        conn.close(); return

    if args.summary:
        send_daily_summary(conn, dry_run=args.dry_run)
        conn.close(); return

    auto_portfolio = args.auto_portfolio

    if args.loop:
        print(f"Monitor loop every {args.interval}s (Ctrl-C to stop).")
        if auto_portfolio:
            print("  auto-portfolio: ON — BUY disclosures will be added, "
                  "SELL/SHORT will remove pol_copy positions.")
        try:
            while True:
                n = run_once(conn, dry_run=args.dry_run,
                             auto_portfolio=auto_portfolio)
                print(f"  pass done — {n} alert(s) fired at {datetime.now():%H:%M:%S}\n")
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("  stopped.")
    else:
        n = run_once(conn, dry_run=args.dry_run, auto_portfolio=auto_portfolio)
        print(f"\nDone — {n} alert(s) fired.")
    conn.close()


if __name__ == "__main__":
    main()
