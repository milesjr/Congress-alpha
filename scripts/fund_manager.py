"""Fund manager — runs a $1k paper portfolio on the in-jurisdiction
politician signal, managed with hedge-fund-style scoring, sizing, and risk
rules rather than blind copy-trading.

The politician in-jurisdiction BUY disclosure is the alpha engine (the only
signal with backtested edge: +13% vs SPY at 9mo). Everything else — pol track
record, disclosure size, multi-pol confirmation, RSI, earnings dates, sector
caps, SPY regime — is filtering and risk management layered on top.

Usage:
    python fund_manager.py run                # evaluate signals, manage exits, report
    python fund_manager.py run --no-discord   # console only
    python fund_manager.py report             # positions + NAV vs SPY, no trading
    python fund_manager.py log                # full decision audit trail
    python fund_manager.py reset --confirm    # wipe paper state, restart at $1k

Paper mode is the default and the only mode implemented. When live trading is
added (Robinhood/Alpaca), the execute_* functions are the only swap point.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn, init_schema                    # noqa: E402
from discord_alerts import send_alert, COLOR_GREEN, COLOR_RED, COLOR_BLUE  # noqa: E402
from monitor import fetch_snapshot                            # noqa: E402
from politician_backtest import (                             # noqa: E402
    POLITICIAN_COMMITTEES, COMMITTEE_SECTORS,
    classify_pol_trade, trade_sector, normalize_ticker,
)

STARTING_CASH = 1_000.00
MAX_POSITIONS = 10
BASE_WEIGHT = 0.10          # target position = 10% of equity
MIN_TICKET = 50.00          # don't open positions smaller than this
STOP_LOSS = -0.18           # exit at -18%
MAX_HOLD_DAYS = 270         # 9-month time exit (backtest sweet spot)
LOOKBACK_DAYS = 21          # how far back to scan for unprocessed disclosures
BUY_THRESHOLD = 0.85        # composite score needed to open
RSI_SKIP = 75               # don't chase overbought entries
SECTOR_CAP = 3              # max open positions per sector
REBUY_COOLDOWN_DAYS = 30    # after selling, wait before re-entering same ticker

# Politician quality weights, derived from the June 2026 pol_compare backtest
# (9mo alpha primary, consistency across horizons secondary). Below 0.7 a
# politician's buy only passes if a second politician confirms the ticker.
POL_SCORE = {
    "Markwayne Mullin":   1.30,  # +14.6% 9mo alpha, positive every horizon, n=67
    "Timothy Moore":      1.25,  # +104.7% 9mo but volatile at 12mo, n=31
    "Joshua Gottheimer":  1.10,  # +9.8% 9mo, n=45
    "John Fetterman":     1.00,  # modest but steady, +38.6% at 24mo, n=30
    "Gregory Stanton":    1.00,  # small n, strong long-horizon
    "Rohit Khanna":       0.80,  # 55 in-jur buys, zero completed exits yet
    "John Boozman":       0.60,  # -8.2% 9mo alpha
    "Thomas Tuberville":  0.50,  # negative from 9mo out
    "William Keating":    0.50,  # -21.6% 9mo alpha
    "Byron Donalds":      0.50,  # deeply negative short-term
}
POL_SCORE_DEFAULT = 0.80        # untracked/new politicians


# ─────────────────────────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────────────────────────
FUND_SCHEMA = """
CREATE TABLE IF NOT EXISTS fund_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS fund_positions (
    ticker      TEXT PRIMARY KEY,
    shares      REAL NOT NULL,
    entry_price REAL NOT NULL,
    entry_date  TEXT NOT NULL,
    cost_total  REAL NOT NULL,
    sector      TEXT,
    signal_pol  TEXT,
    signal_trade_id TEXT,
    score       REAL
);
CREATE TABLE IF NOT EXISTS fund_trades (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT DEFAULT (datetime('now')),
    ticker      TEXT NOT NULL,
    side        TEXT NOT NULL,          -- 'buy' / 'sell'
    shares      REAL,
    price       REAL,
    dollars     REAL,
    reason      TEXT,                   -- entry signal or exit reason
    pnl_pct     REAL,                   -- sells only
    pnl_dollars REAL                    -- sells only
);
CREATE TABLE IF NOT EXISTS fund_decisions (
    trade_id    TEXT PRIMARY KEY,       -- political_trades.trade_id evaluated
    ts          TEXT DEFAULT (datetime('now')),
    ticker      TEXT,
    politician  TEXT,
    decision    TEXT,                   -- 'buy' / 'skip'
    score       REAL,
    reasons     TEXT                    -- JSON list of scoring notes
);
CREATE TABLE IF NOT EXISTS fund_nav (
    date        TEXT PRIMARY KEY,
    cash        REAL,
    positions_value REAL,
    nav         REAL,
    spy_close   REAL
);
"""


def ensure_fund_schema(conn):
    conn.executescript(FUND_SCHEMA)
    if conn.execute("SELECT value FROM fund_meta WHERE key='cash'").fetchone() is None:
        conn.execute("INSERT INTO fund_meta (key, value) VALUES ('cash', ?)",
                     (str(STARTING_CASH),))
        conn.execute("INSERT INTO fund_meta (key, value) VALUES ('inception', ?)",
                     (datetime.now().strftime("%Y-%m-%d"),))
    conn.commit()


def get_cash(conn) -> float:
    return float(conn.execute(
        "SELECT value FROM fund_meta WHERE key='cash'").fetchone()[0])


def set_cash(conn, v: float):
    conn.execute("UPDATE fund_meta SET value=? WHERE key='cash'", (str(v),))
    conn.commit()


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────
def jurisdiction_sectors(pol: str) -> set[str]:
    aliases = {"Rohit Khanna": "Ro Khanna",
               "Thomas Tuberville": "Tommy Tuberville",
               "Richard McCormick": "Rich McCormick",
               "Valerie Hoyle": "Val Hoyle",
               "Daniel Meuser": "Dan Meuser"}
    key = aliases.get(pol, pol)
    out: set[str] = set()
    for c in POLITICIAN_COMMITTEES.get(key, set()):
        out |= COMMITTEE_SECTORS.get(c, set())
    return out


def live_quote(ticker: str) -> dict | None:
    """Snapshot with last price + RSI; None if no live price."""
    try:
        snap = fetch_snapshot(normalize_ticker(ticker))
        if snap.get("last"):
            return snap
    except Exception:
        pass
    return None


def spy_regime(conn) -> tuple[bool, float | None]:
    """(risk_on, last_spy_close). risk_on = SPY above its 200-day MA."""
    df = pd.read_sql(
        "SELECT date, close FROM prices WHERE ticker='SPY' ORDER BY date DESC LIMIT 220",
        conn)
    if len(df) < 200:
        return True, (df["close"].iloc[0] if not df.empty else None)
    last = float(df["close"].iloc[0])
    ma200 = float(df["close"].head(200).mean())
    return last >= ma200, last


def multi_pol_confirms(conn, ticker: str, disclosure_date: str) -> list[str]:
    """Other politicians with an in-jurisdiction BUY of this ticker within
    45 days before the given disclosure."""
    since = (pd.to_datetime(disclosure_date) - pd.Timedelta(days=45)
             ).strftime("%Y-%m-%d")
    rows = conn.execute("""
        SELECT DISTINCT politician, transaction_type, raw_json
        FROM political_trades
        WHERE ticker=? AND disclosure_date BETWEEN ? AND ?
    """, (ticker, since, disclosure_date)).fetchall()
    confirms = []
    for pol, tt, raw in rows:
        if classify_pol_trade(tt, raw) != "buy":
            continue
        if trade_sector(raw) in jurisdiction_sectors(pol):
            confirms.append(pol)
    return sorted(set(confirms))


# ─────────────────────────────────────────────────────────────────
# Scoring — the "manager brain"
# ─────────────────────────────────────────────────────────────────
def score_signal(conn, pol: str, ticker: str, sector: str,
                 amount_max: float | None, disclosure_date: str,
                 snap: dict | None) -> tuple[float, list[str]]:
    """Composite conviction score. >= BUY_THRESHOLD opens a position.
    Returns (score, list-of-reason-strings)."""
    reasons = []
    score = POL_SCORE.get(pol, POL_SCORE_DEFAULT)
    reasons.append(f"pol track record {pol}: {score:.2f}")

    confirms = [p for p in multi_pol_confirms(conn, ticker, disclosure_date)
                if p != pol]
    if confirms:
        score += 0.25
        reasons.append(f"+0.25 multi-pol confirmation: {', '.join(confirms)}")
    elif score < 0.70:
        reasons.append("BLOCK: weak-record pol with no second-pol confirmation")
        return 0.0, reasons

    if amount_max and amount_max >= 50_000:
        score += 0.15
        reasons.append(f"+0.15 large disclosure band (max ${amount_max:,.0f})")

    if snap:
        rsi = snap.get("rsi14")
        if rsi is not None:
            if rsi >= RSI_SKIP:
                reasons.append(f"BLOCK: RSI {rsi:.0f} >= {RSI_SKIP} — chasing")
                return 0.0, reasons
            if rsi <= 35:
                score += 0.10
                reasons.append(f"+0.10 dip entry (RSI {rsi:.0f})")
        fund = snap.get("fundamentals") or {}
        margins = fund.get("profit_margins")
        if margins is not None and margins < -0.20:
            score -= 0.15
            reasons.append(f"-0.15 deeply unprofitable ({margins:.0%} margins)")

    return round(score, 2), reasons


# ─────────────────────────────────────────────────────────────────
# Execution (paper)
# ─────────────────────────────────────────────────────────────────
def execute_buy(conn, ticker: str, dollars: float, price: float,
                sector: str, pol: str, trade_id: str, score: float,
                reason: str):
    shares = dollars / price
    conn.execute("""
        INSERT INTO fund_positions
        (ticker, shares, entry_price, entry_date, cost_total, sector,
         signal_pol, signal_trade_id, score)
        VALUES (?,?,?,?,?,?,?,?,?)
    """, (ticker, shares, price, datetime.now().strftime("%Y-%m-%d"),
          dollars, sector, pol, trade_id, score))
    conn.execute("""
        INSERT INTO fund_trades (ticker, side, shares, price, dollars, reason)
        VALUES (?,?,?,?,?,?)
    """, (ticker, "buy", shares, price, dollars, reason))
    set_cash(conn, get_cash(conn) - dollars)


def execute_sell(conn, pos: dict, price: float, reason: str):
    proceeds = pos["shares"] * price
    pnl_d = proceeds - pos["cost_total"]
    pnl_pct = price / pos["entry_price"] - 1
    conn.execute("""
        INSERT INTO fund_trades
        (ticker, side, shares, price, dollars, reason, pnl_pct, pnl_dollars)
        VALUES (?,?,?,?,?,?,?,?)
    """, (pos["ticker"], "sell", pos["shares"], price, proceeds,
          reason, pnl_pct, pnl_d))
    conn.execute("DELETE FROM fund_positions WHERE ticker=?", (pos["ticker"],))
    set_cash(conn, get_cash(conn) + proceeds)
    return pnl_pct, pnl_d


def get_positions(conn) -> list[dict]:
    cols = ["ticker", "shares", "entry_price", "entry_date", "cost_total",
            "sector", "signal_pol", "signal_trade_id", "score"]
    return [dict(zip(cols, r)) for r in conn.execute(
        f"SELECT {','.join(cols)} FROM fund_positions").fetchall()]


# ─────────────────────────────────────────────────────────────────
# Exit management
# ─────────────────────────────────────────────────────────────────
def manage_exits(conn, quotes: dict[str, dict]) -> list[dict]:
    """Check all exit conditions. Returns list of executed sells for reporting."""
    sells = []
    for pos in get_positions(conn):
        tk = pos["ticker"]
        snap = quotes.get(tk)
        if not snap:
            continue
        price = snap["last"]
        held_days = (datetime.now()
                     - datetime.strptime(pos["entry_date"], "%Y-%m-%d")).days
        pnl = price / pos["entry_price"] - 1

        reason = None
        # 1. A tracked politician committee-sold/shorted this ticker after entry
        rows = conn.execute("""
            SELECT politician, transaction_type, raw_json FROM political_trades
            WHERE ticker=? AND disclosure_date >= ?
        """, (tk, pos["entry_date"])).fetchall()
        for pol, tt, raw in rows:
            act = classify_pol_trade(tt, raw)
            if act in ("sell", "short") and trade_sector(raw) in jurisdiction_sectors(pol):
                reason = f"politician exit: {pol} disclosed {act}"
                break
        # 2. Stop loss
        if reason is None and pnl <= STOP_LOSS:
            reason = f"stop loss hit ({pnl:+.1%})"
        # 3. Time exit at 9 months
        if reason is None and held_days >= MAX_HOLD_DAYS:
            reason = f"time exit ({held_days}d >= {MAX_HOLD_DAYS}d)"

        if reason:
            pnl_pct, pnl_d = execute_sell(conn, pos, price, reason)
            sells.append({"ticker": tk, "price": price, "reason": reason,
                          "pnl_pct": pnl_pct, "pnl_dollars": pnl_d})
            print(f"  SELL {tk} @ ${price:.2f}  {pnl_pct:+.1%}  — {reason}")
    return sells


# ─────────────────────────────────────────────────────────────────
# Entry evaluation
# ─────────────────────────────────────────────────────────────────
def candidate_disclosures(conn) -> list[dict]:
    """New, unevaluated in-jurisdiction BUY disclosures from the last
    LOOKBACK_DAYS."""
    since = (datetime.now() - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    rows = conn.execute("""
        SELECT trade_id, politician, ticker, disclosure_date,
               transaction_type, amount_max, raw_json
        FROM political_trades
        WHERE disclosure_date >= ? AND ticker != ''
          AND trade_id NOT IN (SELECT trade_id FROM fund_decisions)
        ORDER BY disclosure_date
    """, (since,)).fetchall()
    out = []
    for tid, pol, tk, dd, tt, amax, raw in rows:
        if classify_pol_trade(tt, raw) != "buy":
            continue
        sector = trade_sector(raw)
        if sector not in jurisdiction_sectors(pol):
            continue
        out.append({"trade_id": tid, "politician": pol, "ticker": tk,
                    "disclosure_date": dd, "amount_max": amax,
                    "sector": sector})
    return out


def record_decision(conn, cand: dict, decision: str, score: float,
                    reasons: list[str]):
    conn.execute("""
        INSERT OR REPLACE INTO fund_decisions
        (trade_id, ticker, politician, decision, score, reasons)
        VALUES (?,?,?,?,?,?)
    """, (cand["trade_id"], cand["ticker"], cand["politician"],
          decision, score, json.dumps(reasons)))
    conn.commit()


def evaluate_entries(conn, quotes: dict[str, dict]) -> list[dict]:
    """Score candidates, open positions where warranted. Returns buys."""
    cands = candidate_disclosures(conn)
    if not cands:
        print("  no new in-jurisdiction disclosures to evaluate")
        return []
    print(f"  {len(cands)} new disclosure(s) to evaluate")

    risk_on, _ = spy_regime(conn)
    size_mult = 1.0 if risk_on else 0.5
    if not risk_on:
        print("  ⚠ SPY below 200dma — position sizes halved")

    buys = []
    for cand in cands:
        tk, pol = cand["ticker"], cand["politician"]
        held = {p["ticker"] for p in get_positions(conn)}
        reasons_pre = []

        # Structural skips (don't need a quote)
        if tk in held:
            record_decision(conn, cand, "skip", 0,
                            ["already holding this ticker"])
            continue
        if len(held) >= MAX_POSITIONS:
            record_decision(conn, cand, "skip", 0,
                            [f"portfolio full ({MAX_POSITIONS} positions)"])
            continue
        recent_sell = conn.execute("""
            SELECT 1 FROM fund_trades WHERE ticker=? AND side='sell'
              AND ts >= datetime('now', ?) LIMIT 1
        """, (tk, f"-{REBUY_COOLDOWN_DAYS} days")).fetchone()
        if recent_sell:
            record_decision(conn, cand, "skip", 0,
                            [f"sold within last {REBUY_COOLDOWN_DAYS}d — cooldown"])
            continue
        sector_count = sum(1 for p in get_positions(conn)
                           if p["sector"] == cand["sector"])
        if sector_count >= SECTOR_CAP:
            record_decision(conn, cand, "skip", 0,
                            [f"sector cap: already {sector_count} in {cand['sector']}"])
            continue

        snap = quotes.get(tk) or live_quote(tk)
        if snap:
            quotes[tk] = snap
        if not snap:
            record_decision(conn, cand, "skip", 0, ["no live quote"])
            continue

        score, reasons = score_signal(
            conn, pol, tk, cand["sector"], cand["amount_max"],
            cand["disclosure_date"], snap)
        reasons = reasons_pre + reasons

        if score < BUY_THRESHOLD:
            record_decision(conn, cand, "skip", score,
                            reasons + [f"score {score} < {BUY_THRESHOLD} threshold"])
            print(f"    SKIP {tk} ({pol}) score {score}")
            continue

        # Size: 10% of equity, scaled by conviction and regime
        cash = get_cash(conn)
        equity = cash + sum(p["shares"] * (quotes.get(p["ticker"], {}).get("last")
                                           or p["entry_price"])
                            for p in get_positions(conn))
        dollars = equity * BASE_WEIGHT * min(score, 1.4) * size_mult
        dollars = min(dollars, cash * 0.95)
        if dollars < MIN_TICKET:
            record_decision(conn, cand, "skip", score,
                            reasons + [f"insufficient cash (${cash:.0f} free)"])
            continue

        price = snap["last"]
        reason_str = f"{pol} in-jur buy ({cand['sector']}), score {score}"
        execute_buy(conn, tk, dollars, price, cand["sector"], pol,
                    cand["trade_id"], score, reason_str)
        record_decision(conn, cand, "buy", score, reasons)
        buys.append({"ticker": tk, "pol": pol, "dollars": dollars,
                     "price": price, "score": score,
                     "reasons": reasons})
        print(f"    BUY  {tk} ${dollars:.0f} @ ${price:.2f} "
              f"(score {score}, {pol})")
    return buys


# ─────────────────────────────────────────────────────────────────
# NAV + reporting
# ─────────────────────────────────────────────────────────────────
def snapshot_nav(conn, quotes: dict[str, dict]) -> dict:
    cash = get_cash(conn)
    pos_val = 0.0
    for p in get_positions(conn):
        last = (quotes.get(p["ticker"]) or {}).get("last") or p["entry_price"]
        pos_val += p["shares"] * last
    nav = cash + pos_val
    spy = conn.execute(
        "SELECT close FROM prices WHERE ticker='SPY' ORDER BY date DESC LIMIT 1"
    ).fetchone()
    spy_close = spy[0] if spy else None
    conn.execute("""
        INSERT OR REPLACE INTO fund_nav (date, cash, positions_value, nav, spy_close)
        VALUES (?,?,?,?,?)
    """, (datetime.now().strftime("%Y-%m-%d"), cash, pos_val, nav, spy_close))
    conn.commit()
    return {"cash": cash, "positions_value": pos_val, "nav": nav,
            "spy_close": spy_close}


def performance_vs_spy(conn) -> dict | None:
    rows = conn.execute(
        "SELECT date, nav, spy_close FROM fund_nav ORDER BY date").fetchall()
    if len(rows) < 1:
        return None
    d0, nav0, spy0 = rows[0]
    d1, nav1, spy1 = rows[-1]
    out = {"since": d0,
           "fund_ret": nav1 / STARTING_CASH - 1,
           "nav": nav1}
    if spy0 and spy1:
        out["spy_ret"] = spy1 / spy0 - 1
        out["alpha"] = out["fund_ret"] - out["spy_ret"]
    return out


def report(conn, quotes: dict[str, dict], buys=None, sells=None,
           discord: bool = True):
    positions = get_positions(conn)
    nav = snapshot_nav(conn, quotes)
    perf = performance_vs_spy(conn)

    print()
    print("=" * 78)
    print(f"  FUND REPORT — {datetime.now():%Y-%m-%d}  (paper)")
    print("=" * 78)
    print(f"  NAV ${nav['nav']:,.2f}   cash ${nav['cash']:,.2f}   "
          f"invested ${nav['positions_value']:,.2f}   "
          f"({len(positions)}/{MAX_POSITIONS} positions)")
    if perf and perf.get("spy_ret") is not None:
        print(f"  since {perf['since']}:  fund {perf['fund_ret']:+.2%}  "
              f"SPY {perf['spy_ret']:+.2%}  alpha {perf['alpha']:+.2%}")

    if positions:
        print(f"\n  {'TICKER':<8} {'ENTRY':>9} {'LAST':>9} {'P/L%':>8} "
              f"{'VALUE':>9} {'DAYS':>5}  SIGNAL")
        print("  " + "-" * 72)
        for p in sorted(positions, key=lambda x: x["ticker"]):
            last = (quotes.get(p["ticker"]) or {}).get("last") or p["entry_price"]
            pnl = last / p["entry_price"] - 1
            days = (datetime.now()
                    - datetime.strptime(p["entry_date"], "%Y-%m-%d")).days
            print(f"  {p['ticker']:<8} {p['entry_price']:>9.2f} {last:>9.2f} "
                  f"{pnl:>+7.1%} {p['shares']*last:>9.2f} {days:>5}  "
                  f"{p['signal_pol']} ({p['score']})")

    if discord:
        fields = [
            {"name": "NAV", "value": f"${nav['nav']:,.2f}", "inline": True},
            {"name": "Cash", "value": f"${nav['cash']:,.2f}", "inline": True},
            {"name": "Positions",
             "value": f"{len(positions)}/{MAX_POSITIONS}", "inline": True},
        ]
        if perf and perf.get("alpha") is not None:
            fields.append({"name": "vs SPY since inception",
                           "value": f"fund {perf['fund_ret']:+.2%} · "
                                    f"SPY {perf['spy_ret']:+.2%} · "
                                    f"alpha {perf['alpha']:+.2%}",
                           "inline": False})
        for b in (buys or []):
            fields.append({"name": f"🟢 BUY {b['ticker']}",
                           "value": f"${b['dollars']:.0f} @ ${b['price']:.2f} — "
                                    f"score {b['score']} ({b['pol']})",
                           "inline": False})
        for s in (sells or []):
            emoji = "🔴" if s["pnl_pct"] < 0 else "💰"
            fields.append({"name": f"{emoji} SELL {s['ticker']}",
                           "value": f"{s['pnl_pct']:+.1%} (${s['pnl_dollars']:+.2f}) — "
                                    f"{s['reason']}",
                           "inline": False})
        pos_lines = []
        for p in sorted(positions, key=lambda x: x["ticker"]):
            last = (quotes.get(p["ticker"]) or {}).get("last") or p["entry_price"]
            pnl = last / p["entry_price"] - 1
            pos_lines.append(f"`{p['ticker']:<6}` {pnl:+.1%}")
        if pos_lines:
            fields.append({"name": "Holdings",
                           "value": "\n".join(pos_lines)[:1024],
                           "inline": False})
        color = COLOR_GREEN if (perf or {}).get("fund_ret", 0) >= 0 else COLOR_RED
        send_alert(
            title=f"📊 Congress Alpha Fund — {datetime.now():%b %d}",
            message=f"Paper portfolio update. "
                    f"{len(buys or [])} buy(s), {len(sells or [])} sell(s) today.",
            color=color, fields=fields)


# ─────────────────────────────────────────────────────────────────
# Commands
# ─────────────────────────────────────────────────────────────────
def cmd_run(args):
    init_schema()
    conn = get_conn()
    ensure_fund_schema(conn)

    print("Fund manager pass (paper)...")
    # Quotes for held tickers first (needed for exits + NAV)
    quotes: dict[str, dict] = {}
    for p in get_positions(conn):
        q = live_quote(p["ticker"])
        if q:
            quotes[p["ticker"]] = q

    print("\nExit checks...")
    sells = manage_exits(conn, quotes)
    if not sells:
        print("  no exits triggered")

    print("\nEntry evaluation...")
    buys = evaluate_entries(conn, quotes)

    report(conn, quotes, buys=buys, sells=sells,
           discord=not args.no_discord)
    conn.close()


def cmd_report(args):
    init_schema()
    conn = get_conn()
    ensure_fund_schema(conn)
    quotes = {}
    for p in get_positions(conn):
        q = live_quote(p["ticker"])
        if q:
            quotes[p["ticker"]] = q
    report(conn, quotes, discord=not args.no_discord)
    conn.close()


def cmd_log(args):
    init_schema()
    conn = get_conn()
    ensure_fund_schema(conn)
    print(f"\n{'TS':<20} {'TICKER':<8} {'POL':<22} {'DEC':<5} {'SCORE':>5}  REASONS")
    print("-" * 110)
    for ts, tk, pol, dec, score, reasons in conn.execute("""
        SELECT ts, ticker, politician, decision, score, reasons
        FROM fund_decisions ORDER BY ts DESC LIMIT ?""", (args.limit,)):
        rs = "; ".join(json.loads(reasons or "[]"))[:60]
        print(f"{ts:<20} {tk:<8} {(pol or '')[:21]:<22} {dec:<5} {score:>5}  {rs}")
    conn.close()


def cmd_reset(args):
    if not args.confirm:
        sys.exit("Add --confirm to wipe all paper fund state.")
    init_schema()
    conn = get_conn()
    ensure_fund_schema(conn)
    for t in ("fund_positions", "fund_trades", "fund_decisions", "fund_nav",
              "fund_meta"):
        conn.execute(f"DELETE FROM {t}")
    conn.commit()
    ensure_fund_schema(conn)   # re-seed cash
    print(f"Paper fund reset to ${STARTING_CASH:,.2f}.")
    conn.close()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run");    r.add_argument("--no-discord", action="store_true")
    p = sub.add_parser("report"); p.add_argument("--no-discord", action="store_true")
    l = sub.add_parser("log");    l.add_argument("--limit", type=int, default=40)
    x = sub.add_parser("reset");  x.add_argument("--confirm", action="store_true")
    args = ap.parse_args()
    {"run": cmd_run, "report": cmd_report,
     "log": cmd_log, "reset": cmd_reset}[args.cmd](args)


if __name__ == "__main__":
    main()
