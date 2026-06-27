"""Copy-the-politicians strategy — track recent buys from top-performing
Congressional members, rank by recency + track record, emit candidates.

Methodology:
  1. Curated list of historically top-performing politicians (sourced from
     publicly reported 2022-2024 STOCK Act disclosure rankings).
  2. For each: pull recent disclosed BUYS from the political_trades table.
  3. Rank candidates by:
       - politician's "tier" (top tier = better historical record)
       - recency of trade
       - size (amount_max)
       - cluster bonus if multiple top politicians bought same ticker
  4. Filter out:
       - sells (we're a buy-the-buys strategy)
       - already-old trades (>60 days since transaction)
       - OPTIONS unless --include-options (high-risk derivatives)
       - trades on tickers user already holds (avoid double-down)

Honest caveats:
  - Disclosure lag = up to 45 days. The stock has already moved by the time
    you see the trade. Edge is post-disclosure alpha, smaller than the
    politician's own return.
  - We don't have per-politician historical return data in our DB. Tiering
    is based on publicly reported rankings, not computed from our cache.
  - Data freshness depends on which source populated political_trades:
       house-clerk XML  → filings only, NO ticker (useless for this strategy)
       finnhub         → per-trade with ticker (needs free API key)
       community feeds → gated currently
    Run `politicians.py fetch --source finnhub --tickers ...` after adding
    a Finnhub key to config/finnhub.json.

Usage:
    python copy_politicians.py                    # show ranked candidates
    python copy_politicians.py --days 60          # consider last 60 days
    python copy_politicians.py --min-tier 2       # only tier 1-2 politicians
    python copy_politicians.py --discord          # post top picks to Discord
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn  # noqa: E402
from discord_alerts import send_alert, COLOR_GREEN, COLOR_BLUE  # noqa: E402


# Top performers tiered by reported track record across 2022-2024 studies.
# This is a STARTING POINT — adjust as you see actual results. Sources include
# Unusual Whales' annual ranking and various academic studies on Congressional
# trading performance.
#
# TIER 1 — consistently top-decile, large trade sizes, well-documented track record
# TIER 2 — frequently outperformed, smaller sample size
# TIER 3 — interesting to watch but mixed track record
TOP_POLITICIANS = {
    # TIER 1
    "Nancy Pelosi": 1,
    "Paul Pelosi": 1,
    "Tommy Tuberville": 1,
    "Markwayne Mullin": 1,
    # TIER 2
    "Dan Crenshaw": 2,
    "Ro Khanna": 2,
    "Susie Lee": 2,
    "Josh Gottheimer": 2,
    "Mark Green": 2,
    "Bill Foster": 2,
    "Daniel Goldman": 2,
    "Brian Mast": 2,
    "Kevin Hern": 2,
    "Michael McCaul": 2,
    # TIER 3
    "Ron Wyden": 3,
    "Sheldon Whitehouse": 3,
    "Tom Carper": 3,
}


def is_buy(transaction_type: str) -> bool:
    tt = (transaction_type or "").lower()
    return ("purchase" in tt) or tt.startswith("p")


def is_option(asset_desc: str, transaction_type: str) -> bool:
    s = (asset_desc or "").lower() + " " + (transaction_type or "").lower()
    return any(kw in s for kw in ["option", "call", "put", "warrant", "derivative"])


def match_politician(name_in_db: str) -> tuple[str | None, int | None]:
    """DB names may have prefixes like 'Hon.' or different formatting.
    Match by surname containment."""
    if not name_in_db:
        return None, None
    nb = name_in_db.lower()
    for canonical, tier in TOP_POLITICIANS.items():
        parts = canonical.lower().split()
        last = parts[-1]
        # require last name match and at least one given-name match
        if last in nb and any(p in nb for p in parts[:-1] if len(p) > 2):
            return canonical, tier
        # also try simple last-name uniqueness (e.g., "Tuberville" is unique)
        if last in nb and parts[-1] in ("tuberville", "pelosi", "mullin",
                                          "crenshaw", "gottheimer", "khanna"):
            return canonical, tier
    return None, None


def rank_candidates(conn, days: int, min_tier: int,
                     include_options: bool = False,
                     skip_owned: bool = True) -> list[dict]:
    cutoff = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
    rows = conn.execute("""
        SELECT trade_id, transaction_date, disclosure_date, chamber, politician,
               party, state, ticker, asset_desc, transaction_type,
               amount_min, amount_max
        FROM political_trades
        WHERE transaction_date >= ?
          AND ticker IS NOT NULL AND ticker != ''
        ORDER BY transaction_date DESC
    """, (cutoff,)).fetchall()

    owned = set()
    if skip_owned:
        owned = {r[0] for r in conn.execute(
            "SELECT ticker FROM portfolio").fetchall()}

    # Group by ticker; track which top politicians bought each
    ticker_bucket: dict[str, dict] = {}
    for (trade_id, td, dd, ch, pol, pty, st, tk, ad, tt,
         amin, amax) in rows:
        if not is_buy(tt):
            continue
        if not include_options and is_option(ad, tt):
            continue
        if tk in owned:
            continue
        canonical, tier = match_politician(pol)
        if canonical is None or tier is None:
            continue
        if tier > min_tier:
            continue

        b = ticker_bucket.setdefault(tk, {
            "ticker": tk, "buys": [], "max_tier": 4, "size_max": 0.0,
            "latest_date": td, "best_politician": canonical,
        })
        b["buys"].append({
            "politician": canonical, "tier": tier,
            "date": td, "disclosed": dd, "chamber": ch, "party": pty,
            "amount_min": amin, "amount_max": amax,
            "type": tt, "asset_desc": ad,
        })
        b["max_tier"] = min(b["max_tier"], tier)
        if (amax or 0) > b["size_max"]:
            b["size_max"] = amax or 0
            b["best_politician"] = canonical
        if td > (b["latest_date"] or ""):
            b["latest_date"] = td

    # Score each bucket
    today = datetime.utcnow().date()
    scored = []
    for tk, b in ticker_bucket.items():
        # base = inverse of tier
        score = (4 - b["max_tier"]) * 25  # tier 1 = 75, tier 2 = 50, tier 3 = 25
        # cluster bonus
        score += min(25, (len(b["buys"]) - 1) * 8)
        # size bonus (max disclosed amount in millions)
        score += min(15, b["size_max"] / 100000)
        # recency penalty
        try:
            days_since = (today - datetime.strptime(b["latest_date"], "%Y-%m-%d").date()).days
            score -= min(30, days_since / 2)  # -0.5 per day, capped
        except Exception:
            days_since = None
        b["score"] = round(score, 1)
        b["days_since"] = days_since
        scored.append(b)
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored


def print_report(candidates: list[dict], top: int = 20):
    if not candidates:
        print("\n  No buy signals from tracked politicians in window.")
        print("  Likely cause: political_trades table is empty or only has")
        print("  filing-level data (no tickers). Run:")
        print("    python politicians.py fetch --source finnhub --portfolio")
        print("  (needs Finnhub free API key in config/finnhub.json)")
        return
    print(f"\n  {len(candidates)} ticker(s) bought by top politicians in window. "
          f"Top {min(top, len(candidates))}:")
    print(f"\n  {'#':<3} {'TICKER':<7} {'SCORE':>6} {'#BUYS':>6} {'TIER':>5} "
          f"{'AGE':>5} {'MAX$':>14} POLITICIANS")
    print("  " + "-" * 110)
    for i, b in enumerate(candidates[:top], 1):
        pols_short = ", ".join(sorted({x["politician"] for x in b["buys"]}))
        if len(pols_short) > 50:
            pols_short = pols_short[:47] + "..."
        days = b["days_since"]
        size = f"${b['size_max']:,.0f}"
        print(f"  {i:<3} {b['ticker']:<7} {b['score']:>6.1f} {len(b['buys']):>6} "
              f"{b['max_tier']:>5} {days if days is not None else '?':>5} "
              f"{size:>14}  {pols_short}")

    # Detail block
    print("\n  -- DETAIL (top 5) --")
    for b in candidates[:5]:
        print(f"\n  {b['ticker']}  ·  score {b['score']}  ·  "
              f"{len(b['buys'])} buy(s)  ·  latest {b['latest_date']}")
        for x in b["buys"][:5]:
            amt = f"${x['amount_min'] or 0:,.0f}–${x['amount_max'] or 0:,.0f}"
            print(f"    {x['date']}  {x['politician']:<22}  tier {x['tier']}  "
                  f"{x['type'][:18]:<18}  {amt}")


def post_discord(candidates: list[dict], top: int = 5):
    if not candidates:
        send_alert(
            title="Copy-politicians screen — no buys today",
            message="No buys from tracked top performers in window. "
                    "Ensure Finnhub source is populated.",
            color=COLOR_BLUE,
        )
        return
    fields = []
    for b in candidates[:top]:
        pols = ", ".join(sorted({x["politician"] for x in b["buys"]}))
        latest = b["buys"][0]
        amt = f"${latest['amount_min'] or 0:,.0f}–${latest['amount_max'] or 0:,.0f}"
        fields.append({
            "name": f"{b['ticker']}  ·  score {b['score']}",
            "value": (f"**Bought by:** {pols}\n"
                      f"Tier {b['max_tier']} · {len(b['buys'])} buy(s) · "
                      f"latest {b['latest_date']} ({b['days_since']}d ago)\n"
                      f"Max size: {amt}"),
            "inline": False,
        })
    send_alert(
        title=f"Copy-politicians — {len(candidates)} candidate(s)",
        message=f"Recent buys from top-performing Congress members.",
        color=COLOR_GREEN,
        fields=fields,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=45,
                    help="Look-back window in days (default 45 = STOCK Act limit)")
    ap.add_argument("--min-tier", type=int, default=2,
                    help="Only consider tier <= this (1=top, 3=mixed)")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--include-options", action="store_true")
    ap.add_argument("--no-skip-owned", action="store_true",
                    help="Include tickers already in your portfolio")
    ap.add_argument("--discord", action="store_true")
    args = ap.parse_args()

    conn = get_conn()
    candidates = rank_candidates(conn, args.days, args.min_tier,
                                  include_options=args.include_options,
                                  skip_owned=not args.no_skip_owned)
    print_report(candidates, top=args.top)

    # State of the political_trades table
    total = conn.execute("SELECT COUNT(*) FROM political_trades").fetchone()[0]
    with_ticker = conn.execute("SELECT COUNT(*) FROM political_trades "
                                 "WHERE ticker IS NOT NULL AND ticker != ''").fetchone()[0]
    print(f"\n  cache state: {total:,} total records, {with_ticker:,} with ticker")
    if with_ticker == 0 and total > 0:
        print("  WARNING: all records are filing-level (no ticker) — strategy is dormant.")
        print("  Add a free Finnhub API key to enable per-trade data.")

    if args.discord:
        post_discord(candidates, top=5)
    conn.close()


if __name__ == "__main__":
    main()
