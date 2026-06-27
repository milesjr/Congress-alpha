"""Backtest every politician's BUYS — measure realized forward return at
multiple horizons and rank by alpha vs SPY benchmark.

Methodology:
  1. Load every BUY from political_trades with a valid ticker + transaction_date.
  2. Ensure ticker price data is cached — fetch missing tickers via yfinance.
  3. For each BUY, find the close price on transaction_date (or next trading
     day), then compute return at +30 / +60 / +90 / +180 / +365 calendar days.
  4. Compute the same windowed SPY return as the benchmark.
  5. Per-trade alpha = ticker return - SPY return over the same window.
  6. Aggregate per politician: trade count, mean alpha, median, win rate,
     Sharpe-ish at each horizon.
  7. Rank politicians by 90-day mean alpha (default).

Honest caveats:
  - Disclosure lag: actual trades happen up to 45 days before pubDate. We use
    transaction_date (txDate) — i.e., we backtest as if we could have copied
    the trade on the day it happened (BEST case). A "follow disclosure"
    backtest using pubDate as entry would be more realistic and lower-edge.
  - The `value` field from Capitol Trades is a midpoint of the SEC band, not
    the actual position size. We treat all trades equally.
  - Options trades are excluded by default (txTypeExtended check via raw_json
    field; harder to backtest stock-equivalent return).
  - Survivorship: tickers that delisted are silently dropped (no prices to
    backtest with). This biases UP — the dropped trades may be losers.
  - Sample size: politicians with <20 valid buy trades get noisy stats.

Usage:
    python politician_backtest.py                       # full backtest
    python politician_backtest.py --skip-fetch          # use only cached prices
    python politician_backtest.py --horizon-days 90     # rank by 90d alpha
    python politician_backtest.py --min-trades 20       # only show politicians
                                                          with at least 20 buys
    python politician_backtest.py --entry-mode disclosure # use pubDate as entry
                                                          (more realistic)
"""
from __future__ import annotations

import argparse
import json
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

HORIZONS = [30, 60, 90, 180, 365]


# ─────────────────────────────────────────────────────────────────
# Committee → industry oversight mappings
# Source: 119th Congress committee assignments (as of Jan 2026 — may be stale)
# Sectors use Capitol Trades' lowercase-hyphenated taxonomy.
# ─────────────────────────────────────────────────────────────────
COMMITTEE_SECTORS = {
    "armed_services":     {"industrials"},                   # aerospace & defense
    "agriculture":        {"consumer-staples", "materials"}, # food, fertilizer
    "financial_services": {"financials"},
    "banking":            {"financials", "real-estate"},
    "energy_commerce":    {"energy", "health-care",
                            "communication-services",
                            "information-technology"},
    "health":             {"health-care"},
    "transportation":     {"industrials"},
    "intelligence":       {"information-technology", "industrials"},
    "homeland_security":  {"information-technology", "industrials"},
    "science":            {"information-technology"},
    "epw":                {"utilities", "energy", "materials"},
    "veterans":           {"health-care"},
    "commerce":           {"communication-services",
                            "information-technology",
                            "consumer-discretionary"},
    "foreign_affairs":    set(),
    "judiciary":          set(),
    "ways_means":         set(),
    "small_business":     set(),
    "appropriations":     set(),   # broad — leave empty (oversees everything)
    "education":          set(),
    "oversight":          set(),   # broad
    "rules":              set(),
    "budget":             set(),
}


# Politician → committee assignments. Includes name variants seen in Capitol
# Trades data (e.g., "Thomas Tuberville" vs "Tommy Tuberville").
POLITICIAN_COMMITTEES = {
    # Senators
    "John Fetterman":       {"banking", "commerce", "epw", "agriculture"},
    "Tommy Tuberville":     {"armed_services", "agriculture", "health", "veterans"},
    "Thomas Tuberville":    {"armed_services", "agriculture", "health", "veterans"},
    "Markwayne Mullin":     {"banking", "commerce", "armed_services"},
    "John Boozman":         {"agriculture", "appropriations", "epw", "veterans"},
    "Gary Peters":          {"homeland_security", "armed_services", "commerce"},
    "Tina Smith":           {"banking", "health", "agriculture"},
    "Bernie Moreno":        {"banking", "commerce"},
    "Richard Blumenthal":   {"armed_services", "judiciary", "commerce", "veterans"},
    # Representatives
    "Nancy Pelosi":         set(),
    "Timothy Moore":        {"energy_commerce"},
    "Tim Moore":            {"energy_commerce"},
    "Joshua Gottheimer":    {"financial_services", "intelligence"},
    "Josh Gottheimer":      {"financial_services", "intelligence"},
    "Byron Donalds":        {"financial_services"},
    "Scott Peters":         {"energy_commerce"},
    "Gregory Stanton":      {"judiciary", "transportation"},
    "Greg Stanton":         {"judiciary", "transportation"},
    "Charles Fleischmann":  {"appropriations"},
    "Chuck Fleischmann":    {"appropriations"},
    "William Keating":      {"foreign_affairs", "homeland_security"},
    "Bill Keating":         {"foreign_affairs", "homeland_security"},
    "Kelly Morrison":       {"education"},
    "Mike Kelly":           {"ways_means"},
    "Maria Elvira Salazar": {"foreign_affairs", "small_business"},
    "Rich McCormick":       {"armed_services", "foreign_affairs"},
    "Richard McCormick":    {"armed_services", "foreign_affairs"},
    "Dwight Evans":         {"ways_means", "small_business"},
    "Dan Meuser":           {"financial_services", "foreign_affairs"},
    "Steve Cohen":          {"judiciary", "transportation"},
    "Brian Babin":          {"science", "transportation"},
    "John McGuire":         {"armed_services", "education"},
    "Chip Roy":             {"judiciary"},
    "Buddy Carter":         {"energy_commerce"},
    "Sara Jacobs":          {"armed_services", "foreign_affairs"},
    "Val Hoyle":            {"education", "agriculture"},
    "Valerie Hoyle":        {"education", "agriculture"},
    "Ro Khanna":            {"armed_services", "agriculture", "oversight"},
}


def jurisdiction_sectors(politician: str) -> set[str]:
    """Return the set of sectors a politician oversees via their committee
    assignments. Returns empty set if politician is unknown or assignments
    are broad/unmapped."""
    comms = POLITICIAN_COMMITTEES.get(politician, set())
    sectors = set()
    for c in comms:
        sectors |= COMMITTEE_SECTORS.get(c, set())
    return sectors


def trade_sector(raw_json: str | None) -> str:
    """Parse the issuer sector out of the raw JSON blob (CT taxonomy)."""
    if not raw_json:
        return ""
    try:
        d = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
        issuer = d.get("issuer") or {}
        return (issuer.get("sector") or "").lower()
    except Exception:
        return ""


def classify_pol_trade(tx_type: str, raw_json: str | None) -> str:
    """Categorize a politician's trade by directional intent:

      'buy'   — bullish open: buy stock, buy calls, exercise calls, sell puts
      'sell'  — bullish-close / mildly-bearish: sell stock, sell calls (covered)
      'short' — bearish open: explicit short sale, buy puts
      'other' — exchanges, transfers, unclassified

    Best-effort classifier — Capitol Trades doesn't tag put-vs-call uniformly,
    so we look at both txType and the raw JSON's txTypeExtended / comment.
    """
    tt = (tx_type or "").lower()
    raw = (raw_json or "").lower()

    # Look at the JSON's option type if available
    is_put = ('"txtypeextended":"put"' in raw
              or '"assettype":"put"' in raw
              or 'put option' in raw
              or 'puts.' in raw or 'put.' in raw
              or ' put ' in raw)
    is_call = ('"txtypeextended":"call"' in raw
               or '"assettype":"call"' in raw
               or 'call option' in raw
               or 'calls.' in raw or 'call.' in raw)

    if "short" in tt:
        return "short"

    if tt.startswith("buy") or tt.startswith("p") or "purchase" in tt:
        if is_put:
            return "short"      # buying puts = bearish
        return "buy"

    if "sell" in tt or "sale" in tt:
        if is_put:
            return "buy"        # selling puts = collecting premium = bullish
        return "sell"

    return "other"


# ─────────────────────────────────────────────────────────────────
# Step 1 — ensure all needed prices are cached
# ─────────────────────────────────────────────────────────────────
def normalize_ticker(t: str) -> str:
    """Capitol Trades sometimes uses BRK/B, RDS.A etc. yfinance uses dashes."""
    return t.replace("/", "-").replace(".", "-").strip().upper()


def fetch_missing_tickers(conn) -> dict:
    """Fetch any ticker in political_trades that isn't in our prices cache.
    Returns dict of failures keyed by ticker."""
    cur = conn.cursor()
    needed = {row[0] for row in cur.execute(
        "SELECT DISTINCT ticker FROM political_trades WHERE ticker != ''")}
    have = {row[0] for row in cur.execute(
        "SELECT DISTINCT ticker FROM prices")}
    # Map original → yfinance ticker (and back)
    failures = {}
    to_fetch = []
    for orig in sorted(needed - have):
        yf_t = normalize_ticker(orig)
        if yf_t in have:
            continue
        to_fetch.append((orig, yf_t))
    if not to_fetch:
        print("  all needed tickers already cached")
        return failures
    print(f"  need to fetch {len(to_fetch)} missing tickers...")
    for i, (orig, yf_t) in enumerate(to_fetch, 1):
        try:
            r = fetch_one_ticker(conn, yf_t, years=3, skip_news=True,
                                   skip_fundamentals=True)
            if r["prices"] == 0:
                failures[orig] = "no price history"
        except Exception as e:
            failures[orig] = str(e)[:80]
        if i % 25 == 0:
            print(f"    [{i}/{len(to_fetch)}]  failed: {len(failures)}")
        time.sleep(0.1)
    print(f"  fetched. {len(to_fetch) - len(failures)} ok, {len(failures)} failed.")
    return failures


# ─────────────────────────────────────────────────────────────────
# Step 2 — build price lookup table
# ─────────────────────────────────────────────────────────────────
def load_price_panel(conn) -> dict[str, pd.Series]:
    """Per-ticker price series indexed by date."""
    panel = {}
    tickers = [r[0] for r in conn.execute(
        "SELECT DISTINCT ticker FROM prices").fetchall()]
    for t in tickers:
        df = pd.read_sql(
            "SELECT date, close FROM prices WHERE ticker=? ORDER BY date",
            conn, params=(t,))
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        panel[t] = df["close"]
    return panel


def lookup_price(series: pd.Series, target: pd.Timestamp) -> float | None:
    """Find close price on target date or the next trading day within ±5d."""
    if target in series.index:
        return float(series.loc[target])
    # Next available date within window
    window = series.loc[target:target + pd.Timedelta(days=5)]
    if not window.empty:
        return float(window.iloc[0])
    return None


# ─────────────────────────────────────────────────────────────────
# Step 3 — per-trade forward returns + alpha
# ─────────────────────────────────────────────────────────────────
def is_buy(tx_type: str) -> bool:
    tt = (tx_type or "").lower()
    return ("purchase" in tt) or tt.startswith("p") or "buy" in tt


def is_sell(tx_type: str) -> bool:
    tt = (tx_type or "").lower()
    return "sell" in tt or "sale" in tt


def is_option(raw_json: str | None, asset_desc: str | None) -> bool:
    """Detect option trades. NOTE: when --include-options is set, we still
    flag these so per-trade rows know what they are — we just don't exclude."""
    if not raw_json:
        s = (asset_desc or "")
    else:
        s = raw_json + (asset_desc or "")
    s = s.lower()
    return any(kw in s for kw in ["option", "call ", "put ",
                                    "warrant", "txtypeextended\":\"option"])


def backtest(conn, entry_mode: str = "transaction",
              include_options: bool = False) -> pd.DataFrame:
    """Returns a DataFrame of per-trade forward returns and alpha vs SPY."""
    print("\nLoading price panel...")
    panel = load_price_panel(conn)
    if "SPY" not in panel:
        sys.exit("SPY not in prices cache — backtest needs benchmark.")
    spy = panel["SPY"]
    print(f"  {len(panel)} tickers, SPY from {spy.index.min().date()} "
          f"to {spy.index.max().date()}")

    print("\nLoading politician BUYS...")
    rows = conn.execute("""
        SELECT trade_id, politician, party, chamber, state, ticker,
               transaction_date, disclosure_date, transaction_type,
               amount_min, amount_max, asset_desc, raw_json
        FROM political_trades
        WHERE ticker != '' AND transaction_date IS NOT NULL
    """).fetchall()
    print(f"  {len(rows):,} total trades with tickers")

    # Capture every classifiable trade (buy/sell/short). Filter "other".
    results = []
    skipped = {"unclassified": 0, "option_excluded": 0, "no_ticker": 0,
                "no_entry_price": 0}
    for (tid, pol, party, chamber, state, tk, td, dd, tt, amin, amax,
         asset, raw) in rows:
        action = classify_pol_trade(tt, raw)
        if action == "other":
            skipped["unclassified"] += 1; continue
        is_opt = is_option(raw, asset)
        if is_opt and not include_options:
            skipped["option_excluded"] += 1; continue

        yf_t = normalize_ticker(tk)
        price_series = panel.get(yf_t)
        if price_series is None:
            price_series = panel.get(tk)
        if price_series is None:
            skipped["no_ticker"] += 1; continue

        entry_str = td if entry_mode == "transaction" else (dd or td)
        try:
            entry_date = pd.to_datetime(entry_str)
        except Exception:
            skipped["no_entry_price"] += 1; continue

        entry_price = lookup_price(price_series, entry_date)
        spy_entry = lookup_price(spy, entry_date)
        if entry_price is None or spy_entry is None:
            skipped["no_entry_price"] += 1; continue

        # Committee jurisdiction check
        sector = trade_sector(raw)
        jur_set = jurisdiction_sectors(pol)
        in_jurisdiction = bool(jur_set) and sector in jur_set

        row = {
            "trade_id": tid, "politician": pol, "party": party,
            "chamber": chamber, "state": state, "ticker": tk,
            "sector": sector,
            "tx_date": entry_date, "disclosure_date": dd,
            "amount_max": amax, "entry_price": entry_price,
            "is_option": is_opt,
            "action": action,
            "in_jurisdiction": in_jurisdiction,
            "n_committees_mapped": len(jur_set),
        }
        for h in HORIZONS:
            exit_date = entry_date + pd.Timedelta(days=h)
            ep = lookup_price(price_series, exit_date)
            sp = lookup_price(spy, exit_date)
            if ep is not None and sp is not None:
                ret = ep / entry_price - 1
                spy_ret = sp / spy_entry - 1
                row[f"ret_{h}"] = ret
                row[f"spy_{h}"] = spy_ret
                row[f"alpha_{h}"] = ret - spy_ret
            else:
                row[f"ret_{h}"] = row[f"spy_{h}"] = row[f"alpha_{h}"] = np.nan
        results.append(row)

    df = pd.DataFrame(results)
    print(f"  built {len(df):,} usable trade-rows")
    print(f"  skipped: {skipped}")
    return df


# ─────────────────────────────────────────────────────────────────
# Step 4 — per-politician aggregation
# ─────────────────────────────────────────────────────────────────
def aggregate(df: pd.DataFrame, horizon: int = 90,
               min_trades: int = 5,
               action: str = "buy") -> pd.DataFrame:
    """One row per politician for trades of the given action (buy/sell/short).

    Sign convention for "signal_alpha" — positive = politician was right:
      - buy   :  signal_alpha = +alpha (stock beats SPY = good buy)
      - sell  :  signal_alpha = -alpha (stock underperforms SPY = good sell, avoided loss)
      - short :  signal_alpha = -alpha (stock falls vs SPY = good short)
    """
    if "action" in df.columns:
        df = df[df["action"] == action].copy()
    sign = 1 if action == "buy" else -1
    ret_col = f"ret_{horizon}"
    alpha_col = f"alpha_{horizon}"
    spy_col = f"spy_{horizon}"

    g = df.groupby("politician")
    out = pd.DataFrame({
        "n_trades":  g["trade_id"].count(),
        "n_with_ret": g[ret_col].apply(lambda s: s.notna().sum()),
        "n_options": g["is_option"].apply(lambda s: int(s.sum()))
                       if "is_option" in df.columns else 0,
        "mean_ret":   g[ret_col].mean(),
        "median_ret": g[ret_col].median(),
        "mean_spy":   g[spy_col].mean(),
        "mean_alpha": g[alpha_col].mean(),                   # raw alpha
        "signal_alpha": sign * g[alpha_col].mean(),           # direction-adjusted
        "median_signal": sign * g[alpha_col].median(),
        "win_rate":   g[ret_col].apply(lambda s: (s > 0).mean()),
        "signal_win_rate": g[alpha_col].apply(
            lambda s: ((sign * s) > 0).mean()),               # % of trades where politician was right
        "std_ret":    g[ret_col].std(),
        "party":      g["party"].first(),
        "chamber":    g["chamber"].first(),
    }).reset_index()
    out = out[out["n_with_ret"] >= min_trades].copy()
    out["action"] = action
    return out.sort_values("signal_alpha", ascending=False).reset_index(drop=True)


def report(agg: pd.DataFrame, horizon: int, df: pd.DataFrame,
            action: str = "buy"):
    sign_explain = {
        "buy":   "stock > SPY (politician was right to buy)",
        "sell":  "stock < SPY (politician was right to sell — avoided underperformance)",
        "short": "stock < SPY (politician was right that it would tank)",
    }[action]
    print()
    print("=" * 132)
    print(f"  PER-POLITICIAN BACKTEST  ·  ACTION={action.upper()}  ·  "
          f"{horizon}-DAY HORIZON")
    print(f"  signal_alpha > 0  ⇒  {sign_explain}")
    print("=" * 132)
    print(f"  {'POLITICIAN':<26} {'P':<3} {'CH':<7} {'N':>5} {'WITH':>5} "
          f"{'OPT':>4} {'MEAN_RET':>10} {'SPY':>9} "
          f"{'SIGNAL':>10} {'MED':>10} {'STK-WIN':>7} {'SIG-WIN':>7}")
    print("  " + "-" * 130)
    for _, r in agg.iterrows():
        n_opt = int(r.get('n_options') or 0)
        print(f"  {r['politician']:<26} {r['party'][:1].upper():<3} "
              f"{r['chamber'][:5]:<7} {r['n_trades']:>5} {r['n_with_ret']:>5} "
              f"{n_opt:>4} {r['mean_ret']:>+9.2%} "
              f"{r['mean_spy']:>+8.2%} {r['signal_alpha']:>+9.2%} "
              f"{r['median_signal']:>+9.2%} {r['win_rate']:>6.1%} "
              f"{r['signal_win_rate']:>6.1%}")

    # Top trades for this action
    print()
    print("=" * 100)
    sign = 1 if action == "buy" else -1
    df_act = df[df["action"] == action].copy() if "action" in df.columns else df
    col = f"alpha_{horizon}"
    df_act = df_act.dropna(subset=[col]).copy()
    df_act["_signal"] = sign * df_act[col]
    top = df_act.sort_values("_signal", ascending=False).head(15)
    print(f"  TOP {action.upper()} SIGNALS — sorted by {horizon}d signal alpha (politician was right)")
    print("=" * 100)
    print(f"  {'POLITICIAN':<24} {'TICKER':<6} {'DATE':<12} {'RETURN':>9} "
          f"{'SPY':>9} {'SIGNAL':>9}")
    print("  " + "-" * 88)
    for _, r in top.iterrows():
        print(f"  {r['politician']:<24} {r['ticker']:<6} "
              f"{r['tx_date'].strftime('%Y-%m-%d'):<12} "
              f"{r[f'ret_{horizon}']:>+8.1%} {r[f'spy_{horizon}']:>+8.1%} "
              f"{r['_signal']:>+8.1%}")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fetch", action="store_true",
                    help="Skip yfinance fetch for missing tickers")
    ap.add_argument("--horizon-days", type=int, default=90,
                    choices=HORIZONS, help="Rank by this horizon")
    ap.add_argument("--min-trades", type=int, default=10,
                    help="Min trades to include politician in rankings")
    ap.add_argument("--entry-mode", choices=["transaction", "disclosure"],
                    default="transaction",
                    help="'transaction' = backtest as if you copied on tx date "
                         "(best case). 'disclosure' = realistic copy-after-disclosure.")
    ap.add_argument("--include-options", action="store_true",
                    help="Include option trades, measured by underlying-stock return"
                         " (NOT actual option P/L which would be ~5-20x leveraged)")
    ap.add_argument("--committee-only", action="store_true",
                    help="Restrict to trades on sectors the politician oversees via committee")
    ap.add_argument("--committee-compare", action="store_true",
                    help="Show side-by-side: in-jurisdiction vs out-of-jurisdiction performance")
    ap.add_argument("--action", choices=["buy", "sell", "short", "all"],
                    default="buy", help="Which trade direction to backtest")
    ap.add_argument("--csv", help="Save per-trade results to CSV")
    args = ap.parse_args()

    init_schema()
    conn = get_conn()

    if not args.skip_fetch:
        print("Step 1: fetching missing tickers...")
        fetch_missing_tickers(conn)

    print(f"\nStep 2-3: backtest (entry mode = {args.entry_mode}, "
          f"options {'INCLUDED' if args.include_options else 'excluded'})...")
    df = backtest(conn, entry_mode=args.entry_mode,
                   include_options=args.include_options)

    # Committee filter — applied AFTER the underlying backtest is built so we
    # can also do the compare view.
    if args.committee_compare:
        print(f"\nCommittee jurisdiction split:")
        in_n = df["in_jurisdiction"].sum()
        out_n = (~df["in_jurisdiction"]).sum()
        unmapped = (df["n_committees_mapped"] == 0).sum()
        print(f"  in jurisdiction:  {in_n:,} trades")
        print(f"  out jurisdiction: {out_n:,} trades")
        print(f"  unmapped (no committee data): {unmapped:,} trades")

        for label, sub in [("IN JURISDICTION", df[df["in_jurisdiction"]]),
                            ("OUT OF JURISDICTION",
                             df[~df["in_jurisdiction"] & (df["n_committees_mapped"] > 0)])]:
            print(f"\n  ─── {label} ─── ({len(sub):,} trades)")
            for act in (["buy", "sell", "short"] if args.action == "all"
                          else [args.action]):
                agg_view = aggregate(sub, horizon=args.horizon_days,
                                       min_trades=5, action=act)
                if agg_view.empty:
                    continue
                report(agg_view, args.horizon_days, sub, action=act)
        conn.close()
        return

    if args.committee_only:
        before = len(df)
        df = df[df["in_jurisdiction"]].copy()
        print(f"\nCommittee filter: {len(df):,} of {before:,} trades remain "
              f"(politician's sector oversight).")

    # Summary of action breakdown
    if "action" in df.columns:
        print(f"\nAction breakdown:")
        for a, n in df["action"].value_counts().items():
            print(f"  {a:<6} {n:,} trades")

    if df.empty:
        sys.exit("No usable trades. Did you populate political_trades?")

    print(f"\nStep 4: aggregating per politician (min {args.min_trades} trades)...")
    actions = ["buy", "sell", "short"] if args.action == "all" else [args.action]
    for act in actions:
        agg = aggregate(df, horizon=args.horizon_days,
                         min_trades=args.min_trades, action=act)
        if agg.empty:
            print(f"\n  No politicians with >={args.min_trades} {act} trades. "
                  f"(Lower --min-trades to see them.)")
            continue
        report(agg, args.horizon_days, df, action=act)

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"\nSaved per-trade results to {args.csv}")

    # Save aggregate as research artifact
    today = datetime.now().strftime("%Y-%m-%d")
    res_path = Path("research") / f"{today}-politician-backtest-{args.horizon_days}d.csv"
    res_path.parent.mkdir(exist_ok=True)
    agg.to_csv(res_path, index=False)
    print(f"Saved aggregate ranking to {res_path}")

    conn.close()


if __name__ == "__main__":
    main()
