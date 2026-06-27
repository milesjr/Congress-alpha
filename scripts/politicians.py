"""Congressional / political trading disclosures.

Data-source situation (2026):
  - The community S3 buckets (house-stock-watcher / senate-stock-watcher) that
    aggregated all PTRs into JSON are now gated and return 403.
  - Capitol Trades' BFF API sits behind Cloudflare and blocks non-browser clients.
  - The official House Clerk XML feed works and gives filing-level data
    (member, date, filing type) but NOT per-trade detail without parsing PDFs.
  - Finnhub free tier (60 calls/min, sign up at finnhub.io) provides full
    transaction-level data per ticker — recommended free path.

Available sources, in priority order:
  --source house-clerk     Official XML, filing-level only (no per-trade $)
  --source finnhub         Per-ticker transactions, needs free API key in
                           config/finnhub.json or FINNHUB_API_KEY env var
  --source community       Legacy S3 endpoints — currently broken, kept for
                           the day they come back online

Usage:
    python politicians.py fetch --source house-clerk
    python politicians.py fetch --source finnhub --tickers GRAB SE NVDA
    python politicians.py fetch --source finnhub --portfolio
    python politicians.py latest --days 14
    python politicians.py ticker GRAB
    python politicians.py politician "Pelosi"
    python politicians.py portfolio
    python politicians.py top --days 90
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn, init_schema  # noqa: E402

# Legacy aggregator endpoints (currently broken — kept for fallback)
HOUSE_URL  = "https://house-stock-watcher-data.s3-us-west-2.amazonaws.com/data/all_transactions.json"
SENATE_URL = "https://senate-stock-watcher-data.s3-us-west-2.amazonaws.com/aggregate/all_transactions.json"

# Official House Clerk index ZIP for current year
HOUSE_CLERK_TEMPLATE = "https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{year}FD.ZIP"

# Finnhub free tier
FINNHUB_KEY_PATH = Path(__file__).resolve().parents[1] / "config" / "finnhub.json"
FINNHUB_SENATE_URL = "https://finnhub.io/api/v1/stock/congressional-trading?symbol={symbol}&token={token}"

USER_AGENT = "Mozilla/5.0 (compatible; StockAnalysisBot/1.0)"


def _get_finnhub_key() -> str | None:
    k = os.environ.get("FINNHUB_API_KEY")
    if k:
        return k
    if FINNHUB_KEY_PATH.exists():
        try:
            return json.loads(FINNHUB_KEY_PATH.read_text()).get("api_key")
        except Exception:
            return None
    return None

# Common "amount" strings like "$1,001 - $15,000" → (1001, 15000)
_AMOUNT_RE = re.compile(r"\$?([\d,]+)(?:\s*-\s*\$?([\d,]+))?")


def parse_amount(s: str | None) -> tuple[float | None, float | None]:
    if not s:
        return (None, None)
    m = _AMOUNT_RE.search(s.replace("Over ", "").replace("More than ", ""))
    if not m:
        return (None, None)
    lo = float(m.group(1).replace(",", ""))
    hi = float(m.group(2).replace(",", "")) if m.group(2) else lo
    return (lo, hi)


def _norm_date(s: str | None) -> str | None:
    if not s:
        return None
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s.split("T")[0], fmt.split("T")[0]).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return s[:10] if len(s) >= 10 else s


def _http_get_json(url: str) -> list:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def _trade_id(chamber, politician, ticker, tx_date, tx_type, amount_min) -> str:
    h = hashlib.sha1(f"{chamber}|{politician}|{ticker}|{tx_date}|{tx_type}|{amount_min}"
                     .encode("utf-8")).hexdigest()
    return h


def normalize_house(rec: dict) -> dict:
    ticker = (rec.get("ticker") or "").upper().strip()
    if ticker in ("--", "N/A"):
        ticker = ""
    lo, hi = parse_amount(rec.get("amount"))
    tx_date = _norm_date(rec.get("transaction_date"))
    disclosure_date = _norm_date(rec.get("disclosure_date"))
    politician = rec.get("representative") or rec.get("disclosure_year") or ""
    return {
        "chamber": "house",
        "politician": politician.strip(),
        "party": rec.get("party") or "",
        "state": rec.get("state") or rec.get("district") or "",
        "ticker": ticker,
        "asset_desc": rec.get("asset_description") or "",
        "transaction_type": rec.get("type") or "",
        "transaction_date": tx_date,
        "disclosure_date": disclosure_date,
        "amount_min": lo,
        "amount_max": hi,
        "raw_json": json.dumps(rec),
    }


def normalize_senate(rec: dict) -> dict:
    ticker = (rec.get("ticker") or "").upper().strip()
    if ticker in ("--", "N/A"):
        ticker = ""
    lo, hi = parse_amount(rec.get("amount"))
    tx_date = _norm_date(rec.get("transaction_date"))
    disclosure_date = _norm_date(rec.get("disclosure_date"))
    senator = rec.get("senator") or ""
    return {
        "chamber": "senate",
        "politician": senator.strip(),
        "party": rec.get("party") or "",
        "state": rec.get("state") or "",
        "ticker": ticker,
        "asset_desc": rec.get("asset_description") or rec.get("asset_type") or "",
        "transaction_type": rec.get("type") or "",
        "transaction_date": tx_date,
        "disclosure_date": disclosure_date,
        "amount_min": lo,
        "amount_max": hi,
        "raw_json": json.dumps(rec),
    }


def upsert(conn, rows: list[dict]) -> int:
    n = 0
    for r in rows:
        if not r["politician"] or not r["transaction_date"]:
            continue
        tid = _trade_id(r["chamber"], r["politician"], r["ticker"],
                        r["transaction_date"], r["transaction_type"], r["amount_min"])
        conn.execute("""
            INSERT INTO political_trades (
                trade_id, chamber, politician, party, state, ticker, asset_desc,
                transaction_type, transaction_date, disclosure_date,
                amount_min, amount_max, raw_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trade_id) DO UPDATE SET
                disclosure_date=excluded.disclosure_date,
                amount_min=excluded.amount_min, amount_max=excluded.amount_max,
                raw_json=excluded.raw_json
        """, (tid, r["chamber"], r["politician"], r["party"], r["state"],
              r["ticker"], r["asset_desc"], r["transaction_type"],
              r["transaction_date"], r["disclosure_date"],
              r["amount_min"], r["amount_max"], r["raw_json"]))
        n += 1
    conn.commit()
    return n


def fetch_house(conn) -> int:
    print(f"  fetching House (legacy S3 — currently gated) ...")
    data = _http_get_json(HOUSE_URL)
    rows = [normalize_house(r) for r in data]
    n = upsert(conn, rows)
    print(f"    {n:,} House records upserted")
    return n


def fetch_senate(conn) -> int:
    print(f"  fetching Senate (legacy S3 — currently gated) ...")
    data = _http_get_json(SENATE_URL)
    rows = [normalize_senate(r) for r in data]
    n = upsert(conn, rows)
    print(f"    {n:,} Senate records upserted")
    return n


# ─────────────────────────────────────────────────────────────────
# House Clerk official XML — filing-level only (no per-trade $ detail)
# ─────────────────────────────────────────────────────────────────
def fetch_house_clerk(conn, year: int | None = None) -> int:
    year = year or datetime.utcnow().year
    url = HOUSE_CLERK_TEMPLATE.format(year=year)
    print(f"  fetching House Clerk XML index for {year} ...")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        zip_bytes = resp.read()

    rows = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
        if not xml_names:
            print("    no XML inside ZIP")
            return 0
        with zf.open(xml_names[0]) as f:
            tree = ET.parse(f)
        root = tree.getroot()
        # Each child is a <Member> element with filing metadata
        for m in root.findall(".//Member"):
            ft = (m.findtext("FilingType") or "").strip()
            # Only Periodic Transaction Reports = trades
            if ft != "P":
                continue
            prefix = (m.findtext("Prefix") or "").strip()
            last = (m.findtext("Last") or "").strip()
            first = (m.findtext("First") or "").strip()
            suffix = (m.findtext("Suffix") or "").strip()
            state = (m.findtext("StateDst") or "").strip()
            filing_date = _norm_date(m.findtext("FilingDate") or "")
            doc_id = (m.findtext("DocID") or "").strip()
            year_ = m.findtext("Year") or ""

            politician = " ".join(p for p in [prefix, first, last, suffix] if p)
            rows.append({
                "chamber": "house",
                "politician": politician,
                "party": "",
                "state": state,
                "ticker": "",  # filing-level only — no ticker without PDF parse
                "asset_desc": f"PTR filed {filing_date} (DocID {doc_id}, year {year_})",
                "transaction_type": "PTR filing",
                "transaction_date": filing_date,
                "disclosure_date": filing_date,
                "amount_min": None,
                "amount_max": None,
                "raw_json": json.dumps({"doc_id": doc_id, "year": year_,
                                         "source": "house-clerk-xml"}),
            })
    n = upsert(conn, rows)
    print(f"    {n:,} House Clerk filing-level records upserted (no per-trade $)")
    return n


# ─────────────────────────────────────────────────────────────────
# Finnhub adapter — per-ticker, needs free API key
# ─────────────────────────────────────────────────────────────────
def fetch_finnhub(conn, tickers: list[str]) -> int:
    key = _get_finnhub_key()
    if not key:
        print("  Finnhub API key not set — add to config/finnhub.json or FINNHUB_API_KEY env var.")
        print("  Free signup at https://finnhub.io/register")
        return 0
    total = 0
    for tk in tickers:
        url = FINNHUB_SENATE_URL.format(symbol=urllib.parse.quote(tk),
                                          token=urllib.parse.quote(key))
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read())
        except Exception as e:
            print(f"    {tk}: finnhub fetch failed: {e}")
            continue
        items = data.get("data") or []
        rows = []
        for rec in items:
            tx_type = (rec.get("transactionType") or "").strip()
            lo, hi = parse_amount(rec.get("amount"))
            chamber = "senate" if "senate" in (rec.get("position") or "").lower() \
                       else "house"
            rows.append({
                "chamber": chamber,
                "politician": rec.get("name") or "",
                "party": "",
                "state": "",
                "ticker": tk.upper(),
                "asset_desc": rec.get("assetName") or "",
                "transaction_type": tx_type,
                "transaction_date": _norm_date(rec.get("transactionDate")),
                "disclosure_date": _norm_date(rec.get("filingDate")),
                "amount_min": lo,
                "amount_max": hi,
                "raw_json": json.dumps(rec),
            })
        n = upsert(conn, rows)
        total += n
        print(f"    {tk}: {n:,} Finnhub records upserted")
    return total


# ─────────────────────────────────────────────────────────────────
# Query helpers
# ─────────────────────────────────────────────────────────────────
def _print_rows(rows, header):
    if not rows:
        print("  (no rows)")
        return
    print(header)
    print("-" * len(header))
    for r in rows:
        print(r)


def cmd_latest(conn, days: int = 14, limit: int = 30):
    cutoff = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
    rows = conn.execute("""
        SELECT disclosure_date, transaction_date, chamber, politician, party,
               ticker, transaction_type, amount_min, amount_max
        FROM political_trades
        WHERE disclosure_date >= ?
        ORDER BY disclosure_date DESC, transaction_date DESC
        LIMIT ?
    """, (cutoff, limit)).fetchall()
    hdr = (f"{'DISCL':<11} {'TX DATE':<11} {'CHM':<6} {'POLITICIAN':<28} "
           f"{'P':<3} {'TICKER':<7} {'TYPE':<18} {'AMOUNT':>22}")
    if not rows:
        print(f"  no disclosures in last {days} days — run `fetch` first?")
        return
    print(hdr); print("-" * len(hdr))
    for dd, td, ch, pol, pty, tk, tp, lo, hi in rows:
        amt = f"${(lo or 0):,.0f}-${(hi or 0):,.0f}"
        print(f"{dd or '-':<11} {td or '-':<11} {ch:<6} {(pol or '')[:28]:<28} "
              f"{(pty or '')[:3]:<3} {(tk or '')[:7]:<7} {(tp or '')[:18]:<18} {amt:>22}")


def cmd_ticker(conn, ticker: str, limit: int = 50):
    rows = conn.execute("""
        SELECT disclosure_date, transaction_date, chamber, politician, party,
               transaction_type, amount_min, amount_max
        FROM political_trades WHERE ticker=?
        ORDER BY transaction_date DESC LIMIT ?
    """, (ticker.upper(), limit)).fetchall()
    if not rows:
        print(f"  no trades on {ticker.upper()} in cache.")
        return
    hdr = (f"{'DISCL':<11} {'TX DATE':<11} {'CHM':<6} {'POLITICIAN':<28} "
           f"{'P':<3} {'TYPE':<18} {'AMOUNT':>22}")
    print(f"\nTrades on {ticker.upper()}:")
    print(hdr); print("-" * len(hdr))
    buys = sells = 0
    buy_amt = sell_amt = 0.0
    for dd, td, ch, pol, pty, tp, lo, hi in rows:
        amt = f"${(lo or 0):,.0f}-${(hi or 0):,.0f}"
        print(f"{dd or '-':<11} {td or '-':<11} {ch:<6} {(pol or '')[:28]:<28} "
              f"{(pty or '')[:3]:<3} {(tp or '')[:18]:<18} {amt:>22}")
        midpoint = ((lo or 0) + (hi or 0)) / 2
        if (tp or "").lower().startswith("p") or "purchase" in (tp or "").lower():
            buys += 1; buy_amt += midpoint
        elif "sale" in (tp or "").lower() or "sell" in (tp or "").lower():
            sells += 1; sell_amt += midpoint
    print("-" * len(hdr))
    print(f"  Summary: {buys} buy(s) ~${buy_amt:,.0f} mid  |  {sells} sale(s) ~${sell_amt:,.0f} mid")


def cmd_politician(conn, name: str, limit: int = 50):
    rows = conn.execute("""
        SELECT disclosure_date, transaction_date, chamber, party,
               ticker, transaction_type, amount_min, amount_max, asset_desc
        FROM political_trades WHERE politician LIKE ?
        ORDER BY transaction_date DESC LIMIT ?
    """, (f"%{name}%", limit)).fetchall()
    if not rows:
        print(f"  no trades found matching '{name}'.")
        return
    hdr = (f"{'DISCL':<11} {'TX DATE':<11} {'CHM':<6} {'P':<3} {'TICKER':<7} "
           f"{'TYPE':<18} {'AMOUNT':>22}")
    print(f"\nTrades for politicians matching '{name}':")
    print(hdr); print("-" * len(hdr))
    for dd, td, ch, pty, tk, tp, lo, hi, ad in rows:
        amt = f"${(lo or 0):,.0f}-${(hi or 0):,.0f}"
        print(f"{dd or '-':<11} {td or '-':<11} {ch:<6} {(pty or '')[:3]:<3} "
              f"{(tk or '')[:7]:<7} {(tp or '')[:18]:<18} {amt:>22}")


def cmd_portfolio(conn, days: int = 365, limit: int = 100):
    cutoff = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
    rows = conn.execute("""
        SELECT pt.transaction_date, pt.disclosure_date, pt.chamber, pt.politician,
               pt.party, pt.ticker, pt.transaction_type, pt.amount_min, pt.amount_max
        FROM political_trades pt
        INNER JOIN portfolio p ON p.ticker = pt.ticker
        WHERE pt.transaction_date >= ?
        ORDER BY pt.transaction_date DESC LIMIT ?
    """, (cutoff, limit)).fetchall()
    if not rows:
        print("  no political trades on your portfolio tickers (in window).")
        return
    hdr = (f"{'TX DATE':<11} {'DISCL':<11} {'CHM':<6} {'POLITICIAN':<28} {'P':<3} "
           f"{'TICKER':<7} {'TYPE':<18} {'AMOUNT':>22}")
    print(f"\nPolitical trades on your portfolio (last {days}d):")
    print(hdr); print("-" * len(hdr))
    for td, dd, ch, pol, pty, tk, tp, lo, hi in rows:
        amt = f"${(lo or 0):,.0f}-${(hi or 0):,.0f}"
        print(f"{td or '-':<11} {dd or '-':<11} {ch:<6} {(pol or '')[:28]:<28} "
              f"{(pty or '')[:3]:<3} {(tk or '')[:7]:<7} {(tp or '')[:18]:<18} {amt:>22}")


def cmd_top(conn, days: int = 90, limit: int = 25):
    cutoff = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
    rows = conn.execute("""
        SELECT ticker,
               SUM(CASE WHEN lower(transaction_type) LIKE 'p%' OR lower(transaction_type) LIKE '%purchase%'
                        THEN 1 ELSE 0 END) AS buys,
               SUM(CASE WHEN lower(transaction_type) LIKE '%sale%' OR lower(transaction_type) LIKE '%sell%'
                        THEN 1 ELSE 0 END) AS sells,
               SUM(((COALESCE(amount_min,0)+COALESCE(amount_max,0))/2)) AS gross,
               COUNT(*) AS n
        FROM political_trades
        WHERE transaction_date >= ? AND ticker != '' AND ticker IS NOT NULL
        GROUP BY ticker
        ORDER BY n DESC
        LIMIT ?
    """, (cutoff, limit)).fetchall()
    hdr = f"{'TICKER':<8} {'TRADES':>7} {'BUYS':>5} {'SALES':>6} {'GROSS $ (mid)':>16}"
    print(f"\nTop traded tickers by politicians (last {days}d):")
    print(hdr); print("-" * len(hdr))
    for tk, b, s, gross, n in rows:
        print(f"{tk:<8} {n:>7} {b:>5} {s:>6} ${(gross or 0):>15,.0f}")


def get_new_portfolio_trades_since(conn, since: str) -> list[dict]:
    """Used by monitor.py: returns political trades on portfolio tickers
    where disclosure_date > since."""
    rows = conn.execute("""
        SELECT pt.trade_id, pt.transaction_date, pt.disclosure_date, pt.chamber,
               pt.politician, pt.party, pt.ticker, pt.transaction_type,
               pt.amount_min, pt.amount_max
        FROM political_trades pt
        INNER JOIN portfolio p ON p.ticker = pt.ticker
        WHERE pt.disclosure_date > ?
        ORDER BY pt.disclosure_date DESC
    """, (since,)).fetchall()
    keys = ["trade_id", "transaction_date", "disclosure_date", "chamber",
            "politician", "party", "ticker", "transaction_type",
            "amount_min", "amount_max"]
    return [dict(zip(keys, r)) for r in rows]


def main():
    init_schema()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch")
    f.add_argument("--source", choices=["house-clerk", "finnhub", "community", "all"],
                   default="house-clerk",
                   help="house-clerk (default, filings only) | finnhub (needs key, full trades) | community (broken)")
    f.add_argument("--chamber", choices=["house", "senate", "both"], default="both",
                   help="Only used with --source community")
    f.add_argument("--tickers", nargs="+", help="Tickers for --source finnhub")
    f.add_argument("--portfolio", action="store_true",
                   help="Use portfolio tickers for --source finnhub")
    f.add_argument("--year", type=int, help="Year for --source house-clerk (default = current)")

    l = sub.add_parser("latest")
    l.add_argument("--days", type=int, default=14)
    l.add_argument("--limit", type=int, default=30)

    t = sub.add_parser("ticker"); t.add_argument("ticker")
    t.add_argument("--limit", type=int, default=50)

    pol = sub.add_parser("politician"); pol.add_argument("name")
    pol.add_argument("--limit", type=int, default=50)

    pf = sub.add_parser("portfolio")
    pf.add_argument("--days", type=int, default=365)

    tp = sub.add_parser("top")
    tp.add_argument("--days", type=int, default=90)
    tp.add_argument("--limit", type=int, default=25)

    args = p.parse_args()
    conn = get_conn()

    if args.cmd == "fetch":
        src = args.source
        if src in ("house-clerk", "all"):
            try: fetch_house_clerk(conn, args.year)
            except Exception as e: print(f"  House Clerk fetch failed: {e}")
        if src == "finnhub" or (src == "all" and _get_finnhub_key()):
            tickers = []
            if args.portfolio:
                tickers = [r[0] for r in conn.execute("SELECT ticker FROM portfolio").fetchall()]
            elif args.tickers:
                tickers = [t.upper() for t in args.tickers]
            if not tickers:
                print("  --source finnhub needs --tickers ... or --portfolio")
            else:
                try: fetch_finnhub(conn, tickers)
                except Exception as e: print(f"  Finnhub fetch failed: {e}")
        if src == "community":
            if args.chamber in ("house", "both"):
                try: fetch_house(conn)
                except Exception as e: print(f"  House fetch failed: {e}")
            if args.chamber in ("senate", "both"):
                try: fetch_senate(conn)
                except Exception as e: print(f"  Senate fetch failed: {e}")
        # quick count
        n = conn.execute("SELECT COUNT(*) FROM political_trades").fetchone()[0]
        print(f"\n  total records in cache: {n:,}")
    elif args.cmd == "latest":
        cmd_latest(conn, args.days, args.limit)
    elif args.cmd == "ticker":
        cmd_ticker(conn, args.ticker, args.limit)
    elif args.cmd == "politician":
        cmd_politician(conn, args.name, args.limit)
    elif args.cmd == "portfolio":
        cmd_portfolio(conn, args.days)
    elif args.cmd == "top":
        cmd_top(conn, args.days, args.limit)
    conn.close()


if __name__ == "__main__":
    main()
