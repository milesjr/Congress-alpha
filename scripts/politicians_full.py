"""Full politician trades scraper — pulls every trade from every tracked
politician's Capitol Trades page by parsing the embedded Next.js JSON.

This is FAR faster than per-trade WebFetch: one HTTPS request per page returns
all ~12-100 trades visible on that page in machine-readable form, including:
  - ticker, company name, asset description
  - transaction type, date, disclosure date, $ range
  - politician metadata (party, chamber, state)
  - 30-day rolling EOD price performance after the trade (used for backtest!)

Usage:
    python politicians_full.py fetch                      # use built-in roster
    python politicians_full.py fetch --max-pages 5        # 5 pages per politician
    python politicians_full.py discover --top 60          # find top 60 active traders
    python politicians_full.py stats                      # count by chamber/party
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn, init_schema  # noqa: E402

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
              "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36")

HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "identity",
    "Referer": "https://www.capitoltrades.com/",
}

# Seed roster of top traders by historical volume and notoriety.
# `discover` subcommand can expand this from Capitol Trades' ranking page.
SEED_POLITICIANS = [
    ("Ro Khanna",            "K000389"),
    ("Josh Gottheimer",       "G000583"),
    ("Richard Blumenthal",    "B001277"),
    ("Nancy Pelosi",          "P000197"),
    ("Tommy Tuberville",      "T000278"),
    ("Markwayne Mullin",      "M001190"),
    ("John Boozman",          "B001236"),
    ("Val Hoyle",             "H001094"),
    ("Tim Moore",             "M001236"),
    ("Byron Donalds",         "D000032"),
    ("Scott Peters",          "P000608"),
    ("Greg Stanton",          "S001211"),
    ("Chuck Fleischmann",     "F000459"),
    ("Kelly Morrison",        "M001234"),
    ("Bill Keating",          "K000375"),
    ("John Fetterman",        "F000479"),
    ("Mike Kelly",            "K000376"),
    ("Maria Elvira Salazar",  "S000168"),
    ("Rich McCormick",        "M001218"),
    ("Dwight Evans",          "E000296"),
    ("Dan Meuser",            "M001204"),
    ("Steve Cohen",           "C001068"),
    ("Gary Peters",           "P000595"),
    ("Tina Smith",            "S001203"),
    ("Brian Babin",           "B001291"),
    ("John McGuire",          "M001239"),
    ("Bernie Moreno",         "M001242"),
    ("Chip Roy",              "R000614"),
    ("Sara Jacobs",           "J000305"),
    ("Buddy Carter",          "C001103"),
]


# ─────────────────────────────────────────────────────────────────
# HTML/JSON parsing
# ─────────────────────────────────────────────────────────────────
def http_get(url: str, retries: int = 2) -> str:
    last_err = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:
            last_err = e
            time.sleep(1 + attempt)
    raise last_err


_PUSH_RE = re.compile(r'self\.__next_f\.push\(\[\d+,"((?:[^"\\]|\\.)*)"\]\)', re.S)


def extract_trade_objects(html: str) -> list[dict]:
    """Capitol Trades streams data via self.__next_f.push(...) chunks containing
    JSON-with-JS-escapes. Concatenate the chunks, decode the JS escapes, then
    extract every JSON object whose body contains the field "_txId"."""
    pushes = _PUSH_RE.findall(html)
    if not pushes:
        return []
    big = "".join(pushes)
    try:
        big = big.encode("utf-8").decode("unicode_escape")
    except Exception:
        pass

    out = []
    pos = 0
    marker = '"_txId"'
    while True:
        i = big.find(marker, pos)
        if i < 0:
            break
        # Walk back to opening {
        depth = 0
        start = i
        while start > 0:
            start -= 1
            ch = big[start]
            if ch == "}":
                depth += 1
            elif ch == "{":
                if depth == 0:
                    break
                depth -= 1
        # Walk forward to matching close
        depth = 0
        end = start
        in_str = False
        esc = False
        while end < len(big):
            ch = big[end]
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = not in_str
            elif not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end += 1
                        break
            end += 1
        try:
            out.append(json.loads(big[start:end]))
        except json.JSONDecodeError:
            pass
        pos = end + 1
    return out


# ─────────────────────────────────────────────────────────────────
# Normalization → DB rows
# ─────────────────────────────────────────────────────────────────
AMOUNT_BUCKETS = {
    "1K--15K":    (1_001,    15_000),
    "15K--50K":   (15_001,   50_000),
    "50K--100K":  (50_001,   100_000),
    "100K--250K": (100_001,  250_000),
    "250K--500K": (250_001,  500_000),
    "500K--1M":   (500_001,  1_000_000),
    "1M--5M":     (1_000_001, 5_000_000),
    "5M--25M":    (5_000_001, 25_000_000),
    "25M--50M":   (25_000_001, 50_000_000),
    "Over 50M":   (50_000_001, None),
}


def parse_amount(s) -> tuple[float | None, float | None]:
    if isinstance(s, dict):
        return (s.get("lower"), s.get("upper"))
    if not s:
        return (None, None)
    key = str(s).replace(",", "").replace(" ", "")
    if key in AMOUNT_BUCKETS:
        return AMOUNT_BUCKETS[key]
    m = re.search(r"(\d[\d,]*)(?:[^\d]+(\d[\d,]*))?", str(s))
    if m:
        lo = float(m.group(1).replace(",", ""))
        hi = float(m.group(2).replace(",", "")) if m.group(2) else lo
        return (lo, hi)
    return (None, None)


def _norm_date(s) -> str | None:
    if not s:
        return None
    s = str(s)
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ",
                 "%m/%d/%Y"):
        try:
            return datetime.strptime(s.split("T")[0], fmt.split("T")[0]).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return s[:10]


def _trade_id(chamber, politician, ticker, tx_date, tx_type, amount_min) -> str:
    return hashlib.sha1(
        f"{chamber}|{politician}|{ticker}|{tx_date}|{tx_type}|{amount_min}"
        .encode("utf-8")).hexdigest()


def normalize_trade(rec: dict, politician_name: str,
                     politician_id: str) -> dict | None:
    issuer = rec.get("issuer") or {}
    ticker = (issuer.get("issuerTicker") or rec.get("issuerTicker") or "")
    ticker = ticker.split(":")[0].upper().strip()
    if ticker in ("--", "N/A"):
        ticker = ""

    p = rec.get("politician") or {}
    chamber = (p.get("chamber") or rec.get("chamber") or "").lower()
    if chamber not in ("house", "senate"):
        chamber = ""
    party = p.get("party") or ""
    state = p.get("_stateId") or p.get("state") or p.get("stateId") or ""
    actual_name = (f"{p.get('firstName','')} {p.get('lastName','')}".strip()
                    or politician_name)

    tx_type = str(rec.get("txType") or rec.get("transactionType") or "")
    tx_date = _norm_date(rec.get("txDate") or rec.get("transactionDate"))
    disclosure_date = _norm_date(rec.get("pubDate") or rec.get("filingDate")
                                   or rec.get("disclosureDate"))

    # Capitol Trades reports `value` as the midpoint of the disclosed range.
    # Bucket the midpoint back into the standard SEC bands to populate
    # amount_min / amount_max consistently with our other sources.
    midpoint = rec.get("value")
    if midpoint is None:
        amount_min = amount_max = None
    else:
        midpoint = float(midpoint)
        if midpoint <= 15_000:
            amount_min, amount_max = 1_001, 15_000
        elif midpoint <= 50_000:
            amount_min, amount_max = 15_001, 50_000
        elif midpoint <= 100_000:
            amount_min, amount_max = 50_001, 100_000
        elif midpoint <= 250_000:
            amount_min, amount_max = 100_001, 250_000
        elif midpoint <= 500_000:
            amount_min, amount_max = 250_001, 500_000
        elif midpoint <= 1_000_000:
            amount_min, amount_max = 500_001, 1_000_000
        elif midpoint <= 5_000_000:
            amount_min, amount_max = 1_000_001, 5_000_000
        elif midpoint <= 25_000_000:
            amount_min, amount_max = 5_000_001, 25_000_000
        elif midpoint <= 50_000_000:
            amount_min, amount_max = 25_000_001, 50_000_000
        else:
            amount_min, amount_max = 50_000_001, midpoint

    asset_desc = (issuer.get("issuerName") or rec.get("issuerName")
                   or rec.get("assetName") or "")
    if rec.get("comment"):
        asset_desc = f"{asset_desc} — {rec['comment']}"[:500]

    if not tx_date or not actual_name:
        return None
    return {
        "trade_id": _trade_id(chamber, actual_name, ticker, tx_date, tx_type,
                                amount_min),
        "chamber": chamber,
        "politician": actual_name,
        "party": party,
        "state": state,
        "ticker": ticker,
        "asset_desc": asset_desc,
        "transaction_type": tx_type,
        "transaction_date": tx_date,
        "disclosure_date": disclosure_date,
        "amount_min": amount_min,
        "amount_max": amount_max,
        "raw_json": json.dumps(rec)[:8000],
    }


def upsert_trades(conn, rows: list[dict]) -> int:
    n = 0
    for r in rows:
        try:
            conn.execute("""
                INSERT INTO political_trades (
                    trade_id, chamber, politician, party, state, ticker,
                    asset_desc, transaction_type, transaction_date, disclosure_date,
                    amount_min, amount_max, raw_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trade_id) DO UPDATE SET
                    disclosure_date=excluded.disclosure_date,
                    amount_min=excluded.amount_min, amount_max=excluded.amount_max
            """, (r["trade_id"], r["chamber"], r["politician"], r["party"],
                  r["state"], r["ticker"], r["asset_desc"],
                  r["transaction_type"], r["transaction_date"],
                  r["disclosure_date"], r["amount_min"], r["amount_max"],
                  r["raw_json"]))
            n += 1
        except Exception as e:
            print(f"    upsert failed for {r.get('politician')} {r.get('ticker')}: {e}")
    conn.commit()
    return n


# ─────────────────────────────────────────────────────────────────
# Fetch one politician (all pages)
# ─────────────────────────────────────────────────────────────────
def fetch_politician(conn, name: str, pid: str, max_pages: int = 5,
                       page_size: int = 50) -> int:
    """Fetch all trades for one politician via the /trades?politician=ID URL,
    which embeds the trade objects directly in HTML chunks."""
    total = 0
    for page in range(1, max_pages + 1):
        url = (f"https://www.capitoltrades.com/trades?politician={pid}"
               f"&page={page}&pageSize={page_size}")
        try:
            html = http_get(url)
        except Exception as e:
            print(f"  {name} ({pid}) page {page}: fetch failed: {e}")
            break
        trades = extract_trade_objects(html)
        if not trades:
            print(f"  {name:<26} page {page}: 0 trades (end of history)")
            break
        normed = [t for t in (normalize_trade(rec, name, pid) for rec in trades) if t]
        n = upsert_trades(conn, normed)
        total += n
        print(f"  {name:<26} page {page}: {n:>3} trades upserted "
              f"(cumulative {total})")
        if len(trades) < page_size:
            break
        time.sleep(0.4)
    return total


# ─────────────────────────────────────────────────────────────────
# CLI commands
# ─────────────────────────────────────────────────────────────────
def cmd_fetch(args):
    init_schema()
    conn = get_conn()
    print(f"\nFetching {len(SEED_POLITICIANS)} politicians, "
          f"up to {args.max_pages} pages each...\n")
    grand_total = 0
    for name, pid in SEED_POLITICIANS:
        try:
            grand_total += fetch_politician(conn, name, pid, max_pages=args.max_pages)
        except Exception as e:
            print(f"  {name} ({pid}): top-level failure: {e}")
    n_total = conn.execute("SELECT COUNT(*) FROM political_trades").fetchone()[0]
    n_with_t = conn.execute("SELECT COUNT(*) FROM political_trades "
                              "WHERE ticker != '' AND ticker IS NOT NULL").fetchone()[0]
    print(f"\nDone. Upserted {grand_total} this run. "
          f"Cache: {n_total:,} total / {n_with_t:,} with ticker.")
    conn.close()


def cmd_stats(args):
    conn = get_conn()
    print("\nPolitical trades cache stats:")
    n = conn.execute("SELECT COUNT(*) FROM political_trades").fetchone()[0]
    with_t = conn.execute("SELECT COUNT(*) FROM political_trades "
                            "WHERE ticker != '' AND ticker IS NOT NULL").fetchone()[0]
    print(f"  total: {n:,}  ·  with ticker: {with_t:,}")

    print("\n  Top 15 politicians by trade count:")
    for row in conn.execute("""
        SELECT politician, party, chamber, COUNT(*) as n,
               SUM(amount_max) as max_total
        FROM political_trades WHERE ticker != '' AND ticker IS NOT NULL
        GROUP BY politician
        ORDER BY n DESC LIMIT 15
    """).fetchall():
        pol, party, ch, n, mt = row
        print(f"    {pol:<28} {party:<3} {ch:<7} {n:>5} trades  ${(mt or 0):>15,.0f}")

    print("\n  Top 12 tickers by frequency:")
    for row in conn.execute("""
        SELECT ticker, COUNT(*) as n,
               SUM(CASE WHEN lower(transaction_type) LIKE 'p%' OR lower(transaction_type) LIKE '%purchase%'
                        THEN 1 ELSE 0 END) as buys
        FROM political_trades WHERE ticker != '' AND ticker IS NOT NULL
        GROUP BY ticker
        ORDER BY n DESC LIMIT 12
    """).fetchall():
        tk, n, buys = row
        print(f"    {tk:<8} total={n:>5}  buys={buys:>5}")
    conn.close()


def cmd_discover(args):
    """Scrape Capitol Trades politician roster to expand SEED_POLITICIANS."""
    print("Fetching politician roster page by page...")
    found = []
    for page in range(1, args.pages + 1):
        url = f"https://www.capitoltrades.com/politicians?sortBy=-trades&page={page}"
        try:
            html = http_get(url)
        except Exception as e:
            print(f"  page {page}: fetch failed: {e}")
            break
        try:
            data = extract_next_data(html)
        except Exception as e:
            print(f"  page {page}: parse failed: {e}")
            break
        # Walk for politicians list
        pols = []

        def walk(node):
            if isinstance(node, list):
                if node and isinstance(node[0], dict):
                    k = set(node[0].keys())
                    # heuristic: a politician record has 'firstName' or 'politicianId' or 'lastName'
                    if ({"firstName", "lastName"}.issubset(k)
                            or "politicianId" in k):
                        pols.extend(node)
                        return
                for x in node:
                    walk(x)
            elif isinstance(node, dict):
                for v in node.values():
                    walk(v)

        walk(data)
        seen = {p["id"] for p in found}
        for p in pols:
            pid = p.get("politicianId") or p.get("id")
            if not pid or pid in seen:
                continue
            name = f"{p.get('firstName','')} {p.get('lastName','')}".strip()
            found.append({"name": name, "id": pid,
                          "trades": p.get("trades") or p.get("countTrades", 0),
                          "party": p.get("party"), "state": p.get("state"),
                          "chamber": p.get("chamber")})
        if len(pols) < 12:
            break
        time.sleep(0.3)
    # Sort by trade count desc
    found.sort(key=lambda r: r["trades"] or 0, reverse=True)
    print(f"\nDiscovered {len(found)} politicians.")
    print("\nTop {} by trade count:".format(args.top))
    print(f"  {'NAME':<28} {'ID':<10} {'TRADES':>7} {'PARTY':<6} {'CHAMBER':<8}")
    for p in found[:args.top]:
        print(f"  {p['name']:<28} {p['id']:<10} {p['trades']:>7} "
              f"{(p.get('party') or '?')[:6]:<6} {(p.get('chamber') or '?')[:8]:<8}")
    if args.json:
        Path(args.json).write_text(json.dumps(found, indent=2))
        print(f"\nSaved roster to {args.json}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="Fetch all SEED_POLITICIANS")
    f.add_argument("--max-pages", type=int, default=5,
                    help="Pages to fetch per politician (12 trades/page)")

    sub.add_parser("stats", help="Show cache stats")

    d = sub.add_parser("discover", help="Discover top traders from CT roster")
    d.add_argument("--pages", type=int, default=10, help="Roster pages to scan")
    d.add_argument("--top", type=int, default=60, help="Show top N")
    d.add_argument("--json", help="Save full roster to this JSON path")

    args = p.parse_args()
    if args.cmd == "fetch":
        cmd_fetch(args)
    elif args.cmd == "stats":
        cmd_stats(args)
    elif args.cmd == "discover":
        cmd_discover(args)


if __name__ == "__main__":
    main()
