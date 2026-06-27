"""Manage portfolio holdings used by the alerts engine.

Usage:
    python portfolio.py add GRAB --shares 1000 --cost 3.50
    python portfolio.py add SE   --shares 25   --cost 145.20 --opened 2025-11-01
    python portfolio.py remove GRAB
    python portfolio.py list
    python portfolio.py import holdings.csv          # csv with: ticker,shares,cost_basis[,opened_at,notes]
    python portfolio.py value                        # mark-to-market vs cost basis
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn, init_schema  # noqa: E402


def add(conn, ticker, shares, cost_basis=None, cost_total=None,
        opened_at=None, notes=None):
    ticker = ticker.upper()
    if cost_total is None and cost_basis is not None:
        cost_total = shares * cost_basis
    if cost_basis is None and cost_total is not None and shares:
        cost_basis = cost_total / shares
    conn.execute("""
        INSERT INTO portfolio (ticker, shares, cost_basis, cost_total, opened_at, notes)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(ticker) DO UPDATE SET
            shares=excluded.shares,
            cost_basis=excluded.cost_basis,
            cost_total=excluded.cost_total,
            opened_at=COALESCE(excluded.opened_at, portfolio.opened_at),
            notes=COALESCE(excluded.notes, portfolio.notes)
    """, (ticker, shares, cost_basis, cost_total, opened_at, notes))
    conn.commit()
    print(f"  {ticker}: {shares} shares @ ${cost_basis or 0:.2f}  (total ${cost_total or 0:,.2f})")


def remove(conn, ticker):
    conn.execute("DELETE FROM portfolio WHERE ticker=?", (ticker.upper(),))
    conn.commit()
    print(f"  removed {ticker.upper()}")


def list_holdings(conn):
    rows = conn.execute("""
        SELECT ticker, shares, cost_basis, cost_total, opened_at, notes
        FROM portfolio ORDER BY ticker
    """).fetchall()
    if not rows:
        print("Portfolio is empty.")
        return
    print(f"{'TICKER':<8} {'SHARES':>10} {'COST/SH':>10} {'COST TOTAL':>14} {'OPENED':>12}  NOTES")
    print("-" * 72)
    total_cost = 0.0
    for t, sh, cb, ct, op, nt in rows:
        total_cost += ct or 0
        print(f"{t:<8} {sh:>10.4f} {cb or 0:>10.2f} {ct or 0:>14,.2f} {op or '-':>12}  {nt or ''}")
    print("-" * 72)
    print(f"{'TOTAL COST':>33}  ${total_cost:,.2f}")


def value_mtm(conn):
    """Mark-to-market portfolio vs cost basis using latest cached close."""
    rows = conn.execute("""
        SELECT p.ticker, p.shares, p.cost_basis, p.cost_total,
               (SELECT close FROM prices WHERE ticker=p.ticker
                ORDER BY date DESC LIMIT 1) AS last_close,
               (SELECT date FROM prices WHERE ticker=p.ticker
                ORDER BY date DESC LIMIT 1) AS last_date
        FROM portfolio p
        ORDER BY p.ticker
    """).fetchall()
    if not rows:
        print("Portfolio is empty.")
        return
    print(f"{'TICKER':<8} {'SHARES':>10} {'COST':>10} {'LAST':>10} {'MKT VAL':>14} "
          f"{'P/L $':>14} {'P/L %':>8}  {'AS-OF':>12}")
    print("-" * 96)
    tot_cost = tot_val = 0.0
    for t, sh, cb, ct, last, asof in rows:
        if last is None:
            print(f"{t:<8}  no price cache — run _fetch_data.py")
            continue
        mkt = sh * last
        pl = mkt - (ct or 0)
        plpct = (pl / ct * 100) if ct else 0
        tot_cost += ct or 0
        tot_val += mkt
        print(f"{t:<8} {sh:>10.4f} {cb or 0:>10.2f} {last:>10.2f} {mkt:>14,.2f} "
              f"{pl:>14,.2f} {plpct:>7.1f}%  {asof:>12}")
    print("-" * 96)
    pl_tot = tot_val - tot_cost
    plpct_tot = (pl_tot / tot_cost * 100) if tot_cost else 0
    print(f"{'TOTAL':<8} {'':>10} {'':>10} {'':>10} {tot_val:>14,.2f} "
          f"{pl_tot:>14,.2f} {plpct_tot:>7.1f}%")


def import_csv(conn, path):
    p = Path(path)
    if not p.exists():
        sys.exit(f"CSV not found: {p}")
    with p.open(newline="") as f:
        rd = csv.DictReader(f)
        n = 0
        for row in rd:
            ticker = row["ticker"].strip().upper()
            shares = float(row["shares"])
            cb = float(row["cost_basis"]) if row.get("cost_basis") else None
            ct = float(row["cost_total"]) if row.get("cost_total") else None
            op = row.get("opened_at") or None
            nt = row.get("notes") or None
            add(conn, ticker, shares, cb, ct, op, nt)
            n += 1
    print(f"\nImported {n} holdings.")


def main():
    init_schema()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add")
    a.add_argument("ticker")
    a.add_argument("--shares", type=float, required=True)
    a.add_argument("--cost", type=float, help="Average cost per share")
    a.add_argument("--total", type=float, help="Total $ paid")
    a.add_argument("--opened", help="YYYY-MM-DD of first purchase")
    a.add_argument("--notes")

    r = sub.add_parser("remove"); r.add_argument("ticker")
    sub.add_parser("list")
    sub.add_parser("value")
    i = sub.add_parser("import"); i.add_argument("csv_path")

    args = p.parse_args()
    conn = get_conn()
    if args.cmd == "add":
        add(conn, args.ticker, args.shares, args.cost, args.total, args.opened, args.notes)
    elif args.cmd == "remove":
        remove(conn, args.ticker)
    elif args.cmd == "list":
        list_holdings(conn)
    elif args.cmd == "value":
        value_mtm(conn)
    elif args.cmd == "import":
        import_csv(conn, args.csv_path)
    conn.close()


if __name__ == "__main__":
    main()
