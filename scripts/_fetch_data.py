"""Fetch prices + fundamentals + earnings + news from yfinance into the local
SQLite cache. Idempotent — safe to re-run; price rows upsert by (ticker, date)
and fundamentals rows upsert by (ticker, snapshot_date).

Usage:
    python _fetch_data.py --tickers AAPL MSFT NVDA
    python _fetch_data.py --watchlist               # everything in watchlist
    python _fetch_data.py --tickers AAPL --years 5  # 5 years of price history
    python _fetch_data.py --tickers AAPL --skip-news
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

import yfinance as yf  # noqa: E402


def _none_if_nan(v):
    if v is None:
        return None
    try:
        if isinstance(v, float) and (v != v):  # NaN check
            return None
    except Exception:
        pass
    return v


def fetch_one_ticker(conn: sqlite3.Connection, ticker: str,
                      years: int = 2, skip_news: bool = False,
                      skip_fundamentals: bool = False) -> dict:
    """Fetch prices + (optionally) fundamentals/earnings/news for one ticker.
    Returns a dict of what was upserted.

    skip_fundamentals=True is much faster — useful for big universes when
    only OHLCV is needed (e.g., technical backtests)."""
    t = yf.Ticker(ticker)
    info = t.info if not skip_fundamentals else {}
    cur = conn.cursor()

    # ─── tickers metadata (only when we have info) ───
    if not skip_fundamentals:
        cur.execute("""
            INSERT INTO tickers (ticker, name, sector, industry, market_cap,
                                  country, exchange, currency)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker) DO UPDATE SET
                name=excluded.name, sector=excluded.sector, industry=excluded.industry,
                market_cap=excluded.market_cap, country=excluded.country,
                exchange=excluded.exchange, currency=excluded.currency,
                fetched_at=datetime('now')
        """, (ticker, info.get("shortName") or info.get("longName"),
              info.get("sector"), info.get("industry"),
              _none_if_nan(info.get("marketCap")),
              info.get("country"), info.get("exchange"), info.get("currency")))
    else:
        # Insert minimal stub row so the foreign-keyish joins don't break
        cur.execute("INSERT OR IGNORE INTO tickers (ticker) VALUES (?)", (ticker,))

    # ─── prices ───
    end = datetime.now()
    start = end - timedelta(days=int(years * 365.25))
    hist = t.history(start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
                      auto_adjust=False)
    n_prices = 0
    if not hist.empty:
        rows = []
        for dt, r in hist.iterrows():
            rows.append((
                ticker, dt.strftime("%Y-%m-%d"),
                _none_if_nan(r.get("Open")),
                _none_if_nan(r.get("High")),
                _none_if_nan(r.get("Low")),
                _none_if_nan(r.get("Close")),
                _none_if_nan(r.get("Volume")),
                _none_if_nan(r.get("Dividends")),
                _none_if_nan(r.get("Stock Splits")),
            ))
        cur.executemany("""
            INSERT INTO prices (ticker, date, open, high, low, close, volume,
                                 dividends, stock_splits)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker, date) DO UPDATE SET
                open=excluded.open, high=excluded.high, low=excluded.low,
                close=excluded.close, volume=excluded.volume,
                dividends=excluded.dividends, stock_splits=excluded.stock_splits
        """, rows)
        n_prices = len(rows)

    if skip_fundamentals:
        conn.commit()
        return {"prices": n_prices, "earnings": 0, "news": 0,
                 "name": None, "sector": None, "price": None}

    # ─── fundamentals snapshot ───
    snap_date = datetime.now().strftime("%Y-%m-%d")
    cur.execute("""
        INSERT INTO fundamentals (
            ticker, snapshot_date, current_price, market_cap, trailing_pe,
            forward_pe, peg_ratio, price_to_book, price_to_sales,
            enterprise_value, ev_to_ebitda, dividend_yield, beta,
            profit_margins, operating_margins, return_on_equity,
            return_on_assets, revenue_growth, earnings_growth, debt_to_equity,
            current_ratio, quick_ratio, free_cash_flow,
            fifty_two_week_high, fifty_two_week_low,
            fifty_day_avg, two_hundred_day_avg, average_volume,
            short_ratio, short_pct_float, held_pct_insiders,
            held_pct_institutions, analyst_mean, analyst_count,
            target_mean_price, target_high_price, target_low_price, raw_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(ticker, snapshot_date) DO UPDATE SET
            current_price=excluded.current_price, raw_json=excluded.raw_json
    """, (
        ticker, snap_date,
        _none_if_nan(info.get("currentPrice") or info.get("regularMarketPrice")),
        _none_if_nan(info.get("marketCap")),
        _none_if_nan(info.get("trailingPE")),
        _none_if_nan(info.get("forwardPE")),
        _none_if_nan(info.get("pegRatio")),
        _none_if_nan(info.get("priceToBook")),
        _none_if_nan(info.get("priceToSalesTrailing12Months")),
        _none_if_nan(info.get("enterpriseValue")),
        _none_if_nan(info.get("enterpriseToEbitda")),
        _none_if_nan(info.get("dividendYield")),
        _none_if_nan(info.get("beta")),
        _none_if_nan(info.get("profitMargins")),
        _none_if_nan(info.get("operatingMargins")),
        _none_if_nan(info.get("returnOnEquity")),
        _none_if_nan(info.get("returnOnAssets")),
        _none_if_nan(info.get("revenueGrowth")),
        _none_if_nan(info.get("earningsGrowth")),
        _none_if_nan(info.get("debtToEquity")),
        _none_if_nan(info.get("currentRatio")),
        _none_if_nan(info.get("quickRatio")),
        _none_if_nan(info.get("freeCashflow")),
        _none_if_nan(info.get("fiftyTwoWeekHigh")),
        _none_if_nan(info.get("fiftyTwoWeekLow")),
        _none_if_nan(info.get("fiftyDayAverage")),
        _none_if_nan(info.get("twoHundredDayAverage")),
        _none_if_nan(info.get("averageVolume")),
        _none_if_nan(info.get("shortRatio")),
        _none_if_nan(info.get("shortPercentOfFloat")),
        _none_if_nan(info.get("heldPercentInsiders")),
        _none_if_nan(info.get("heldPercentInstitutions")),
        _none_if_nan(info.get("recommendationMean")),
        _none_if_nan(info.get("numberOfAnalystOpinions")),
        _none_if_nan(info.get("targetMeanPrice")),
        _none_if_nan(info.get("targetHighPrice")),
        _none_if_nan(info.get("targetLowPrice")),
        json.dumps({k: v for k, v in info.items()
                     if isinstance(v, (str, int, float, bool, type(None)))}),
    ))

    # ─── earnings ───
    n_earnings = 0
    try:
        ed = t.earnings_dates
        if ed is not None and not ed.empty:
            rows = []
            for dt, r in ed.iterrows():
                actual = _none_if_nan(r.get("Reported EPS"))
                est = _none_if_nan(r.get("EPS Estimate"))
                beat = (((actual - est) / abs(est)) * 100
                          if (actual is not None and est not in (None, 0)) else None)
                rows.append((
                    ticker, dt.strftime("%Y-%m-%d"),
                    dt.strftime("%Y-%m-%d %H:%M:%S"),
                    est, actual, beat,
                    _none_if_nan(r.get("Revenue") if "Revenue" in r else None),
                ))
            if rows:
                cur.executemany("""
                    INSERT INTO earnings (ticker, period_end, report_date, est_eps,
                                          actual_eps, beat_pct, revenue)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(ticker, period_end) DO UPDATE SET
                        report_date=excluded.report_date,
                        est_eps=excluded.est_eps, actual_eps=excluded.actual_eps,
                        beat_pct=excluded.beat_pct, revenue=excluded.revenue
                """, rows)
                n_earnings = len(rows)
    except Exception as e:
        print(f"  earnings fetch failed for {ticker}: {e}")

    # ─── news ───
    n_news = 0
    if not skip_news:
        try:
            news_items = (t.news or [])[:20]
            rows = []
            for n in news_items:
                content = n.get("content") or n
                pub = content.get("pubDate") or content.get("providerPublishTime")
                if isinstance(pub, (int, float)):
                    pub = datetime.utcfromtimestamp(pub).strftime("%Y-%m-%d %H:%M:%S")
                title = content.get("title", "")
                publisher = (content.get("provider") or {}).get("displayName") if isinstance(content.get("provider"), dict) else content.get("publisher", "")
                link = (content.get("canonicalUrl") or {}).get("url") if isinstance(content.get("canonicalUrl"), dict) else content.get("link", "")
                summary = content.get("summary") or content.get("description", "")
                if title and pub:
                    rows.append((ticker, pub, title, publisher, link, summary))
            if rows:
                cur.executemany("""
                    INSERT INTO news (ticker, published, title, publisher, link, summary)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(ticker, published, title) DO NOTHING
                """, rows)
                n_news = len(rows)
        except Exception as e:
            print(f"  news fetch failed for {ticker}: {e}")

    conn.commit()
    return {"prices": n_prices, "earnings": n_earnings, "news": n_news,
             "name": info.get("shortName"), "sector": info.get("sector"),
             "price": info.get("currentPrice")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", nargs="+", help="Tickers to fetch")
    p.add_argument("--watchlist", action="store_true", help="Fetch every ticker on the watchlist")
    p.add_argument("--years", type=float, default=2.0, help="Years of price history (default 2)")
    p.add_argument("--skip-news", action="store_true")
    p.add_argument("--sleep", type=float, default=0.3, help="Seconds between tickers")
    args = p.parse_args()

    init_schema()
    conn = get_conn()

    if args.watchlist:
        tickers = [r[0] for r in conn.execute("SELECT ticker FROM watchlist").fetchall()]
        if not tickers:
            sys.exit("Watchlist is empty. Add tickers first or use --tickers.")
    elif args.tickers:
        tickers = [t.upper() for t in args.tickers]
    else:
        sys.exit("Provide --tickers OR --watchlist.")

    print(f"Fetching {len(tickers)} ticker(s), {args.years}y of prices...\n")
    for i, t in enumerate(tickers, 1):
        try:
            r = fetch_one_ticker(conn, t, years=args.years, skip_news=args.skip_news)
            print(f"  [{i}/{len(tickers)}] {t:<6}  {r['name'] or '?':<30}  "
                  f"{r['sector'] or '':<22} ${r['price'] or '?'}  "
                  f"prices+{r['prices']}  earnings+{r['earnings']}  news+{r['news']}")
        except Exception as e:
            print(f"  [{i}/{len(tickers)}] {t:<6}  FAILED: {e}")
        if i < len(tickers):
            time.sleep(args.sleep)

    conn.close()
    print(f"\nDone.")


if __name__ == "__main__":
    main()
