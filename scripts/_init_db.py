"""Create SQLite schema for the stock-analysis project.

Tables:
  tickers       — ticker metadata (name, sector, industry, market cap snapshot)
  prices        — daily OHLCV per ticker (ticker, date, open/high/low/close, volume,
                  adjusted_close, dividends, stock_splits)
  fundamentals  — periodic snapshot (ticker, snapshot_date, pe, fwd_pe, peg, pb,
                  div_yield, beta, profit_margin, roe, rev_growth, eps_growth,
                  analyst_mean, analyst_count, fifty_two_week_high/low, raw_json)
  watchlist     — tickers user is actively tracking + notes
  earnings      — earnings calendar (ticker, date, est_eps, actual_eps, beat_pct)
  news          — news headlines per ticker for sentiment analysis
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "stocks.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


SCHEMA = """
CREATE TABLE IF NOT EXISTS tickers (
    ticker        TEXT PRIMARY KEY,
    name          TEXT,
    sector        TEXT,
    industry      TEXT,
    market_cap    REAL,
    country       TEXT,
    exchange      TEXT,
    currency      TEXT,
    fetched_at    TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS prices (
    ticker        TEXT,
    date          TEXT,
    open          REAL,
    high          REAL,
    low           REAL,
    close         REAL,
    volume        REAL,
    dividends     REAL,
    stock_splits  REAL,
    PRIMARY KEY (ticker, date)
);
CREATE INDEX IF NOT EXISTS idx_prices_ticker_date ON prices(ticker, date DESC);

CREATE TABLE IF NOT EXISTS fundamentals (
    ticker             TEXT,
    snapshot_date      TEXT,
    current_price      REAL,
    market_cap         REAL,
    trailing_pe        REAL,
    forward_pe         REAL,
    peg_ratio          REAL,
    price_to_book      REAL,
    price_to_sales     REAL,
    enterprise_value   REAL,
    ev_to_ebitda       REAL,
    dividend_yield     REAL,
    beta               REAL,
    profit_margins     REAL,
    operating_margins  REAL,
    return_on_equity   REAL,
    return_on_assets   REAL,
    revenue_growth     REAL,
    earnings_growth    REAL,
    debt_to_equity     REAL,
    current_ratio      REAL,
    quick_ratio        REAL,
    free_cash_flow     REAL,
    fifty_two_week_high REAL,
    fifty_two_week_low  REAL,
    fifty_day_avg      REAL,
    two_hundred_day_avg REAL,
    average_volume     REAL,
    short_ratio        REAL,
    short_pct_float    REAL,
    held_pct_insiders  REAL,
    held_pct_institutions REAL,
    analyst_mean       REAL,
    analyst_count      INTEGER,
    target_mean_price  REAL,
    target_high_price  REAL,
    target_low_price   REAL,
    raw_json           TEXT,
    PRIMARY KEY (ticker, snapshot_date)
);

CREATE TABLE IF NOT EXISTS watchlist (
    ticker        TEXT PRIMARY KEY,
    added_at      TEXT DEFAULT (datetime('now')),
    notes         TEXT,
    target_buy    REAL,
    target_sell   REAL,
    tags          TEXT
);

CREATE TABLE IF NOT EXISTS earnings (
    ticker        TEXT,
    period_end    TEXT,
    report_date   TEXT,
    est_eps       REAL,
    actual_eps    REAL,
    beat_pct      REAL,
    revenue       REAL,
    PRIMARY KEY (ticker, period_end)
);

CREATE TABLE IF NOT EXISTS news (
    ticker        TEXT,
    published     TEXT,
    title         TEXT,
    publisher     TEXT,
    link          TEXT,
    summary       TEXT,
    PRIMARY KEY (ticker, published, title)
);

CREATE TABLE IF NOT EXISTS portfolio (
    ticker        TEXT PRIMARY KEY,
    shares        REAL    NOT NULL,
    cost_basis    REAL,                  -- average $/share paid
    cost_total    REAL,                  -- total $ paid (shares * cost_basis if not given)
    opened_at     TEXT,                  -- YYYY-MM-DD of first purchase (optional)
    notes         TEXT,
    added_at      TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS alert_rules (
    rule_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker        TEXT NOT NULL,         -- '*' = applies to all portfolio holdings
    kind          TEXT NOT NULL,         -- price_pct_day, price_abs, rsi_low, rsi_high,
                                         -- earnings_beat, earnings_miss, hi_52w, lo_52w,
                                         -- analyst_change, pnl_pct
    threshold     REAL,                  -- numeric threshold (% or $ depending on kind)
    direction     TEXT,                  -- 'above' or 'below' (where applicable)
    cooldown_min  INTEGER DEFAULT 60,    -- minutes before same alert can re-fire
    enabled       INTEGER DEFAULT 1,
    notes         TEXT,
    created_at    TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS alerts_sent (
    sent_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    rule_id       INTEGER,
    ticker        TEXT,
    kind          TEXT,
    payload       TEXT,                  -- JSON of the values at fire time
    fired_at      TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_alerts_sent_lookup
    ON alerts_sent(ticker, kind, fired_at DESC);

CREATE TABLE IF NOT EXISTS political_trades (
    trade_id          TEXT PRIMARY KEY,   -- hash of (chamber|politician|ticker|tx_date|tx_type|amount_min)
    chamber           TEXT,               -- 'house' or 'senate'
    politician        TEXT,
    party             TEXT,
    state             TEXT,
    ticker            TEXT,
    asset_desc        TEXT,
    transaction_type  TEXT,               -- Purchase / Sale / Sale (Partial) / Exchange ...
    transaction_date  TEXT,               -- YYYY-MM-DD
    disclosure_date   TEXT,               -- YYYY-MM-DD
    amount_min        REAL,               -- $ lower bound of disclosed range
    amount_max        REAL,               -- $ upper bound
    raw_json          TEXT,
    fetched_at        TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_pol_ticker        ON political_trades(ticker, transaction_date DESC);
CREATE INDEX IF NOT EXISTS idx_pol_politician    ON political_trades(politician, transaction_date DESC);
CREATE INDEX IF NOT EXISTS idx_pol_disclosure    ON political_trades(disclosure_date DESC);
"""


def get_conn():
    return sqlite3.connect(DB_PATH)


def init_schema(conn=None):
    own = False
    if conn is None:
        conn = get_conn(); own = True
    conn.executescript(SCHEMA)
    conn.commit()
    if own:
        conn.close()


if __name__ == "__main__":
    init_schema()
    print(f"Schema initialized at {DB_PATH}")
