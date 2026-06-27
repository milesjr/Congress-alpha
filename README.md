# Congress Alpha — Copying In-Jurisdiction Politician Trades

A systematic strategy for tracking U.S. congressional stock disclosures and automatically mirroring in-jurisdiction buys: trades where the politician sits on the committee that directly oversees the sector they just bought into.

---

## The Thesis

U.S. senators and representatives are required by the STOCK Act to disclose personal stock trades within 45 days. The public filings are aggregated on [Capitol Trades](https://www.capitoltrades.com).

The edge is not "politicians trade better than average." Many don't. The edge is **committee jurisdiction** — a politician buying a stock in an industry they literally regulate has informational access that market participants don't. A member of the Senate Armed Services Committee buying a defense contractor, or an Energy & Commerce member buying a telecom, is acting on knowledge baked into their legislative role.

**Out-of-jurisdiction trades are noise. In-jurisdiction trades are signal.**

---

## Backtest Results (as of June 2026)

**Dataset:** 314 in-jurisdiction buy trades, 28 politicians, Capitol Trades data from May 2023 – June 2026  
**Entry:** Disclosure date (the day the filing becomes public — the only realistic entry point)  
**Benchmark:** SPY same-period return

### Portfolio-Level Alpha vs S&P 500

| Horizon | Politician Return | S&P 500 | Alpha |
|---------|:-----------------:|:-------:|:-----:|
| 3 months | +8.5% | +4.4% | **+4.0%** |
| 6 months | +15.1% | +10.8% | **+4.3%** |
| 9 months | +30.4% | +17.4% | **+13.0%** |
| 12 months | +24.1% | +21.9% | **+2.3%** |
| 15 months | +18.2% | +23.8% | -5.6% |
| 24 months | +56.1% | +42.3% | **+13.7%** |

Equal-weight across all in-jurisdiction buys. The edge peaks at 9 months and recovers strongly at 24 months.

### Best Individual Signals

| Politician | Party | Chamber | Trades | Best Alpha | Consistent? |
|------------|-------|---------|-------:|-----------|-------------|
| Markwayne Mullin | R | Senate | 67 | +44.1% (24mo) | Yes — positive at every horizon |
| John Fetterman | D | Senate | 30 | +38.6% (24mo) | Yes — steady across all horizons |
| Timothy Moore | R | House | 31 | +104.7% (9mo) | Volatile — huge 9mo, fades at 12mo |
| Joshua Gottheimer | D | House | 45 | +19.3% (12mo) | Moderate |
| Gregory Stanton | D | House | 9 | +42.7% (24mo) | Long-tail payoff |

### Negative Signals (avoid or fade)

| Politician | Notes |
|------------|-------|
| William Keating | Collapses from 6mo out — -37% alpha at 24mo |
| Thomas Tuberville | Negative alpha from 9mo, -25% at 24mo |
| Byron Donalds | Deeply negative short-term; long-run recovery unclear |

---

## Committee → Sector Mappings

Jurisdiction is determined by matching a trade's sector (from Capitol Trades) against the politician's committee assignments:

| Committee | Covered Sectors |
|-----------|-----------------|
| Armed Services | Industrials (defense & aerospace) |
| Energy & Commerce | Energy, Health Care, Communication Services, IT |
| Financial Services / Banking | Financials, Real Estate |
| Agriculture | Consumer Staples, Materials |
| Health | Health Care |
| Intelligence | IT, Industrials |
| Science | IT |
| Commerce | Communication Services, IT, Consumer Discretionary |
| Environment & Public Works | Utilities, Energy, Materials |

---

## How It Works

### Data Pipeline

```
Capitol Trades (public HTML)
        ↓
politicians_full.py fetch       ← scrapes trade-level data (ticker, date, sector, type)
        ↓
SQLite (data/stocks.db)
        ↓
monitor.py --once --auto-portfolio
        ↓
[new in-jurisdiction BUY disclosure] → add to portfolio + Discord alert (green)
[new in-jurisdiction SELL disclosure] → remove from portfolio + Discord alert (yellow)
```

### Auto-Portfolio Logic

- Every time a new **in-jurisdiction BUY** surfaces in the disclosures, the ticker is automatically added to the portfolio at the current spot price, tagged `pol_copy`.
- When a tracked politician discloses a **SELL or SHORT** on a `pol_copy` position, it's automatically removed.
- Manual holdings (e.g., BTC, personal stock picks) are never touched — the `pol_copy` tag protects them.

### Jurisdiction Check

```python
# A trade is "in-jurisdiction" when:
politician_committees = POLITICIAN_COMMITTEES[name]       # which committees they sit on
committee_sectors     = COMMITTEE_SECTORS[committee]      # what sectors those oversee
trade_sector          = issuer.sector                     # what sector the stock is in
in_jurisdiction       = trade_sector in committee_sectors
```

---

## Key Caveats

1. **Disclosure lag** — politicians have up to 45 days to file. Entry is on disclosure date, not transaction date. Some alpha is already gone by then.
2. **Equal-weight sizing** — the actual SEC filing only reports a dollar band (e.g., $1,001–$15,000), not the exact amount. Position sizing is assumed equal-weight.
3. **Survivorship bias** — tickers that delisted drop out of the backtest silently. Results are biased upward.
4. **Sample size** — 314 in-jurisdiction trades across ~3 years. Sufficient for direction, not for high-confidence Sharpe estimates.
5. **Past performance** — several politicians' committee assignments changed with the 119th Congress (Jan 2026). Mappings may be partially stale.

---

## Roadmap

### Phase 1 — Completed
- [x] Capitol Trades scraper (`politicians_full.py`)
- [x] In-jurisdiction backtest with per-politician breakdown (`politician_backtest.py`)
- [x] Multi-horizon comparison vs S&P 500 (`pol_compare.py`)
- [x] Auto-portfolio management on disclosure (`monitor.py --auto-portfolio`)
- [x] Discord alerts for every committee-filtered trade

### Phase 2 — In Progress
- [ ] Robinhood API agent — execute real trades automatically when a BUY disclosure fires
- [ ] Position sizing rules — weight by amount band midpoint and politician signal strength
- [ ] Sell signal filter — only exit on politician SELL if in-jurisdiction (not just any sell)
- [ ] Multi-politician aggregation — hold position until *all* politicians who bought have sold

### Phase 3 — Future
- [ ] Real-time disclosure polling (Capitol Trades updates ~daily)
- [ ] Expand tracked politician list beyond current 28 (Capitol Trades ranks ~400+)
- [ ] Committee assignment auto-refresh from congress.gov when new session begins
- [ ] Robinhood paper trading mode for 90-day live validation before real capital

---

## Robinhood Agent Design (Phase 2)

The agent will subscribe to the same disclosure event stream that currently drives Discord alerts. When `monitor.py --auto-portfolio` fires a `pol_committee_buy`:

```
New in-jurisdiction BUY disclosure detected
        ↓
Fetch live quote via Robinhood API
        ↓
Size position (default: fixed dollar amount per signal, e.g. $500)
        ↓
Submit market order (or limit at +0.5% to avoid chasing)
        ↓
Log to portfolio DB with pol_copy tag
        ↓
Discord confirmation with fill price
```

Exit:
```
In-jurisdiction SELL/SHORT disclosure from same politician
        ↓
Close position at market open next session
        ↓
Record realized P/L vs SPY same-period return
        ↓
Discord alert with trade summary
```

Target hold: **6–9 months** (where alpha is most consistent based on backtest).

---

## Tech Stack

- **Python 3.11** with yfinance, pandas, numpy
- **SQLite** — price cache + trade history + portfolio + alert dedup
- **Capitol Trades** — public HTML scraping (no API key required)
- **Discord** — webhook + bot for live alerts
- **Robinhood** — planned Phase 2 execution layer

---

*All data sourced from public STOCK Act disclosures. This is research, not financial advice.*
