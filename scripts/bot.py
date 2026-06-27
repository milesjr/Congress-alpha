"""Discord bot — talk to the stock-analysis system from your channel.

Setup once:
  1. https://discord.com/developers/applications → New Application → Bot tab
       - Reset Token → copy it
       - Enable "MESSAGE CONTENT INTENT" (toggle ON)
  2. OAuth2 → URL Generator
       - scopes: bot + applications.commands
       - permissions: Send Messages, Embed Links, Use Slash Commands
       - Open URL, pick your server, Authorize
  3. Save token to:
       env var:  DISCORD_BOT_TOKEN
       or file:  ../config/discord_bot.json   {"token": "...", "guild_id": 1234567}
       guild_id is OPTIONAL but recommended — slash commands sync instantly to a
       single guild instead of taking up to an hour for global sync.
  4. Run:  python bot.py

Slash commands available:
  /price       quick price + RSI + day move
  /snapshot    full snapshot with valuation metrics
  /portfolio   your holdings with P/L
  /why         AI 'what's happening and why' for a ticker
  /news        recent headlines for a ticker
  /politicians political trades on a ticker
  /alerts      list active alert rules
  /check       manually trigger a monitor pass (alerts will post here)
  /add         add a position to your portfolio
  /remove      remove a position
  /swing       run swing screener and post top candidates
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

import discord
from discord import app_commands

sys.path.insert(0, str(Path(__file__).parent))
from _init_db import get_conn, init_schema  # noqa: E402
import portfolio as portfolio_mod  # noqa: E402
import monitor as monitor_mod  # noqa: E402
from ai_commentary import generate_commentary  # noqa: E402
from web_context import get_context  # noqa: E402
from politicians import cmd_ticker as politicians_ticker_query  # noqa: E402
import swing_screener as swing_mod  # noqa: E402
import copy_politicians as copy_pol_mod  # noqa: E402

import yfinance as yf  # noqa: E402

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "discord_bot.json"


def load_config() -> dict:
    cfg = {}
    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text())
        except Exception as e:
            print(f"  failed to parse {CONFIG_PATH}: {e}")
    cfg.setdefault("token", os.environ.get("DISCORD_BOT_TOKEN"))
    return cfg


CFG = load_config()

intents = discord.Intents.default()
intents.message_content = True   # required for command-content reading if we ever add prefix commands

client = discord.Client(intents=intents)
tree = app_commands.CommandTree(client)


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────
def _embed(title: str, description: str = "", color: int = 0x3498DB) -> discord.Embed:
    e = discord.Embed(title=title[:256], description=description[:4000],
                       color=color, timestamp=datetime.utcnow())
    e.set_footer(text="Stock Analysis monitor")
    return e


async def _snapshot_async(ticker: str) -> dict:
    """Off-thread yfinance snapshot."""
    return await asyncio.to_thread(monitor_mod.fetch_snapshot, ticker)


# ─────────────────────────────────────────────────────────────────
# /price — quick snapshot
# ─────────────────────────────────────────────────────────────────
@tree.command(name="price", description="Quick price snapshot for a ticker")
@app_commands.describe(ticker="Stock or crypto ticker, e.g. GRAB, AAPL, BTC-USD")
async def cmd_price(interaction: discord.Interaction, ticker: str):
    await interaction.response.defer(thinking=True)
    ticker = ticker.upper().strip()
    try:
        snap = await _snapshot_async(ticker)
    except Exception as e:
        await interaction.followup.send(f"Failed to fetch {ticker}: {e}")
        return
    if not snap.get("last"):
        await interaction.followup.send(f"No live price for {ticker}.")
        return
    color = 0x2ECC71 if (snap.get("day_pct") or 0) >= 0 else 0xE74C3C
    e = _embed(f"{ticker}  ·  ${snap['last']:.2f}",
               f"{snap.get('name') or ''}", color=color)
    e.add_field(name="Day %", value=f"{snap.get('day_pct') or 0:+.2f}%", inline=True)
    e.add_field(name="Prev close", value=f"${snap.get('prev_close') or 0:.2f}", inline=True)
    e.add_field(name="RSI(14)", value=f"{snap.get('rsi14') or 0:.1f}", inline=True)
    if snap.get("hi_52w"):
        e.add_field(name="52w range",
                    value=f"${snap['lo_52w']:.2f} – ${snap['hi_52w']:.2f}", inline=False)
    await interaction.followup.send(embed=e)


# ─────────────────────────────────────────────────────────────────
# /snapshot — fuller view with fundamentals
# ─────────────────────────────────────────────────────────────────
@tree.command(name="snapshot", description="Full snapshot with valuation metrics")
@app_commands.describe(ticker="Stock or crypto ticker")
async def cmd_snapshot(interaction: discord.Interaction, ticker: str):
    await interaction.response.defer(thinking=True)
    ticker = ticker.upper().strip()
    try:
        snap = await _snapshot_async(ticker)
    except Exception as e:
        await interaction.followup.send(f"Failed: {e}")
        return
    if not snap.get("last"):
        await interaction.followup.send(f"No live price for {ticker}.")
        return
    color = 0x2ECC71 if (snap.get("day_pct") or 0) >= 0 else 0xE74C3C
    e = _embed(f"{ticker}  ·  ${snap['last']:.2f}",
               snap.get("name") or "", color=color)
    e.add_field(name="Day %", value=f"{snap.get('day_pct') or 0:+.2f}%", inline=True)
    e.add_field(name="RSI(14)", value=f"{snap.get('rsi14') or 0:.1f}", inline=True)
    if snap.get("hi_52w"):
        e.add_field(name="52w range",
                    value=f"${snap['lo_52w']:.2f} – ${snap['hi_52w']:.2f}", inline=True)
    for f in monitor_mod.fundamentals_summary_fields(snap.get("fundamentals", {})):
        e.add_field(name=f["name"], value=f["value"], inline=f.get("inline", True))
    await interaction.followup.send(embed=e)


# ─────────────────────────────────────────────────────────────────
# /portfolio — P/L table
# ─────────────────────────────────────────────────────────────────
@tree.command(name="portfolio", description="Show portfolio holdings with P/L (live prices)")
async def cmd_portfolio(interaction: discord.Interaction):
    await interaction.response.defer(thinking=True)

    def _build():
        conn = get_conn()
        rows = conn.execute("""
            SELECT ticker, shares, cost_basis, cost_total FROM portfolio ORDER BY ticker
        """).fetchall()
        conn.close()
        if not rows:
            return None
        out = []
        tot_cost = tot_val = 0.0
        for tk, sh, cb, ct in rows:
            try:
                fi = yf.Ticker(tk).fast_info
                last = fi.get("last_price") or fi.get("lastPrice")
            except Exception:
                last = None
            if last is None:
                out.append((tk, sh, cb, ct, None, None, None, None))
                continue
            mkt = sh * last
            cost = ct or (sh * (cb or 0))
            pl = mkt - cost
            plpct = (pl / cost * 100) if cost else 0
            tot_cost += cost; tot_val += mkt
            out.append((tk, sh, cb, ct, float(last), mkt, pl, plpct))
        return out, tot_cost, tot_val

    res = await asyncio.to_thread(_build)
    if res is None:
        await interaction.followup.send("Portfolio is empty. Add holdings with `/add`.")
        return
    out, tot_cost, tot_val = res
    pl_tot = tot_val - tot_cost
    plpct_tot = (pl_tot / tot_cost * 100) if tot_cost else 0
    color = 0x2ECC71 if pl_tot >= 0 else 0xE74C3C
    e = _embed(f"Portfolio  ·  ${tot_val:,.0f}  ({pl_tot:+,.0f} / {plpct_tot:+.1f}%)",
               f"Cost basis: ${tot_cost:,.0f}", color=color)
    for tk, sh, cb, ct, last, mkt, pl, plpct in out:
        if last is None:
            e.add_field(name=tk, value="no live price", inline=False)
            continue
        e.add_field(
            name=f"{tk}  ·  {sh:.4f} sh",
            value=(f"@ ${cb or 0:.2f} → ${last:.2f}  ·  "
                   f"${mkt:,.0f}  ·  ${pl:+,.0f} ({plpct:+.1f}%)"),
            inline=False,
        )
    await interaction.followup.send(embed=e)


# ─────────────────────────────────────────────────────────────────
# /why — AI commentary
# ─────────────────────────────────────────────────────────────────
@tree.command(name="why", description="AI: what's happening with this ticker and why")
@app_commands.describe(ticker="Ticker to explain")
async def cmd_why(interaction: discord.Interaction, ticker: str):
    await interaction.response.defer(thinking=True)
    ticker = ticker.upper().strip()
    try:
        snap = await _snapshot_async(ticker)
    except Exception as e:
        await interaction.followup.send(f"Failed: {e}")
        return
    text, items = await asyncio.to_thread(
        generate_commentary, snap, snap.get("fundamentals"), snap.get("name")
    )
    color = 0x3498DB
    if snap.get("day_pct") is not None:
        color = 0x2ECC71 if snap["day_pct"] >= 0 else 0xE74C3C
    e = _embed(f"{ticker}  ·  What's happening and why", text, color=color)
    if items:
        srcs = "\n".join(f"• [{h['title'][:90]}]({h['link']})" if h.get('link')
                          else f"• {h['title'][:90]}" for h in items[:5])
        e.add_field(name="Sources", value=srcs[:1024], inline=False)
    await interaction.followup.send(embed=e)


# ─────────────────────────────────────────────────────────────────
# /news — recent headlines
# ─────────────────────────────────────────────────────────────────
@tree.command(name="news", description="Recent headlines for a ticker")
@app_commands.describe(ticker="Ticker")
async def cmd_news(interaction: discord.Interaction, ticker: str):
    await interaction.response.defer(thinking=True)
    ticker = ticker.upper().strip()
    try:
        items = await asyncio.to_thread(get_context, ticker, None, 8)
    except Exception as e:
        await interaction.followup.send(f"Failed: {e}")
        return
    if not items:
        await interaction.followup.send(f"No recent headlines for {ticker}.")
        return
    e = _embed(f"{ticker}  ·  recent headlines")
    body = "\n".join(
        f"• [{h['title'][:100]}]({h['link']})  · _{h.get('publisher','')}_"
        if h.get("link") else f"• {h['title'][:100]}"
        for h in items[:10]
    )
    e.description = body[:4000]
    await interaction.followup.send(embed=e)


# ─────────────────────────────────────────────────────────────────
# /politicians — recent trades on a ticker
# ─────────────────────────────────────────────────────────────────
@tree.command(name="politicians", description="Political trades on a ticker (last 90d)")
@app_commands.describe(ticker="Ticker")
async def cmd_politicians(interaction: discord.Interaction, ticker: str):
    await interaction.response.defer(thinking=True)
    ticker = ticker.upper().strip()

    def _q():
        conn = get_conn()
        rows = conn.execute("""
            SELECT transaction_date, disclosure_date, chamber, politician, party,
                   transaction_type, amount_min, amount_max
            FROM political_trades WHERE ticker=?
            ORDER BY transaction_date DESC LIMIT 12
        """, (ticker,)).fetchall()
        conn.close()
        return rows

    rows = await asyncio.to_thread(_q)
    if not rows:
        await interaction.followup.send(
            f"No political trades on {ticker} in cache. "
            f"Run `python scripts/politicians.py fetch --source finnhub --tickers {ticker}` "
            f"(needs free Finnhub key) for per-trade data."
        )
        return
    e = _embed(f"{ticker}  ·  political trades")
    for td, dd, ch, pol, pty, tp, lo, hi in rows[:10]:
        amt = f"${(lo or 0):,.0f}–${(hi or 0):,.0f}"
        e.add_field(
            name=f"{pol} ({pty or '?'}, {ch})",
            value=f"{tp or '?'} · {amt} · tx {td or '?'} · disclosed {dd or '?'}",
            inline=False,
        )
    await interaction.followup.send(embed=e)


# ─────────────────────────────────────────────────────────────────
# /alerts — list active alert rules
# ─────────────────────────────────────────────────────────────────
@tree.command(name="alerts", description="List active alert rules")
async def cmd_alerts(interaction: discord.Interaction):
    await interaction.response.defer(thinking=True)
    def _q():
        conn = get_conn()
        rows = conn.execute("""
            SELECT rule_id, ticker, kind, threshold, direction, cooldown_min, notes
            FROM alert_rules WHERE enabled=1 ORDER BY ticker, kind
        """).fetchall()
        conn.close()
        return rows
    rows = await asyncio.to_thread(_q)
    if not rows:
        await interaction.followup.send("No active rules.")
        return
    e = _embed("Active alert rules")
    for rid, tk, kind, thr, dirn, cd, note in rows[:24]:
        thr_s = ""
        if thr is not None:
            thr_s = f" · {dirn or ''} {thr}"
        e.add_field(
            name=f"#{rid}  {tk}  {kind}",
            value=f"{note or ''}{thr_s} · cooldown {cd}m",
            inline=False,
        )
    await interaction.followup.send(embed=e)


# ─────────────────────────────────────────────────────────────────
# /check — manually trigger a monitor pass
# ─────────────────────────────────────────────────────────────────
@tree.command(name="check", description="Run a monitor pass now (alerts post via webhook)")
async def cmd_check(interaction: discord.Interaction):
    await interaction.response.defer(thinking=True)
    def _run():
        conn = get_conn()
        n = monitor_mod.run_once(conn, dry_run=False)
        conn.close()
        return n
    n = await asyncio.to_thread(_run)
    await interaction.followup.send(f"Monitor pass complete — {n} alert(s) fired.")


# ─────────────────────────────────────────────────────────────────
# /add — add a portfolio position
# ─────────────────────────────────────────────────────────────────
@tree.command(name="add", description="Add a position to your portfolio")
@app_commands.describe(ticker="Ticker", shares="Number of shares/units",
                        cost="Average cost per share (optional)")
async def cmd_add(interaction: discord.Interaction, ticker: str, shares: float,
                   cost: float | None = None):
    await interaction.response.defer(thinking=True)
    def _run():
        conn = get_conn()
        portfolio_mod.add(conn, ticker, shares, cost)
        conn.close()
    await asyncio.to_thread(_run)
    msg = f"Added {ticker.upper()}: {shares} shares"
    if cost is not None:
        msg += f" @ ${cost:.2f}  (total ${shares*cost:,.2f})"
    await interaction.followup.send(msg)


# ─────────────────────────────────────────────────────────────────
# /swing — run the swing screener and post top candidates
# ─────────────────────────────────────────────────────────────────
@tree.command(name="swing",
               description="Run swing screener (BOUNCE/PULLBACK/CAPITULATION) and show top candidates")
@app_commands.describe(top="How many to show (default 5)")
async def cmd_swing(interaction: discord.Interaction, top: int = 5):
    await interaction.response.defer(thinking=True)

    def _run():
        conn = get_conn()
        candidates = swing_mod.screen_all(conn, use_ai=False)
        conn.close()
        return candidates

    candidates = await asyncio.to_thread(_run)
    if not candidates:
        await interaction.followup.send(
            "No swing candidates today across the universe.")
        return

    n = min(top, len(candidates))
    e = _embed(f"Swing screen — {n} of {len(candidates)} candidate(s)",
               f"Top {n} ranked by composite score (quant + fundamentals + earnings):",
               color=0x2ECC71)
    for r in candidates[:n]:
        f = r["fundamentals"]
        ear = r["earnings"]
        good = [g[6:] for g in (f.get("flags", []) + ear.get("flags", []))
                if g.startswith("good")][:3]
        warn = [w[6:] for w in (f.get("flags", []) + ear.get("flags", []))
                if w.startswith("warn")][:2]
        val_parts = [
            f"**Setup:** {', '.join(r['setups'])}  ·  **Score:** {r['composite_score']}",
            f"RSI {r['rsi14']:.1f} · off 52w hi {(r['dd_52w_high']*100):+.1f}% · "
            f"vs 200dMA {(r['dist_200ma']*100):+.1f}% · 6m mom {(r['mom_6m']*100):+.1f}%",
        ]
        if f.get("pe") and f.get("target"):
            val_parts.append(
                f"P/E {f['pe']:.1f}  ·  Fwd P/E {f.get('fwd_pe', 0):.1f}  ·  "
                f"target ${f['target']:.2f} ({f.get('target_upside_pct', 0):+.0f}%)")
        if ear.get("history"):
            beat_s = "/".join(f"{h['beat']:+.0f}%" for h in ear["history"][:4])
            val_parts.append(f"Earnings: {beat_s}  ·  streak {ear.get('beat_streak', 0)}q")
        if good:
            val_parts.append("✓ " + " · ".join(good))
        if warn:
            val_parts.append("⚠ " + " · ".join(warn))
        e.add_field(
            name=f"{r['ticker']}  ·  ${r['price']:.2f}",
            value="\n".join(val_parts)[:1024],
            inline=False,
        )
    await interaction.followup.send(embed=e)


# ─────────────────────────────────────────────────────────────────
# /copy_pols — recent buys from top-performing Congress members
# ─────────────────────────────────────────────────────────────────
@tree.command(name="copy_pols",
               description="Recent buys from top-performing Congressional members (45d window)")
@app_commands.describe(days="Look-back window (default 45)",
                        tier="Max politician tier 1-3 (default 2)")
async def cmd_copy_pols(interaction: discord.Interaction,
                          days: int = 45, tier: int = 2):
    await interaction.response.defer(thinking=True)

    def _run():
        conn = get_conn()
        candidates = copy_pol_mod.rank_candidates(
            conn, days=days, min_tier=tier, skip_owned=True)
        # also stats
        total = conn.execute(
            "SELECT COUNT(*) FROM political_trades").fetchone()[0]
        with_ticker = conn.execute(
            "SELECT COUNT(*) FROM political_trades "
            "WHERE ticker IS NOT NULL AND ticker != ''").fetchone()[0]
        conn.close()
        return candidates, total, with_ticker

    candidates, total, with_ticker = await asyncio.to_thread(_run)
    if not candidates:
        msg = (f"No buys from tracked politicians in last {days} days.\n"
               f"Cache: {total:,} records ({with_ticker:,} with ticker).")
        if with_ticker == 0:
            msg += ("\n**Strategy dormant** — political_trades has no "
                    "per-trade data. Add a free Finnhub key to "
                    "`config/finnhub.json`, then run `politicians.py fetch "
                    "--source finnhub`.")
        await interaction.followup.send(msg)
        return
    e = _embed(f"Copy-politicians — {len(candidates)} ticker(s)",
                f"Tier <={tier}, last {days}d. Ranked by score (tier + cluster + size + recency).",
                color=0x2ECC71)
    for b in candidates[:5]:
        pols = ", ".join(sorted({x["politician"] for x in b["buys"]}))
        latest = b["buys"][0]
        amt = f"${latest['amount_min'] or 0:,.0f}–${latest['amount_max'] or 0:,.0f}"
        e.add_field(
            name=f"{b['ticker']}  ·  score {b['score']}",
            value=(f"**Bought by:** {pols}\n"
                   f"Tier {b['max_tier']} · {len(b['buys'])} buy(s) · "
                   f"latest {b['latest_date']} ({b['days_since']}d ago)\n"
                   f"Max size: {amt}"),
            inline=False,
        )
    await interaction.followup.send(embed=e)


# ─────────────────────────────────────────────────────────────────
# /swing_pols — committee-filtered politician buys
# ─────────────────────────────────────────────────────────────────
@tree.command(name="swing_pols",
               description="Recent in-jurisdiction BUYS from tracked politicians (highest-signal)")
@app_commands.describe(days="Look-back window in days (default 30)",
                        top="Max to show (default 8)")
async def cmd_swing_pols(interaction: discord.Interaction,
                          days: int = 30, top: int = 8):
    await interaction.response.defer(thinking=True)

    def _run():
        from politician_backtest import (jurisdiction_sectors, trade_sector,
                                            POLITICIAN_COMMITTEES, is_buy as ib)
        from datetime import timedelta as _td
        conn = get_conn()
        cutoff = (datetime.utcnow() - _td(days=days)).strftime("%Y-%m-%d")
        rows = conn.execute("""
            SELECT trade_id, transaction_date, disclosure_date, chamber,
                   politician, party, ticker, transaction_type,
                   amount_min, amount_max, raw_json
            FROM political_trades
            WHERE disclosure_date >= ? AND ticker IS NOT NULL AND ticker != ''
            ORDER BY disclosure_date DESC, transaction_date DESC
        """, (cutoff,)).fetchall()
        hits = []
        for (tid, td, dd, ch, pol, pty, tk, tt, amin, amax, raw) in rows:
            if not ib(tt):
                continue
            jur = jurisdiction_sectors(pol)
            if not jur:
                continue
            sec = trade_sector(raw)
            if sec not in jur:
                continue
            comms = POLITICIAN_COMMITTEES.get(pol, set())
            hits.append({
                "ticker": tk, "politician": pol, "party": pty,
                "chamber": ch, "sector": sec, "tx_date": td,
                "disclosure_date": dd, "amount_min": amin,
                "amount_max": amax, "committees": list(comms),
            })
        conn.close()
        return hits

    hits = await asyncio.to_thread(_run)
    if not hits:
        await interaction.followup.send(
            f"No in-jurisdiction politician buys in last {days} days. "
            "Run `python scripts/politicians_full.py fetch` to refresh.")
        return
    e = _embed(f"Committee buys — {len(hits)} hit(s)",
                f"Tracked politicians buying stocks in their oversight sectors "
                f"(last {days}d). Highest-signal politician alert.",
                color=0x2ECC71)
    for h in hits[:top]:
        amt = f"${(h['amount_min'] or 0):,.0f}-${(h['amount_max'] or 0):,.0f}"
        comm_str = ", ".join(sorted(h["committees"])).replace("_", " ").title()
        e.add_field(
            name=f"{h['ticker']}  ·  {h['politician']}",
            value=(f"**Sector:** {h['sector'].replace('-', ' ').title()}  ·  "
                   f"**Committee(s):** {comm_str}\n"
                   f"{h['party']} · {(h['chamber'] or '?').title()} · "
                   f"tx {h['tx_date']}, disclosed {h['disclosure_date']}\n"
                   f"Amount: {amt}"),
            inline=False,
        )
    await interaction.followup.send(embed=e)


# ─────────────────────────────────────────────────────────────────
# /remove — remove a portfolio position
# ─────────────────────────────────────────────────────────────────
@tree.command(name="remove", description="Remove a position from your portfolio")
@app_commands.describe(ticker="Ticker to remove")
async def cmd_remove(interaction: discord.Interaction, ticker: str):
    await interaction.response.defer(thinking=True)
    def _run():
        conn = get_conn()
        portfolio_mod.remove(conn, ticker)
        conn.close()
    await asyncio.to_thread(_run)
    await interaction.followup.send(f"Removed {ticker.upper()}.")


# ─────────────────────────────────────────────────────────────────
# Lifecycle
# ─────────────────────────────────────────────────────────────────
@client.event
async def on_ready():
    print(f"  logged in as {client.user} ({client.user.id})")
    guild_id = CFG.get("guild_id")
    try:
        if guild_id:
            g = discord.Object(id=int(guild_id))
            tree.copy_global_to(guild=g)
            synced = await tree.sync(guild=g)
            print(f"  synced {len(synced)} commands to guild {guild_id}")
        else:
            synced = await tree.sync()
            print(f"  synced {len(synced)} global commands (may take up to 1h to appear)")
    except Exception as e:
        print(f"  command sync failed: {e}")


@tree.error
async def on_app_command_error(interaction: discord.Interaction,
                                  error: app_commands.AppCommandError):
    traceback.print_exception(type(error), error, error.__traceback__)
    msg = f"Command failed: {error}"
    if interaction.response.is_done():
        await interaction.followup.send(msg)
    else:
        await interaction.response.send_message(msg, ephemeral=True)


def main():
    init_schema()
    token = CFG.get("token")
    if not token:
        sys.exit(
            "No bot token configured.\n"
            "Set DISCORD_BOT_TOKEN env var or create config/discord_bot.json:\n"
            '  {"token": "...", "guild_id": 123456789}'
        )
    client.run(token)


if __name__ == "__main__":
    main()
