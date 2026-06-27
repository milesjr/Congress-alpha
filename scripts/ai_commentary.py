"""AI 'what's happening and why' commentary via the Anthropic API.

Requires ANTHROPIC_API_KEY in the environment (or in config/anthropic.json).
If neither is set, returns a plain-English fallback that summarizes the
quantitative data without an LLM call — so the monitor never breaks.

Used by monitor.py to enrich alert embeds with a short, sourced narrative
that cites the headlines it actually saw.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from web_context import get_context, format_for_prompt

ANTHROPIC_KEY_PATH = Path(__file__).resolve().parents[1] / "config" / "anthropic.json"
DEFAULT_MODEL = "claude-haiku-4-5-20251001"   # fast + cheap for short commentary


def get_api_key() -> str | None:
    k = os.environ.get("ANTHROPIC_API_KEY")
    if k:
        return k
    if ANTHROPIC_KEY_PATH.exists():
        try:
            return json.loads(ANTHROPIC_KEY_PATH.read_text()).get("api_key")
        except Exception:
            return None
    return None


def _fallback_commentary(snap: dict, items: list[dict]) -> str:
    """No-LLM fallback: stitch together quantitative facts + top headline."""
    bits = []
    if snap.get("day_pct") is not None:
        direction = "rose" if snap["day_pct"] > 0 else "fell"
        bits.append(f"{snap['ticker']} {direction} {abs(snap['day_pct']):.2f}% today.")
    if items:
        bits.append(f"Top headline: \"{items[0]['title']}\""
                    + (f" ({items[0]['publisher']})" if items[0].get('publisher') else ""))
    return " ".join(bits) or "No commentary available."


def generate_commentary(snap: dict, fundamentals: dict | None = None,
                          company_name: str | None = None,
                          max_tokens: int = 220,
                          model: str = DEFAULT_MODEL) -> tuple[str, list[dict]]:
    """Generate a 2-3 sentence 'what's happening and why' narrative.

    Returns (commentary_text, headlines_used). headlines_used is included so
    the caller can surface the sources alongside the narrative.
    """
    items = get_context(snap["ticker"], company_name or snap.get("name"), limit=8)
    key = get_api_key()
    if not key:
        return _fallback_commentary(snap, items), items

    # Build prompt
    snap_lines = [
        f"Ticker: {snap['ticker']}" + (f" ({company_name or snap.get('name') or ''})"),
        f"Last price: ${snap['last']:.2f}" if snap.get("last") else "",
        f"Day change: {snap['day_pct']:+.2f}%" if snap.get("day_pct") is not None else "",
        f"52w range: ${snap.get('lo_52w', 0):.2f}–${snap.get('hi_52w', 0):.2f}"
            if snap.get("hi_52w") else "",
        f"RSI(14): {snap['rsi14']:.1f}" if snap.get("rsi14") else "",
    ]
    if fundamentals:
        fd = []
        for k, label in [("trailing_pe", "P/E"), ("forward_pe", "Fwd P/E"),
                          ("price_to_sales", "P/S"), ("price_to_book", "P/B"),
                          ("ev_to_ebitda", "EV/EBITDA"), ("market_cap", "Mkt cap"),
                          ("profit_margins", "Profit margin"),
                          ("revenue_growth", "Rev growth YoY"),
                          ("earnings_growth", "EPS growth YoY"),
                          ("analyst_mean", "Analyst rating (1=buy)"),
                          ("target_mean_price", "Avg target"),
                          ("beta", "Beta")]:
            v = fundamentals.get(k)
            if v is None:
                continue
            if k == "market_cap":
                fd.append(f"{label} ${v/1e9:.1f}B")
            elif k in ("profit_margins", "revenue_growth", "earnings_growth"):
                fd.append(f"{label} {v*100:.1f}%")
            elif k == "target_mean_price":
                fd.append(f"{label} ${v:.2f}")
            else:
                fd.append(f"{label} {v:.2f}")
        if fd:
            snap_lines.append("Valuation: " + " · ".join(fd))

    quant_block = "\n".join(l for l in snap_lines if l)
    news_block = format_for_prompt(items)

    prompt = f"""You are a buy-side equity analyst writing a 2-3 sentence brief on what is happening with this stock RIGHT NOW and WHY.

Quantitative snapshot:
{quant_block}

Recent headlines (last few days):
{news_block}

Write a tight 2-3 sentence narrative that:
- Says what happened (the move) and what is most likely driving it, citing the SPECIFIC headline(s).
- Avoids generic boilerplate. No "investors should consider..." or "time will tell."
- If headlines do not explain the move, say so honestly and point to what to watch.
- Do not give buy/sell advice.

Output the narrative only — no preamble, no bullet points."""

    try:
        import urllib.request
        body = json.dumps({
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=body,
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read())
        text = "".join(b.get("text", "") for b in data.get("content", [])).strip()
        return text or _fallback_commentary(snap, items), items
    except Exception as e:
        print(f"  Anthropic call failed ({e}) — using fallback")
        return _fallback_commentary(snap, items), items


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("ticker")
    args = p.parse_args()
    import yfinance as yf
    t = yf.Ticker(args.ticker)
    info = t.info or {}
    fi = t.fast_info or {}
    snap = {
        "ticker": args.ticker,
        "name": info.get("shortName"),
        "last": fi.get("last_price") or info.get("currentPrice"),
        "day_pct": ((fi.get("last_price") / fi.get("previous_close") - 1) * 100)
                    if fi.get("last_price") and fi.get("previous_close") else None,
        "hi_52w": fi.get("year_high"), "lo_52w": fi.get("year_low"),
    }
    fundamentals = {
        "trailing_pe": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "price_to_sales": info.get("priceToSalesTrailing12Months"),
        "price_to_book": info.get("priceToBook"),
        "ev_to_ebitda": info.get("enterpriseToEbitda"),
        "market_cap": info.get("marketCap"),
        "profit_margins": info.get("profitMargins"),
        "revenue_growth": info.get("revenueGrowth"),
        "earnings_growth": info.get("earningsGrowth"),
        "analyst_mean": info.get("recommendationMean"),
        "target_mean_price": info.get("targetMeanPrice"),
        "beta": info.get("beta"),
    }
    text, items = generate_commentary(snap, fundamentals, info.get("shortName"))
    print("\n" + text + "\n")
    print(f"--- {len(items)} headlines used ---")
    for it in items[:5]:
        print(f"  • {it['title']}  ({it.get('publisher','')})")
