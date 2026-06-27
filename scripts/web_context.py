"""Free web-context fetcher for ticker headlines.

Two sources, in order:
  1. yfinance Ticker.news  — already cached by _fetch_data.py, but we re-pull live
                              to catch breaking items between fetches
  2. Google News RSS       — free, no API key, returns recent headlines for any query
                              endpoint: https://news.google.com/rss/search?q=<ticker>+stock

Returns a list of dicts: {title, publisher, link, published, summary}
"""
from __future__ import annotations

import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime

import yfinance as yf

USER_AGENT = "Mozilla/5.0 (compatible; StockAnalysisBot/1.0)"


def _strip_html(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").strip()


def fetch_yf_news(ticker: str, limit: int = 8) -> list[dict]:
    out = []
    try:
        items = yf.Ticker(ticker).news or []
    except Exception:
        items = []
    for n in items[:limit]:
        c = n.get("content") or n
        title = c.get("title", "")
        pub = c.get("pubDate") or c.get("providerPublishTime")
        if isinstance(pub, (int, float)):
            pub = datetime.utcfromtimestamp(pub).strftime("%Y-%m-%d %H:%M")
        publisher = ""
        if isinstance(c.get("provider"), dict):
            publisher = c["provider"].get("displayName", "")
        else:
            publisher = c.get("publisher", "")
        link = ""
        if isinstance(c.get("canonicalUrl"), dict):
            link = c["canonicalUrl"].get("url", "")
        else:
            link = c.get("link", "")
        summary = c.get("summary") or c.get("description", "")
        if title:
            out.append({
                "title": title, "publisher": publisher, "link": link,
                "published": str(pub) if pub else "", "summary": _strip_html(summary),
            })
    return out


def fetch_google_news(query: str, limit: int = 8) -> list[dict]:
    q = urllib.parse.quote_plus(f"{query} stock")
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    out = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=10) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        for item in root.iter("item"):
            t = item.findtext("title") or ""
            link = item.findtext("link") or ""
            pub = item.findtext("pubDate") or ""
            src_el = item.find("source")
            publisher = src_el.text if src_el is not None else ""
            desc = _strip_html(item.findtext("description") or "")
            if t:
                out.append({
                    "title": t, "publisher": publisher, "link": link,
                    "published": pub, "summary": desc[:400],
                })
            if len(out) >= limit:
                break
    except Exception as e:
        print(f"  google news fetch failed for {query}: {e}")
    return out


def get_context(ticker: str, company_name: str | None = None,
                 limit: int = 8) -> list[dict]:
    """Combined: yfinance + Google News, de-duped by title."""
    items = fetch_yf_news(ticker, limit=limit)
    seen = {i["title"].lower() for i in items}
    q = company_name or ticker
    for it in fetch_google_news(q, limit=limit):
        if it["title"].lower() not in seen:
            items.append(it)
            seen.add(it["title"].lower())
        if len(items) >= limit * 2:
            break
    return items[: limit * 2]


def format_for_prompt(items: list[dict]) -> str:
    if not items:
        return "(no recent headlines available)"
    lines = []
    for i, it in enumerate(items[:12], 1):
        bits = [f"{i}. {it['title']}"]
        if it.get("publisher"):
            bits.append(f"({it['publisher']})")
        if it.get("published"):
            bits.append(f"[{it['published']}]")
        lines.append(" ".join(bits))
        if it.get("summary"):
            lines.append(f"   {it['summary'][:240]}")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse, sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    p = argparse.ArgumentParser()
    p.add_argument("ticker")
    p.add_argument("--name", help="Company name (improves Google News results)")
    p.add_argument("--limit", type=int, default=8)
    args = p.parse_args()
    items = get_context(args.ticker, args.name, args.limit)
    print(format_for_prompt(items))
