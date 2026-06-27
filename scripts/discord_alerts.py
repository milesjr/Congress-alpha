"""Discord webhook sender for portfolio alerts.

Setup once:
  1. In your Discord server: Server Settings -> Integrations -> Webhooks -> New Webhook.
  2. Copy webhook URL.
  3. Save it to either:
        env var:   DISCORD_WEBHOOK_URL
        or file:   ../config/discord.json   {"webhook_url": "https://discord.com/api/webhooks/..."}

Usage from other scripts:
    from discord_alerts import send_alert
    send_alert(title="GRAB price alert", message="Down 5% today", color=0xE74C3C)

Direct test:
    python discord_alerts.py --test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "discord.json"

# Color presets (Discord embed colors)
COLOR_GREEN  = 0x2ECC71   # bull / beat
COLOR_RED    = 0xE74C3C   # bear / miss
COLOR_BLUE   = 0x3498DB   # info
COLOR_YELLOW = 0xF1C40F   # warning / heads-up
COLOR_PURPLE = 0x9B59B6   # earnings


def get_webhook_url() -> str | None:
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if url:
        return url
    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text())
            return cfg.get("webhook_url")
        except Exception as e:
            print(f"  failed to parse {CONFIG_PATH}: {e}")
    return None


def send_alert(title: str, message: str, color: int = COLOR_BLUE,
                fields: list[dict] | None = None,
                url: str | None = None,
                webhook_url: str | None = None,
                dry_run: bool = False) -> bool:
    """Post a Discord embed. Returns True on success.

    fields: list of {"name": str, "value": str, "inline": bool}
    """
    embed = {
        "title": title[:256],
        "description": message[:4000],
        "color": color,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
    if url:
        embed["url"] = url
    if fields:
        embed["fields"] = [{"name": f["name"][:256],
                            "value": str(f["value"])[:1024],
                            "inline": f.get("inline", True)} for f in fields[:25]]

    payload = json.dumps({"embeds": [embed]}).encode("utf-8")

    if dry_run:
        try:
            print(json.dumps({"embeds": [embed]}, indent=2, ensure_ascii=False))
        except UnicodeEncodeError:
            print(json.dumps({"embeds": [embed]}, indent=2))
        return True

    hook = webhook_url or get_webhook_url()
    if not hook:
        print("  no DISCORD_WEBHOOK_URL configured — set env var or config/discord.json")
        return False

    req = urllib.request.Request(
        hook,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "StockAnalysisBot (https://github.com/local, 1.0)",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return 200 <= resp.status < 300
    except Exception as e:
        print(f"  Discord post failed: {e}")
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true", help="Send a test alert")
    p.add_argument("--dry-run", action="store_true", help="Print payload, don't POST")
    p.add_argument("--title", default="Test alert")
    p.add_argument("--message", default="If you see this, the webhook is wired up.")
    args = p.parse_args()

    if args.test:
        ok = send_alert(
            title=args.title,
            message=args.message,
            color=COLOR_BLUE,
            fields=[
                {"name": "Source", "value": "Stock Analysis monitor", "inline": True},
                {"name": "When", "value": datetime.now().strftime("%Y-%m-%d %H:%M"),
                 "inline": True},
            ],
            dry_run=args.dry_run,
        )
        print("  sent." if ok else "  FAILED.")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
