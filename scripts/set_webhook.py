"""Point the Telegram bot at the deployed server (or switch back to long polling).

    python scripts/set_webhook.py https://your-app.vercel.app/webhook/telegram
    python scripts/set_webhook.py --delete        # back to local polling

Reads TELEGRAM_BOT_TOKEN and TELEGRAM_WEBHOOK_SECRET from .env. The same secret must be set in
the Vercel project's environment variables (TELEGRAM_WEBHOOK_SECRET).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("url", nargs="?", help="public https URL ending in /webhook/telegram")
    parser.add_argument("--delete", action="store_true", help="remove the webhook")
    args = parser.parse_args()

    settings = Settings()
    token = settings.telegram_bot_token.strip()
    if not token:
        print("TELEGRAM_BOT_TOKEN is not set in .env")
        return 1
    base = f"{settings.telegram_api_base_url.rstrip('/')}/bot{token}"

    if args.delete:
        r = httpx.post(f"{base}/deleteWebhook", json={"drop_pending_updates": False}, timeout=15)
        print("Webhook removed; polling can be used again." if r.is_success else f"Failed: {r.status_code}")
        return 0 if r.is_success else 1

    url = (args.url or settings.telegram_webhook_url).strip()
    secret = settings.telegram_webhook_secret.strip()
    if not url.startswith("https://"):
        print("Give the public https URL, e.g. https://your-app.vercel.app/webhook/telegram")
        return 1
    if not secret:
        print("TELEGRAM_WEBHOOK_SECRET is not set in .env (any long random string).")
        return 1
    r = httpx.post(
        f"{base}/setWebhook",
        json={
            "url": url,
            "secret_token": secret,
            "allowed_updates": ["message", "edited_message", "callback_query"],
        },
        timeout=15,
    )
    print(f"Webhook set to {url}" if r.is_success else f"Failed: {r.status_code} {r.text[:200]}")
    return 0 if r.is_success else 1


if __name__ == "__main__":
    raise SystemExit(main())
