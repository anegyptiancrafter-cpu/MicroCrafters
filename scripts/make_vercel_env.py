"""Build a Vercel-ready env file (`vercel.env`) from your local `.env`.

Usage:
    python scripts/make_vercel_env.py --url https://<your-app>.vercel.app

It copies only the variables the Vercel deployment needs, forces serverless-safe values
(webhook mode, 20s LLM timeout), and generates any missing random secrets. Secret values are
never printed. Import the result in Vercel: Project -> Settings -> Environment Variables ->
"Import .env" (or paste its content). `vercel.env` is git-ignored; delete it after importing.
"""

from __future__ import annotations

import argparse
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

COPY_KEYS = [
    "DATABASE_URL",
    "TELEGRAM_BOT_TOKEN", "OWNER_TELEGRAM_CHAT_ID",
    "LLM_PRIMARY_PROVIDER", "LLM_PROVIDER_ORDER",
    "GEMINI_API_KEY", "GEMINI_MODELS", "GEMINI_COMPAT_MODELS", "GEMINI_REASONING_EFFORT",
    "GEMINI_PRIMARY_MODEL", "GEMINI_FALLBACK_MODEL", "GEMINI_FALLBACK_MODELS", "GEMINI_PLANNER_MODEL",
    "GROQ_API_KEY", "GROQ_MODELS", "GROQ_MODEL", "GROQ_FALLBACK_MODELS",
    "CODIV_API_KEY", "CODIV_MODEL", "CODIV_BASE_URL",
    "SANDBASE_API_KEY", "SANDBASE_MODEL", "COARENA_API_KEY", "COARENA_MODEL",
    "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_MODEL",
    "SYSTEM1_BACKEND", "OPENJEV_API_URL", "OPENJEV_API_KEY",
    "STT_PRIMARY_PROVIDER", "ELEVENLABS_API_KEY", "ELEVENLABS_SCRIBE_MODEL",
    "OPENAI_API_KEY", "OPENAI_STT_MODEL", "STT_MIN_CONFIDENCE",
    "BAKERY_NAME_AR", "BAKERY_NAME_EN", "TIMEZONE",
    "STRICT_LIVE_AI", "LOCAL_FALLBACK", "APPROVAL_REMINDER_MIN",
    "PSEUDONYM_SALT",
]
GENERATED = ["CONSOLE_AUTH_TOKEN", "DASHBOARD_JWT_SECRET", "CRON_SECRET", "TELEGRAM_WEBHOOK_SECRET"]
SECRETISH = ("KEY", "TOKEN", "SECRET", "DATABASE_URL")


def parse_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if not KEY_RE.match(key):
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        values[key] = val  # later lines win
    return values


def fmt(key: str, val: str) -> str:
    return f'{key}="{val}"' if re.search(r"[\s#]", val) else f"{key}={val}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="", help="Your Vercel URL, e.g. https://my-app.vercel.app")
    ap.add_argument("--env", default=str(ROOT / ".env"))
    ap.add_argument("--out", default=str(ROOT / "vercel.env"))
    args = ap.parse_args()

    src = parse_env(Path(args.env))
    if not src:
        print(f"No variables found in {args.env}. Create your .env first.", file=sys.stderr)
        return 1
    previous = parse_env(Path(args.out))  # keep generated secrets stable between runs

    out: dict[str, str] = {k: src[k] for k in COPY_KEYS if src.get(k, "") != ""}
    notes: list[str] = []

    for k in GENERATED:
        val = src.get(k) or previous.get(k)
        if not val:
            val = secrets.token_hex(32)
            notes.append(f"generated a new random {k}")
        out[k] = val

    out["APP_ENV"] = "production"
    out["TELEGRAM_MODE"] = "webhook"
    out["LLM_TIMEOUT_SEC"] = "20"
    if args.url:
        out["TELEGRAM_WEBHOOK_URL"] = args.url.rstrip("/") + "/webhook/telegram"
    else:
        notes.append("no --url given: set TELEGRAM_WEBHOOK_URL after the first deploy")

    problems: list[str] = []
    if not out.get("DATABASE_URL"):
        problems.append("DATABASE_URL is missing (Supabase Transaction pooler, port 6543)")
    elif ":6543/" not in out["DATABASE_URL"]:
        problems.append("DATABASE_URL does not use port 6543 (use the Transaction pooler)")
    if not out.get("TELEGRAM_BOT_TOKEN"):
        problems.append("TELEGRAM_BOT_TOKEN is missing")
    if not any(out.get(k) for k in ("GEMINI_API_KEY", "GROQ_API_KEY", "SANDBASE_API_KEY", "COARENA_API_KEY")):
        problems.append("no LLM API key found (GEMINI_API_KEY / GROQ_API_KEY / ...)")

    lines = [fmt(k, v) for k, v in out.items()]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {args.out} with {len(out)} variables:")
    for k, v in out.items():
        shown = "<hidden>" if any(t in k for t in SECRETISH) else v
        print(f"  {k} = {shown}")
    for n in notes:
        print(f"note: {n}")
    for p in problems:
        print(f"WARNING: {p}")
    print("\nNext: Vercel -> Settings -> Environment Variables -> Import .env, then delete vercel.env.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
