# MicroCraft Deployment Guide (`docs/DEPLOY.md`)

---

## 1. Local Development vs. Production Webhook Mode

- **Polling Mode (`TELEGRAM_MODE=polling`, default):** Requires zero inbound ports or TLS tunnels. At startup `TelegramPoller` automatically calls `deleteWebhook` (avoiding Telegram `409` conflicts), holds a SQLite instance lease (`poller_leases`) to avoid duplicate pollers under reload, and honors `Retry-After` backoff on HTTP `429`.
- **Webhook Mode (`TELEGRAM_MODE=webhook`):** Expose FastAPI over HTTPS and set:
  ```env
  TELEGRAM_MODE=webhook
  TELEGRAM_WEBHOOK_URL=https://your-domain.example/webhook/telegram
  TELEGRAM_WEBHOOK_SECRET=<long-random-32byte-hex>
  ```
  On startup, FastAPI calls Telegram `setWebhook` with `secret_token`. Every inbound `POST /webhook/telegram` verifies `X-Telegram-Bot-Api-Secret-Token` via `hmac.compare_digest` before touching `TelegramAdapter`.

---

## 2. Reverse Proxy / Tunnel Options

- **Cloudflare Tunnel (Quick Demo):**
  `cloudflared tunnel --url http://localhost:8000` → set `TELEGRAM_WEBHOOK_URL` to the HTTPS URL + `/webhook/telegram`.
- **Caddy / Nginx TLS Reverse Proxy:**
  Forward HTTPS traffic to `127.0.0.1:8000`, disable response buffering (`proxy_buffering off`) for Server-Sent Events on `/api/trace/{thread_id}`.

---

## 3. Enabling Live Google Sheets & Google Calendar

1. Create a Google Cloud Service Account and download the JSON key file **outside the repo** (or in `.env`-pointed non-git path).
2. Share the target Google Sheet and Google Calendar (`OWNER_CALENDAR_ID`) with the Service Account email.

---

## 4. Free 5-Minute External Cron (`cron-job.org`) for Vercel Hobby

Vercel Hobby only runs built-in Cron jobs once per day (`30 5 * * *` in `vercel.json`). To keep 10-minute HITL approval reminders, TTL expiry sweeps, and deposit follow-ups responsive at $0 cost:

1. Create a free job on [cron-job.org](https://cron-job.org).
2. **URL:** `https://<your-app>.vercel.app/api/cron/tick`
3. **Method:** `GET` (matches `@application.get("/api/cron/tick")` in `src/api/main.py`)
4. **Header:** `Authorization: Bearer <CRON_SECRET>`
5. **Schedule:** Every 5 minutes (`*/5 * * * *`)

---

## 5. Optional Google Calendar Sync

Set `GOOGLE_CALENDAR_ID` plus either `GOOGLE_CALENDAR_CREDENTIALS_JSON` (raw Service Account JSON string, recommended for Vercel/Docker) or `GOOGLE_SERVICE_ACCOUNT_JSON` (file path). Local SQLite/Postgres stays the primary source of truth, so Calendar API errors never block order approval.
3. Configure `.env`:
   ```env
   GOOGLE_SERVICE_ACCOUNT_JSON=/secure/path/service-account.json
   GOOGLE_SHEETS_SPREADSHEET_ID=<spreadsheet_id>
   LOCAL_FALLBACK=true
   ```
4. Run `python scripts/preflight.py` and check `orders_sheets` / `oven_calendar` report `LIVE`.

---

## 4. Storage, Backups & Containerization

- SQLite databases (`data/runtime/microcraft.db`, `langgraph_checkpoints.db`) run in **WAL mode** with `synchronous=NORMAL`.
- Back up safely using SQLite's online backup API (`sqlite3 data/runtime/microcraft.db ".backup backup.db"`).
- Docker: `docker compose up --build` binds port `8000`, loads `.env`, and mounts `./data/runtime` persistently.
- Reset synthetic state before demos: `python scripts/purge_runtime_data.py --all`.
