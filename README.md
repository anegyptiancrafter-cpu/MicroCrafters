<div align="center">

<img src="docs/assets/wasla-icon.png" alt="WASLA — Voice-to-Order Bakery AI Agent" width="132" />

# WASLA

### من الفويس إلى الطلبية · From a Voice Note to a Verified Bakery Order

**A fast, deterministic voice-and-text order operations AI agent for artisan bakeries and home kitchens.**  
Understands Levantine/Jordanian Arabic and English messages, collects missing order details one slot at a time, computes pricing, recipe BOM inventory, and oven capacity deterministically, and gates every consequential write behind explicit owner approval.

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LangGraph-Durable_HITL-E8A33A?style=for-the-badge" alt="LangGraph Durable HITL" />
  <img src="https://img.shields.io/badge/SQLite_WAL_%7C_Postgres-0B1220?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite WAL / Postgres" />
  <img src="https://img.shields.io/badge/External_Writes-Owner_Approved-159570?style=for-the-badge" alt="Owner Approved Writes" />
</p>

<p>
  <a href="#-architecture--workflow">Architecture</a> ·
  <a href="#-voice-to-order-lifecycle">Order Lifecycle</a> ·
  <a href="#-curated-3--4-menu">Menu</a> ·
  <a href="#-bot-commands">Commands</a> ·
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-verification--tests">Verification</a>
</p>

</div>

---

> [!IMPORTANT]
> **Core Trust Boundary — Zero LLM Write Authority:** Language models interpret messages and draft replies, **never** commit business mutations or invent numbers. Pricing, deposits, recipe Bill-of-Materials (BOM) deductions, and oven-slot capacity execute strictly in deterministic Python (`src/engine/`). Every order confirmation, calendar booking, inventory deduction, invoice generation, and procurement dispatch requires explicit owner approval, dry-run validation, idempotent execution, and SHA-256 audit logging.

---

## ✨ Why WASLA

| Pillar | What It Does |
| :--- | :--- |
| ⚡ **Sub-Millisecond Deterministic Routing** | Single-pass rule router ([`src/routing/intent_router.py`](src/routing/intent_router.py)) routes inquiries, chitchat, orders, owner ops, and escalations with zero external classifier latency. |
| 🎙️ **Dialect Voice & Text Understanding** | Handles Levantine/Jordanian Arabic, English, and Arabizi across voice notes (ElevenLabs Scribe v2 with Gemini/OpenAI/Whisper fallback) and text, wrapped in prompt-injection guardrails. |
| 🧮 **100% Deterministic Business Engine** | Menu matching, JOD pricing, 30% deposit tiers, recipe BOM stock checks, and 2-hour oven capacity scheduling run in pure Python + Pydantic ([`src/engine/`](src/engine/)). |
| 🛡️ **Replay-Safe Two-Node Owner HITL** | Split strictly into `dispatch_approval_card` (idempotent send) and `await_owner_decision` (`interrupt()`), ensuring retries or crashes never duplicate orders, bookings, or deductions. |
| 📋 **Curated 3 × 4 Menu & Clean `/reset`** | Professional 3-section × 4-dish menu accessible via `/menu` (AR/EN), plus reliable `/reset` that cleanly purges checkpoints, writes, and pending edits while preserving the SHA-256 audit chain. |
| 🔄 **Cache Hygiene & Channel Parity** | Auto-reloading `mtime + size` catalog/BOM/RAG caches, `Cache-Control: no-store` API headers, and identical LangGraph execution across Telegram, WhatsApp, Dashboard (`/app`), Console (`/console`), and CLI. |

---

## 🏛️ Architecture & Workflow

*Rendered with [Pele](https://github.com/obsidianmd/pele) — automatically adapts to GitHub Light and Dark themes. Open standalone SVG: [`wasla-architecture-dark.svg`](docs/assets/wasla-architecture-dark.svg) · [`wasla-architecture-light.svg`](docs/assets/wasla-architecture-light.svg).*

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wasla-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/wasla-architecture-light.svg" />
    <img src="docs/assets/wasla-architecture-dark.svg" alt="WASLA Simplified Architecture & LangGraph Workflow" width="100%" />
  </picture>
</div>

### Runtime Routes

| Route | Behavior | External Writes |
| :--- | :--- | :---: |
| `FAST_INQUIRY` | Read-only live catalog, BM25 Menu RAG, and delivery-zone lookup. Preserves an active order draft during mid-order side questions. | None |
| `CHITCHAT_REPLY` | Concise greeting or out-of-scope response with zero side effects. | None |
| `ORDER_FLOW` | Extract slots → merge draft → deterministic slot gate (1 missing slot at a time) → itemized customer echo confirmation → deterministic pricing, BOM & oven math → Owner HITL card. | Owner Approved Only |
| `OWNER_OPS` | Aggregates confirmed orders and recipe BOM shortages into a procurement HITL approval card. | Owner Approved Only |
| `OWNER_ESCALATE` | Routes cancellations, complaints, and watchdog timeouts directly for human owner review. | None Automatically |

---

## 🔁 Voice-to-Order Lifecycle

*End-to-end execution from an inbound customer voice note to an owner-approved order and Arabic RTL PDF invoice (rendered with [Pele](https://github.com/obsidianmd/pele)).*

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wasla-hitl-sequence-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/wasla-hitl-sequence-light.svg" />
    <img src="docs/assets/wasla-hitl-sequence-dark.svg" alt="WASLA Voice-to-Order Owner HITL Sequence" width="100%" />
  </picture>
</div>

---

## 🧁 Curated 3 × 4 Menu

WASLA ships with a clean, curated **3-section × 4-dish (12 items)** sweet-shop & patisserie catalog in [`data/menu_catalog.json`](data/menu_catalog.json), paired 1-to-1 with [`data/recipes_bom.json`](data/recipes_bom.json) and [`data/menu_knowledge.json`](data/menu_knowledge.json). Editing the JSON files on disk refreshes the running matcher, RAG index, and MCP gateway automatically without restarting.

<details>
<summary><strong>View all 3 sections &amp; 12 dishes (JOD pricing &amp; prep lead times)</strong></summary>

<br />

| Section | Dish | Price (JOD) | Unit | Lead Time |
| :--- | :--- | :---: | :---: | :---: |
| **🎂 Celebration Cakes & Tortes** | Belgian Chocolate Celebration Cake (20 Servings) | `32.00` | cake | 18h |
| | Red Velvet Cream Cheese Cake (15 Servings) | `28.00` | cake | 18h |
| | Lotus Biscoff Caramel Cake (15 Servings) | `26.00` | cake | 12h |
| | San Sebastian Burnt Cheesecake | `22.00` | cake | 8h |
| **🍯 Artisan Arabic Sweets** | Nabulsi Cheese Kunafa Tray | `15.00` | tray | 4h |
| | Artisan Ajwa Date Maamoul | `10.00` | kg | 4h |
| | Crispy Pistachio Baklava | `18.00` | kg | 5h |
| | Fresh Clotted Cream Warbat Tray | `14.00` | tray | 4h |
| **🥐 Western Desserts & Sweet Treats** | Italian Espresso Tiramisu Tray (12 Servings) | `19.00` | tray | 6h |
| | Belgian Chocolate & Walnut Brownies Box (12 pcs) | `12.00` | box | 4h |
| | Cinnamon Rolls Box with Cream Cheese Glaze (9 pcs) | `11.00` | box | 4h |
| | Nutella-Stuffed Chocolate Cookies Box (12 pcs) | `10.50` | box | 3h |

</details>

---

## 🤖 Bot Commands

| Command | Scope | Action |
| :--- | :---: | :--- |
| `/menu` · `/menu en` | Customer | Displays the formatted 3-section × 4-dish menu with prices and descriptions (Arabic or English). |
| `/start` · `/help` | Customer | Welcome message, example prompts, and available command guide. |
| `/status` | Customer | Shows the latest order reference, status, total, and scheduled slot. |
| `/reset` | Customer / Owner | Cleanly purges active draft, LangGraph checkpoints & writes, pending cards, and ForceReply markers (preserves SHA-256 audit chain). |
| `/forget` | Customer | Erases pseudonymized identity, memory profile, and active thread state while keeping anonymized audit records. |
| `/cancel` | Customer | Escalates a cancellation/refund request to the owner for manual approval. |
| `/pending` · `/today` · `/procurement` | Owner | Lists pending approval cards, today's confirmed orders/oven bookings, or drafts a BOM procurement card. |
| `/pause` · `/resume` | Owner | Global kill-switch pausing/resuming write execution and proactive jobs while keeping read-only inquiries active. |
| `/digest_now` · `/followups_now` | Owner | Triggers the daily owner digest or deposit follow-up HITL cards immediately. |

---

## 🚀 Quick Start

Requires **Python 3.11+**. Local fallback (`LOCAL_FALLBACK=true`) works completely offline out of the box using SQLite WAL mirrors.

### 1. Clone & Create Virtual Environment

```bash
git clone https://github.com/anegyptiancrafter-cpu/MicroCrafters.git
cd MicroCrafters
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
```

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install, Preflight & Run

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python scripts/preflight.py --skip-network
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

- **Judge Console:** `http://localhost:8000/console`
- **Owner Dashboard:** `http://localhost:8000/app` (when `web/dist` is built)
- **Health & Readiness:** `http://localhost:8000/health`

### 3. Configuration (Optional Live Integrations)

Copy [`.env.example`](.env.example) to `.env` and populate only the integrations you want to enable. **Never commit `.env`, API keys, service-account JSONs, or real customer PII.**

<details>
<summary><strong>Environment variables reference</strong></summary>

- **LLM & Speech:** `LLM_PROVIDER_ORDER`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `CODIV_API_KEY`, `SANDBASE_API_KEY`, `COARENA_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `ELEVENLABS_API_KEY`, `OPENAI_API_KEY`
- **Messaging:** `TELEGRAM_BOT_TOKEN`, `OWNER_TELEGRAM_CHAT_ID`, `TELEGRAM_MODE`, `TELEGRAM_WEBHOOK_SECRET`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_VERIFY_TOKEN`, `WHATSAPP_APP_SECRET`
- **Google Integrations:** `GOOGLE_SERVICE_ACCOUNT_JSON`, `GOOGLE_SHEETS_SPREADSHEET_ID`, `GOOGLE_CALENDAR_ID`
- **Storage & Security:** `DATABASE_URL` (blank = SQLite WAL; set Supabase/Postgres URI for serverless), `CONSOLE_AUTH_TOKEN`, `DASHBOARD_JWT_SECRET`, `CRON_SECRET`, `LOCAL_FALLBACK`, `STRICT_LIVE_AI`
- **Optional Tracing:** `LANGFUSE_ENABLED`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`

</details>

---

## 🧪 Verification & Tests

```bash
# Unit, integration, replay, adversarial, /menu, /reset & cache suite
python -m pytest -q --ignore=tests/evals

# Linting & bytecode compilation
python -m ruff check .
python -m compileall -q src contracts tests evals scripts

# Security, PII hygiene & offline readiness checks
python scripts/secret_scan.py
python scripts/pii_guard.py
python scripts/preflight.py --skip-network
```

---

## 🗂️ Repository Map

```text
contracts/          Typed Pydantic v2 schemas & FastMCP request/response contracts
src/
├── routing/        Sub-millisecond single-pass deterministic IntentRouter
├── engine/         Arabic normalization, 3×4 menu matching, JOD pricing, BOM, oven math & slot gate
├── graph/          LangGraph StateGraph, order_flow, hitl_flow, nodes & live-reloading MCP gateway
├── system2/        Structured LLM slot extraction, grounded responder & output verification engine
├── senses/         Dialect STT pipeline (ElevenLabs Scribe v2 + fallbacks & confidence gate)
├── agent/          Trusted OrderExecutor, numeric grounding, customer memory & SSE trace broadcaster
├── channels/       Unified handle_inbound, Telegram primary adapter, WhatsApp webhook & RTL cards
├── mcp_servers/    5 FastMCP servers (Sheets, Calendar, Arabic RTL PDF Invoice, Telegram, WhatsApp)
├── audit/          SHA-256 hash-chained SQLite/Postgres ledger, idempotent effects & fact ledger
├── scheduler/      Amman daily digest, unpaid deposit follow-ups & reactive low-stock HITL cards
└── api/            FastAPI app, Judge Console (/console), Owner Dashboard API (/api/dashboard/*)
web/                React + TypeScript Owner Dashboard frontend (/app)
data/               Curated 3×4 menu catalog, BOM recipes, knowledge base & Amman delivery zones
tests/              210+ unit, integration, replay-idempotency, adversarial & cache/reset tests
docs/               Architecture specs, Pele-rendered SVGs, WASLA branding icon & deployment guides
```

---

## 🔌 API & Operator Surfaces

| Endpoint | Purpose |
| :--- | :--- |
| `GET /health` | Readiness, active backends, catalog count, and SHA-256 audit chain status (`Cache-Control: no-store`). |
| `GET /console` · `GET /app` | Local Judge Workbench Console and React Owner Dashboard. |
| `POST /api/console/message` · `/api/console/audio` | Submit text or voice turns into the shared LangGraph pipeline. |
| `GET /api/hitl/pending` · `POST /api/hitl/resume` | Inspect pending owner approval cards and execute atomic Approve / Edit / Reject decisions. |
| `GET /api/trace/{thread_id}` | Server-Sent Events (SSE) execution trace stream for a conversation thread. |
| `POST /webhook/telegram` · `/webhook/whatsapp` | Production messaging webhooks with signature/secret verification. |

> [!TIP]
> When deploying with `APP_ENV=production` (or serverless), set a strong `CONSOLE_AUTH_TOKEN` (`openssl rand -hex 32`). Console operator routes fail closed (`503` / `401`) if unconfigured or unauthenticated. See [`docs/DEPLOY.md`](docs/DEPLOY.md), [`docs/DEPLOY-VERCEL-SUPABASE.md`](docs/DEPLOY-VERCEL-SUPABASE.md), and [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) for deployment and security guides.
