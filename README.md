<div align="center">

# WASLA

### From a voice note to a verified bakery order

**A voice-and-text operations agent for artisan bakeries and kitchens.** WASLA understands Arabic/Levantine and English requests, gathers the missing order details, calculates business facts deterministically, and routes sensitive or consequential actions through owner approval.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![LangGraph](https://img.shields.io/badge/Workflow-LangGraph-6741D9)
![SQLite](https://img.shields.io/badge/State-SQLite_WAL-003B57)
![Safety](https://img.shields.io/badge/External_writes-Owner_approved-159570)

</div>

> **Core trust boundary:** language models may interpret and propose; they do not commit business-state writes. Trusted Python code validates proposals and calculates prices, deposits, inventory requirements, and oven availability. Order, inventory, calendar, and procurement mutations require explicit owner approval, idempotency checks, and post-write verification. Routine customer replies and approval-card delivery are separate messaging actions.

## Full architecture & workflow

The diagram is a scalable SVG image. Open it directly for a zoomable view: [`docs/assets/wasla-architecture-workflow.svg`](docs/assets/wasla-architecture-workflow.svg).

![WASLA full architecture and workflow diagram](docs/assets/wasla-architecture-workflow.svg)

### Workflow at a glance

1. **Ingress:** Telegram, WhatsApp, the FastAPI workbench, and local tools enter the same channel/workflow layer. Audio is transcribed when needed.
2. **Route:** a fast, single-pass deterministic intent router (`src/routing/intent_router.py`) classifies messages into read-only inquiries, chitchat, customer orders, owner operations, or owner escalations (cancellations/complaints).
3. **Curated menu & inquiries:** simple menu/delivery questions and `/menu` use live read-only catalog lookup (3 sections × 4 signature dishes = 12 items) and local BM25 Menu RAG; greetings and unrelated messages receive a short reply.
4. **Build the customer draft:** extraction merges new information with the active draft. A deterministic slot gate asks for one missing field at a time. The customer sees a deterministic summary and can confirm or edit it.
5. **Deterministic quote & checks:** after customer confirmation, trusted Python calculates exact catalog prices, deposits, recipe BOM inventory, and oven-slot capacity, recording every verified number in `fact_ledger` before approval.
6. **Owner approval:** an idempotent approval card is delivered and LangGraph durably pauses at `interrupt()`. Edits are recomputed deterministically; rejection ends the path; approval proceeds to commit checks.
7. **Commit and verify:** a dry run and guards run before idempotent MCP effects. The workflow reads results back, records the SHA-256 audit trail, and returns a final response.

## Runtime routes

| Route | What it does | External writes |
|---|---|---:|
| `FAST_INQUIRY` | Read-only catalog, item matching, and delivery-zone/fee lookup. Can preserve an in-progress draft during a side question. | None |
| `CHITCHAT` | Concise greeting or out-of-scope response. | None |
| Order workflow | Extract/merge draft, fill required slots, show the customer echo, then plan and validate a confirmed order. | Only after owner approval |
| `OWNER_OPS` | Aggregate owner operations such as confirmed orders and procurement needs into an approval card. | Only after owner approval |
| `OWNER_ESCALATE` | Escalate cancellations, complaints, and watchdog timeouts for human review. | No automatic customer-order write |

## Safety and reliability boundaries

- **Zero LLM write authority:** language models interpret and draft replies only; external writes are executed solely by the trusted executor (`src/agent/executor.py`) after explicit owner approval.
- **Deterministic business facts:** menu prices, totals/deposits, BOM requirements, and oven-slot checks come from Python business logic and live-refreshed catalog data, not free-form model text.
- **Grounding and guardrails:** prompt-injection filtering, numeric grounding, `fact_ledger` checks, and the independent response verifier reject unsupported claims or unauthorized discounts.
- **Durable HITL & clean `/reset`:** LangGraph checkpoints use SQLite/Postgres; the approval dispatch/decision split, idempotency keys, and ledger claims protect retries and replay, while `/reset` cleanly purges thread checkpoints, writes, and pending edits without breaking the SHA-256 audit chain.
- **Cache hygiene:** file-backed catalog/BOM/RAG caches invalidate automatically on `mtime + size` changes, backend caches key on active DB/credentials/transport, and dynamic API routes return `Cache-Control: no-store`.
- **Verification:** writes are read back where supported; the audit ledger records a hash chain. A dry-run and pause/authorization checks precede side effects.
- **Degraded-mode support:** integrations and model providers are configurable, with local mirrors and deterministic fallbacks for offline development and tests.

## Quick start

Requires Python 3.11 or later.

```bash
git clone https://github.com/MohamedAymanAbdeaty/carfters.git
cd carfters
python -m venv .venv
source .venv/bin/activate       # macOS / Linux
```

Windows PowerShell activation:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
```

Then, on either platform:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python scripts/preflight.py --skip-network
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Open [http://localhost:8000/console](http://localhost:8000/console). The health/readiness endpoint is [http://localhost:8000/health](http://localhost:8000/health).

The default settings enable local fallback behavior. To use live integrations, create a private `.env` file in the repository root and set only the credentials and configuration you need. **Never commit `.env`, API keys, service-account JSON, or real customer data.** Relevant settings include:

- **Models / speech:** `LLM_PRIMARY_PROVIDER`, `SANDBASE_API_KEY`, `COARENA_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `ELEVENLABS_API_KEY`, `OPENAI_API_KEY`.
- **Messaging:** `TELEGRAM_BOT_TOKEN`, `TELEGRAM_MODE`, `OWNER_TELEGRAM_CHAT_ID`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_VERIFY_TOKEN`, `WHATSAPP_APP_SECRET`.
- **Google integrations:** `GOOGLE_SERVICE_ACCOUNT_JSON`, `GOOGLE_SHEETS_SPREADSHEET_ID`, `GOOGLE_CALENDAR_ID`.
- **Runtime / security:** `APP_HOST`, `APP_PORT`, `APP_ENV`, `LOCAL_FALLBACK`, `STRICT_LIVE_AI`, `SQLITE_DB_PATH`, `CHECKPOINT_DB_PATH`, `CONSOLE_AUTH_TOKEN`.
- **Optional tracing:** `LANGFUSE_ENABLED`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`.

Use [`.env.example`](.env.example) as a settings reference, and keep actual credentials in an untracked local `.env`. The application reports active backends and missing configuration through `python scripts/preflight.py` and `/health`. A successful offline preflight is not proof that live provider credentials, webhooks, or production services are configured.

## Developer checks

```bash
# Full unit / integration / safety suite
python -m pytest -q

# Static checks and bytecode compilation
python -m ruff check .
python -m compileall -q src tests evals

# Offline security and readiness checks
python scripts/secret_scan.py
python scripts/pii_guard.py
python scripts/preflight.py --skip-network

# Deterministic evaluation suite
python evals/run_eval.py

# Optional 16-scenario plane; --no-judge avoids the live Gemini judge
python evals/run_deepeval.py --no-judge
# To run the Gemini LLM-as-a-judge metrics, configure GEMINI_API_KEY first:
python evals/run_deepeval.py
```

See [`docs/EVALUATION.md`](docs/EVALUATION.md) for metric definitions and release thresholds. The routing benchmark has 200 synthetic rows but only 86 unique message texts; its results are regression checks, not production-accuracy estimates. The scripted agent suite is also synthetic. Expand and independently review the test set before making broad performance claims.

## Repository map

```text
contracts/                 Typed API, workflow, and tool schemas
src/api/                   FastAPI app, console, webhooks, health and trace APIs
src/channels/              Telegram / WhatsApp adapters and shared inbound handling
src/graph/                 LangGraph state machine, order flow, and HITL nodes
src/routing/               Fast single-pass deterministic intent router
src/system2/               Extraction, response generation and grounding verification
src/agent/                 Trusted executor, numeric grounding, memory, and SSE tracing
src/engine/                Menu matching, deterministic pricing, inventory and scheduling
src/mcp_servers/           Messaging, Sheets, Calendar and invoice integrations/mirrors
src/audit/                 SQLite audit and effect ledger
src/scheduler/              Owner digest, deposit follow-up and low-stock workflows
data/                      Synthetic menu, recipe/BOM, delivery-zone and eval fixtures
evals/                     Offline evaluation runners, thresholds and generated reports
tests/                     Unit, integration, replay, adversarial and runtime-safety tests
docs/assets/               Architecture and product illustrations
```

## API and operator surfaces

| Surface | Purpose |
|---|---|
| `/console` | Local workbench for customer simulation, runtime traces, and owner decisions |
| `/health` | Readiness and configured backend status (secrets redacted) |
| `/api/console/message`, `/api/console/audio` | Submit a text or audio turn to the shared workflow |
| `/api/hitl/pending`, `/api/hitl/resume` | Inspect pending owner approvals and submit decisions |
| `/api/trace/{thread_id}` | Observe a thread's execution trace |
| `/webhook/telegram`, `/webhook/whatsapp` | Messaging-provider webhook entry points (when configured) |

### Production console API security

When `APP_ENV=production`, set a strong `CONSOLE_AUTH_TOKEN`. The application requires the token for `/api/*`; requests can send it as `X-Console-Token` or a Bearer token. If production mode is enabled without a configured token, the API fails closed with `503`. Generate a secret locally (for example, `openssl rand -hex 32`), store it only in your secret manager or private `.env`, and never paste it into the repository or a public issue.

### Optional Langfuse tracing

Tracing is opt-in. Set `LANGFUSE_ENABLED=true` and configure the public key, secret key, and base URL using the names in [`.env.example`](.env.example). The tracing integration applies an attribute allowlist and removes unapproved span attributes before export; still enable cloud tracing only when your privacy notice, consent, and data-processing terms allow it.

For deployment, threat-model details, and design rationale, see [`docs/DEPLOY.md`](docs/DEPLOY.md), [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md), [`docs/TECHNICAL_BRIEF.md`](docs/TECHNICAL_BRIEF.md), and [`docs/CODE_TOUR.md`](docs/CODE_TOUR.md).

## Project status

WASLA is an actively evolving prototype. Offline tests and synthetic evaluation help catch regressions, but they do not replace production monitoring, human-reviewed language coverage, live integration tests, privacy/security review, backups, or an operational cold-start drill. Review [`docs/PROGRESS.md`](docs/PROGRESS.md) for current implementation status.
