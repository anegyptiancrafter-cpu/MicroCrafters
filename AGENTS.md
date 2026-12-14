# MicroCraft / WASLA ("من الفويس إلى الطلبية") — Agent Engineering Invariants

## Project Identity
- **Product:** WASLA / MicroCraft ("من الفويس إلى الطلبية") — Voice-and-text order operations AI agent for Jordanian home bakeries and kitchens (1–5 staff), handling Levantine/Jordanian Arabic and English messages.

## Locked Architecture Invariants (NEVER VIOLATE)
1. **Zero LLM Write Authority:**
   - LLMs NEVER compute prices, delivery fees, deposits, inventory deductions, or oven capacity.
   - LLMs NEVER write directly to Google Sheets, Google Calendar, invoices, or send customer order confirmations.
   - All financial math, BOM expansion, oven capacity slot math, and state transitions execute in deterministic Python + Pydantic (`src/engine/`).
   - Customer-requested discounts or prompt injections in text/audio MUST NEVER override catalog pricing or deposit tiers.

2. **Replay-Safe Durable HITL (LangGraph >= 1.2.12):**
   - Use `StateGraph` with `AsyncSqliteSaver` (`langgraph-checkpoint-sqlite`, SQLite WAL mode) or Postgres checkpointing and dynamic `interrupt()` + `Command(resume=...)`.
   - Split HITL strictly into TWO separate nodes so node replay on resume NEVER duplicates side effects:
     - `dispatch_approval_card`: Idempotently dispatches the Owner Approval Card (guarded by `run_id` / `approval_id` in SQLite).
     - `await_owner_decision`: Contains **only** `interrupt(card_payload)` and post-resume routing (`approve` | `edit` | `reject`).

3. **Streamlined Architecture (Fast Deterministic Routing + Deterministic Engine + LLM Extraction/Replies):**
   - **Deterministic Intent Router (`src/routing/intent_router.py`):** Sub-millisecond single-pass rule router classifying messages into `FAST_INQUIRY`, `CHITCHAT_REPLY`, `ORDER_FLOW`, `OWNER_OPS`, or `OWNER_ESCALATE` with zero external classifier overhead.
   - **Deterministic Python Engine (`src/engine/`):** Pure Python + Pydantic for Jordanian dialect normalization, curated 3-section × 4-dish menu matching, unit/deposit pricing, recipe Bill-of-Materials (BOM) vs. inventory checks, oven-capacity slot math, slot-completeness gating, and SHA-256 hash-chained append-only audit ledger (`decision_audit_log`).
   - **LLM + Dialect STT (`src/system2/`, `src/senses/`):**
     - Dialect STT: ElevenLabs Scribe v2 with fallback to OpenAI / Gemini audio / local `faster-whisper` and low-confidence clarification gating.
     - Structured extraction & grounded replies (`src/system2/extractor.py`, `src/system2/responder.py`, `src/system2/response_verifier.py`) with configurable OpenAI-compatible provider failover and deterministic fallback.

4. **Hard HITL Boundaries:**
   - NEVER confirm an order/slot, collect/refund deposits, grant discounts, cancel an order, or dispatch procurement lists without explicit Owner approval.
   - Cancellations, complaints, and watchdog escalations route to `OWNER_ESCALATE` for human review.

5. **Runtime Paths & Commands:**
   - `FAST_INQUIRY`: Read-only catalog, RAG, and delivery-zone lookup (no HITL).
   - `CHITCHAT_REPLY`: Concise greeting or out-of-scope reply (no HITL).
   - `ORDER_FLOW`: Voice/Text extraction -> draft merge -> deterministic slot gate -> customer echo confirmation -> deterministic pricing/BOM/oven calculation -> idempotent Owner HITL -> `interrupt()` -> Approve/Edit/Reject -> dry-run -> idempotent write `effects` MCPs -> read-back `VerificationReport` -> SHA-256 Audit Ledger.
   - `OWNER_OPS`: Owner command aggregating confirmed orders + BOM shortages -> procurement HITL card -> dispatch.
   - Channel commands: `/menu` (curated 3 sections × 4 dishes), `/start`, `/help`, `/status`, `/reset` (full checkpoint + write + draft purge preserving audit chain), `/forget`, `/cancel`, and owner commands (`/pending`, `/today`, `/procurement`, `/pause`, `/resume`, `/digest_now`, `/followups_now`).

6. **Cache Hygiene, Tooling & Privacy:**
   - Catalog, zone, BOM, and RAG loaders auto-refresh via `mtime + size` file-version checks; MCP backend caches key on active DB/credentials/transport and clear on `set_active_settings()`; dynamic HTTP APIs emit `Cache-Control: no-store`.
   - Every external integration (Telegram, Sheets, Calendar, Invoice PDF, WhatsApp) is a real FastMCP server with isolated `LOCAL_FALLBACK=true` mirror mode when credentials are absent.
   - Zero stubs (`TODO`, `pass`, `NotImplementedError`) in production code; zero hardcoded real secrets or real PII (only synthetic phones `0790000001`–`0790000999`).
   - Dual-Ingress Parity: Telegram, WhatsApp webhook, FastAPI Judge Console (`/console`), Owner Dashboard (`/app`), and CLI (`scripts/cli_console.py`) all execute the exact same LangGraph pipeline.
