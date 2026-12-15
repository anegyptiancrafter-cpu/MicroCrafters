"""FastAPI backend: Dual-Ingress Telegram + WhatsApp Webhooks + Arabic RTL Judge Console API."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from contracts.schemas import InboundMessage, OwnerDecision
from src.channels.base import handle_inbound, resume_hitl_decision
from src.channels.registry import ChannelRegistry
from src.channels.telegram import TelegramAdapter, TelegramPoller, run_approval_reminder_sweep
from src.channels.whatsapp import WhatsAppAdapter, wa_audio_filename
from src.config import PROJECT_ROOT, Settings, get_active_settings, set_active_settings
from src.graph.workflow import MicroCraftWorkflowEngine
from src.mcp_servers.telegram_server import TelegramBackend, set_telegram_transport
from src.observability.tracing import (
    configure_observability,
    flush_observability,
    get_tracer,
    redact_secrets,
)
from src.scheduler import ProactiveScheduler

logger = logging.getLogger(__name__)
STATIC_CONSOLE_DIR = Path(__file__).resolve().parent / "static" / "console"

# Re-export for backward compatibility with existing tests
_wa_audio_filename = wa_audio_filename


class ConsoleMessageRequest(BaseModel):
    """Customer or Owner message submitted via the Dual-Ingress Judge Console."""

    thread_id: str | None = None
    customer_phone: str = Field(default="0790000010")
    customer_name: str = Field(default="أم لين")
    text: str = Field(default="")
    sample_audio_name: str | None = None


class HitlResumeRequest(BaseModel):
    """Owner decision submitted via Judge Console or channel interactive reply."""

    thread_id: str
    decision: OwnerDecision


def create_app(
    settings_override: Settings | None = None,
    telegram_transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
) -> FastAPI:
    """Application factory enabling clean isolated test instances."""
    settings = settings_override or get_active_settings()
    set_active_settings(settings)
    set_telegram_transport(telegram_transport)
    configure_observability(settings)
    tracer = get_tracer("microcraft.api")

    boot_lock: asyncio.Lock | None = None
    # A public Vercel deployment is always treated as production: operator APIs fail closed.
    is_production = settings.app_env.strip().lower() in {"production", "prod"} or settings.serverless

    async def boot_runtime(application: FastAPI, *, background: bool) -> None:
        """Create engine, channels and scheduler once. `background=False` on serverless."""
        if getattr(application.state, "engine", None) is not None:
            return
        engine = MicroCraftWorkflowEngine(settings)
        await engine.startup()
        registry = ChannelRegistry()
        wa_adapter = WhatsAppAdapter(engine, settings)
        tg_adapter = TelegramAdapter(engine, settings, transport=telegram_transport)
        registry.register(wa_adapter)
        registry.register(tg_adapter)
        poller = TelegramPoller(tg_adapter, settings, registry=registry)
        scheduler = ProactiveScheduler(engine, settings)
        registry.scheduler_trigger = scheduler.handle_command
        engine.nodes.executor.on_bom_deducted = (
            lambda ded: scheduler.low_stock_trigger(deduct_response=ded)
        )
        if background:
            await scheduler.start()
            if (settings.telegram_bot_token or "").strip():
                if settings.telegram_mode.lower() == "webhook":
                    if (
                        settings.telegram_webhook_url.strip()
                        and settings.telegram_webhook_secret.strip()
                    ):
                        try:
                            await tg_adapter.backend.set_webhook(
                                url=settings.telegram_webhook_url.strip(),
                                secret_token=settings.telegram_webhook_secret.strip(),
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Telegram setWebhook failed: %s", redact_secrets(str(exc))
                            )
                elif settings.telegram_mode.lower() == "polling":
                    await poller.start()

        from src.api.dashboard import AuthService
        from src.sqlite_utils import get_pg_store

        application.state.dashboard_auth = AuthService(settings)
        pg = get_pg_store()
        if pg is not None:
            pg.enable_rls()  # keep Supabase's public REST API blind to our tables

        application.state.settings = settings
        application.state.engine = engine
        application.state.registry = registry
        application.state.whatsapp_adapter = wa_adapter
        application.state.telegram_adapter = tg_adapter
        application.state.telegram_poller = poller
        application.state.scheduler = scheduler

    async def shutdown_runtime(application: FastAPI) -> None:
        engine = getattr(application.state, "engine", None)
        if engine is None:
            return
        await application.state.scheduler.stop()
        await application.state.telegram_poller.stop()
        await engine.shutdown()
        application.state.engine = None
        flush_observability()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        # Vercel functions are request-scoped: no polling loops or in-process scheduler there
        # (Telegram uses its webhook, scheduled work uses Vercel Cron -> /api/cron/tick).
        await boot_runtime(application, background=not settings.serverless)
        try:
            yield
        finally:
            await shutdown_runtime(application)

    application = FastAPI(
        title="WASLA — وصلة (من الفويس إلى الطلبية)",
        version="0.3.0",
        description="Voice-to-order AI agent for Jordanian sweet shops & home bakeries (Telegram primary + WhatsApp)",
        lifespan=lifespan,
    )

    def _console_request_authorized(request: Request) -> bool:
        configured = (settings.console_auth_token or "").strip()
        if not configured:
            return not is_production
        provided = request.headers.get("X-Console-Token", "").strip()
        if not provided:
            authorization = request.headers.get("Authorization", "").strip()
            if authorization.lower().startswith("bearer "):
                provided = authorization[7:].strip()
        return bool(provided) and hmac.compare_digest(provided, configured)

    @application.middleware("http")
    async def lazy_runtime_middleware(request: Request, call_next):
        # Some serverless hosts never send the ASGI lifespan events; boot on first request.
        nonlocal boot_lock
        if getattr(request.app.state, "engine", None) is None:
            if boot_lock is None:
                boot_lock = asyncio.Lock()
            async with boot_lock:
                await boot_runtime(request.app, background=False)
        return await call_next(request)

    def _own_auth_path(path: str) -> bool:
        # Dashboard/auth routes use per-user JWTs; cron uses the platform's CRON_SECRET.
        return path.startswith(("/api/dashboard/", "/api/auth/", "/api/cron/"))

    @application.middleware("http")
    async def no_store_api_cache_middleware(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if request.url.path.startswith("/api/") or request.url.path == "/health":
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
            response.headers["Pragma"] = "no-cache"
        return response

    @application.middleware("http")
    async def console_auth_middleware(request: Request, call_next):
        if (
            request.url.path.startswith("/api/")
            and not _own_auth_path(request.url.path)
            and not _console_request_authorized(request)
        ):
            if not (settings.console_auth_token or "").strip():
                return JSONResponse(
                    status_code=503,
                    content={
                        "detail": "Console API disabled: CONSOLE_AUTH_TOKEN is not configured"
                    },
                )
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing or invalid console token"},
                headers={"WWW-Authenticate": "Bearer"},
            )
        return await call_next(request)

    @application.exception_handler(Exception)
    async def global_exception_boundary(request: Request, exc: Exception) -> JSONResponse:
        trace_id = uuid.uuid4().hex[:8]
        logger.exception(
            "Unhandled API error [path=%s trace=%s]: %s",
            request.url.path,
            trace_id,
            redact_secrets(str(exc)),
        )
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "trace_id": trace_id,
                "message_ar": f"عذراً، حدث خطأ غير متوقع. رمز المتابعة: {trace_id}",
            },
        )

    from src.api.dashboard import build_router

    application.include_router(build_router(settings.timezone))

    if STATIC_CONSOLE_DIR.exists():
        application.mount(
            "/static/console",
            StaticFiles(directory=str(STATIC_CONSOLE_DIR)),
            name="console-static",
        )

    def _engine(req: Request) -> MicroCraftWorkflowEngine:
        return req.app.state.engine

    web_dist = PROJECT_ROOT / "web" / "dist"
    if (web_dist / "index.html").exists() and not settings.serverless:
        # Local/Docker: serve the built React app (landing, signup, dashboard) at /app.
        application.mount("/app/assets", StaticFiles(directory=str(web_dist / "assets")), name="web-assets")

        @application.get("/app", include_in_schema=False)
        @application.get("/app/{rest:path}", include_in_schema=False)
        async def serve_web(rest: str = "") -> FileResponse:
            candidate = (web_dist / rest).resolve()
            if rest and candidate.is_file() and web_dist.resolve() in candidate.parents:
                return FileResponse(str(candidate))
            return FileResponse(str(web_dist / "index.html"))

    @application.get("/", include_in_schema=False)
    async def root_redirect() -> RedirectResponse:
        has_web = (web_dist / "index.html").exists() and not settings.serverless
        return RedirectResponse(url="/app" if has_web else "/console")

    @application.get("/console", response_class=HTMLResponse)
    async def serve_console() -> HTMLResponse:
        index_file = STATIC_CONSOLE_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Console UI not found")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @application.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        eng = _engine(request)
        chain_ok, chain_count, chain_err = eng.nodes.ledger.verify_chain()
        pending = eng.nodes.ledger.list_pending_approvals()
        tg_configured = bool((settings.telegram_bot_token or "").strip())
        wa_configured = bool(settings.whatsapp_phone_number_id and settings.whatsapp_access_token)
        google_sa = bool(
            settings.google_service_account_json
            and Path(settings.google_service_account_json).exists()
        )
        sheets_live = bool(google_sa and settings.google_sheets_spreadsheet_id)
        return {
            "status": "ok",
            "service": "microcraft",
            "local_fallback": settings.local_fallback,
            "strict_live_ai": settings.strict_live_ai,
            "router": "deterministic_intent_router",
            "catalog_items": len(eng.nodes.menu_matcher.catalog),
            "llm_primary_provider": settings.llm_primary_provider,
            "sandbase_configured": bool((settings.sandbase_api_key or "").strip().strip("<>")),
            "sandbase_model": settings.sandbase_model,
            "coarena_configured": bool((settings.coarena_api_key or "").strip().strip("<>")),
            "coarena_model": settings.coarena_model,
            "telegram_configured": tg_configured,
            "telegram_mode": settings.telegram_mode,
            "telegram_backend": "live" if tg_configured else "mirror",
            "whatsapp_configured": wa_configured,
            "whatsapp_backend": "live" if wa_configured else "mirror",
            "sheets_backend": "live" if sheets_live else "mirror",
            "calendar_backend": "live" if google_sa else "mirror",
            "system_paused": eng.nodes.ledger.get_runtime_kv("system_paused") == "true",
            "audit_chain_valid": chain_ok,
            "audit_records": chain_count,
            "audit_error": chain_err,
            "pending_hitl_count": len(pending),
        }

    @application.get("/api/presets")
    async def get_presets() -> dict[str, Any]:
        presets_path = PROJECT_ROOT / "samples" / "canonical_presets.json"
        presets = json.loads(presets_path.read_text(encoding="utf-8")) if presets_path.exists() else {}
        return {
            "presets": presets,
            "sample_audio": [
                "canonical_voice_order.wav",
                "self_correction_order.wav",
            ],
        }

    @application.post("/api/console/message")
    async def console_message(payload: ConsoleMessageRequest, request: Request) -> dict[str, Any]:
        eng = _engine(request)
        thread_id = payload.thread_id or f"console-{uuid.uuid4().hex[:10]}"
        is_owner = payload.customer_phone == settings.owner_whatsapp_number

        with tracer.start_as_current_span(
            "console_message",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            span.set_attribute("channel", "console")
            if payload.sample_audio_name:
                safe_name = Path(payload.sample_audio_name).name
                audio_path = PROJECT_ROOT / "samples" / safe_name
                if not audio_path.exists():
                    raise HTTPException(status_code=404, detail=f"Sample audio not found: {safe_name}")
                txt_path = audio_path.with_suffix(".txt")
                hint = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else None
                audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
                inbound = InboundMessage(
                    channel="console",
                    user_ref=payload.customer_phone,
                    chat_id=payload.customer_phone,
                    message_id=f"console-{uuid.uuid4().hex[:8]}",
                    kind="audio",
                    timestamp=datetime.now(UTC).isoformat(),
                    display_name=payload.customer_name,
                    audio_filename=safe_name,
                    audio_bytes_b64=audio_b64,
                    transcript_hint=hint,
                    is_owner=is_owner,
                    thread_id=thread_id,
                )
                return await handle_inbound(inbound, eng, registry=request.app.state.registry)

            if not payload.text.strip():
                raise HTTPException(status_code=422, detail="Message text cannot be empty")
            inbound = InboundMessage(
                channel="console",
                user_ref=payload.customer_phone,
                chat_id=payload.customer_phone,
                message_id=f"console-{uuid.uuid4().hex[:8]}",
                kind="command" if payload.text.strip().startswith("/") else "text",
                text=payload.text,
                timestamp=datetime.now(UTC).isoformat(),
                display_name=payload.customer_name,
                is_owner=is_owner,
                thread_id=thread_id,
            )
            return await handle_inbound(inbound, eng, registry=request.app.state.registry)

    @application.post("/api/console/audio")
    async def console_audio_upload(
        request: Request,
        audio_file: Annotated[UploadFile, File()],
        thread_id: Annotated[str | None, Form()] = None,
        customer_phone: Annotated[str, Form()] = "0790000010",
        customer_name: Annotated[str, Form()] = "أم لين",
        transcript_hint: Annotated[str | None, Form()] = None,
        stt_provider: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        eng = _engine(request)
        tid = thread_id or f"console-{uuid.uuid4().hex[:10]}"
        max_audio_bytes = 8 * 1024 * 1024  # 8 MiB cap for console uploads
        chunks: list[bytes] = []
        total_bytes = 0
        while True:
            chunk = await audio_file.read(65536)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_audio_bytes:
                raise HTTPException(status_code=413, detail="Audio file exceeds 8 MB limit")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
        audio_b64 = base64.b64encode(raw_bytes).decode("ascii")
        inbound = InboundMessage(
            channel="console",
            user_ref=customer_phone,
            chat_id=customer_phone,
            message_id=f"console-aud-{uuid.uuid4().hex[:8]}",
            kind="audio",
            timestamp=datetime.now(UTC).isoformat(),
            display_name=customer_name,
            audio_filename=audio_file.filename or "voice.wav",
            audio_bytes_b64=audio_b64,
            transcript_hint=transcript_hint,
            stt_provider_override=stt_provider,
            is_owner=(customer_phone == settings.owner_whatsapp_number),
            thread_id=tid,
        )
        return await handle_inbound(inbound, eng, registry=request.app.state.registry)

    @application.post("/api/hitl/resume")
    async def hitl_resume(payload: HitlResumeRequest, request: Request) -> dict[str, Any]:
        eng = _engine(request)
        with tracer.start_as_current_span(
            "hitl_resume",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            span.set_attribute("channel", "console")
            span.set_attribute("action", payload.decision.action)
            claimed, result = await resume_hitl_decision(
                eng, payload.thread_id, payload.decision, is_approval_id=False
            )
            if not claimed:
                raise HTTPException(
                    status_code=409,
                    detail=result.get("detail")
                    or f"Thread {payload.thread_id} is not awaiting HITL approval ({result.get('status')})",
                )
            return result

    @application.get("/api/hitl/pending")
    async def hitl_pending(request: Request) -> list[dict[str, Any]]:
        return _engine(request).nodes.ledger.list_pending_approvals()

    @application.get("/api/threads/{thread_id}")
    async def get_thread(thread_id: str, request: Request) -> dict[str, Any]:
        eng = _engine(request)
        state = await eng.get_thread_state(thread_id)
        audit = [r.model_dump() for r in eng.nodes.ledger.get_thread_records(thread_id)]
        trace_events = eng.nodes.broadcaster.get_history(thread_id)
        return {"state": state, "audit_records": audit, "trace_events": trace_events}

    @application.get("/api/trace/{thread_id}")
    async def stream_trace(
        thread_id: str,
        request: Request,
        once: bool = Query(default=False),
    ) -> StreamingResponse:
        eng = _engine(request)
        broadcaster = eng.nodes.broadcaster
        queue = broadcaster.subscribe(thread_id)

        async def _event_stream():
            try:
                yield "retry: 2000\n\n"
                history = broadcaster.get_history(thread_id)
                last_seq = 0
                for idx, evt in enumerate(history):
                    last_seq = max(last_seq, int(evt.get("seq") or 0))
                    payload = json.dumps(evt, ensure_ascii=False, default=str)
                    yield f"id: {idx}\nevent: {evt.get('event_type', 'message')}\ndata: {payload}\n\n"
                if once:
                    return
                seq = len(history)
                while not await request.is_disconnected():
                    try:
                        evt = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    # Events emitted between subscribe() and history snapshot are in both;
                    # skip them to avoid duplicated SSE frames.
                    if int(evt.get("seq") or 0) <= last_seq:
                        continue
                    last_seq = int(evt.get("seq") or last_seq)
                    payload = json.dumps(evt, ensure_ascii=False, default=str)
                    yield f"id: {seq}\nevent: {evt.get('event_type', 'message')}\ndata: {payload}\n\n"
                    seq += 1
            finally:
                broadcaster.unsubscribe(thread_id, queue)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get("/api/effects")
    async def get_effects(
        request: Request,
        approval_id: str | None = None,
    ) -> list[dict[str, Any]]:
        return _engine(request).nodes.ledger.list_effects(approval_id=approval_id)

    @application.post("/api/system/pause")
    async def pause_system(request: Request) -> dict[str, Any]:
        _engine(request).nodes.ledger.set_runtime_kv("system_paused", "true")
        return {"status": "ok", "system_paused": True}

    @application.post("/api/system/resume")
    async def resume_system(request: Request) -> dict[str, Any]:
        _engine(request).nodes.ledger.set_runtime_kv("system_paused", "false")
        return {"status": "ok", "system_paused": False}

    @application.get("/api/cron/tick")
    async def cron_tick(request: Request) -> dict[str, Any]:
        secret = (settings.cron_secret or "").strip()
        provided = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        if not secret or not hmac.compare_digest(provided, secret):
            raise HTTPException(status_code=401, detail="Invalid cron secret")
        sched_res = await request.app.state.scheduler.run_tick()
        reminder_res = await run_approval_reminder_sweep(request.app.state.engine, settings)
        return {**sched_res, "approval_reminders": reminder_res}

    async def _read_limited_body(request: Request, max_bytes: int, detail: str) -> bytes:
        content_length = request.headers.get("content-length")
        if content_length:
            with contextlib.suppress(ValueError):
                if int(content_length) > max_bytes:
                    raise HTTPException(status_code=413, detail=detail)
        chunks: list[bytes] = []
        total_read = 0
        async for chunk in request.stream():
            total_read += len(chunk)
            if total_read > max_bytes:
                raise HTTPException(status_code=413, detail=detail)
            chunks.append(chunk)
        return b"".join(chunks)

    @application.post("/api/scheduler/tick")
    async def scheduler_tick(request: Request) -> dict[str, Any]:
        sched_res = await request.app.state.scheduler.run_tick()
        reminder_res = await run_approval_reminder_sweep(request.app.state.engine, settings)
        return {**sched_res, "approval_reminders": reminder_res}

    @application.get("/api/catalog")
    async def get_catalog(request: Request) -> list[dict[str, Any]]:
        return await _engine(request).nodes.gateway.read_menu_catalog()

    @application.get("/api/orders")
    async def get_orders(request: Request) -> list[dict[str, Any]]:
        return await _engine(request).nodes.gateway.list_orders()

    @application.get("/api/calendar")
    async def get_calendar(request: Request) -> list[dict[str, Any]]:
        return await _engine(request).nodes.gateway.list_oven_bookings()

    @application.get("/api/inventory")
    async def get_inventory(request: Request) -> dict[str, float]:
        return await _engine(request).nodes.gateway.read_inventory()

    @application.get("/api/outbox")
    async def get_outbox(request: Request, thread_id: str | None = None) -> list[dict[str, Any]]:
        from src.mcp_servers.whatsapp_server import WhatsAppBackend

        return WhatsAppBackend(settings).list_outbox(thread_id=thread_id)

    @application.get("/api/telegram/outbox")
    async def get_telegram_outbox(
        request: Request, thread_id: str | None = None
    ) -> list[dict[str, Any]]:
        return TelegramBackend(settings, transport=telegram_transport).list_outbox(
            thread_id=thread_id
        )

    @application.get("/api/audit-verify")
    async def verify_audit(request: Request) -> dict[str, Any]:
        ok, count, err = _engine(request).nodes.ledger.verify_chain()
        return {"valid": ok, "record_count": count, "error": err}

    @application.get("/api/invoices/{filename}")
    async def download_invoice(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        if not safe_name.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Invalid invoice filename")
        from fastapi.responses import Response

        from src.mcp_servers.invoice_server import load_invoice_pdf

        stored = load_invoice_pdf(settings, safe_name[: -len(".pdf")])
        if stored is None:
            raise HTTPException(status_code=404, detail="Invoice PDF not found")
        return Response(  # type: ignore[return-value]
            content=stored,
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
        )

    @application.post("/webhook/telegram")
    async def telegram_webhook(request: Request) -> dict[str, Any]:
        expected_secret = (settings.telegram_webhook_secret or "").strip()
        provided_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if not expected_secret or not hmac.compare_digest(provided_secret, expected_secret):
            raise HTTPException(status_code=403, detail="Invalid Telegram webhook secret token")

        raw_body = await _read_limited_body(
            request, 1_048_576, "Telegram webhook payload too large"
        )
        try:
            update = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON update payload") from exc

        tg_adapter: TelegramAdapter = request.app.state.telegram_adapter
        res = await tg_adapter.process_update(update, registry=request.app.state.registry)
        return {"status": "ok", "result": res}

    @application.get("/webhook/whatsapp")
    async def whatsapp_verify(
        hub_mode: str = Query(default="", alias="hub.mode"),
        hub_verify_token: str = Query(default="", alias="hub.verify_token"),
        hub_challenge: str = Query(default="", alias="hub.challenge"),
    ) -> PlainTextResponse:
        configured_verify_token = (settings.whatsapp_verify_token or "").strip()
        if (
            hub_mode == "subscribe"
            and configured_verify_token
            and hmac.compare_digest(hub_verify_token, configured_verify_token)
        ):
            return PlainTextResponse(hub_challenge)
        raise HTTPException(status_code=403, detail="WhatsApp verification token mismatch")

    @application.post("/webhook/whatsapp")
    async def whatsapp_webhook(request: Request) -> dict[str, Any]:
        raw_body = await _read_limited_body(
            request, 1_048_576, "WhatsApp webhook payload too large"
        )
        app_secret = (settings.whatsapp_app_secret or "").strip()
        if not app_secret:
            if is_production:
                raise HTTPException(
                    status_code=503,
                    detail="WhatsApp webhook disabled: WHATSAPP_APP_SECRET is not configured",
                )
        else:
            import hashlib

            sig = request.headers.get("X-Hub-Signature-256", "")
            expected = "sha256=" + hmac.new(
                app_secret.encode("utf-8"),
                raw_body,
                hashlib.sha256,
            ).hexdigest()
            if not hmac.compare_digest(sig, expected):
                raise HTTPException(status_code=403, detail="Invalid WhatsApp webhook signature")

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid WhatsApp JSON payload") from exc

        wa_adapter: WhatsAppAdapter = request.app.state.whatsapp_adapter
        return await wa_adapter.process_webhook_payload(
            payload, registry=request.app.state.registry
        )

    return application


app = create_app()
