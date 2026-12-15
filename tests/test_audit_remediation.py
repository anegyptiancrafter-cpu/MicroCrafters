"""Targeted regression suite for Phases 1-5 of the Telegram & runtime remediation."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from contracts.mcp_contracts import (
    FinalizeTelegramCardRequest,
    SendTelegramTextRequest,
    UpsertOrderRequest,
)
from contracts.schemas import (
    MatchedOrderLine,
    OwnerApprovalCard,
    OwnerDecision,
    PricingBreakdown,
)
from src.agent.executor import EffectInProgressError
from src.api.main import create_app
from src.audit.ledger import AuditLedger
from src.channels.base import handle_inbound, resume_hitl_decision
from src.channels.cards import (
    parse_telegram_edit_reply,
    telegram_card_keyboard,
)
from src.channels.privacy import PseudonymService
from src.channels.telegram import (
    TelegramAdapter,
    TelegramPoller,
    run_approval_reminder_sweep,
)
from src.config import Settings
from src.graph.hitl_flow import run_execute_approved_writes, run_recompute_hitl_patch
from src.graph.workflow import MicroCraftWorkflowEngine
from src.mcp_servers.sheets_server import SheetsBackend
from src.mcp_servers.telegram_server import (
    TelegramApiError,
    TelegramBackend,
    _truncate_html,
    split_telegram_text,
)
from src.observability.tracing import redact_secrets, register_redacted_secrets
from src.pgcompat import _qualify_upsert, split_script
from src.system2.responder import System2Responder
from src.tenancy import bind_route, current_tenant, ensure_tenant, tenant_for_user, tenant_scope


def _settings(tmp_path: Path, **extra: Any) -> Settings:
    cfg: dict[str, Any] = {
        "_env_file": None,
        "sqlite_db_path": str(tmp_path / "mc.db"),
        "checkpoint_db_path": str(tmp_path / "cp.db"),
        "invoice_output_dir": str(tmp_path / "inv"),
        "local_fallback": True,
        "telegram_bot_token": "123456789:TEST_TOKEN_FOR_OFFLINE_MOCK_ONLY_01",
        "telegram_webhook_secret": "wh-secret-test",
        "owner_telegram_chat_id": "900001",
        "console_auth_token": "console-secret-xyz",
        "dashboard_jwt_secret": "jwt-secret-xyz-12345",
        "cron_secret": "cron-secret-xyz",
        "proactive_scheduler_enabled": False,
    }
    cfg.update(extra)
    return Settings(**cfg)


def _sample_card(
    approval_id: str = "ORD-TEST-1",
    *,
    channel: str = "telegram",
    card_type: str = "new_order",
    lines: list[MatchedOrderLine] | None = None,
) -> OwnerApprovalCard:
    if lines is None:
        lines = [
            MatchedOrderLine(
                item_id="KUNAFA-NABULSI-TRAY",
                name_ar="صينية كنافة نابلسية",
                name_en="Nabulsi Kunafa Tray",
                raw_query="كنافة",
                match_score=99.0,
                quantity=1.0,
                unit="tray",
                unit_price_jod=15.0,
                line_total_jod=15.0,
            )
        ]
    return OwnerApprovalCard(
        approval_id=approval_id,
        run_id=f"run-{approval_id.lower()}",
        thread_id="telegram:test-thread",
        card_type=card_type,  # type: ignore[arg-type]
        channel=channel,  # type: ignore[arg-type]
        customer_phone="cust-ref-001",
        customer_name="عميل اختبار",
        delivery_mode="delivery",
        delivery_zone="عبدون",
        lines=lines,
        pricing=PricingBreakdown(
            subtotal_jod=15.0,
            delivery_fee_jod=3.5,
            total_jod=18.5,
            deposit_required_jod=0.0,
            deposit_reason="Disabled",
            remaining_on_delivery_jod=18.5,
        ),
        summary_ar="ملخص اختبار",
        summary_en="Test summary",
        created_at=datetime.now(UTC).isoformat(),
    )


# ------------------------------------------------------------------ Phase 1 regressions


def test_claim_telegram_update_reclaims_error_and_stale_only(tmp_path: Path) -> None:
    ledger = AuditLedger(tmp_path / "ledger.db")
    assert ledger.claim_telegram_update(10, "h1") is True
    # Fresh in-flight claim is rejected
    assert ledger.claim_telegram_update(10, "h1", stale_after_seconds=120.0) is False
    # Stale processing claim is reclaimed
    assert ledger.claim_telegram_update(10, "h1", stale_after_seconds=0.0) is True
    # Error claim is reclaimed
    ledger.complete_telegram_update(10, "error")
    assert ledger.claim_telegram_update(10, "h1") is True
    # Done claim is strictly deduplicated
    ledger.complete_telegram_update(10, "done")
    assert ledger.claim_telegram_update(10, "h1") is False


async def test_poller_offset_held_on_error_and_concurrent_per_chat_fifo(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        adapter = TelegramAdapter(engine, settings)
        poller = TelegramPoller(adapter, settings)
        order_log: list[str] = []

        batch = [
            {"update_id": 100, "message": {"chat": {"id": 1, "type": "private"}, "text": "a1"}},
            {"update_id": 101, "message": {"chat": {"id": 2, "type": "private"}, "text": "b1"}},
            {"update_id": 102, "message": {"chat": {"id": 1, "type": "private"}, "text": "a2"}},
        ]

        async def fake_get_updates(**kwargs: Any) -> list[dict[str, Any]]:
            return batch

        async def fake_process(upd: dict[str, Any], registry: Any = None) -> dict[str, Any]:
            uid = upd["update_id"]
            order_log.append(f"start:{uid}")
            await asyncio.sleep(0.01)
            order_log.append(f"end:{uid}")
            if uid == 101:
                return {"status": "error"}
            return {"status": "ok"}

        adapter.backend.get_updates = fake_get_updates  # type: ignore[method-assign]
        adapter.process_update = fake_process  # type: ignore[method-assign]

        await poller.poll_once()
        # Chat 1 preserved strict FIFO order (a1 finished before a2 started)
        assert order_log.index("end:100") < order_log.index("start:102")
        # Offset held at failed update 101
        assert poller._offset == 101
    finally:
        await engine.shutdown()


async def test_telegram_api_call_idempotent_retry_rules(tmp_path: Path) -> None:
    settings = _settings(tmp_path)

    # 1. ReadTimeout on mutating sendMessage MUST NOT retry
    calls = {"n": 0}

    def read_timeout_handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ReadTimeout("timeout")

    b1 = TelegramBackend(settings, transport=httpx.MockTransport(read_timeout_handler))
    with pytest.raises(TelegramApiError):
        await b1.api_call("sendMessage", json_payload={"chat_id": "1", "text": "hi"})
    assert calls["n"] == 1

    # 2. HTTP 502 on mutating sendMessage MUST NOT retry
    calls["n"] = 0

    def bad_gw_handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(502, json={"ok": False, "description": "bad gateway"})

    b2 = TelegramBackend(settings, transport=httpx.MockTransport(bad_gw_handler))
    with pytest.raises(TelegramApiError):
        await b2.api_call("sendMessage", json_payload={"chat_id": "1", "text": "hi"})
    assert calls["n"] == 1

    # 3. HTTP 502 on idempotent getMe DOES retry
    calls["n"] = 0

    def idemp_502_handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(502, json={"ok": False, "description": "transient"})
        return httpx.Response(200, json={"ok": True, "result": {"username": "testbot"}})

    b3 = TelegramBackend(settings, transport=httpx.MockTransport(idemp_502_handler))
    me = await b3.get_me()
    assert me["username"] == "testbot" and calls["n"] == 2

    # 4. ConnectError on mutating sendMessage DOES retry
    calls["n"] = 0

    def conn_err_handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 5}})

    b4 = TelegramBackend(settings, transport=httpx.MockTransport(conn_err_handler))
    res = await b4.api_call("sendMessage", json_payload={"chat_id": "1", "text": "hi"})
    assert res["message_id"] == 5 and calls["n"] == 2


async def test_claim_effect_in_progress_rejected_at_call_sites(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        card = _sample_card("ORD-INPROG-1")
        engine.nodes.ledger.register_hitl_dispatch(
            run_id=card.run_id,
            approval_id=card.approval_id,
            thread_id=card.thread_id,
            card_payload=card.model_dump(),
            channel="telegram",
        )
        engine.nodes.ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="generate_invoice",
            compensating_action="unlink_invoice_pdf",
        )
        with pytest.raises(EffectInProgressError):
            await engine.nodes.executor.execute_approved_effects(
                card=card,
                decision=OwnerDecision(action="approve"),
                slot_start="2026-12-20T16:00:00+03:00",
                slot_end="2026-12-20T18:00:00+03:00",
                final_pricing=card.pricing,  # type: ignore[arg-type]
                delivery_mode="delivery",
                customer_chat_id="555",
                gateway=engine.nodes.gateway,
                reply_builder=lambda **_: "ok",
            )

        fu_card = _sample_card("FU-INPROG-1", card_type="deposit_followup")
        engine.nodes.ledger.register_hitl_dispatch(
            run_id=fu_card.run_id,
            approval_id=fu_card.approval_id,
            thread_id=fu_card.thread_id,
            card_payload=fu_card.model_dump(),
            channel="telegram",
        )
        engine.nodes.ledger.claim_effect(
            run_id=fu_card.run_id,
            approval_id=fu_card.approval_id,
            effect_key="send_deposit_followup_reminder",
            compensating_action="owner_manual_followup",
        )
        claimed, outcome = await resume_hitl_decision(
            engine,
            fu_card.approval_id,
            OwnerDecision(action="approve"),
            is_approval_id=True,
        )
        assert claimed is False and outcome["error"] == "effect_in_progress"
    finally:
        await engine.shutdown()


def test_sheets_upsert_updates_existing_row_in_place(tmp_path: Path) -> None:
    backend = SheetsBackend(_settings(tmp_path))

    class FakeWS:
        def __init__(self) -> None:
            self.rows: list[list[Any]] = [["order_id"]]
            self.updated: list[tuple[str, list[list[Any]]]] = []
            self.appended: list[list[Any]] = []

        def col_values(self, col: int) -> list[str]:
            return [str(r[0]) for r in self.rows]

        def append_row(self, values: list[Any], value_input_option: str = "") -> None:
            self.rows.append(values)
            self.appended.append(values)

        def update(
            self, values: list[list[Any]], range_name: str, value_input_option: str = ""
        ) -> None:
            self.updated.append((range_name, values))

    class FakeSS:
        def __init__(self, ws: FakeWS) -> None:
            self.ws = ws

        def worksheet(self, name: str) -> FakeWS:
            return self.ws

    ws = FakeWS()
    backend._get_gspread_spreadsheet = lambda: FakeSS(ws)  # type: ignore[method-assign]
    card = _sample_card("ORD-GS-1")
    req = UpsertOrderRequest(
        order_id="ORD-GS-1",
        thread_id=card.thread_id,
        customer_phone=card.customer_phone,
        customer_name=card.customer_name,
        status="confirmed",
        delivery_mode="delivery",
        lines=card.lines,
        pricing=card.pricing,  # type: ignore[arg-type]
    )
    r1 = backend.upsert_order(req)
    assert r1.sheet_row_id == "gsheet:ORD-GS-1"
    assert len(ws.appended) == 1 and len(ws.updated) == 0

    r2 = backend.upsert_order(req.model_copy(update={"status": "cancelled"}))
    assert r2.sheet_row_id == "gsheet:ORD-GS-1:r2"
    assert len(ws.appended) == 1 and len(ws.updated) == 1
    assert ws.updated[0][0] == "A2:L2"


# ------------------------------------------------------------------ Phase 2 regressions


async def test_pause_releases_claim_and_dry_run_finalizes_card_and_no_wa_fallback(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        card = _sample_card("ORD-PAUSE-1")
        engine.nodes.ledger.register_hitl_dispatch(
            run_id=card.run_id,
            approval_id=card.approval_id,
            thread_id=card.thread_id,
            card_payload=card.model_dump(),
            channel="telegram",
        )
        engine.nodes.ledger.record_card_delivery(card.run_id, "900001", "mirror-card-1")
        engine.nodes.ledger.try_claim_hitl_decision(card.run_id, {"action": "claiming:approve"})
        engine.nodes.ledger.set_runtime_kv("system_paused", "true")
        pause_out = await run_execute_approved_writes(
            engine.nodes,
            {
                "approval_card": card.model_dump(),
                "owner_decision": OwnerDecision(action="approve").model_dump(),
                "whatsapp_dispatches": [],
                "audit_hashes": [],
            },
        )
        assert pause_out["dry_run_report"]["paused"] is True
        rec = engine.nodes.ledger.get_dispatch_record(card.run_id)
        assert rec is not None and rec["decision_status"] == "pending"
        engine.nodes.ledger.set_runtime_kv("system_paused", "false")

        # deposit_followup keyboard omits Edit button & rejects edit & refuses WhatsApp fallback
        kb = telegram_card_keyboard("FU-123", allow_edit=False)
        cb_data = [b["callback_data"] for row in kb for b in row]
        assert "hitl:FU-123:e" not in cb_data

        fu_card = _sample_card("FU-MISSING-VAULT", card_type="deposit_followup")
        engine.nodes.ledger.register_hitl_dispatch(
            run_id=fu_card.run_id,
            approval_id=fu_card.approval_id,
            thread_id=fu_card.thread_id,
            card_payload=fu_card.model_dump(),
            channel="telegram",
        )
        engine.nodes.ledger.record_card_delivery(fu_card.run_id, "900001", "mirror-fu-1")

        claimed_edit, edit_out = await resume_hitl_decision(
            engine,
            fu_card.approval_id,
            OwnerDecision(action="edit", edit_instruction="qty 2"),
            is_approval_id=True,
        )
        assert claimed_edit is False and edit_out["error"] == "edit_not_supported"

        from src.mcp_servers.whatsapp_server import WhatsAppBackend

        wa_before = len(WhatsAppBackend(settings).list_outbox())
        claimed_ok, fail_out = await resume_hitl_decision(
            engine,
            fu_card.approval_id,
            OwnerDecision(action="approve"),
            is_approval_id=True,
        )
        assert claimed_ok is False and fail_out["error"] == "missing_telegram_chat_id"
        assert len(WhatsAppBackend(settings).list_outbox()) == wa_before
    finally:
        await engine.shutdown()


# ------------------------------------------------------------------ Phase 3 & 5 API/security regressions


def test_webhook_size_cap_console_audio_cap_and_no_query_token(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        # ?token= query param MUST be rejected
        assert client.get("/api/orders?token=console-secret-xyz").status_code == 401
        assert (
            client.get(
                "/api/trace/some-thread?token=console-secret-xyz&once=true"
            ).status_code
            == 401
        )
        assert (
            client.get("/api/orders", headers={"X-Console-Token": "console-secret-xyz"}).status_code
            == 200
        )

        # /webhook/telegram > 1 MiB -> 413
        oversized = b'{"update_id": 1, "pad": "' + (b"a" * 1_100_000) + b'"}'
        r_big = client.post(
            "/webhook/telegram",
            headers={
                "X-Telegram-Bot-Api-Secret-Token": "wh-secret-test",
                "Content-Type": "application/json",
            },
            content=oversized,
        )
        assert r_big.status_code == 413

        # /api/console/audio > 8 MiB -> 413
        r_aud = client.post(
            "/api/console/audio",
            headers={"X-Console-Token": "console-secret-xyz"},
            files={"audio_file": ("big.wav", b"\x00" * (8 * 1024 * 1024 + 16), "audio/wav")},
        )
        assert r_aud.status_code == 413

        # Relative /api/invoices/ URL omitted from Telegram post-approval reply
        card = _sample_card("ORD-REL-1", channel="telegram")
        resp = System2Responder(_settings(tmp_path)).format_post_decision_customer_reply(
            card=card,
            decision=OwnerDecision(action="approve"),
            final_pricing=card.pricing,
            invoice_url="/api/invoices/ORD-REL-1.pdf",
        )
        assert "/api/invoices/" not in resp


# ------------------------------------------------------------------ Phase 4 regressions


def test_per_tenant_owner_link_route_overwrite_and_reminder_sweep(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    seq = 500

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seq
        method = request.url.path.rsplit("/", 1)[-1]
        if method == "getMe":
            return httpx.Response(200, json={"ok": True, "result": {"username": "wasla_bot"}})
        if method == "sendMessage":
            seq += 1
            calls.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": seq}})
        return httpx.Response(200, json={"ok": True, "result": True})

    app = create_app(_settings(tmp_path), telegram_transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        r1 = client.post(
            "/api/auth/signup",
            json={"bakery_name": "مخبز 1", "owner_name": "O1", "email": "o1@example.com", "password": "password-123"},
        )
        r2 = client.post(
            "/api/auth/signup",
            json={"bakery_name": "مخبز 2", "owner_name": "O2", "email": "o2@example.com", "password": "password-123"},
        )
        h1 = {"Authorization": f"Bearer {r1.json()['token']}"}
        t1 = tenant_for_user(r1.json()["user"]["user_id"])
        t2 = tenant_for_user(r2.json()["user"]["user_id"])
        db = client.app.state.settings.sqlite_db_file

        # No silent route overwrite when already bound to t1
        assert bind_route(db, "telegram", "777", t1) is True
        assert TelegramAdapter._resolve_tenant(db, "777", t2) == t1

        # One-time owner link token via dashboard + case-insensitive /START
        link_res = client.post("/api/dashboard/telegram-owner-link", headers=h1)
        assert link_res.status_code == 200
        code = link_res.json()["code"]
        assert code.startswith("link_")

        upd_link = {
            "update_id": 9001,
            "message": {
                "message_id": 1,
                "chat": {"id": 888001, "type": "private"},
                "from": {"id": 888001},
                "text": f"/START {code}",
            },
        }
        linked = client.post(
            "/webhook/telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "wh-secret-test"},
            json=upd_link,
        )
        assert linked.json()["result"]["status"] == "owner_linked"
        assert linked.json()["result"]["tenant"] == t1

        # Reusing the same one-time token is rejected
        reused = client.post(
            "/webhook/telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "wh-secret-test"},
            json={**upd_link, "update_id": 9002},
        )
        assert reused.json()["result"]["status"] == "invalid_owner_link"

        # Tenant isolation: global OWNER_TELEGRAM_CHAT_ID (900001) is NOT owner of tenant t1
        engine = client.app.state.engine
        ensure_tenant(engine, t1)
        with tenant_scope(t1):
            priv = PseudonymService(engine.nodes.ledger, client.app.state.settings)
            assert priv.resolve_owner_telegram_chat_id() == "888001"
            assert priv.is_verified_owner("telegram", "888001") is True
            assert priv.is_verified_owner("telegram", "900001") is False

        # Tenant context resets cleanly after request
        assert current_tenant() is None

        # Unbound tenant t2 does NOT inherit global owner chat_id and mark_reminder_sent is NOT called
        ensure_tenant(engine, t2)
        with tenant_scope(t2):
            c2 = _sample_card("ORD-T2-REM")
            engine.nodes.ledger.register_hitl_dispatch(
                run_id=c2.run_id,
                approval_id=c2.approval_id,
                thread_id=c2.thread_id,
                card_payload=c2.model_dump(),
                channel="telegram",
            )
            # Backdate dispatched_at so reminder is due
            with engine.nodes.ledger._connect() as conn:
                conn.execute(
                    "UPDATE hitl_dispatch_guard SET dispatched_at = ? WHERE approval_id = ?",
                    ((datetime.now(UTC) - timedelta(hours=1)).isoformat(), c2.approval_id),
                )
                conn.commit()
        sweep = asyncio.run(run_approval_reminder_sweep(engine, client.app.state.settings))
        assert sweep["reminded"] == 0
        with tenant_scope(t2):
            rec = engine.nodes.ledger.get_dispatch_by_approval_id("ORD-T2-REM")
            assert rec is not None and rec["reminder_sent_at"] is None


# ------------------------------------------------------------------ Phase 5 regressions


async def test_html_split_truncate_edit_validation_redaction_and_pgcompat(tmp_path: Path) -> None:
    # 1. Balanced HTML splitting & truncation
    long_html = "<b>" + ("كنافة ساخنة &amp; طازجة\n" * 15) + "</b>"
    chunks = split_telegram_text(long_html, max_len=140)
    assert len(chunks) > 1
    for ch in chunks:
        assert len(ch) <= 140
        assert ch.count("<b>") == ch.count("</b>")
    trunc = _truncate_html("<b>hello &amp; world</b>", 15)
    assert len(trunc) <= 15 and trunc.endswith("</b>")

    # 2. parse_telegram_edit_reply: negation, case-insensitive, timezone, deposit > total
    card = _sample_card("ORD-EDIT-1")
    d1 = parse_telegram_edit_reply("بدون توصيل 2026-12-20 17:00", card, timezone_name="Asia/Amman")
    assert d1.edited_delivery_mode == "pickup"
    assert d1.edited_slot_start is not None and "+03:00" in d1.edited_slot_start
    d2 = parse_telegram_edit_reply("Pickup total 20 deposit 5", card)
    assert d2.edited_delivery_mode == "pickup"
    with pytest.raises(ValueError, match="deposit_exceeds_total"):
        parse_telegram_edit_reply("total 10 deposit 15", card)

    # 3. run_recompute_hitl_patch rejects invalid qty before superseding & targets line 2
    two_lines = [
        MatchedOrderLine(
            item_id="A", name_ar="كنافة", name_en="Kunafa", raw_query="كنافة",
            match_score=99.0, quantity=1.0, unit="tray", unit_price_jod=15.0, line_total_jod=15.0,
        ),
        MatchedOrderLine(
            item_id="B", name_ar="معمول", name_en="Maamoul", raw_query="معمول",
            match_score=99.0, quantity=1.0, unit="kg", unit_price_jod=10.0, line_total_jod=10.0,
        ),
    ]
    c_multi = _sample_card("ORD-MULTI-1", lines=two_lines)
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        engine.nodes.ledger.register_hitl_dispatch(
            run_id=c_multi.run_id,
            approval_id=c_multi.approval_id,
            thread_id=c_multi.thread_id,
            card_payload=c_multi.model_dump(),
            channel="telegram",
        )
        with pytest.raises(ValueError, match="invalid_edit_quantity"):
            await run_recompute_hitl_patch(
                engine.nodes,
                {
                    "approval_card": c_multi.model_dump(),
                    "owner_decision": OwnerDecision(
                        action="edit", edit_instruction="الكمية -2", recompute_only=True
                    ).model_dump(),
                    "audit_hashes": [],
                },
            )
        assert (
            engine.nodes.ledger.get_dispatch_by_approval_id("ORD-MULTI-1")["decision_status"]  # type: ignore[index]
            == "pending"
        )
        patch = await run_recompute_hitl_patch(
            engine.nodes,
            {
                "approval_card": c_multi.model_dump(),
                "owner_decision": OwnerDecision(
                    action="edit", edit_instruction="السطر 2 الكمية 3", recompute_only=True
                ).model_dump(),
                "customer_reply": "original reply",
                "audit_hashes": [],
            },
        )
        assert "customer_reply" not in patch
        assert patch["matched_lines"][0]["quantity"] == 1.0
        assert patch["matched_lines"][1]["quantity"] == 3.0

        # /pending truncation footer & text truncation notice
        for i in range(12):
            pc = _sample_card(f"ORD-PEND-{i}")
            engine.nodes.ledger.register_hitl_dispatch(
                run_id=pc.run_id,
                approval_id=pc.approval_id,
                thread_id=pc.thread_id,
                card_payload=pc.model_dump(),
                channel="telegram",
            )
        from contracts.schemas import InboundMessage

        pend_res = await handle_inbound(
            InboundMessage(
                channel="telegram",
                user_ref="owner",
                chat_id="900001",
                message_id="m1",
                kind="command",
                text="/pending",
                timestamp=datetime.now(UTC).isoformat(),
                is_owner=True,
            ),
            engine,
        )
        assert "بطاقة أخرى" in pend_res["customer_reply"]

        long_in = await handle_inbound(
            InboundMessage(
                channel="telegram",
                user_ref="cust",
                chat_id="123",
                message_id="m2",
                kind="text",
                text="أ" * 2500,
                timestamp=datetime.now(UTC).isoformat(),
            ),
            engine,
        )
        assert long_in["execution_path"] == "TEXT_TOO_LONG"
    finally:
        await engine.shutdown()

    # 4. Finalized outbox IDs are unique (no overwrite on repeated finalize)
    tg_backend = TelegramBackend(_settings(tmp_path, telegram_bot_token=""))
    await tg_backend.finalize_approval_card(
        FinalizeTelegramCardRequest(
            chat_id="900001", message_id="42", updated_html="<b>v1</b>", thread_id="t1"
        )
    )
    await tg_backend.finalize_approval_card(
        FinalizeTelegramCardRequest(
            chat_id="900001", message_id="42", updated_html="<b>v2</b>", thread_id="t1"
        )
    )
    finals = [m for m in tg_backend.list_outbox("t1") if m["message_type"] == "card_finalized"]
    assert len(finals) == 2

    # 5. Redaction covers new provider secrets & variable-length Telegram tokens
    s = _settings(
        tmp_path,
        sandbase_api_key="sb-live-secret-value-1234",
        groq_api_key="gsk_live_secret_value_1234",
        codiv_api_key="cdv_live_secret_value_1234",
        console_auth_token="console-secret-long-token",
        cron_secret="cron-secret-long-token",
        dashboard_jwt_secret="jwt-secret-long-token",
    )
    register_redacted_secrets(s)
    masked = redact_secrets(
        "sb-live-secret-value-1234 gsk_live_secret_value_1234 cdv_live_secret_value_1234 "
        "console-secret-long-token cron-secret-long-token jwt-secret-long-token "
        "1234567890:ABCDEFGHIJ_klmnopqrstuvwx12345678"
    )
    assert "sb-live-secret-value-1234" not in masked
    assert "gsk_live_secret_value_1234" not in masked
    assert "cdv_live_secret_value_1234" not in masked
    assert "ABCDEFGHIJ_klmnopqrstuvwx12345678" not in masked

    # 6. pgcompat quote/comment-aware split_script & literal-safe _qualify_upsert
    stmts = split_script("INSERT INTO t VALUES ('a;b'); /* ; */ -- ;\nSELECT 1;")
    assert len(stmts) == 2 and "'a;b'" in stmts[0]
    q = _qualify_upsert(
        "INSERT INTO t (id, note) VALUES (1, 'x') ON CONFLICT (id) DO UPDATE SET note = 'note'"
    )
    assert "SET note = 'note'" in q

    # 7. Duplicate 'دير غبار' removed from KHALDA in delivery_zones.json
    zones = json.loads(Path("data/delivery_zones.json").read_text(encoding="utf-8"))
    khalda = next(z for z in zones if z["zone_id"] == "KHALDA")
    assert "دير غبار" not in khalda["aliases"]
    abdoun = next(z for z in zones if z["zone_id"] == "ABDOUN")
    assert "دير غبار" in abdoun["aliases"]

    # 8. Non-double-escaping 400 retry on Telegram sendMessage
    sent_payloads: list[dict[str, Any]] = []

    def bad_html_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_payloads.append(body)
        if body.get("parse_mode") == "HTML":
            return httpx.Response(400, json={"ok": False, "description": "can't parse entities"})
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 99}})

    b_html = TelegramBackend(
        _settings(tmp_path), transport=httpx.MockTransport(bad_html_handler)
    )
    r_html = await b_html.send_text_message(
        SendTelegramTextRequest(
            chat_id="1", text="<b>A &amp; B</b>", thread_id="t-html"
        )
    )
    assert r_html.status == "sent"
    assert len(sent_payloads) == 2
    assert "parse_mode" not in sent_payloads[1]
    assert sent_payloads[1]["text"] == "A & B"


async def test_forcereply_binding_today_timezone_and_audio_b64_cap(tmp_path: Path) -> None:
    import base64
    from zoneinfo import ZoneInfo

    from contracts.schemas import InboundMessage

    settings = _settings(tmp_path, telegram_max_audio_bytes=1024)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        adapter = TelegramAdapter(engine, settings)
        # 1. ForceReply binding: unrelated message does NOT consume tg_pending_edit
        engine.nodes.ledger.set_runtime_kv(
            "tg_pending_edit:900001",
            json.dumps({"approval_id": "ORD-FR-1", "prompt_message_id": 777}),
        )
        res_unrelated = await adapter.process_update(
            {
                "update_id": 5001,
                "message": {
                    "message_id": 10,
                    "chat": {"id": 900001, "type": "private"},
                    "from": {"id": 900001},
                    "text": "رسالة عادية بدون رد",
                },
            }
        )
        assert res_unrelated["status"] != "edit_applied"
        assert engine.nodes.ledger.get_runtime_kv("tg_pending_edit:900001") is not None

        # 2. Inline audio b64 exceeding telegram_max_audio_bytes is rejected via TelegramAdapter
        oversized_b64 = base64.b64encode(b"\x00" * 2048).decode("ascii")
        res_aud = await adapter.process_update(
            {
                "update_id": 5002,
                "message": {
                    "message_id": 11,
                    "chat": {"id": 555, "type": "private"},
                    "from": {"id": 555},
                    "voice": {"file_id": "v1", "duration": 2, "bytes_b64": oversized_b64},
                },
            }
        )
        assert res_aud["status"] == "audio_too_large"

        # 3. /today filters orders to local settings.timezone date (not UTC or all-time)
        tz = ZoneInfo(settings.timezone)
        now_local = datetime.now(tz)
        today_slot = now_local.isoformat()
        yesterday_slot = (now_local - timedelta(days=1)).isoformat()

        c_today = _sample_card("ORD-TODAY-1")
        c_yest = _sample_card("ORD-YEST-1")
        for cid, slot in ((c_today, today_slot), (c_yest, yesterday_slot)):
            SheetsBackend(settings).upsert_order(
                UpsertOrderRequest(
                    order_id=cid.approval_id,
                    thread_id=cid.thread_id,
                    customer_phone=cid.customer_phone,
                    customer_name=cid.customer_name,
                    status="confirmed",
                    delivery_mode="delivery",
                    lines=cid.lines,
                    pricing=cid.pricing,  # type: ignore[arg-type]
                    scheduled_slot_start=slot,
                )
            )
        today_res = await handle_inbound(
            InboundMessage(
                channel="telegram",
                user_ref="owner",
                chat_id="900001",
                message_id="m-today",
                kind="command",
                text="/today",
                timestamp=datetime.now(UTC).isoformat(),
                is_owner=True,
            ),
            engine,
        )
        assert "طلبيات مؤكدة اليوم: 1" in today_res["customer_reply"]
    finally:
        await engine.shutdown()


def test_dashboard_approvals_omit_removed_allergy_fields(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        r = client.post(
            "/api/auth/signup",
            json={
                "bakery_name": "مخبز اختبار",
                "owner_name": "Owner",
                "email": "noallergy@example.com",
                "password": "password-123",
            },
        )
        headers = {"Authorization": f"Bearer {r.json()['token']}"}
        t_id = tenant_for_user(r.json()["user"]["user_id"])
        engine = client.app.state.engine
        ensure_tenant(engine, t_id)
        with tenant_scope(t_id):
            card = _sample_card("ORD-NO-ALLERGY")
            engine.nodes.ledger.register_hitl_dispatch(
                run_id=card.run_id,
                approval_id=card.approval_id,
                thread_id=card.thread_id,
                card_payload=card.model_dump(),
                channel="telegram",
            )
        resp = client.get("/api/dashboard/approvals", headers=headers)
        assert resp.status_code == 200
        items = resp.json()
        assert len(items) == 1
        assert "contains_allergens" not in items[0]
        assert "allergy_warning" not in items[0]


# ------------------------------------------------------------------ Verification-gap regressions


async def test_dry_run_blocked_finalizes_card_and_notifies_owner(tmp_path: Path) -> None:
    from src.agent.executor import DryRunReport
    from src.mcp_servers.telegram_server import set_telegram_transport

    tg_calls: list[tuple[str, dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        method = req.url.path.rsplit("/", 1)[-1]
        body = json.loads(req.content.decode("utf-8")) if req.content else {}
        tg_calls.append((method, body))
        if method == "sendMessage":
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 910}})
        if method == "editMessageText":
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 321}})
        return httpx.Response(200, json={"ok": True, "result": True})

    settings = _settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    set_telegram_transport(httpx.MockTransport(handler))
    try:
        card = _sample_card("ORD-DRYRUN-BLK")
        engine.nodes.ledger.register_hitl_dispatch(
            run_id=card.run_id,
            approval_id=card.approval_id,
            thread_id=card.thread_id,
            card_payload=card.model_dump(),
            channel="telegram",
        )
        engine.nodes.ledger.record_card_delivery(card.run_id, "900001", "321")
        engine.nodes.ledger.try_claim_hitl_decision(card.run_id, {"action": "claiming:approve"})

        async def fail_dry_run(**_: Any) -> DryRunReport:
            return DryRunReport(
                approval_id=card.approval_id,
                passed=False,
                errors=["PDF dry-run render failed: invalid order template"],
            )

        engine.nodes.executor.run_dry_run = fail_dry_run  # type: ignore[method-assign]
        out = await run_execute_approved_writes(
            engine.nodes,
            {
                "approval_card": card.model_dump(),
                "owner_decision": OwnerDecision(action="approve").model_dump(),
                "whatsapp_dispatches": [],
                "audit_hashes": [],
            },
        )
        assert out["dry_run_report"]["passed"] is False
        rec = engine.nodes.ledger.get_dispatch_record(card.run_id)
        assert rec is not None and rec["decision_status"] == "blocked:dry_run"

        # Owner received Telegram alert
        owner_msgs = [
            b for m, b in tg_calls if m == "sendMessage" and str(b.get("chat_id")) == "900001"
        ]
        assert owner_msgs and "ORD-DRYRUN-BLK" in owner_msgs[0]["text"]

        # Card finalized with inline_keyboard cleared
        edits = [b for m, b in tg_calls if m == "editMessageText"]
        assert len(edits) == 1
        assert str(edits[0]["message_id"]) == "321"
        assert edits[0]["reply_markup"] == {"inline_keyboard": []}
    finally:
        set_telegram_transport(None)
        await engine.shutdown()


def test_cron_tick_sweeps_reminders_across_tenants(tmp_path: Path) -> None:
    sent_messages: list[dict[str, Any]] = []
    seq = 700

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal seq
        method = req.url.path.rsplit("/", 1)[-1]
        if method == "getMe":
            return httpx.Response(200, json={"ok": True, "result": {"username": "wasla_bot"}})
        if method == "sendMessage":
            seq += 1
            sent_messages.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": seq}})
        return httpx.Response(200, json={"ok": True, "result": True})

    app = create_app(_settings(tmp_path), telegram_transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        # Unauthorized cron call must fail with 401
        assert client.get("/api/cron/tick").status_code == 401
        assert (
            client.get("/api/cron/tick", headers={"Authorization": "Bearer wrong"}).status_code
            == 401
        )

        # Sign up a tenant and link its own Telegram owner chat
        r_auth = client.post(
            "/api/auth/signup",
            json={
                "bakery_name": "مخبز الكرون",
                "owner_name": "Cron Owner",
                "email": "cron@example.com",
                "password": "password-123",
            },
        )
        headers = {"Authorization": f"Bearer {r_auth.json()['token']}"}
        tenant = tenant_for_user(r_auth.json()["user"]["user_id"])
        link_code = client.post("/api/dashboard/telegram-owner-link", headers=headers).json()[
            "code"
        ]
        client.post(
            "/webhook/telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "wh-secret-test"},
            json={
                "update_id": 9100,
                "message": {
                    "message_id": 1,
                    "chat": {"id": 444001, "type": "private"},
                    "from": {"id": 444001},
                    "text": f"/start {link_code}",
                },
            },
        )
        sent_messages.clear()

        # Insert an overdue pending approval card inside that tenant
        engine = client.app.state.engine
        ensure_tenant(engine, tenant)
        with tenant_scope(tenant):
            card = _sample_card("ORD-CRON-REM")
            engine.nodes.ledger.register_hitl_dispatch(
                run_id=card.run_id,
                approval_id=card.approval_id,
                thread_id=card.thread_id,
                card_payload=card.model_dump(),
                channel="telegram",
            )
            with engine.nodes.ledger._connect() as conn:
                conn.execute(
                    "UPDATE hitl_dispatch_guard SET dispatched_at = ? WHERE approval_id = ?",
                    ((datetime.now(UTC) - timedelta(hours=1)).isoformat(), card.approval_id),
                )
                conn.commit()

        res = client.get(
            "/api/cron/tick", headers={"Authorization": "Bearer cron-secret-xyz"}
        )
        assert res.status_code == 200
        body = res.json()
        assert body["approval_reminders"]["reminded"] == 1
        assert current_tenant() is None
        assert any(
            str(m.get("chat_id")) == "444001" and "ORD-CRON-REM" in str(m.get("text"))
            for m in sent_messages
        )
        with tenant_scope(tenant):
            rec = engine.nodes.ledger.get_dispatch_by_approval_id("ORD-CRON-REM")
            assert rec is not None and rec["reminder_sent_at"] is not None


async def test_resume_locks_are_isolated_per_tenant(tmp_path: Path) -> None:
    import src.channels.base as channels_base

    settings = _settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        ensure_tenant(engine, "t_alpha01")
        ensure_tenant(engine, "t_beta002")
        seen_lock_keys: list[str] = []
        entered_both = asyncio.Event()
        active_count = {"n": 0}

        async def fake_locked(
            eng: Any, identifier: str, decision: Any, *, is_approval_id: bool
        ) -> tuple[bool, dict[str, Any]]:
            seen_lock_keys.extend(sorted(channels_base._RESUME_LOCKS.keys()))
            active_count["n"] += 1
            if active_count["n"] == 2:
                entered_both.set()
            # If locks collided on the same key, the second task could never enter here
            await asyncio.wait_for(entered_both.wait(), timeout=2.0)
            return True, {"tenant": current_tenant()}

        orig = channels_base._resume_hitl_decision_locked
        channels_base._resume_hitl_decision_locked = fake_locked  # type: ignore[assignment]
        try:
            async def run_for(tenant: str) -> tuple[bool, dict[str, Any]]:
                with tenant_scope(tenant):
                    return await resume_hitl_decision(
                        engine, "SAME-ID", OwnerDecision(action="approve"), is_approval_id=True
                    )

            r_a, r_b = await asyncio.gather(run_for("t_alpha01"), run_for("t_beta002"))
            assert r_a == (True, {"tenant": "t_alpha01"})
            assert r_b == (True, {"tenant": "t_beta002"})
            assert "t_alpha01:SAME-ID" in seen_lock_keys
            assert "t_beta002:SAME-ID" in seen_lock_keys
            assert "t_alpha01:SAME-ID" not in channels_base._RESUME_LOCKS
            assert "t_beta002:SAME-ID" not in channels_base._RESUME_LOCKS
        finally:
            channels_base._resume_hitl_decision_locked = orig  # type: ignore[assignment]
    finally:
        await engine.shutdown()


async def test_poller_loop_exits_when_lease_renewal_lost(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        adapter = TelegramAdapter(engine, settings)
        poller = TelegramPoller(adapter, settings)
        lease_calls = {"n": 0}
        poll_calls = {"n": 0}

        def fake_lease(name: str, instance_id: str, pid: int) -> bool:
            lease_calls["n"] += 1
            return lease_calls["n"] == 1

        async def fake_poll_once() -> int:
            poll_calls["n"] += 1
            return 0

        engine.nodes.ledger.acquire_poller_lease = fake_lease  # type: ignore[method-assign]
        poller.poll_once = fake_poll_once  # type: ignore[method-assign]
        await asyncio.wait_for(poller._poll_loop(), timeout=5.0)
        assert lease_calls["n"] == 2
        assert poll_calls["n"] == 1
    finally:
        await engine.shutdown()


def test_dashboard_invoice_download_requires_jwt_and_tenant_match(tmp_path: Path) -> None:
    from contracts.mcp_contracts import GenerateInvoiceRequest
    from src.mcp_servers.invoice_server import InvoiceBackend

    mock = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"ok": True, "result": []})
    )
    settings = _settings(tmp_path)
    app = create_app(settings, telegram_transport=mock)
    with TestClient(app) as client:
        r1 = client.post(
            "/api/auth/signup",
            json={
                "bakery_name": "مخبز أ",
                "owner_name": "Owner A",
                "email": "inva@example.com",
                "password": "password-123",
            },
        )
        r2 = client.post(
            "/api/auth/signup",
            json={
                "bakery_name": "مخبز ب",
                "owner_name": "Owner B",
                "email": "invb@example.com",
                "password": "password-123",
            },
        )
        h1 = {"Authorization": f"Bearer {r1.json()['token']}"}
        h2 = {"Authorization": f"Bearer {r2.json()['token']}"}
        t1 = tenant_for_user(r1.json()["user"]["user_id"])
        engine = client.app.state.engine
        ensure_tenant(engine, t1)
        with tenant_scope(t1):
            card = _sample_card("ORD-INV-JWT")
            inv = InvoiceBackend(settings).generate_arabic_pdf(
                GenerateInvoiceRequest(
                    order_id=card.approval_id,
                    bakery_name_ar="مخبز أ",
                    bakery_name_en="Bakery A",
                    customer_name=card.customer_name,
                    customer_phone=card.customer_phone,
                    delivery_mode="delivery",
                    delivery_zone=card.delivery_zone,
                    scheduled_slot_start="2026-12-20T16:00:00+03:00",
                    lines=card.lines,
                    pricing=card.pricing,  # type: ignore[arg-type]
                )
            )
            SheetsBackend(settings).upsert_order(
                UpsertOrderRequest(
                    order_id=card.approval_id,
                    thread_id=card.thread_id,
                    customer_phone=card.customer_phone,
                    customer_name=card.customer_name,
                    status="confirmed",
                    delivery_mode="delivery",
                    lines=card.lines,
                    pricing=card.pricing,  # type: ignore[arg-type]
                    invoice_path=inv.pdf_path,
                )
            )

        orders = client.get("/api/dashboard/orders", headers=h1).json()
        assert orders[0]["invoice_url"] == "/api/dashboard/orders/ORD-INV-JWT/invoice"

        url = orders[0]["invoice_url"]
        assert client.get(url).status_code == 401
        assert (
            client.get(url, headers={"X-Console-Token": "console-secret-xyz"}).status_code == 401
        )
        assert client.get(url, headers=h2).status_code == 404
        ok = client.get(url, headers=h1)
        assert ok.status_code == 200
        assert ok.headers["content-type"].startswith("application/pdf")
        assert ok.content.startswith(b"%PDF")
