"""Unit and integration tests for free UX enhancements (Features 1-4)."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from contracts.mcp_contracts import BookOvenSlotRequest, SendTelegramDocumentRequest
from contracts.schemas import (
    MatchedOrderLine,
    OwnerApprovalCard,
    OwnerDecision,
    PricingBreakdown,
)
from src.agent.executor import OrderExecutor
from src.agent.trace import TraceBroadcaster
from src.audit.ledger import AuditLedger
from src.channels.privacy import PseudonymService
from src.channels.telegram import TelegramAdapter
from src.config import Settings
from src.engine.geo_zones import resolve_zone_from_coords
from src.engine.ics_builder import build_order_ics
from src.graph.workflow import MicroCraftWorkflowEngine
from src.mcp_servers.calendar_server import CalendarBackend
from src.mcp_servers.telegram_server import TelegramBackend
from src.observability.tracing import redact_secrets, register_redacted_secrets
from src.senses.stt import DialectSTTService, build_stt_domain_prompt, clear_stt_prompt_cache


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "app_env": "test",
        "database_url": "",
        "sqlite_db_path": str(tmp_path / "runtime" / "microcraft.db"),
        "checkpoint_db_path": str(tmp_path / "runtime" / "checkpoints.db"),
        "invoice_output_dir": str(tmp_path / "runtime" / "invoices"),
        "telegram_bot_token": "",
        "owner_telegram_chat_id": "9990001",
        "gemini_api_key": "",
        "groq_api_key": "",
        "openai_api_key": "",
        "elevenlabs_api_key": "",
        "local_fallback": True,
        "strict_live_ai": False,
        "timezone": "Asia/Amman",
    }
    data.update(overrides)
    return Settings(**data)


def _sample_card(order_id: str = "ORD-ICS-01") -> OwnerApprovalCard:
    return OwnerApprovalCard(
        approval_id=f"APR-{order_id}",
        run_id=f"run-{order_id}",
        thread_id="telegram:usr-abc123",
        channel="telegram",
        card_type="new_order",
        order_id=order_id,
        customer_phone="0790000042",
        customer_name="عميل تجريبي",
        delivery_mode="delivery",
        delivery_zone="عبدون",
        delivery_address="شارع عبدون الرئيسي",
        scheduled_slot_start="2026-12-20T16:00:00+03:00",
        scheduled_slot_end="2026-12-20T18:00:00+03:00",
        lines=[
            MatchedOrderLine(
                raw_query="كنافة نابلسية",
                match_score=100.0,
                item_id="KUNAFA-NABULSI-TRAY",
                name_ar="كنافة نابلسية",
                name_en="Kunafa Nabulsi",
                quantity=2.0,
                unit="tray",
                unit_price_jod=15.0,
                line_total_jod=30.0,
            )
        ],
        pricing=PricingBreakdown(
            subtotal_jod=30.0,
            delivery_fee_jod=3.5,
            total_jod=33.5,
            deposit_required_jod=0.0,
            deposit_reason="No advance deposit required",
            remaining_on_delivery_jod=33.5,
        ),
        inventory_check={"sufficient": True, "shortages": []},
        calendar_check={"available": True},
        considered_summary="طلب كنافة",
        summary_ar="طلب كنافة",
        summary_en="Kunafa order",
        created_at="2026-12-15T10:00:00+00:00",
    )


# ------------------------------------------------------------------ Feature 1: .ics invites


def test_build_order_ics_rfc5545_and_no_pii() -> None:
    raw = build_order_ics(
        order_id="ORD-100",
        slot_start="2026-12-20T16:00:00+03:00",
        slot_end="2026-12-20T18:00:00+03:00",
        delivery_mode="delivery",
        delivery_zone="عبدون, عمان; Jordan",
        items_summary="2 كنافة نابلسية, 1 معمول\nملاحظة",
        total_jod=33.5,
        bakery_name="مخبز الجادور",
        timezone_name="Asia/Amman",
        dtstamp=datetime(2026, 12, 15, 10, 0, tzinfo=UTC),
    )
    text = raw.decode("utf-8")
    assert text.startswith("BEGIN:VCALENDAR\r\n")
    assert text.endswith("END:VCALENDAR\r\n")
    assert "\r\nBEGIN:VALARM\r\n" in text
    assert "TRIGGER:-PT60M\r\n" in text
    assert "UID:ORD-100@wasla.local\r\n" in text
    # 16:00+03:00 == 13:00Z
    assert "DTSTART:20261220T130000Z\r\n" in text
    assert "DTEND:20261220T150000Z\r\n" in text
    # Escaped delimiter chars
    assert r"عبدون\, عمان\; Jordan" in text
    assert r"\n" in text
    # Ensure no synthetic/raw phone numbers leak
    assert "079" not in text

    # Missing or unparseable slot_start must raise rather than fabricating a timestamp
    with pytest.raises(ValueError):
        build_order_ics(order_id="ORD-BAD", slot_start="")
    with pytest.raises(ValueError):
        build_order_ics(order_id="ORD-BAD", slot_start="not-a-date")


async def test_telegram_send_document_uses_ics_mime_type(tmp_path: Path) -> None:
    seen_ct: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_ct.append(request.content.decode("latin-1", errors="ignore"))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 77}})

    settings = _settings(tmp_path, telegram_bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ123456")
    backend = TelegramBackend(settings, transport=httpx.MockTransport(handler))
    ics_file = tmp_path / "order-ORD-1.ics"
    ics_file.write_bytes(b"BEGIN:VCALENDAR\r\nEND:VCALENDAR\r\n")
    res = await backend.send_document(
        SendTelegramDocumentRequest(
            chat_id="555111",
            document_path=str(ics_file),
            caption="calendar",
            filename="order-ORD-1.ics",
            thread_id="telegram:t1",
        )
    )
    assert res.status == "sent"
    assert seen_ct and "text/calendar; charset=utf-8" in seen_ct[0]


async def test_executor_ics_dispatch_is_idempotent_and_non_blocking(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db_file = Path(settings.sqlite_db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    ledger = AuditLedger(db_file)
    executor = OrderExecutor(settings=settings, ledger=ledger, broadcaster=TraceBroadcaster())
    card = _sample_card("ORD-ICS-IDEM")
    sent_docs: list[tuple[str, str]] = []

    class FakeGateway:
        async def send_telegram_document(self, req: SendTelegramDocumentRequest) -> dict[str, Any]:
            sent_docs.append((req.chat_id, req.filename))
            return {"message_id": f"doc-{len(sent_docs)}", "status": "sent"}

    gw = FakeGateway()
    dispatches1: list[dict[str, Any]] = []
    await executor._dispatch_order_ics_invites(
        card=card,
        order_id="ORD-ICS-IDEM",
        slot_start="2026-12-20T16:00:00+03:00",
        slot_end="2026-12-20T18:00:00+03:00",
        delivery_mode="delivery",
        final_pricing=card.pricing,  # type: ignore[arg-type]
        customer_chat_id="111222",
        gateway=gw,
        dispatches=dispatches1,
    )
    # Sent once to customer and once to owner
    assert sent_docs == [("111222", "order-ORD-ICS-IDEM.ics"), ("9990001", "order-ORD-ICS-IDEM.ics")]

    # Replay must NOT double-send
    dispatches2: list[dict[str, Any]] = []
    await executor._dispatch_order_ics_invites(
        card=card,
        order_id="ORD-ICS-IDEM",
        slot_start="2026-12-20T16:00:00+03:00",
        slot_end="2026-12-20T18:00:00+03:00",
        delivery_mode="delivery",
        final_pricing=card.pricing,  # type: ignore[arg-type]
        customer_chat_id="111222",
        gateway=gw,
        dispatches=dispatches2,
    )
    assert len(sent_docs) == 2

    # Failing .ics send must NOT raise / block approval
    card_fail = _sample_card("ORD-ICS-FAIL")

    class FailingGateway:
        async def send_telegram_document(self, _req: SendTelegramDocumentRequest) -> dict[str, Any]:
            raise RuntimeError("telegram timeout")

    await executor._dispatch_order_ics_invites(
        card=card_fail,
        order_id="ORD-ICS-FAIL",
        slot_start="2026-12-20T16:00:00+03:00",
        slot_end="2026-12-20T18:00:00+03:00",
        delivery_mode="delivery",
        final_pricing=card_fail.pricing,  # type: ignore[arg-type]
        customer_chat_id="111222",
        gateway=FailingGateway(),
        dispatches=[],
    )
    eff = ledger.get_effect(card_fail.approval_id, "send_ics:ORD-ICS-FAIL")
    assert eff is not None and eff["status"] == "failed"

    # Missing/unparseable slot_start must skip gracefully without claiming effects
    card_bad_slot = _sample_card("ORD-ICS-BADSLOT")
    await executor._dispatch_order_ics_invites(
        card=card_bad_slot,
        order_id="ORD-ICS-BADSLOT",
        slot_start="not-a-valid-date",
        slot_end=None,
        delivery_mode="delivery",
        final_pricing=card_bad_slot.pricing,  # type: ignore[arg-type]
        customer_chat_id="111222",
        gateway=gw,
        dispatches=[],
    )
    assert len(sent_docs) == 2
    assert ledger.get_effect(card_bad_slot.approval_id, "send_ics:ORD-ICS-BADSLOT") is None
    _ = OwnerDecision


# ------------------------------------------------------------------ Feature 2: STT domain prompting


def test_build_stt_domain_prompt_includes_menu_and_zones_and_caches(tmp_path: Path) -> None:
    clear_stt_prompt_cache()
    settings = _settings(tmp_path)
    p1 = build_stt_domain_prompt(tenant_id="t_demo1234", settings=settings, max_chars=800)
    p2 = build_stt_domain_prompt(tenant_id="t_demo1234", settings=settings, max_chars=800)
    assert p1 == p2
    assert len(p1) <= 800
    # Contains core ordering terms + menu items + zones
    assert "كيلو" in p1
    assert "كيكة" in p1 or "كنافة" in p1 or "معمول" in p1
    assert "طبربور" in p1 or "عبدون" in p1 or "الجبيهة" in p1


def test_whisper_requests_receive_domain_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_stt_prompt_cache()
    captured: list[dict[str, str]] = []
    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", errors="ignore")
        captured.append({"url": str(request.url), "body": body})
        return httpx.Response(200, json={"text": "بدي ٢ كنافة"})

    def patched_client(**kwargs: Any) -> httpx.Client:
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", patched_client)
    settings = _settings(tmp_path, openai_api_key="sk-test-oai", groq_api_key="gsk-test-groq")
    stt = DialectSTTService(settings)
    expected_prompt = build_stt_domain_prompt(settings=settings)

    res_oai = stt._transcribe_openai(b"OggS" + b"\x00" * 64, "v.ogg", 2.0)
    assert res_oai is not None and res_oai.provider == "openai_gpt_transcribe"
    assert expected_prompt[:40] in captured[0]["body"]

    res_groq = stt._transcribe_groq_whisper(b"OggS" + b"\x00" * 64, "v.ogg", 2.0)
    assert res_groq is not None and res_groq.provider == "groq_whisper"
    assert expected_prompt[:40] in captured[1]["body"]
    assert "api.groq.com" in captured[1]["url"]


# ------------------------------------------------------------------ Feature 3: Location -> zone


def test_resolve_zone_from_coords_amman_and_out_of_coverage_and_polygon() -> None:
    zones = json.loads(Path("data/delivery_zones.json").read_text(encoding="utf-8"))

    abdoun = resolve_zone_from_coords(31.9467, 35.8842, zones)
    assert abdoun is not None and abdoun.zone_code == "ABDOUN" and abdoun.delivery_fee_jod == 3.5

    khalda = resolve_zone_from_coords(31.9990, 35.8390, zones)
    assert khalda is not None and khalda.zone_code == "KHALDA" and khalda.delivery_fee_jod == 3.5

    sweifieh = resolve_zone_from_coords(31.9547, 35.8622, zones)
    assert sweifieh is not None and sweifieh.zone_code == "SWEIFIEH" and sweifieh.delivery_fee_jod == 3.0

    # Tabarbour kitchen pin resolves to TABARBOUR delivery (never PICKUP)
    tab = resolve_zone_from_coords(32.0017, 35.9412, zones)
    assert tab is not None and tab.zone_code == "TABARBOUR" and tab.delivery_fee_jod == 2.0

    # Out of coverage (Paris)
    assert resolve_zone_from_coords(48.8566, 2.3522, zones) is None
    # Unavailable governorate (Irbid)
    irbid = resolve_zone_from_coords(32.5556, 35.8500, zones)
    assert irbid is not None and irbid.zone_code == "IRBID" and irbid.available is False

    # Polygon matching takes priority
    poly_zones = [
        {
            "zone_id": "CUSTOM_POLY",
            "name_ar": "منطقة مخصصة",
            "fee_jod": 2.25,
            "available": True,
            "polygon": [[31.90, 35.80], [31.92, 35.80], [31.92, 35.82], [31.90, 35.82]],
        }
    ]
    pm = resolve_zone_from_coords(31.91, 35.81, poly_zones)
    assert pm is not None and pm.zone_code == "CUSTOM_POLY" and pm.delivery_fee_jod == 2.25


async def test_telegram_location_handler_privacy_and_coverage_and_rate_limit(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        adapter = TelegramAdapter(engine, settings)
        raw_lat = 31.9467123
        raw_lng = 35.8842456
        res = await adapter.process_update(
            {
                "update_id": 9001,
                "message": {
                    "message_id": 11,
                    "chat": {"id": 5550001, "type": "private"},
                    "from": {"id": 5550001},
                    "location": {"latitude": raw_lat, "longitude": raw_lng},
                },
            }
        )
        assert res.get("zone_code") == "ABDOUN"
        assert res.get("delivery_fee_jod") == 3.5

        # Audit ledger must contain zone_code ONLY — never raw GPS coords!
        with sqlite3.connect(settings.sqlite_db_file) as conn:
            dump = "\n".join(str(r) for r in conn.execute("SELECT payload_json FROM decision_audit_log").fetchall())
        assert "ABDOUN" in dump
        assert "31.9467" not in dump
        assert "35.8842" not in dump

        # Out of coverage offers pickup
        res_out = await adapter.process_update(
            {
                "update_id": 9002,
                "message": {
                    "message_id": 12,
                    "chat": {"id": 5550002, "type": "private"},
                    "from": {"id": 5550002},
                    "location": {"latitude": 48.8566, "longitude": 2.3522},
                },
            }
        )
        assert res_out["status"] == "out_of_coverage"
        outbox = adapter.backend.list_outbox()
        assert any("استلام من المحل" in json.dumps(m, ensure_ascii=False) for m in outbox)

        # Rate limit applies to location updates too
        priv = PseudonymService(engine.nodes.ledger, settings)
        for _ in range(25):
            priv.check_rate_limit("telegram", "5550003")
        res_rl = await adapter.process_update(
            {
                "update_id": 9003,
                "message": {
                    "message_id": 13,
                    "chat": {"id": 5550003, "type": "private"},
                    "from": {"id": 5550003},
                    "location": {"latitude": raw_lat, "longitude": raw_lng},
                },
            }
        )
        assert res_rl["status"] == "rate_limited"

        # resolved_zone_code deterministically drives order_draft & pricing even without zone text
        res_det = await engine.process_message(
            thread_id="tg-pin-det-1",
            customer_phone="0790000044",
            customer_name="عميل تجريبي",
            text="بدي ٢ كنافة نابلسية بكرا ٥ العصر",
            channel="telegram",
            resolved_zone_code="ABDOUN",
        )
        draft = res_det.get("order_draft") or {}
        assert draft.get("delivery_zone_id") == "ABDOUN"
        assert draft.get("delivery_fee_jod") == 3.5
        if res_det.get("delivery_zone"):
            assert res_det["delivery_zone"].get("zone_id") == "ABDOUN"
        if res_det.get("pricing"):
            assert res_det["pricing"].get("delivery_fee_jod") == 3.5
    finally:
        await engine.shutdown()


# ------------------------------------------------------------------ Feature 4: Google Calendar sync


def test_calendar_backend_noop_idempotent_and_non_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_json = '{"type":"service_account","private_key":"-----BEGIN TEST KEY-----"}'
    settings = _settings(tmp_path, google_calendar_credentials_json=secret_json)
    register_redacted_secrets(settings)
    assert secret_json not in redact_secrets(f"leak: {secret_json}")

    req = BookOvenSlotRequest(
        order_id="ORD-CAL-1",
        customer_name="عميل",
        slot_start="2026-12-20T16:00:00+03:00",
        slot_end="2026-12-20T18:00:00+03:00",
        required_oven_units=2,
        summary="خبز طلب ORD-CAL-1",
        description="وصف",
    )

    # 1. Unconfigured -> local mirror gracefully
    local_backend = CalendarBackend(_settings(tmp_path / "local"))
    res_local = local_backend.book_oven_slot(req)
    assert res_local.backend == "sqlite_local_mirror"

    # 2. Mocked Google Calendar insert receives deterministic iCalUID
    captured_body: dict[str, Any] = {}
    mock_svc = MagicMock()

    def fake_insert(calendarId: str, body: dict[str, Any]) -> Any:  # noqa: N803
        captured_body["calendarId"] = calendarId
        captured_body["body"] = body
        m = MagicMock()
        m.execute.return_value = {"id": "gcal-evt-1", "htmlLink": "https://calendar.google.com/e1"}
        return m

    mock_svc.events.return_value.insert.side_effect = fake_insert
    backend = CalendarBackend(settings)
    monkeypatch.setattr(backend, "_get_gcal_service", lambda: mock_svc)
    res_gcal = backend.book_oven_slot(req)
    assert res_gcal.backend == "google_calendar+sqlite"
    assert res_gcal.event_id == "gcal-evt-1"
    assert captured_body["body"]["iCalUID"] == "ORD-CAL-1@wasla.local"
    assert captured_body["body"]["extendedProperties"]["private"]["order_id"] == "ORD-CAL-1"

    # 3. 409 duplicate treated as idempotent success
    def dup_insert(**_kwargs: Any) -> Any:
        m = MagicMock()
        m.execute.side_effect = RuntimeError("HttpError 409: identifier already exists")
        return m

    mock_svc.events.return_value.insert.side_effect = dup_insert
    res_dup = backend.book_oven_slot(req)
    assert res_dup.backend == "google_calendar+sqlite"

    # 4. Transient API failure still commits local mirror cleanly (non-blocking)
    def err_insert(**_kwargs: Any) -> Any:
        m = MagicMock()
        m.execute.side_effect = RuntimeError("503 backendError")
        return m

    mock_svc.events.return_value.insert.side_effect = err_insert
    res_err = backend.book_oven_slot(req.model_copy(update={"order_id": "ORD-CAL-ERR"}))
    assert res_err.backend == "sqlite_local_mirror"
    assert any(b["order_id"] == "ORD-CAL-ERR" for b in backend.list_bookings())
