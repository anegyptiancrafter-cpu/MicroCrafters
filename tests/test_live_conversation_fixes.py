"""Regression tests for live Telegram + Web Dashboard conversation fixes (Bugs 1-5)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from contracts.mcp_contracts import BookOvenSlotRequest
from contracts.schemas import (
    DeliveryZone,
    MenuCatalogItem,
    OwnerDecision,
)
from src.api.main import create_app
from src.channels.base import InboundMessage, handle_inbound
from src.channels.cards import render_telegram_approval_card_html
from src.config import PROJECT_ROOT, Settings
from src.engine.menu_matcher import MenuMatcher
from src.engine.scheduler import is_nearest_slot_request
from src.engine.slot_gate import is_pure_customer_confirmation
from src.graph.workflow import MicroCraftWorkflowEngine
from src.senses.stt import build_stt_domain_prompt, is_likely_stt_hallucination
from src.system2.response_verifier import select_verified_reply, verify_reply

AMMAN_TZ = ZoneInfo("Asia/Amman")
FIXED_NOW = datetime(2026, 12, 14, 20, 0, tzinfo=AMMAN_TZ)


def _settings(tmp_path: Path, **extra: object) -> Settings:
    return Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "live.db"),
        checkpoint_db_path=str(tmp_path / "live_cp.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        local_fallback=True,
        strict_live_ai=False,
        system1_backend="rule",
        coarena_api_key="",
        cloudflare_api_token="",
        cloudflare_account_id="",
        gemini_api_key="",
        sandbase_api_key="",
        console_auth_token="console-secret",
        dashboard_jwt_secret="test-jwt-secret",
        cron_secret="cron-secret",
        max_oven_units_per_slot=6,
        **extra,  # type: ignore[arg-type]
    )


def _patch_clock(monkeypatch: pytest.MonkeyPatch, now: datetime) -> None:
    from src.engine.scheduler import OvenScheduler

    monkeypatch.setattr(OvenScheduler, "current_time", lambda self, reference_now=None: reference_now or now)


def _auth(client: TestClient, email: str = "owner-live@example.com") -> dict[str, str]:
    r = client.post(
        "/api/auth/signup",
        json={
            "bakery_name": "مخبز الاختبار",
            "owner_name": "سارة",
            "email": email,
            "password": "correct-horse-1",
        },
    )
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


async def _seed_full_slot(engine: MicroCraftWorkflowEngine, slot_start: datetime) -> None:
    slot_end = slot_start + timedelta(hours=2)
    await engine.nodes.gateway.book_oven_slot(
        BookOvenSlotRequest(
            order_id="ORD-EXISTING-FULL",
            customer_name="طلب سابق",
            slot_start=slot_start.isoformat(),
            slot_end=slot_end.isoformat(),
            required_oven_units=6,
            summary="ORD-EXISTING-FULL - Full",
        )
    )


@pytest.mark.asyncio
async def test_bug1_busy_slot_owner_override_hitl_and_telegram_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug 1: Busy-slot order carries slot_conflict=True and owner can approve with force_override."""
    _patch_clock(monkeypatch, FIXED_NOW)
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        full_slot = datetime(2026, 12, 16, 16, 0, tzinfo=AMMAN_TZ)
        await _seed_full_slot(engine, full_slot)

        tid = "bug1-override-hitl"
        r1 = await engine.process_message(
            thread_id=tid,
            customer_phone="0790000701",
            customer_name="محمد",
            text="بدي صينية كنافة يوم 16/12 الساعة 4 العصر توصيل عبدون شارع 5 عمارة 2",
        )
        assert r1["interrupted"] is False
        assert r1["oven_slot"]["available"] is False
        assert "طلب استثنائي لمراجعة المالك" in r1["customer_reply"]

        # Confirm with a natural Arabic confirmation phrase ("ارفعو")
        r2 = await engine.process_message(
            thread_id=tid,
            customer_phone="0790000701",
            customer_name="محمد",
            text="ارفعو",
        )
        assert r2["interrupted"] is True
        card = r2["approval_card"]
        assert card is not None
        assert card["slot_conflict"] is True
        assert card["slot_conflict_reason"]

        # Telegram card displays explicit busy-slot warning
        from contracts.schemas import OwnerApprovalCard

        html_card = render_telegram_approval_card_html(OwnerApprovalCard.model_validate(card))
        assert "الفرن مشغول في هذا الموعد" in html_card

        # Owner approves WITHOUT force_override -> soft capacity warning keeps card pending (NO auto-reject)
        res_soft = await engine.resume_hitl(
            thread_id=tid,
            decision=OwnerDecision(action="approve", decided_by="owner", force_override=False),
        )
        assert res_soft["dry_run_report"]["passed"] is False
        assert res_soft["dry_run_report"].get("soft_conflict") is True
        assert "رفض" not in res_soft["customer_reply"]
        # Simulate fresh pending interrupt check isn't wiped to rejection
        assert engine.nodes.ledger.get_pending_approval_for_thread(tid) is not None

        # Owner explicitly approves WITH force_override=True -> succeeds with override marker on calendar
        from src.channels.base import resume_hitl_decision

        claimed, res_ok = await resume_hitl_decision(
            engine,
            card["approval_id"],
            OwnerDecision(action="approve", decided_by="owner", force_override=True),
            is_approval_id=True,
        )
        assert claimed is True
        assert res_ok.get("status") in {"completed", "approved"}
        bookings = await engine.nodes.gateway.list_oven_bookings()
        override_booking = next(
            (b for b in bookings if b.get("order_id") != "ORD-EXISTING-FULL"),
            None,
        )
        assert override_booking is not None
        assert "تجاوز سعة الفرن" in str(override_booking.get("summary") or "")
    finally:
        await engine.shutdown()


def test_bug1_dashboard_api_exposes_conflict_and_supports_force_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug 1: Dashboard API exposes slot_conflict and lets owner override via /decide."""
    _patch_clock(monkeypatch, FIXED_NOW)
    with TestClient(create_app(_settings(tmp_path))) as client:
        headers = _auth(client)
        app_engine = client.app.state.engine
        full_slot = datetime(2026, 12, 16, 16, 0, tzinfo=AMMAN_TZ)

        # Seed the full oven booking on the live dashboard app's event loop, then order via /api/dashboard/chat
        client.portal.call(_seed_full_slot, app_engine, full_slot)
        t1 = client.post(
            "/api/dashboard/chat",
            headers=headers,
            json={
                "text": "بدي صينية كنافة يوم 16/12 الساعة 4 العصر توصيل عبدون شارع 9 عمارة 1",
                "thread_id": "bug1-dash",
            },
        )
        assert t1.status_code == 200, t1.text
        t2 = client.post(
            "/api/dashboard/chat",
            headers=headers,
            json={"text": "تمام أكد", "thread_id": "bug1-dash"},
        )
        assert t2.status_code == 200, t2.text
        card = t2.json()["approval_card"]
        assert card is not None
        approval_id = str(card["approval_id"])

        approvals = client.get("/api/dashboard/approvals", headers=headers).json()
        card_ui = next(c for c in approvals if c["approval_id"] == approval_id)
        assert card_ui["slot_conflict"] is True
        assert card_ui["oven_slot"]["available"] is False

        # Approving without override returns 409 oven_full:* and keeps card pending
        r_fail = client.post(
            f"/api/dashboard/approvals/{approval_id}/decide",
            headers=headers,
            json={"action": "approve", "force_override": False},
        )
        assert r_fail.status_code == 409
        assert r_fail.json()["detail"].startswith("oven_full")

        # Approving with force_override=True succeeds
        r_ok = client.post(
            f"/api/dashboard/approvals/{approval_id}/decide",
            headers=headers,
            json={"action": "approve", "force_override": True},
        )
        assert r_ok.status_code == 200, r_ok.text
        assert r_ok.json()["status"] in {"completed", "approved"}
        assert client.get("/api/dashboard/approvals", headers=headers).json() == []


@pytest.mark.asyncio
async def test_bug1_confirmation_synonyms_and_pending_customer_wording(tmp_path: Path) -> None:
    """Bug 1: Confirmation synonyms accepted; pending reply never references owner card buttons."""
    for phrase in ("ارفعو", "ارفعه", "ابعته", "ابعتو", "موافق", "تمام أكد", "أكده", "تأكيد", "تاكيد"):
        assert is_pure_customer_confirmation(phrase, has_extracted_edits=False) is True
    for bad in ("يمكن", "مش متأكد", "بس غير الموعد", "شو عندكم", "لا"):
        assert is_pure_customer_confirmation(bad, has_extracted_edits=False) is False

    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        tid = "bug1-pending-msg"
        await engine.process_message(
            thread_id=tid,
            customer_phone="0790000703",
            customer_name="منى",
            text="بدي صينية كنافة بكرا العصر استلام",
        )
        esc = await engine.process_message(
            thread_id=tid,
            customer_phone="0790000703",
            customer_name="منى",
            text="تأكيد",
        )
        assert esc["interrupted"] is True
        pending_reply = await engine.process_message(
            thread_id=tid,
            customer_phone="0790000703",
            customer_name="منى",
            text="وين صار طلبي؟",
        )
        assert pending_reply.get("blocked_pending_hitl") is True
        assert "أزرار بطاقة الطلب" not in pending_reply["customer_reply"]
        assert "طلبك ما زال بانتظار موافقة المالك" in pending_reply["customer_reply"]
        assert "/reset" in pending_reply["customer_reply"]
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_bug2_nearest_free_slot_and_verifier_blocks_fake_deferral(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug 2: Reschedule query returns 3 real free slots immediately; verifier rejects fake deferrals."""
    _patch_clock(monkeypatch, FIXED_NOW)
    assert is_nearest_slot_request("خلاص غير الوقت لأي وقت فاضي") is True
    assert is_nearest_slot_request("أقرب موعد متاح") is True
    assert is_nearest_slot_request("امتى فاضي") is True

    # Verifier rejects fake async deferral promises when no HITL card was dispatched
    bad_reply = "دقائق وبتأكد من المالك من أقرب وقت متاح بالفرن وبخبرك فوراً."
    ver = verify_reply(bad_reply, {})
    assert ver.ok is False
    assert any(v.kind == "deferral" for v in ver.violations)

    bad_reply_2 = "ولا يهمك، رح أشوف لك أقرب موعد فاضي وأرجع أبلغك بالتفاصيل فوراً."
    dec = select_verified_reply(bad_reply_2, "اختر أحد المواعيد المتاحة التالية.", {}, lang="ar")
    assert dec.source == "fallback"
    assert dec.reply == "اختر أحد المواعيد المتاحة التالية."

    # Same-turn real scheduler lookup in engine
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        res = await engine.process_message(
            thread_id="bug2-nearest",
            customer_phone="0790000704",
            customer_name="محمد",
            text="خلاص غير الوقت لأي وقت فاضي",
        )
        assert res["interrupted"] is False
        assert "1." in res["customer_reply"]
        assert "2." in res["customer_reply"]
        assert "3." in res["customer_reply"]
        assert len(res["order_draft"]["suggested_slots"]) == 3
        assert "دقائق وبتأكد" not in res["customer_reply"]
        assert "برجع أبلغك" not in res["customer_reply"]
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_bug3_full_menu_intent_routing_never_returns_single_random_item(
    tmp_path: Path,
) -> None:
    """Bug 3: Full-menu phrases across dialects/code-switching return full categorized menu."""
    import json

    catalog = [
        MenuCatalogItem.model_validate(x)
        for x in json.loads((PROJECT_ROOT / "data/menu_catalog.json").read_text("utf-8"))
    ]
    zones = [
        DeliveryZone.model_validate(x)
        for x in json.loads((PROJECT_ROOT / "data/delivery_zones.json").read_text("utf-8"))
    ]
    matcher = MenuMatcher(catalog, zones)

    menu_queries = (
        "الـ menu كده لو سمحت الـ menu",
        "هات المنيو",
        "عايز المنيو",
        "شو عندكم",
        "ايه عندكم",
        "ايه الاصناف",
        "الاسعار",
        "menu",
    )
    for q in menu_queries:
        assert matcher.is_menu_browse_request(q) is True, f"Failed browse check for {q!r}"

    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        for idx, q in enumerate(menu_queries[:4]):
            # Seed an earlier turn mentioning warbat to ensure history bleed never happens
            tid = f"bug3-menu-{idx}"
            await engine.process_message(
                thread_id=tid,
                customer_phone="0790000705",
                customer_name="عميل",
                text="قديش سعر الوربات بالقشطة؟",
            )
            res = await engine.process_message(
                thread_id=tid,
                customer_phone="0790000705",
                customer_name="عميل",
                text=q,
            )
            assert res["execution_path"] == "FAST_INQUIRY", f"{q!r} routed to {res['execution_path']}"
            reply = res["customer_reply"]
            # Must contain multiple real categories/items, never ONLY warbat
            assert "كنافة" in reply
            assert "معمول" in reply
            assert "كيك" in reply
            assert "براونيز" in reply
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_bug4_start_clears_stale_context_after_rejection(tmp_path: Path) -> None:
    """Bug 4: /start after a rejected order clears stale draft and last_rejected_draft."""
    settings = _settings(tmp_path)
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        tid = "bug4-start-clean"
        await engine.process_message(
            thread_id=tid,
            customer_phone="0790000706",
            customer_name="علي",
            text="بدي صينية كنافة بكرا العصر استلام",
        )
        esc = await engine.process_message(
            thread_id=tid,
            customer_phone="0790000706",
            customer_name="علي",
            text="تأكيد",
        )
        assert esc["interrupted"] is True
        await engine.resume_hitl(
            thread_id=tid,
            decision=OwnerDecision(action="reject", owner_reason="الفرن ممتلئ", decided_by="owner"),
        )
        assert engine.nodes.ledger.get_runtime_kv(f"last_rejected_draft:{tid}") is not None

        # User sends /start -> clears stale draft and rejected pointer
        start_res = await handle_inbound(
            InboundMessage(
                channel="telegram",
                user_ref="u-bug4",
                chat_id="90001",
                message_id="m-start",
                kind="command",
                text="/start",
                timestamp=FIXED_NOW.isoformat(),
                thread_id=tid,
            ),
            engine,
        )
        assert start_res["execution_path"] == "COMMAND_START"
        assert engine.nodes.ledger.get_runtime_kv(f"last_rejected_draft:{tid}") is None
        st = await engine.get_thread_state(tid)
        assert (st.get("order_draft") or {}).get("items", []) == []
        assert (st.get("chat_history") or []) == []
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_bug5_stt_hallucination_guard_and_prompt_tuning(tmp_path: Path) -> None:
    """Bug 5: Whisper repetition hallucinations are blocked before LLM; prompt is concise."""
    hallucinated = "ممكن تفضل، قول لك إيه، بات لك إذن، بات لك إذن"
    assert is_likely_stt_hallucination(hallucinated) is True
    assert is_likely_stt_hallucination("اشتركوا في القناة") is True
    assert is_likely_stt_hallucination("شكراً للمشاهدة") is True
    assert is_likely_stt_hallucination("   ...   ") is True
    assert is_likely_stt_hallucination("") is True
    assert is_likely_stt_hallucination("بدي صينية كنافة بكرا العصر") is False
    assert is_likely_stt_hallucination("الـ menu كده لو سمحت") is False

    prompt = build_stt_domain_prompt(settings=_settings(tmp_path))
    assert len(prompt) <= 450
    for term in ("منيو", "menu", "القائمة", "عايز", "بدي", "هات", "تأكيد"):
        assert term in prompt

    # End-to-end: hallucinated transcript triggers polite repeat prompt & LOW_CONFIDENCE_STT
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        import base64

        res = await engine.process_message(
            thread_id="bug5-stt",
            customer_phone="0790000707",
            customer_name="عميل",
            text="",
            message_kind="audio",
            audio_filename="clip.wav",
            audio_bytes_b64=base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64).decode("ascii"),
            transcript_hint=hallucinated,
            stt_provider_override="sample_fixture",
        )
        assert res["execution_path"] == "LOW_CONFIDENCE_STT"
        assert "عفواً ما قدرت أسمع الصوت بوضوح" in res["customer_reply"]
        assert "بات لك إذن" not in res["customer_reply"]
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_voice_full_menu_after_reset_zero_llm_and_broad_deferral_guard(
    tmp_path: Path,
) -> None:
    """Voice full-menu phrases after /reset return full menu with zero LLM calls; broad deferral blocked."""
    import base64
    import io
    import math
    import struct
    import wave

    def _valid_tone_wav() -> str:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            frames = b"".join(
                struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / 16000)))
                for i in range(16000)
            )
            wf.writeframes(frames)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    # Broad fake-deferral verifier regression checks
    blocked_promises = (
        "أكيد، رح أتواصل مع المالك وأرسل لك القائمة بأقرب وقت.",
        "راح أكلم الإدارة وأبلغك بالموعد لاحقاً.",
        "سأتحقق من الشيف وبرجعلك بالتفاصيل بعد شوية.",
        "ثواني وبرد عليك بخصوص القائمة.",
        "شوي وبرد لك الرد.",
        "I will contact the owner and send you the menu shortly.",
    )
    for bad in blocked_promises:
        ver = verify_reply(bad, {})
        assert ver.ok is False, f"Verifier failed to block: {bad!r}"
        assert any(v.kind == "deferral" for v in ver.violations), f"Missing deferral kind for {bad!r}"
        dec = select_verified_reply(bad, "تفضل القائمة الكاملة.", {}, lang="ar")
        assert dec.source == "fallback"
        assert dec.reply == "تفضل القائمة الكاملة."

    # Same phrase allowed only if an actual HITL approval card was dispatched in this turn
    ver_allowed = verify_reply(
        "تم رفع طلبك — رح أتواصل مع المالك بأقرب وقت.",
        {"hitl_card_dispatched_this_turn": True},
    )
    assert not any(v.kind == "deferral" for v in ver_allowed.violations)

    # Exact voice-turn flow right after /reset with zero LLM calls allowed
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        llm_called = {"count": 0}

        def _forbid_llm(*_args: object, **_kwargs: object) -> str:
            llm_called["count"] += 1
            raise AssertionError("LLM must NOT be called for deterministic full-menu voice request")

        engine.nodes.s2_responder.format_fast_inquiry_reply = _forbid_llm  # type: ignore[method-assign]
        wav_b64 = _valid_tone_wav()
        voice_queries = (
            "هاتلي الـ menu يا أسا.",
            "ابعتلي الـmenu يا باشا",
            "هاتلي المنيو",
            "عايز الmenu",
        )
        for idx, transcript in enumerate(voice_queries):
            tid = f"voice-menu-reset-{idx}"
            rst = await handle_inbound(
                InboundMessage(
                    channel="telegram",
                    user_ref="u-voice-menu",
                    chat_id="90010",
                    message_id=f"rst-{idx}",
                    kind="command",
                    text="/reset",
                    timestamp=FIXED_NOW.isoformat(),
                    thread_id=tid,
                ),
                engine,
            )
            assert rst["execution_path"] == "COMMAND_RESET"
            res = await engine.process_message(
                thread_id=tid,
                customer_phone="0790000799",
                customer_name="عميل",
                text="",
                message_kind="audio",
                audio_filename="voice.wav",
                audio_bytes_b64=wav_b64,
                transcript_hint=transcript,
                stt_provider_override="sample_fixture",
            )
            assert res["execution_path"] == "FAST_INQUIRY"
            assert llm_called["count"] == 0
            reply = res["customer_reply"]
            assert "كنافة" in reply
            assert "معمول" in reply
            assert "كيك" in reply
            assert "براونيز" in reply
            assert "المالك" not in reply
            assert "بأقرب وقت" not in reply
    finally:
        await engine.shutdown()
