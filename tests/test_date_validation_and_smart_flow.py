"""Regression & E2E tests for smart date/time parsing, logical validation, and conversation flow."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from contracts.mcp_contracts import BookOvenSlotRequest
from contracts.schemas import CAKE_INSCRIPTION_NONE, MenuCatalogItem, OrderDraft, OrderDraftItem
from src.config import PROJECT_ROOT, Settings
from src.engine.menu_matcher import MenuMatcher
from src.engine.scheduler import OvenScheduler
from src.engine.slot_gate import SlotGateDecision, render_customer_echo_summary
from src.graph.workflow import MicroCraftWorkflowEngine
from src.llm.providers import set_coarena_transport
from src.system2.extractor import System2Extractor
from src.system2.responder import System2Responder

AMMAN_TZ = ZoneInfo("Asia/Amman")
FIXED_NOW = datetime(2026, 12, 14, 20, 14, tzinfo=AMMAN_TZ)


def _settings(
    tmp_path: Path,
    *,
    coarena_key: str = "",
    strict_live_ai: bool = False,
    local_fallback: bool = True,
) -> Settings:
    return Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "microcraft.db"),
        checkpoint_db_path=str(tmp_path / "checkpoints.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        local_fallback=local_fallback,
        strict_live_ai=strict_live_ai,
        sandbase_api_key="",
        coarena_api_key=coarena_key,
        groq_api_key="",
        gemini_api_key="",
        cloudflare_account_id="",
        cloudflare_api_token="",
        telegram_bot_token="",
        whatsapp_access_token="",
        proactive_scheduler_enabled=False,
    )


def _patch_fixed_clock(monkeypatch: pytest.MonkeyPatch, now_dt: datetime = FIXED_NOW) -> None:
    def _fixed_current_time(
        self: OvenScheduler, reference_now: datetime | None = None
    ) -> datetime:
        if reference_now is None:
            return now_dt
        if reference_now.tzinfo is None:
            return reference_now.replace(tzinfo=self.tz)
        return reference_now.astimezone(self.tz)

    monkeypatch.setattr(OvenScheduler, "current_time", _fixed_current_time)


def test_scheduler_parses_all_arabic_english_numeric_dates_and_exact_times() -> None:
    sched = OvenScheduler()

    # Levantine & MSA Arabic months
    res = sched.validate_datetime("25 كانون الأول", "الساعة 17:30", reference_now=FIXED_NOW)
    assert res.valid is True
    assert res.date_resolved == "2026-12-25"
    assert res.customer_requested_at == "2026-12-25T17:30:00+03:00"
    assert res.slot_start == "2026-12-25T16:00:00+03:00"
    assert res.has_explicit_time is True

    msa = sched.validate_datetime("25 ديسمبر", "5:30 مساء", reference_now=FIXED_NOW)
    assert msa.valid is True
    assert msa.customer_requested_at == "2026-12-25T17:30:00+03:00"

    # Year wrap ONLY across Dec -> Jan/Feb/Mar
    jan_wrap = sched.validate_datetime("5 كانون الثاني", "10 الصبح", reference_now=FIXED_NOW)
    assert jan_wrap.valid is True
    assert jan_wrap.date_resolved == "2027-01-05"
    assert jan_wrap.customer_requested_at == "2027-01-05T10:00:00+03:00"

    feb_levantine = sched.validate_datetime("15 شباط", "5pm", reference_now=FIXED_NOW)
    assert feb_levantine.valid is True
    assert feb_levantine.date_resolved == "2027-02-15"
    assert feb_levantine.customer_requested_at == "2027-02-15T17:00:00+03:00"

    # English & numeric formats
    en = sched.validate_datetime("Dec 25, 2026", "10:15am", reference_now=FIXED_NOW)
    assert en.valid is True
    assert en.customer_requested_at == "2026-12-25T10:15:00+03:00"

    dmy = sched.validate_datetime("25/12/2026", "الساعة 5 ونص العصر", reference_now=FIXED_NOW)
    assert dmy.valid is True
    assert dmy.customer_requested_at == "2026-12-25T17:30:00+03:00"

    proclitic = sched.validate_datetime("لبكرا", "العصر", reference_now=FIXED_NOW)
    assert proclitic.valid is True
    assert proclitic.date_resolved == "2026-12-15"


def test_scheduler_logical_date_and_time_validation() -> None:
    sched = OvenScheduler()

    # Same-year past date stays in 2026 and is rejected as past_date (not silently bumped to 2027!)
    past_dec = sched.validate_datetime("10 كانون الأول", "17:00", reference_now=FIXED_NOW)
    assert past_dec.valid is False
    assert past_dec.error_code == "past_date"

    yesterday = sched.validate_datetime("امبارح", "17:00", reference_now=FIXED_NOW)
    assert yesterday.valid is False
    assert yesterday.error_code == "past_date"

    # Past explicit clock time today
    past_today = sched.validate_datetime("اليوم", "الساعة 14:00", reference_now=FIXED_NOW)
    assert past_today.valid is False
    assert past_today.error_code == "past_time"

    # Impossible calendar dates
    feb30 = sched.validate_datetime("30 شباط", "17:00", reference_now=FIXED_NOW)
    assert feb30.valid is False
    assert feb30.error_code == "invalid_date"

    apr31 = sched.validate_datetime("31 نيسان", "17:00", reference_now=FIXED_NOW)
    assert apr31.valid is False
    assert apr31.error_code == "invalid_date"

    # Invalid clock & outside operating hours (both with date and without date)
    bad_clk = sched.validate_datetime("25 كانون الأول", "25:00", reference_now=FIXED_NOW)
    assert bad_clk.valid is False
    assert bad_clk.error_code == "invalid_time"

    dawn = sched.validate_datetime("25 كانون الأول", "3 الفجر", reference_now=FIXED_NOW)
    assert dawn.valid is False
    assert dawn.error_code == "outside_operating_hours"

    late_no_date = sched.validate_datetime(None, "23:00", reference_now=FIXED_NOW)
    assert late_no_date.valid is False
    assert late_no_date.error_code == "outside_operating_hours"

    # Too far future (> 6 months)
    far = sched.validate_datetime("2028-05-01", "12:00", reference_now=FIXED_NOW)
    assert far.valid is False
    assert far.error_code == "too_far_future"

    # Time only with valid hour -> missing_date (keep time!)
    time_only = sched.validate_datetime(None, "الساعة 17:30", reference_now=FIXED_NOW)
    assert time_only.valid is False
    assert time_only.error_code == "missing_date"
    assert "17:30" in (time_only.reason_ar or "")


@pytest.mark.asyncio
async def test_exact_user_transcript_multiline_red_velvet_and_cookies_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fixed_clock(monkeypatch, FIXED_NOW)
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        tid = "user-bug-replay"
        turn1_msg = (
            "1 × كيكة ريد فيلفت بالجبنة الكريمية (15 شخص) — 28.00 د.أ\n"
            "1 × بوكس كوكيز شوكولاتة محشي نوتيلا (12 قطعة) — 10.50 د.أ\n\n"
            "الموعد: 25 كانون الأول الساعة 17:30\n"
            "توصيل إلى عبدون شارع الف عمارة 8\n"
            "الاسم: رنا الحوراني\n"
            "المجموع: 38.50 د.أ"
        )
        r1 = await engine.process_message(
            thread_id=tid,
            customer_phone="0790000301",
            customer_name="Philo Reda",
            text=turn1_msg,
        )
        assert r1["clarification_needed"] is True
        draft1 = r1["order_draft"]
        assert len(draft1["items"]) == 2
        assert {it["sku"] for it in draft1["items"]} == {"CAKE-REDV-15", "COOKIES-CHOC-12"}
        assert all(it["quantity"] == 1.0 for it in draft1["items"])
        assert draft1["requested_datetime"] == "2026-12-25T17:30:00+03:00"
        assert draft1["customer_name"] == "رنا الحوراني"
        assert draft1["delivery_zone"] == "عبدون"
        assert "عمارة 8" in (draft1["delivery_address"] or "")
        assert draft1["customer_stated_total_jod"] == 38.5
        assert draft1["awaiting_slot"] == "cake_inscription"
        # Turn 1 acknowledgment must NOT be stripped by numeric grounding
        assert "17:30" in r1["customer_reply"]
        assert "كيكة ريد فيلفت" in r1["customer_reply"]

        r2 = await engine.process_message(
            thread_id=tid,
            customer_phone="0790000301",
            customer_name="Philo Reda",
            text="بدون كتابة",
        )
        assert r2["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert r2["oven_slot"]["available"] is True
        assert r2["oven_slot"]["customer_requested_at"] == "2026-12-25T17:30:00+03:00"
        assert r2["pricing"]["subtotal_jod"] == 38.5
        assert r2["pricing"]["delivery_fee_jod"] == 3.5
        assert r2["pricing"]["total_jod"] == 42.0

        reply2 = r2["customer_reply"]
        assert "25 كانون الأول" in reply2
        assert "17:30" in reply2
        assert "15 كانون الأول" not in reply2
        assert "18:00" not in reply2
        assert "بحاجة لوقت تحضير أطول" not in reply2
        # Explains 38.50 (items) + 3.50 (Abdoun delivery) = 42.00 clearly
        assert "38.50" in reply2 and "42.00" in reply2
        assert "اكتب «تأكيد»" in reply2

        r3 = await engine.process_message(
            thread_id=tid,
            customer_phone="0790000301",
            customer_name="Philo Reda",
            text="تأكيد",
        )
        assert r3["interrupted"] is True
        card = r3["approval_card"]
        assert card is not None
        assert card["oven_slot"]["customer_requested_at"] == "2026-12-25T17:30:00+03:00"
        assert "2026-12-25T17:30" in card["summary_ar"]
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_illogical_dates_and_quantities_preserve_valid_slots_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fixed_clock(monkeypatch, FIXED_NOW)
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        # 1. Impossible calendar date (30 Feb) rejected immediately, keeping valid time/item/zone/name
        tid_cal = "val-cal-1"
        r1 = await engine.process_message(
            thread_id=tid_cal,
            customer_phone="0790000302",
            customer_name="عميل",
            text="بدي 1 كيكة شوكولاتة يوم 30 شباط الساعة 17:30 توصيل لعبدون شارع 5 اسمي ريم بدون كتابة",
        )
        assert r1["clarification_needed"] is True
        assert r1["order_draft"]["awaiting_slot"] == "requested_datetime"
        assert r1["order_draft"]["datetime_issue"] == "invalid_date"
        assert r1["order_draft"]["requested_date_raw"] is None
        assert r1["order_draft"]["requested_time_raw"] == "الساعة 17:30"
        assert r1["order_draft"]["customer_name"] == "ريم"
        assert r1["order_draft"]["delivery_zone"] == "عبدون"
        assert "30 شباط" in r1["customer_reply"] or "التقويم" in r1["customer_reply"]

        r2 = await engine.process_message(
            thread_id=tid_cal,
            customer_phone="0790000302",
            customer_name="عميل",
            text="26 كانون الأول",
        )
        assert r2["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert r2["order_draft"]["requested_datetime"] == "2026-12-26T17:30:00+03:00"
        assert "26 كانون الأول" in r2["customer_reply"]
        assert "17:30" in r2["customer_reply"]

        # 2. Past date rejected with explanation & alternatives
        p1 = await engine.process_message(
            thread_id="val-past-1",
            customer_phone="0790000303",
            customer_name="عميل",
            text="بدي 1 كيكة ريد فيلفت يوم 10 كانون الأول",
        )
        assert p1["order_draft"]["awaiting_slot"] == "requested_datetime"
        assert p1["order_draft"]["datetime_issue"] == "past_date"
        assert "14 كانون الأول" in p1["customer_reply"]

        # 3. Outside operating hours preserves valid future date while clearing bad time
        h1 = await engine.process_message(
            thread_id="val-hours-1",
            customer_phone="0790000304",
            customer_name="عميل",
            text="بدي 1 كيكة شوكولاتة بكرا الساعة 3 الفجر",
        )
        assert h1["order_draft"]["awaiting_slot"] == "requested_datetime"
        assert h1["order_draft"]["datetime_issue"] == "outside_operating_hours"
        assert h1["order_draft"]["requested_date_raw"] == "بكرا"
        assert h1["order_draft"]["requested_time_raw"] is None
        assert "08:00" in h1["customer_reply"] and "20:00" in h1["customer_reply"]

        # 4. Time without date asks day while retaining exact time
        t1 = await engine.process_message(
            thread_id="val-timeonly-1",
            customer_phone="0790000305",
            customer_name="عميل",
            text="بدي 1 كيكة شوكولاتة الساعة 17:30",
        )
        assert t1["order_draft"]["awaiting_slot"] == "requested_datetime"
        assert t1["order_draft"]["requested_time_raw"] == "الساعة 17:30"
        assert "17:30" in t1["customer_reply"]

        # 5. Unreasonable & fractional discrete quantities rejected; valid followup recovers
        for bad_idx, bad_msg in enumerate(
            [
                "بدي 200 كيكة ريد فيلفت",
                "بدي 0 كيكة ريد فيلفت",
                "بدي 0.5 كيكة ريد فيلفت",
            ]
        ):
            q_tid = f"val-qty-{bad_idx}"
            q1 = await engine.process_message(
                thread_id=q_tid,
                customer_phone="0790000306",
                customer_name="عميل",
                text=bad_msg,
            )
            assert q1["clarification_needed"] is True
            assert q1["order_draft"]["awaiting_slot"] == "quantity"
            assert q1["order_draft"]["items"][0]["quantity_explicit"] is False
            assert q1["order_draft"]["items"][0]["quantity"] == 1.0

            q2 = await engine.process_message(
                thread_id=q_tid,
                customer_phone="0790000306",
                customer_name="عميل",
                text="2",
            )
            assert q2["order_draft"]["items"][0]["quantity"] == 2.0
            assert q2["order_draft"]["items"][0]["quantity_explicit"] is True

        # 6. Half kilo for kg-sold item IS allowed cleanly
        kg1 = await engine.process_message(
            thread_id="val-half-kg",
            customer_phone="0790000307",
            customer_name="عميل",
            text="بدي 0.5 كيلو معمول بالتمر لبكرا 5 العصر استلام من المطبخ اسمي عمر",
        )
        assert kg1["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert kg1["order_draft"]["items"][0]["quantity"] == 0.5
        assert kg1["pricing"]["total_jod"] == 5.0
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_alternative_slot_selection_and_capacity_vs_lead_time_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_fixed_clock(monkeypatch, FIXED_NOW)
    engine = MicroCraftWorkflowEngine(_settings(tmp_path))
    await engine.startup()
    try:
        # Book the 2026-12-25T16:00 window full (6 units) so 17:30 faces an OVEN CAPACITY conflict (not lead time!)
        await engine.nodes.gateway.book_oven_slot(
            BookOvenSlotRequest(
                order_id="EXIST-001",
                customer_name="عميل",
                slot_start="2026-12-25T16:00:00+03:00",
                slot_end="2026-12-25T18:00:00+03:00",
                required_oven_units=6,
                summary="existing booking",
            )
        )
        tid = "alt-select-1"
        r1 = await engine.process_message(
            thread_id=tid,
            customer_phone="0790000308",
            customer_name="عميل",
            text="بدي 1 كيكة شوكولاتة يوم 25 كانون الأول الساعة 17:30 استلام من المطبخ اسمي ليلى بدون كتابة",
        )
        assert r1["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert r1["oven_slot"]["available"] is False
        assert r1["oven_slot"]["lead_time_ok"] is True
        assert len(r1["order_draft"]["suggested_slots"]) >= 2
        assert "جدول الفرن مشغول" in r1["customer_reply"]
        assert "بحاجة لوقت تحضير أطول" not in r1["customer_reply"]
        assert "1)" in r1["customer_reply"]
        assert "اكتب «الأول»" in r1["customer_reply"]
        assert "طلب استثنائي لمراجعة المالك" in r1["customer_reply"]
        assert "نرفع الطلب للمالك للمراجعة كما هو" not in r1["customer_reply"]

        first_alt = r1["order_draft"]["suggested_slots"][0]["slot_start"]
        r2 = await engine.process_message(
            thread_id=tid,
            customer_phone="0790000308",
            customer_name="عميل",
            text="الأول",
        )
        assert r2["execution_path"] == "ORDER_CUSTOMER_CONFIRM"
        assert r2["oven_slot"]["available"] is True
        assert r2["order_draft"]["requested_datetime"] == first_alt
        assert "إذا كل شي صحيح، اكتب «تأكيد»" in r2["customer_reply"]

        # Once the customer picks an available slot and confirms, it proceeds to owner HITL
        r3 = await engine.process_message(
            thread_id=tid,
            customer_phone="0790000308",
            customer_name="عميل",
            text="تأكيد",
        )
        assert r3["interrupted"] is True
        assert r3["approval_card"] is not None
        assert r3["approval_card"]["slot_conflict"] is False
    finally:
        await engine.shutdown()


def test_llm_extractor_and_responder_prompt_context_and_outage_resilience(tmp_path: Path) -> None:
    cfg = _settings(tmp_path, coarena_key="co-test-key", strict_live_ai=False, local_fallback=True)
    catalog = [
        MenuCatalogItem.model_validate(item)
        for item in json.loads((PROJECT_ROOT / "data" / "menu_catalog.json").read_text(encoding="utf-8"))
    ]
    zones_raw = json.loads((PROJECT_ROOT / "data" / "delivery_zones.json").read_text(encoding="utf-8"))
    from contracts.schemas import DeliveryZone

    zones = [DeliveryZone.model_validate(z) for z in zones_raw]
    matcher = MenuMatcher(catalog, zones)

    seen_prompts: list[str] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_msg = "\n".join(m["content"] for m in body["messages"] if m["role"] == "user")
        seen_prompts.append(user_msg)
        if body.get("response_format", {}).get("type") == "json_object":
            payload = {
                "items": [{"raw_name": "كيكة ريد فيلفت", "quantity": 1.0, "quantity_explicit": True}],
                "delivery_mode": "delivery",
                "delivery_zone_raw": "عبدون",
                "requested_date_raw": "25 كانون الأول",
                "requested_time_raw": "17:30",
                "customer_name": "رنا",
                "customer_stated_total_jod": 38.5,
                "missing_fields": [],
            }
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})
        # Gate / validation reply candidate that omits no grounded facts and stays smart
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "تمام رنا! سجّلت كيكة ريد فيلفت ليوم 25 كانون الأول الساعة 17:30 على عبدون. بتحبي نكتب عبارة على الكيكة؟"
                        }
                    }
                ]
            },
        )

    set_coarena_transport(httpx.MockTransport(_mock_handler))
    extractor = System2Extractor(cfg, matcher)
    responder = System2Responder(cfg)
    try:
        ext = extractor.extract(
            "1 كيكة ريد فيلفت 25 كانون الأول 17:30 عبدون اسمي رنا المجموع 38.50 د.أ",
            chat_history=[{"role": "user", "text": "مرحبا"}, {"role": "assistant", "text": "أهلاً!"}],
            reference_now=FIXED_NOW,
        )
        assert ext.requested_date_raw in ("25 كانون الأول", "25 كانون الاول")
        assert ext.customer_stated_total_jod == 38.5
        assert "<current_datetime_amman>" in seen_prompts[0]
        assert "2026-12-14" in seen_prompts[0]
        assert "<menu_catalog_items>" in seen_prompts[0]
        assert "<conversation_history>" in seen_prompts[0]

        draft = OrderDraft(
            items=[
                OrderDraftItem(
                    sku="CAKE-REDV-15",
                    name_ar="كيكة ريد فيلفت بالجبنة الكريمية (15 شخص)",
                    name_en="Red Velvet Cream Cheese Cake (15 servings)",
                    quantity=1.0,
                    quantity_explicit=True,
                    is_custom_cake=True,
                )
            ],
            requested_date_raw="25 كانون الأول",
            requested_time_raw="17:30",
            requested_datetime="2026-12-25T17:30:00+03:00",
            fulfillment_method="delivery",
            delivery_zone="عبدون",
            delivery_address="شارع ألف عمارة 8",
            customer_name="رنا",
        )
        gate_reply = responder.format_gate_reply(
            decision=SlotGateDecision(
                action="ASK_SLOT",
                target_slot="cake_inscription",
                missing_slots=["cake_inscription"],
                message="بتحب نكتب عبارة معينة على الكيكة؟",
                lang="ar",
            ),
            draft=draft,
            zone_fee_jod=3.5,
            item_prices={"CAKE-REDV-15": 28.0},
            raw_customer_text="تمام",
        )
        assert "رنا" in gate_reply
        assert "17:30" in gate_reply
    finally:
        set_coarena_transport(None)

    # Strict outage mode must still fall back gracefully without raising RuntimeError in gate/validation formatters
    outage_cfg = _settings(tmp_path, coarena_key="", strict_live_ai=True, local_fallback=False)
    outage_resp = System2Responder(outage_cfg)
    safe_val = outage_resp.format_validation_reply(
        error_code="past_date",
        reason_ar="التاريخ المطلوب قديم — اليوم 14 كانون الأول 2026.",
        reason_en="Past date.",
        lang="ar",
        raw_customer_text="امبارح",
        draft=OrderDraft(),
        today_display="14 كانون الأول 2026",
        current_time_hhmm="20:14",
    )
    assert "قديم" in safe_val


def test_echo_summary_distinguishes_lead_time_vs_capacity() -> None:
    from contracts.schemas import OvenSlotCheckResult, PricingBreakdown

    draft = OrderDraft(
        items=[OrderDraftItem(sku="CAKE-RED-15", name_ar="كيكة ريد فيلفت", name_en="Red Velvet Cake", quantity=1.0, is_custom_cake=True)],
        fulfillment_method="pickup",
        cake_inscription=CAKE_INSCRIPTION_NONE,
        customer_name="رنا",
    )
    pricing = PricingBreakdown(
        subtotal_jod=28.0,
        delivery_fee_jod=0.0,
        total_jod=28.0,
        deposit_required_jod=8.5,
        deposit_reason="Custom cake",
        remaining_on_delivery_jod=19.5,
    )
    cap_slot = OvenSlotCheckResult(
        requested_slot_start="2026-12-25T16:00:00+02:00",
        requested_slot_end="2026-12-25T18:00:00+02:00",
        customer_requested_at="2026-12-25T17:30:00+02:00",
        available=False,
        required_oven_units=2,
        used_oven_units=6,
        max_oven_units=6,
        lead_time_ok=True,
        min_lead_hours_required=24.0,
        suggested_slots=[{"slot_start": "2026-12-26T08:00:00+02:00", "slot_end": "2026-12-26T10:00:00+02:00"}],
    )
    summary = render_customer_echo_summary(draft, [], pricing, lang="ar", oven_slot=cap_slot)
    assert "17:30" in summary
    assert "جدول الفرن مشغول بهذا الوقت" in summary
    assert "بحاجة لوقت تحضير أطول" not in summary
    assert "1) 26 كانون الأول الساعة 08:00" in summary
    assert "طلب استثنائي لمراجعة المالك" in summary
    assert "قد يرفض أو يقترح وقتاً آخر" in summary

    summary_en = render_customer_echo_summary(draft, [], pricing, lang="en", oven_slot=cap_slot)
    assert "exception for owner review" in summary_en.lower()
    assert "may reject it or suggest another time" in summary_en.lower()


def test_hard_slot_gate_blocks_all_invalid_slot_states():
    """Missing/short-lead/blackout slots stay hard-blocked; soft capacity escalates after confirm."""
    from contracts.schemas import OvenSlotCheckResult
    from src.engine.slot_gate import (
        evaluate_slot_gate,
        is_slot_blocking,
        is_soft_capacity_conflict,
    )

    confirmed_draft = OrderDraft(
        customer_phone="0790000399",
        customer_name="رنا",
        items=[
            OrderDraftItem(
                sku="CAKE-RED-15",
                name_ar="كيكة ريد فيلفت",
                name_en="Red Velvet Cake",
                quantity=1.0,
                is_custom_cake=True,
            )
        ],
        fulfillment_method="pickup",
        requested_datetime="2026-12-25T16:00:00+02:00",
        cake_inscription=CAKE_INSCRIPTION_NONE,
        customer_confirmed=True,
        summary_hash="abc123",
    )

    blocking_cases = [
        # Missing/empty requested_slot_start
        OvenSlotCheckResult(
            requested_slot_start="",
            requested_slot_end="2026-12-25T18:00:00+02:00",
            available=True,
            required_oven_units=1,
            used_oven_units=0,
            max_oven_units=6,
            lead_time_ok=True,
            min_lead_hours_required=24.0,
        ),
        # Capacity full / unavailable
        OvenSlotCheckResult(
            requested_slot_start="2026-12-25T16:00:00+02:00",
            requested_slot_end="2026-12-25T18:00:00+02:00",
            available=False,
            required_oven_units=2,
            used_oven_units=6,
            max_oven_units=6,
            lead_time_ok=True,
            min_lead_hours_required=24.0,
        ),
        # Lead-time insufficient even if available flag is True
        OvenSlotCheckResult(
            requested_slot_start="2026-12-25T16:00:00+02:00",
            requested_slot_end="2026-12-25T18:00:00+02:00",
            available=True,
            required_oven_units=1,
            used_oven_units=0,
            max_oven_units=6,
            lead_time_ok=False,
            min_lead_hours_required=24.0,
        ),
        # Explicit conflict_reason even if available flag is True
        OvenSlotCheckResult(
            requested_slot_start="2026-12-25T16:00:00+02:00",
            requested_slot_end="2026-12-25T18:00:00+02:00",
            available=True,
            required_oven_units=1,
            used_oven_units=0,
            max_oven_units=6,
            lead_time_ok=True,
            min_lead_hours_required=24.0,
            conflict_reason="oven_maintenance_blackout",
        ),
    ]

    for bad_slot in blocking_cases:
        assert is_slot_blocking(bad_slot) is True
        if is_soft_capacity_conflict(bad_slot):
            # Soft capacity conflict may escalate as an explicit owner exception when confirmed
            dec_ok = evaluate_slot_gate(
                draft=confirmed_draft,
                supported_zones=[],
                lang="ar",
                current_summary_hash="abc123",
                oven_slot=bad_slot,
            )
            assert dec_ok.action == "READY_FOR_OWNER_HITL"
            unconfirmed_draft = confirmed_draft.model_copy(update={"customer_confirmed": False})
            dec_wait = evaluate_slot_gate(
                draft=unconfirmed_draft,
                supported_zones=[],
                lang="ar",
                current_summary_hash="abc123",
                oven_slot=bad_slot,
            )
            assert dec_wait.action == "NEEDS_CUSTOMER_CONFIRMATION"
            assert dec_wait.target_slot == "requested_datetime"
            continue
        for lang in ("ar", "en"):
            decision = evaluate_slot_gate(
                draft=confirmed_draft,
                supported_zones=[],
                lang=lang,
                current_summary_hash="abc123",
                oven_slot=bad_slot,
            )
            assert decision.action == "NEEDS_CUSTOMER_CONFIRMATION"
            assert decision.target_slot == "requested_datetime"

    good_slot = OvenSlotCheckResult(
        requested_slot_start="2026-12-25T16:00:00+02:00",
        requested_slot_end="2026-12-25T18:00:00+02:00",
        available=True,
        required_oven_units=1,
        used_oven_units=2,
        max_oven_units=6,
        lead_time_ok=True,
        min_lead_hours_required=24.0,
    )
    assert is_slot_blocking(good_slot) is False
    ok_decision = evaluate_slot_gate(
        draft=confirmed_draft,
        supported_zones=[],
        lang="ar",
        current_summary_hash="abc123",
        oven_slot=good_slot,
    )
    assert ok_decision.action == "READY_FOR_OWNER_HITL"
