"""Tests for the deterministic Arabic fuzzy menu similarity engine & two-turn confirmation."""

from __future__ import annotations

import json
import time
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest

from contracts.schemas import DeliveryZone, MenuCatalogItem
from src.channels.base import InboundMessage, handle_inbound
from src.config import Settings
from src.engine.fuzzy_confirm import (
    PENDING_CONFIRM_TTL_SEC,
    build_pending_confirmation,
    classify_confirmation_reply,
    clear_pending_confirmation,
    load_pending_confirmation,
    pending_confirm_key,
    render_fuzzy_confirmation_prompt,
    render_fuzzy_rejection_reply,
    save_pending_confirmation,
)
from src.engine.menu_matcher import (
    FuzzyMenuCandidate,
    FuzzyMenuMatchResult,
    MenuMatcher,
    PendingItemConfirmation,
    arabic_phonetic_skeleton,
    extract_query_content_tokens,
    normalize_arabic_for_matching,
    strip_arabic_prefixes,
)
from src.graph.workflow import MicroCraftWorkflowEngine
from src.tenancy import tenant_scope


def _load_real_matcher() -> MenuMatcher:
    catalog = [
        MenuCatalogItem.model_validate(x)
        for x in json.loads(Path("data/menu_catalog.json").read_text(encoding="utf-8"))
    ]
    zones = [
        DeliveryZone.model_validate(x)
        for x in json.loads(Path("data/delivery_zones.json").read_text(encoding="utf-8"))
    ]
    return MenuMatcher(catalog, zones)


def _make_engine(tmp_path: Path) -> MicroCraftWorkflowEngine:
    settings = Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "microcraft.db"),
        checkpoint_db_path=str(tmp_path / "checkpoints.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        local_fallback=True,
        strict_live_ai=False,
        system1_backend="rule",
        coarena_api_key="",
        cloudflare_api_token="",
        cloudflare_account_id="",
        gemini_api_key="",
        openai_api_key="",
        anthropic_api_key="",
        mock_external_apis=True,
    )
    return MicroCraftWorkflowEngine(settings=settings)


def test_arabic_normalization_prefixes_and_phonetic_skeleton():
    assert normalize_arabic_for_matching("الــبَقْلاوةُ   أَصْلِيَّةٌ!!") == "البقلاوه اصليه"
    assert normalize_arabic_for_matching("يااااا هلاا") == "يا هلاا"
    assert strip_arabic_prefixes("والبقلاوة") == "بقلاوة"
    assert strip_arabic_prefixes("بالفستق") == "فستق"
    assert strip_arabic_prefixes("للقهوة") == "قهوة"
    assert strip_arabic_prefixes("ال") == "ال"

    sk_baklava = arabic_phonetic_skeleton("بقلاوة")
    sk_balwa = arabic_phonetic_skeleton("بلوة")
    assert sk_baklava and sk_balwa
    assert arabic_phonetic_skeleton("تراميسو") == arabic_phonetic_skeleton("تيراميسو")
    assert arabic_phonetic_skeleton("سينابون") == arabic_phonetic_skeleton("سنابون")

    toks = extract_query_content_tokens(
        "ماشي أخد 2 كيلو بلوة فستق حلبي مقرمشة توصيل عبدون",
        extra_stop_tokens=frozenset({"عبدون"}),
    )
    assert toks == ["بلوه", "فستق", "حلبي", "مقرمشه"]
    assert extract_query_content_tokens("ماشي تمام") == []


def test_fuzzy_matcher_spec_examples_and_precision():
    m = _load_real_matcher()

    res_bak = m.match_menu_fuzzy("ماشي أخد بلوة فستق حلبي مقرمشة")
    assert res_bak.mode == "single_suggestion"
    assert res_bak.candidates[0].item_id == "BAKLAVA-PIST-KG"
    assert res_bak.candidates[0].price_jod == Decimal("18.0")
    assert res_bak.candidates[0].score >= 0.85

    res_tira = m.match_menu_fuzzy("بدي صينية تراميسو بالقهوة")
    assert res_tira.mode == "single_suggestion"
    assert res_tira.candidates[0].item_id == "TIRA-TRAY"

    res_cinn = m.match_menu_fuzzy("عايز بوكس سنابون بالقرفة")
    assert res_cinn.mode == "single_suggestion"
    assert res_cinn.candidates[0].item_id == "CINNAMON-BOX-9"

    res_mamool = m.match_menu_fuzzy("هاخد كيلو معمول عجوه")
    assert res_mamool.mode in {"direct", "single_suggestion"}
    assert res_mamool.candidates[0].item_id == "MAMOOL-DATE-KG"

    res_kunafa = m.match_menu_fuzzy("ابغى كنافه نابسية")
    assert res_kunafa.mode == "single_suggestion"
    assert res_kunafa.candidates[0].item_id == "KUNAFA-NABULSI-TRAY"

    for neg in (
        "مرحبا كيف الحال",
        "شو أخبار الطقس اليوم",
        "بدي بيتزا مارغريتا",
        "ماشي تمام",
        "   ",
        "السلام عليكم",
    ):
        assert m.match_menu_fuzzy(neg).mode == "none", f"Expected none for {neg!r}"

    # Warm-cache latency check on 12 items
    m.match_menu_fuzzy("بلوة فستق حلبي")
    t0 = time.perf_counter()
    for _ in range(50):
        m.match_menu_fuzzy("ماشي أخد بلوة فستق حلبي مقرمشة")
    avg_ms = ((time.perf_counter() - t0) * 1000) / 50
    assert avg_ms < 10.0, f"Unexpectedly slow fuzzy match: {avg_ms:.2f}ms"


def test_fuzzy_matcher_disambiguation_top2():
    """Two nearly identical catalog items yield disambiguation mode with top-2 candidates."""
    cat = [
        MenuCatalogItem(
            item_id="CAKE-A",
            name_ar="كيكة شوكولاتة باللوز",
            name_en="Almond Chocolate Cake",
            category="كيك",
            price_jod=20.0,
            unit="قالب",
            oven_units=1,
            prep_hours=2,
            min_lead_hours=2,
            available=True,
            aliases=["كيكة شوكولاتة"],
        ),
        MenuCatalogItem(
            item_id="CAKE-B",
            name_ar="كيكة شوكولاتة بالبندق",
            name_en="Hazelnut Chocolate Cake",
            category="كيك",
            price_jod=25.0,
            unit="قالب",
            oven_units=1,
            prep_hours=2,
            min_lead_hours=2,
            available=True,
            aliases=["كيكة شوكولاتة"],
        ),
    ]
    m = MenuMatcher(cat, [])
    res = m.match_menu_fuzzy("بدي كيكة شكولاتة")
    assert res.mode == "disambiguation"
    assert len(res.candidates) == 2
    assert {c.item_id for c in res.candidates} == {"CAKE-A", "CAKE-B"}


def test_pending_confirmation_templates_and_ttl_and_tenant_isolation(tmp_path: Path):
    engine = _make_engine(tmp_path)
    ledger = engine.nodes.ledger
    matcher = engine.nodes.menu_matcher
    res = matcher.match_menu_fuzzy("ماشي أخد 2 كيلو بلوة فستق حلبي مقرمشة توصيل عبدون")
    assert res.mode == "single_suggestion"

    now = 1_700_000_000.0
    with tenant_scope("t_alpha01"):
        ledger._init_schema()
        pending = build_pending_confirmation(
            thread_id="t-1",
            heard_text="ماشي أخد 2 كيلو بلوة فستق حلبي مقرمشة توصيل عبدون",
            result=res,
            matcher=matcher,
            now_epoch=now,
        )
        assert pending.preserved_quantity == 2
        assert pending.preserved_unit == "كيلو"
        assert pending.preserved_fulfillment == "delivery"
        assert pending.preserved_zone_code == "ABDOUN"

        txt_prompt = render_fuzzy_confirmation_prompt(pending, voice_already_echoed=False)
        assert "سمعتك قلت:" in txt_prompt
        assert "**بقلاوة فستق حلبي مقرمشة (كيلو)**" in txt_prompt
        assert "18.00 د.أ" in txt_prompt

        tg_prompt = render_fuzzy_confirmation_prompt(pending, voice_already_echoed=True)
        assert "سمعتك قلت:" not in tg_prompt
        assert "**بقلاوة فستق حلبي مقرمشة (كيلو)**" in tg_prompt

        save_pending_confirmation(ledger, pending)
        assert load_pending_confirmation(ledger, "t-1", now_epoch=now + 60) is not None

        with tenant_scope("t_beta002"):
            ledger._init_schema()
            assert load_pending_confirmation(ledger, "t-1", now_epoch=now + 60) is None

        # Even if raw payload existed in the same KV store, tenant_id mismatch denies read
        ledger.set_runtime_kv(
            pending_confirm_key("t-cross"),
            pending.model_copy(update={"thread_id": "t-cross", "tenant_id": "t_beta002"}).model_dump_json(),
        )
        assert load_pending_confirmation(ledger, "t-cross", now_epoch=now + 60) is None

        assert load_pending_confirmation(ledger, "t-1", now_epoch=now + 60) is not None

        assert (
            load_pending_confirmation(ledger, "t-1", now_epoch=now + PENDING_CONFIRM_TTL_SEC + 1)
            is None
        )
        assert ledger.get_runtime_kv(pending_confirm_key("t-1")) is None

    two_cand = PendingItemConfirmation(
        thread_id="t-2",
        heard_text="كيكة شكولاتة",
        created_at_epoch=now,
        candidates=[
            FuzzyMenuCandidate(
                item_id="A",
                name_ar="كيكة أ",
                price_jod=Decimal("20"),
                score=0.70,
                token_score=0.7,
                ngram_score=0.7,
                matched_tokens=["كيكه"],
            ),
            FuzzyMenuCandidate(
                item_id="B",
                name_ar="كيكة ب",
                price_jod=Decimal("22"),
                score=0.68,
                token_score=0.68,
                ngram_score=0.68,
                matched_tokens=["كيكه"],
            ),
        ],
    )
    assert classify_confirmation_reply("1", two_cand).action == "select_1"
    assert classify_confirmation_reply("الأول", two_cand).action == "select_1"
    assert classify_confirmation_reply("2", two_cand).action == "select_2"
    assert classify_confirmation_reply("التاني", two_cand).action == "select_2"
    assert classify_confirmation_reply("لا مش هذا", two_cand).action == "reject"
    assert classify_confirmation_reply("نعم", two_cand).action == "escape"

    one_cand = PendingItemConfirmation(
        thread_id="t-3",
        heard_text="بلوة فستق",
        created_at_epoch=now,
        candidates=two_cand.candidates[:1],
    )
    for aff in ("نعم", "اه", "ايوه", "ايوة", "صح", "تمام", "مزبوط", "مظبوط", "هيك", "yes"):
        assert classify_confirmation_reply(aff, one_cand).action == "confirm", aff
    for neg in ("لا", "لأ", "لاء", "لا مش هذا", "مش هذا", "مو هذا", "غلط", "غيره", "no"):
        assert classify_confirmation_reply(neg, one_cand).action == "reject", neg
    assert classify_confirmation_reply("بدي كنافة نابلسية", one_cand).action == "escape"


@pytest.mark.asyncio
async def test_e2e_two_turn_fuzzy_confirmation_preserved_slots_zero_llm(tmp_path: Path):
    engine = _make_engine(tmp_path)
    await engine.startup()
    try:
        tid = "tg_fuzzy_1"
        with patch.object(
            engine.nodes.s2_extractor,
            "extract",
            side_effect=AssertionError("LLM extractor must NOT be called during fuzzy prompt"),
        ):
            out1 = await engine.process_message(
                thread_id=tid,
                customer_phone="+962790000111",
                text="ماشي أخد 2 كيلو بلوة فستق حلبي مقرمشة توصيل عبدون",
                channel="telegram",
                message_kind="audio",
            )
        reply1 = out1["customer_reply"]
        assert "كيف بقدر أساعدك بخصوص الأصناف أو الطلب" not in reply1
        assert "سمعتك قلت:" not in reply1
        assert "**بقلاوة فستق حلبي مقرمشة (كيلو)**" in reply1
        assert "18.00 د.أ" in reply1
        assert load_pending_confirmation(engine.nodes.ledger, tid) is not None

        out2 = await engine.process_message(
            thread_id=tid,
            customer_phone="+962790000111",
            text="نعم",
            channel="telegram",
            message_kind="text",
        )
        assert load_pending_confirmation(engine.nodes.ledger, tid) is None
        draft = out2["order_draft"]
        assert draft["items"]
        assert draft["items"][0]["sku"] == "BAKLAVA-PIST-KG"
        assert float(draft["items"][0]["quantity"]) == 2.0
        assert draft["fulfillment_method"] == "delivery"
        assert draft["zone_id"] == "ABDOUN"
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_e2e_fuzzy_negative_escape_disambiguation_and_commands(tmp_path: Path):
    engine = _make_engine(tmp_path)
    await engine.startup()
    try:
        # 1. Negative rejection
        tid_neg = "dash_neg_1"
        out1 = await engine.process_message(
            thread_id=tid_neg,
            customer_phone="+962790000222",
            text="ماشي أخد بلوة فستق حلبي مقرمشة",
            channel="dashboard",
        )
        assert "سمعتك قلت:" in out1["customer_reply"]
        assert "18.00 د.أ" in out1["customer_reply"]

        out_neg = await engine.process_message(
            thread_id=tid_neg,
            customer_phone="+962790000222",
            text="لا مش هذا",
            channel="dashboard",
        )
        assert out_neg["customer_reply"] == render_fuzzy_rejection_reply()
        assert load_pending_confirmation(engine.nodes.ledger, tid_neg) is None

        # 2. Escape hatch (switching to exact item)
        tid_esc = "dash_esc_1"
        await engine.process_message(
            thread_id=tid_esc,
            customer_phone="+962790000333",
            text="بدي صينية تراميسو بالقهوة",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, tid_esc) is not None
        out_esc = await engine.process_message(
            thread_id=tid_esc,
            customer_phone="+962790000333",
            text="بدي كنافة نابلسية",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, tid_esc) is None
        assert out_esc["order_draft"]["items"][0]["sku"] == "KUNAFA-NABULSI-TRAY"

        # 3. Disambiguation choice "2"
        tid_dis = "dash_dis_1"
        pending_dis = PendingItemConfirmation(
            thread_id=tid_dis,
            heard_text="كيكة",
            created_at_epoch=time.time(),
            candidates=[
                FuzzyMenuCandidate(
                    item_id="CAKE-REDV-15",
                    name_ar="كيكة ريد فيلفيت (15 شخص)",
                    price_jod=Decimal("28.0"),
                    score=0.72,
                    token_score=0.72,
                    ngram_score=0.7,
                    matched_tokens=["كيكه"],
                ),
                FuzzyMenuCandidate(
                    item_id="TIRA-TRAY",
                    name_ar="تيراميسو بالقهوة (صينية)",
                    price_jod=Decimal("19.0"),
                    score=0.70,
                    token_score=0.70,
                    ngram_score=0.68,
                    matched_tokens=["كيكه"],
                ),
            ],
        )
        save_pending_confirmation(engine.nodes.ledger, pending_dis)
        out_dis = await engine.process_message(
            thread_id=tid_dis,
            customer_phone="+962790000444",
            text="2",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, tid_dis) is None
        assert out_dis["order_draft"]["items"][0]["sku"] == "TIRA-TRAY"

        # 4. System commands evict pending confirmation
        for idx, cmd in enumerate(("/start", "/reset", "/menu", "/help", "/forget")):
            tid_cmd = "tg:998877"
            save_pending_confirmation(
                engine.nodes.ledger,
                pending_dis.model_copy(update={"thread_id": tid_cmd}),
            )
            msg = InboundMessage(
                channel="telegram",
                user_ref="u-fuzzy-cmd",
                chat_id="998877",
                message_id=f"m-cmd-{idx}",
                kind="command",
                text=cmd,
                timestamp="2026-12-14T20:00:00+03:00",
                thread_id=tid_cmd,
            )
            await handle_inbound(msg, engine)
            assert load_pending_confirmation(engine.nodes.ledger, tid_cmd) is None, cmd

        clear_pending_confirmation(engine.nodes.ledger, "nonexistent")

        # 5. Exact catalog item bypasses fuzzy confirmation
        tid_exact = "dash_exact_1"
        out_exact = await engine.process_message(
            thread_id=tid_exact,
            customer_phone="+962790000555",
            text="بدي كنافة نابلسية",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, tid_exact) is None
        assert out_exact["order_draft"]["items"][0]["sku"] == "KUNAFA-NABULSI-TRAY"

        assert FuzzyMenuMatchResult(mode="none", cleaned_query="").mode == "none"
        assert time.time() > 0
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_compound_confirmation_replies_and_safety_guards(tmp_path: Path):
    """Compound affirmative/selection + modifiers plus Guards A, B, and C."""
    engine = _make_engine(tmp_path)
    await engine.startup()
    matcher = engine.nodes.menu_matcher
    try:
        # Unit-level Guard A, B, C checks
        bak_cand = FuzzyMenuCandidate(
            item_id="BAKLAVA-PIST-KG",
            name_ar="بقلاوة فستق حلبي مقرمشة (كيلو)",
            price_jod=Decimal("18.0"),
            score=0.92,
            token_score=0.93,
            ngram_score=0.82,
            matched_tokens=["بقلاوه", "فستق"],
        )
        tira_cand = FuzzyMenuCandidate(
            item_id="TIRA-TRAY",
            name_ar="صينية تيراميسو إيطالي بالقهوة والكاكاو (12 شخص)",
            price_jod=Decimal("19.0"),
            score=0.72,
            token_score=0.72,
            ngram_score=0.65,
            matched_tokens=["تيراميسو"],
        )
        p_single = PendingItemConfirmation(
            thread_id="u-cmp",
            heard_text="بلوة فستق حلبي",
            created_at_epoch=time.time(),
            candidates=[bak_cand],
        )

        # Guard A: retraction / negation after filler -> reject
        for rej_txt in ("آه لا مش هذا", "تمام لأ غيره", "ايوه بطلت", "نعم غلط"):
            c = classify_confirmation_reply(rej_txt, p_single, matcher)
            assert c.action == "reject", f"Guard A failed for {rej_txt!r}: {c}"

        # Guard B: contradictory item switch -> escape
        for sw_txt in ("تمام بس بدي صينية كنافة نابلسية", "آه أعطيني معمول عجوة بدلها"):
            c = classify_confirmation_reply(sw_txt, p_single, matcher)
            assert c.action == "escape", f"Guard B failed for {sw_txt!r}: {c}"

        # Guard C: unrelated question / command / menu -> escape
        for q_txt in (
            "نعم وين موقع المحل؟",
            "نعم شو أخبار الطقس",
            "آه كم ساعة بتفتحوا",
            "تمام /menu",
            "تمام هات المنيو",
        ):
            c = classify_confirmation_reply(q_txt, p_single, matcher)
            assert c.action == "escape", f"Guard C failed for {q_txt!r}: {c}"

        # 1. E2E compound confirm overriding quantity (1 -> 2) while preserving delivery + ABDOUN
        tid1 = "cmp_qty_1"
        await engine.process_message(
            thread_id=tid1,
            customer_phone="+962790000901",
            text="ماشي أخد 1 كيلو بلوة فستق حلبي توصيل عبدون",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, tid1) is not None
        out1 = await engine.process_message(
            thread_id=tid1,
            customer_phone="+962790000901",
            text="نعم بس خليهم 2 كيلو",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, tid1) is None
        d1 = out1["order_draft"]
        assert d1["items"][0]["sku"] == "BAKLAVA-PIST-KG"
        assert float(d1["items"][0]["quantity"]) == 2.0
        assert d1["fulfillment_method"] == "delivery"
        assert d1["zone_id"] == "ABDOUN"

        # 2. E2E compound confirm adding delivery zone + date/time
        tid2 = "cmp_zt_1"
        await engine.process_message(
            thread_id=tid2,
            customer_phone="+962790000902",
            text="ماشي أخد بلوة فستق حلبي مقرمشة",
            channel="dashboard",
        )
        out2 = await engine.process_message(
            thread_id=tid2,
            customer_phone="+962790000902",
            text="آه وتوصيل عبدون بكرا الساعة 5 العصر",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, tid2) is None
        d2 = out2["order_draft"]
        assert d2["items"][0]["sku"] == "BAKLAVA-PIST-KG"
        assert d2["fulfillment_method"] == "delivery"
        assert d2["zone_id"] == "ABDOUN"
        assert d2.get("requested_date_raw") and d2.get("requested_time_raw")

        # 3. E2E compound confirm flipping delivery -> pickup clears zone & sets fee to 0.00
        tid3 = "cmp_pickup_1"
        await engine.process_message(
            thread_id=tid3,
            customer_phone="+962790000903",
            text="ماشي أخد بلوة فستق حلبي توصيل عبدون",
            channel="dashboard",
        )
        out3 = await engine.process_message(
            thread_id=tid3,
            customer_phone="+962790000903",
            text="تمام بس خليها استلام",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, tid3) is None
        d3 = out3["order_draft"]
        assert d3["items"][0]["sku"] == "BAKLAVA-PIST-KG"
        assert d3["fulfillment_method"] == "pickup"
        assert d3.get("zone_id") is None
        assert float(d3.get("delivery_fee_jod") or 0.0) == 0.0

        # 4. E2E compound disambiguation selection ("الأول بس 2 كيلو", "2 وتوصيل خلدا")
        p_dis = PendingItemConfirmation(
            thread_id="cmp_dis_1",
            heard_text="حلوى",
            created_at_epoch=time.time(),
            candidates=[bak_cand, tira_cand],
        )
        save_pending_confirmation(engine.nodes.ledger, p_dis)
        out4a = await engine.process_message(
            thread_id="cmp_dis_1",
            customer_phone="+962790000904",
            text="الأول بس 2 كيلو",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, "cmp_dis_1") is None
        d4a = out4a["order_draft"]
        assert d4a["items"][0]["sku"] == "BAKLAVA-PIST-KG"
        assert float(d4a["items"][0]["quantity"]) == 2.0

        save_pending_confirmation(
            engine.nodes.ledger, p_dis.model_copy(update={"thread_id": "cmp_dis_2"})
        )
        out4b = await engine.process_message(
            thread_id="cmp_dis_2",
            customer_phone="+962790000905",
            text="2 وتوصيل خلدا",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, "cmp_dis_2") is None
        d4b = out4b["order_draft"]
        assert d4b["items"][0]["sku"] == "TIRA-TRAY"
        assert d4b["fulfillment_method"] == "delivery"
        assert d4b["zone_id"] == "KHALDA"

        # 5. E2E Guard A ("آه لا مش هذا") rejects & clears pending confirmation
        tid5 = "cmp_guard_a"
        save_pending_confirmation(
            engine.nodes.ledger, p_single.model_copy(update={"thread_id": tid5})
        )
        out5 = await engine.process_message(
            thread_id=tid5,
            customer_phone="+962790000906",
            text="آه لا مش هذا",
            channel="dashboard",
        )
        assert out5["customer_reply"] == render_fuzzy_rejection_reply()
        assert load_pending_confirmation(engine.nodes.ledger, tid5) is None

        # 6. E2E Guard B ("تمام بس بدي صينية كنافة نابلسية") switches cleanly with NO baklava leaked
        tid6 = "cmp_guard_b"
        save_pending_confirmation(
            engine.nodes.ledger, p_single.model_copy(update={"thread_id": tid6})
        )
        out6 = await engine.process_message(
            thread_id=tid6,
            customer_phone="+962790000907",
            text="تمام بس بدي صينية كنافة نابلسية",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, tid6) is None
        skus6 = [it["sku"] for it in out6["order_draft"]["items"]]
        assert skus6 == ["KUNAFA-NABULSI-TRAY"]

        # 7. E2E Guard C ("نعم وين موقع المحل؟" / "تمام /menu") escapes without trap
        tid7 = "cmp_guard_c"
        save_pending_confirmation(
            engine.nodes.ledger, p_single.model_copy(update={"thread_id": tid7})
        )
        out7 = await engine.process_message(
            thread_id=tid7,
            customer_phone="+962790000908",
            text="نعم وين موقع المحل؟",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, tid7) is None
        assert not (out7.get("order_draft") or {}).get("items")

        tid7b = "cmp_guard_c_menu"
        save_pending_confirmation(
            engine.nodes.ledger, p_single.model_copy(update={"thread_id": tid7b})
        )
        out7b = await engine.process_message(
            thread_id=tid7b,
            customer_phone="+962790000909",
            text="تمام هات المنيو",
            channel="dashboard",
        )
        assert load_pending_confirmation(engine.nodes.ledger, tid7b) is None
        assert out7b["execution_path"] == "FAST_INQUIRY"
    finally:
        await engine.shutdown()
