"""Unit tests for the simplified single-pass deterministic IntentRouter."""

from __future__ import annotations

from src.routing import IntentRouter, is_compound_multi_intent


def test_fast_inquiry_route_for_prices_delivery_and_menu() -> None:
    router = IntentRouter()
    for text in (
        "قديش كيلو المعمول؟ وبتوصلوا على طبربور؟",
        "شو عندكم بالمنيو؟",
        "how much is the red velvet cake?",
    ):
        res = router.route(text)
        assert res.intent == "price_or_delivery_inquiry", text
        assert res.route == "FAST_INQUIRY", text


def test_pistachio_almond_and_nut_dishes_route_normally_as_orders() -> None:
    router = IntentRouter()
    for text in (
        "بدي كيلو بقلاوة فستق لبكرا العصر",
        "بدي سدر منسف مع لوز محمص لتوصيل عبدون",
    ):
        res = router.route(text)
        assert res.intent == "new_order", text
        assert res.route == "ORDER_FLOW", text


def test_existing_order_cancellation_vs_compound_multi_intent() -> None:
    pure_cancel = "بدي ألغي طلبية بكرا وأسترد العربون لو سمحتوا"
    mixed_order_first = "بدي ٢ كنافة ناعمة على عبدون، وقديش التوصيل، والغي طلبي القديم"
    mixed_cancel_first = "الغوا طلبي تبع امبارح وبدي ٢ صينية وربات بكرا ٥ العصر استلام من المطبخ"
    assert not is_compound_multi_intent(pure_cancel)
    assert is_compound_multi_intent(mixed_order_first)
    assert is_compound_multi_intent(mixed_cancel_first)
    assert not is_compound_multi_intent("بدي ألغي كيكة بكرا وأسترد العربون")

    router = IntentRouter()
    cancel_res = router.route(pure_cancel)
    mixed_res = router.route(mixed_cancel_first)
    assert cancel_res.route == "OWNER_ESCALATE"
    assert mixed_res.route == "ORDER_FLOW"


def test_cancel_and_complaint_escalate_to_owner() -> None:
    router = IntentRouter()
    for text in (
        "الله يخليكي لغيلها، صار عنا ظرف",
        "الطلب وصل بارد وعندي شكوى",
        "الكيكة اللي وصلت اليوم غلط ومكتوب عليها اسم ثاني، بدي تعويض فوري",
    ):
        res = router.route(text)
        assert res.route == "OWNER_ESCALATE", text


def test_out_of_scope_question_routes_to_chitchat() -> None:
    router = IntentRouter()
    res = router.route("كيف الطقس اليوم بعمان؟")
    assert res.intent == "out_of_scope_or_chitchat"
    assert res.route == "CHITCHAT_REPLY"


def test_owner_ops_command_skips_customer_extraction() -> None:
    router = IntentRouter()
    res = router.route("جهّزلي طلبيات الخميس وقائمة المشتريات")
    assert res.intent == "owner_ops_command"
    assert res.route == "OWNER_OPS"


def test_active_draft_preserves_order_flow_on_short_slot_answers() -> None:
    router = IntentRouter()
    res = router.route("عبدون", {"has_active_draft": True, "awaiting_slot": "delivery_zone"})
    assert res.route in {"ORDER_FLOW", "ORDER_SLOT_FILL"}
