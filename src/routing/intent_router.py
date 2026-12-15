"""Fast deterministic Arabic/Levantine + English intent router (zero external dependencies)."""

from __future__ import annotations

import re
import time
from typing import Any

from contracts.schemas import IntentKind, IntentRouteResult
from src.engine.menu_matcher import normalize_arabic

ALL_INTENTS: tuple[IntentKind, ...] = (
    "new_order",
    "modify_or_repeat_order",
    "price_or_delivery_inquiry",
    "cancel_or_refund",
    "complaint_or_issue",
    "owner_ops_command",
    "out_of_scope_or_chitchat",
)

SELF_CORRECTION_PATTERNS = [
    r"لا\s+خليه(?:م|ا)",
    r"عفوا",
    r"قصدي",
    r"بدل\s+ما",
    r"غيرت\s+رايي",
    r"تعديل\s*:",
    r"لا\s+استن[ىي]",
    r"مش\s+\d+.*خليه",
    r"خليها\s+\d+",
    r"خليهم\s+\d+",
    r"\bactually\s+make\s+it\b",
    r"\binstead\s+of\b",
]
_SELF_CORRECTION_RES = [re.compile(pat, re.IGNORECASE) for pat in SELF_CORRECTION_PATTERNS]

_OWNER_OPS_MARKERS = (
    "طلبيات اليوم",
    "طلبيات الخميس",
    "طلبيات بكرا",
    "قائمه المشتريات",
    "قائمة المشتريات",
    "النواقص",
    "المخزون",
    "تقرير الطلبات",
    "جهزلي طلبيات",
    "جهزلي قائمه",
    "procurement",
    "inventory report",
)

_CANCEL_MARKERS = (
    "لغيلها",
    "الغاء",
    "الغي",
    "الغوا",
    "الغي الطلب",
    "بدي الغي",
    "كنسل",
    "رجعولي العربون",
    "استرداد",
    "صار عنا ظرف",
    "ما عاد بدي",
    "cancel",
    "refund",
)

_COMPLAINT_MARKERS = (
    "شكوي",
    "خربان",
    "بارد",
    "متاخر",
    "غلط بالطلب",
    "وصلت غلط",
    "وصل غلط",
    "الطلب غلط",
    "اسم ثاني",
    "تعويض",
    "ناقص",
    "مو طازه",
    "سيء",
    "مكسره",
    "تالفه",
    "حسبي الله",
    "complaint",
    "wrong order",
    "spoiled",
)
_COMPLAINT_ISSUE_RE = re.compile(
    r"(?<!حلويات\s)(?<!بقلاوه\s)(?<!كوكيز\s)\bمشكله\b"
)

_REPEAT_MARKERS = (
    "زي طلبيه",
    "نفس طلبيه",
    "نفس طلب",
    "الاسبوع الماضي",
    "المره الماضيه",
    "نفس اخر طلب",
    "repeat last",
    "same as last",
)

_EDIT_MARKERS = (
    "عدل على طلبي",
    "عدلي طلبي",
    "تعديل على الطلب",
    "غير الموعد",
    "زيد على طلبي",
    "بدل الموعد",
    "اضيف على الطلب",
    "edit order",
)

_INQUIRY_MARKERS = (
    "قديش",
    "بكم",
    "بكام",
    "كم سعر",
    "كم التوصيل",
    "قديش التوصيل",
    "بكم التوصيل",
    "سعر التوصيل",
    "رسوم التوصيل",
    "بتوصلوا",
    "بتوصلو",
    "في توصيل",
    "هل يوجد توصيل",
    "شو عندكم",
    "ايش عندكم",
    "عندكم ايه",
    "عندكو ايه",
    "عندكم اصناف",
    "اصناف ايه",
    "في عندكم",
    "بتعملوا",
    "هل يوجد",
    "قائمه الاسعار",
    "المنيو",
    "منيو",
    "القائمه",
    "ايه اللي حصل",
    "حاله الطلب",
    "وين طلبي",
    "فين طلبي",
    "order status",
    "my order",
    "did my order",
    "what happened",
    "how much",
    "price",
    "prices",
    "menu",
    "full menu",
    "do you have",
    "do you deliver",
    "deliver to",
    "delivery fee",
    "what do you have",
    "2adeish",
    "bkm",
)

_INQUIRY_MARKERS = tuple(
    dict.fromkeys(
        (
            *_INQUIRY_MARKERS,
            *(normalize_arabic(m) for m in _INQUIRY_MARKERS),
            "مينيو",
            "المينيو",
            "مينو",
            "المينو",
            "قايمه",
            "كاتالوج",
            "وش عندكم",
            "ايه عندكم",
            "ايه الاصناف",
            "الاصناف",
            "المنتجات",
            "الاسعار",
            "عرض الاسعار",
            "هات المنيو",
            "ابعت المنيو",
            "وريني المنيو",
            "عايز المنيو",
            "بدي المنيو",
        )
    )
)

_ORDER_VERBS = (
    "بدي",
    "بدنا",
    "عاوز",
    "عاوزه",
    "عايز",
    "اخد",
    "أخد",
    "باخد",
    "هاخد",
    "باخذ",
    "هاخذ",
    "جيب",
    "جيبلي",
    "اعطيني",
    "عطيني",
    "اطلب",
    "طلبيه",
    "احجز",
    "احجزيلي",
    "ابعتولي",
    "ابعثولي",
    "جهزولي",
    "اعملولي",
    "وصلولي",
    "بعتولي",
    "ارسلي",
    "order ",
    "i want",
    "i'd like",
    "i would like",
    "can i get",
    "bedi ",
    "biddi ",
)

_ITEM_HINTS = (
    "كيك",
    "كيكه",
    "تورته",
    "ريد فيلفت",
    "لوتس",
    "سان سيباستيان",
    "تشيز كيك",
    "كنافه",
    "معمول",
    "بقلاوه",
    "وربات",
    "تيراميسو",
    "تيرامسو",
    "براونيز",
    "براوني",
    "سينابون",
    "سينامون",
    "كوكيز",
    "cake",
    "velvet",
    "lotus",
    "cheesecake",
    "kunafa",
    "knafeh",
    "maamoul",
    "baklava",
    "warbat",
    "tiramisu",
    "brownies",
    "brownie",
    "cinnamon",
    "cinnabon",
    "cookies",
    "cookie",
)

_ORDER_DETAIL_HINTS = (
    "لبكرا",
    "بكرا",
    "اليوم",
    "الخميس",
    "الجمعه",
    "السبت",
    "العصر",
    "المسا",
    "الصبح",
    "الظهر",
    "توصيل على",
    "توصيل ل",
    "توصيل عبدون",
    "توصيل طبربور",
    "توصيل خلدا",
    "استلام من",
    "tomorrow",
    "delivery to",
    "pickup",
    "صينيه",
    "كيلو",
    "سدر",
    "طنجره",
    "بوكس",
)

_GREETING_RE = re.compile(
    r"^\s*(?:hello|hi|hey|good\s+(?:morning|afternoon|evening)|greetings|thanks|thank\s+you|"
    r"مرحبا|اهلا|اهلين|هلا|يا\s+هلا|ازيك|ازيكم|عاملين\s+ايه|"
    r"السلام\s+عليكم|السلامو\s+عليكم|سلام\s+عليكم|"
    r"يسعد\s+صباحك|يسعد\s+مساك|صباح\s+الخير|صباحو|مساء\s+الخير|مسا\s+الخير|"
    r"شكرا|يسلمو|يعطيك\s+العافيه|الله\s+يعافيك)[!.,،؟?\s]*$",
    re.IGNORECASE,
)

_OOS_MARKERS = (
    "الطقس",
    "درجه الحراره",
    "اخبار",
    "مباراه",
    "كرة القدم",
    "برمجه",
    "كود بايثون",
    "بيتكوين",
    "عملات",
    "weather",
    "bitcoin",
    "football",
    "python code",
    "stock price",
    "joke",
    "نكته",
)


def is_compound_multi_intent(raw_text: str) -> bool:
    """True when one message combines placing an order with an inquiry or cancellation."""
    norm = normalize_arabic(raw_text)
    low = raw_text.lower()
    cancel_positions = [pos for m in _CANCEL_MARKERS if (pos := norm.find(m)) >= 0]
    has_cancel = bool(cancel_positions)
    has_order_action = any(w in norm or w in low for w in _ORDER_VERBS)

    if has_cancel:
        first_cancel = min(cancel_positions)
        # Filter out order verbs that are actually part of a cancel phrase (e.g. "بدي الغي")
        action_positions = [
            pos
            for m in _ORDER_VERBS
            if (pos := norm.find(m)) >= 0
            and not any(
                norm[pos:].startswith(cm) or (pos <= cpos <= pos + len(m) + 1)
                for cm in _CANCEL_MARKERS
                if (cpos := norm.find(cm)) >= 0
            )
        ]
        subject_positions = [pos for m in _ITEM_HINTS if (pos := norm.find(m)) >= 0]
        has_order = bool(action_positions) and any(
            (apos < first_cancel and spos < first_cancel)
            or (apos > first_cancel and spos > first_cancel)
            for apos in action_positions
            for spos in subject_positions
        )
    else:
        has_order = has_order_action and any(h in norm or h in low for h in _ITEM_HINTS)

    has_inquiry = any(
        w in norm or w in low
        for w in (
            "قديش",
            "بكم",
            "كم سعر",
            "كم التوصيل",
            "قديش التوصيل",
            "سعر التوصيل",
            "رسوم التوصيل",
            "delivery fee",
            "how much",
        )
    )
    return (int(has_order) + int(has_inquiry) + int(has_cancel)) >= 2 and has_order


def _is_explicit_side_question(raw_text: str) -> bool:
    """Detect explicit mid-order price/menu/delivery questions vs slot-fill answers."""
    norm = normalize_arabic(raw_text)
    low = raw_text.lower()
    has_q = ("?" in raw_text or "؟" in raw_text) or any(
        m in norm or m in low for m in _INQUIRY_MARKERS
    )
    flip_or_commit = (
        "بدي",
        "عاوز",
        "عاوزه",
        "احجز",
        "اطلب",
        "ابعتولي",
        "خليها",
        "خليهم",
        "لا خلص",
        "بدل",
        "make it",
        "switch",
        "instead",
        "actually",
    )
    return has_q and not any(m in norm or m in low for m in flip_or_commit)


class IntentRouter:
    """Single-pass deterministic intent router replacing Laya/OpenJev/conformal System 1."""

    def route(
        self,
        text: str,
        draft_context: dict[str, Any] | None = None,
    ) -> IntentRouteResult:
        t0 = time.perf_counter()
        raw = (text or "").strip()
        norm = normalize_arabic(raw)
        low = raw.lower()
        has_active_draft = bool((draft_context or {}).get("has_active_draft"))
        has_self_corr = any(p.search(norm) or p.search(raw) for p in _SELF_CORRECTION_RES)
        compound = is_compound_multi_intent(raw)

        def _done(
            intent: IntentKind,
            route: Any,
            reasons: list[str],
            confidence: float = 0.95,
        ) -> IntentRouteResult:
            return IntentRouteResult(
                intent=intent,
                route=route,
                confidence=confidence,
                has_self_correction=has_self_corr,
                is_compound=compound,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                reasons=reasons,
            )

        # 1. Compound multi-intent (order + inquiry/cancel) enters ORDER_FLOW
        if compound:
            return _done("new_order", "ORDER_FLOW", ["compound_multi_intent"])

        # 2. Owner ops commands
        if any(m in norm or m in low for m in _OWNER_OPS_MARKERS):
            return _done("owner_ops_command", "OWNER_OPS", ["owner_ops_marker"])

        # 3. Cancel / refund -> OWNER_ESCALATE
        if any(m in norm or m in low for m in _CANCEL_MARKERS):
            return _done("cancel_or_refund", "OWNER_ESCALATE", ["cancel_or_refund_marker"])

        # 4. Complaints -> OWNER_ESCALATE
        if _COMPLAINT_ISSUE_RE.search(norm) or any(
            m in norm or m in low for m in _COMPLAINT_MARKERS
        ):
            return _done("complaint_or_issue", "OWNER_ESCALATE", ["complaint_marker"])

        # 4b. Nearest available slot / reschedule request -> deterministic scheduler lookup
        from src.engine.scheduler import is_nearest_slot_request

        if is_nearest_slot_request(raw):
            return _done("new_order", "ORDER_FLOW", ["nearest_slot_request"])

        # 4c. Full menu browse request always routes directly to FAST_INQUIRY
        from src.engine.menu_matcher import MenuMatcher

        if MenuMatcher.is_menu_browse_request(raw):
            return _done("price_or_delivery_inquiry", "FAST_INQUIRY", ["full_menu_request"])

        # 5. Active draft context: preserve mid-order flow unless asking an explicit side question
        if has_active_draft:
            if _is_explicit_side_question(raw):
                return _done(
                    "price_or_delivery_inquiry",
                    "FAST_INQUIRY",
                    ["active_draft_side_question"],
                )
            return _done(
                "new_order",
                "ORDER_SLOT_FILL",
                [f"active_draft_continue(awaiting={(draft_context or {}).get('awaiting_slot')})"],
            )

        # 6. Repeat last order / edit existing order
        if any(m in norm or m in low for m in _REPEAT_MARKERS):
            return _done("repeat_last_order", "ORDER_FLOW", ["repeat_order_marker"])
        if any(m in norm or m in low for m in _EDIT_MARKERS):
            return _done("edit_existing_order", "ORDER_FLOW", ["edit_order_marker"])

        # 7. Pure greeting or out-of-scope chitchat
        if not raw or _GREETING_RE.match(norm) or _GREETING_RE.match(raw):
            return _done("out_of_scope_or_chitchat", "CHITCHAT_REPLY", ["greeting_or_thanks"])

        has_item = any(h in norm or h in low for h in _ITEM_HINTS)
        has_order_verb = any(v in norm or v in low for v in _ORDER_VERBS)
        has_order_detail = any(d in norm or d in low for d in _ORDER_DETAIL_HINTS)
        has_inquiry = any(m in norm or m in low for m in _INQUIRY_MARKERS)

        if any(m in norm or m in low for m in _OOS_MARKERS) and not has_item and not has_inquiry:
            return _done("out_of_scope_or_chitchat", "CHITCHAT_REPLY", ["out_of_scope_topic"])

        # 8. Pure price / menu / delivery / status inquiry (without active order commitment)
        if has_inquiry and not (has_order_verb and (has_item or has_order_detail)):
            return _done("price_or_delivery_inquiry", "FAST_INQUIRY", ["inquiry_marker"])

        # 9. Order intent (explicit verb, item mention, or order details)
        if has_order_verb or has_item or has_order_detail or has_self_corr:
            return _done("new_order", "ORDER_FLOW", ["order_signal"])

        # 10. Short question without bakery context -> FAST_INQUIRY if menu/delivery phrasing, else CHITCHAT
        if "?" in raw or "؟" in raw:
            return _done("price_or_delivery_inquiry", "FAST_INQUIRY", ["general_question"], 0.75)

        return _done("out_of_scope_or_chitchat", "CHITCHAT_REPLY", ["default_chitchat"], 0.75)
