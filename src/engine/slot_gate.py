"""Deterministic order-completeness gate, zone prompt rendering, and customer echo summary."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Literal

from pydantic import BaseModel, Field

from contracts.schemas import (
    CAKE_INSCRIPTION_NONE,
    DeliveryZone,
    MatchedOrderLine,
    MenuCatalogItem,
    OrderAwaitingSlot,
    OrderDraft,
    OvenSlotCheckResult,
    PricingBreakdown,
)
from src.engine.display import format_hours_ar, format_slot_display
from src.engine.menu_matcher import normalize_arabic

SlotGateAction = Literal[
    "UNSUPPORTED_ZONE",
    "ASK_SLOT",
    "NEEDS_CUSTOMER_CONFIRMATION",
    "READY_FOR_OWNER_HITL",
]


class SlotGateDecision(BaseModel):
    """Pure deterministic output of `evaluate_slot_gate`."""

    action: SlotGateAction
    target_slot: OrderAwaitingSlot | None = None
    missing_slots: list[str] = Field(default_factory=list)
    message: str = ""
    lang: Literal["ar", "en"] = "ar"
    ask_count: int = 0
    supported_areas: list[str] = Field(default_factory=list)
    rejected_zone_query: str | None = None
    summary_hash: str | None = None


_CONTRAST_OR_EDIT_RE = re.compile(
    r"(?:(?<!\S)(?:بس|لكن|غير|بدل|عدل|تعديل|لا|لأ|لاء|مش|مو)(?!\S)"
    r"|\b(?:but|however|change|edit|make\s+it|actually|instead|wait|except|no|not)\b)",
    re.IGNORECASE,
)

_PURE_CONFIRM_AR_TOKENS: frozenset[str] = frozenset(
    {
        "اه",
        "ايوه",
        "نعم",
        "تمام",
        "اكد",
        "اكده",
        "اكدو",
        "تاكيد",
        "موافق",
        "موافقه",
        "صح",
        "صحيح",
        "ماشي",
        "اوك",
        "اوكي",
        "ممتاز",
        "مضبوط",
        "مزبوط",
        "اعتمد",
        "اعتماد",
        "ارسل",
        "ارسله",
        "ارسلو",
        "ابعت",
        "ابعته",
        "ابعتو",
        "ابعث",
        "ابعثه",
        "ابعثو",
        "ارفع",
        "ارفعه",
        "ارفعو",
        "ارفعوه",
        "يس",
        "طيب",
        "حاضر",
    }
)
_PURE_CONFIRM_AR_POLITE: frozenset[str] = frozenset(
    {"لو", "سمحت", "سمحتي", "شكرا", "يعطيك", "العافيه", "الطلب", "يلا", "خلص", "بليز", "please"}
)
_PURE_CONFIRM_EN_PHRASES: frozenset[str] = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "confirm",
        "confirmed",
        "ok",
        "okay",
        "looks good",
        "all good",
        "sounds good",
        "go ahead",
        "proceed",
        "correct",
        "right",
        "perfect",
        "sure",
        "yes please",
        "send it",
        "yes confirm",
        "ok confirm",
        "confirm please",
        "looks good confirm",
    }
)


def supported_delivery_zones(zones: list[DeliveryZone]) -> list[DeliveryZone]:
    """Return all active delivery zones (excluding kitchen pickup)."""
    return [z for z in zones if z.available and z.zone_id != "PICKUP"]


def format_supported_areas(zones: list[DeliveryZone], lang: Literal["ar", "en"]) -> list[str]:
    """Return formatted display names of supported delivery zones in `lang`."""
    return [z.name_en if lang == "en" else z.name_ar for z in supported_delivery_zones(zones)]


def is_slot_filled(draft: OrderDraft, slot: str) -> bool:
    """Return True if the canonical `slot` is already populated in `draft`."""
    if slot == "item":
        return bool(draft.items)
    if slot == "item_disambiguation":
        return bool(draft.items) or not bool(draft.ambiguous_item_query)
    if slot == "quantity":
        return (
            bool(draft.items)
            and bool(draft.quantity_explicit)
            and all(bool(it.quantity_explicit) for it in draft.items)
        )
    if slot == "requested_datetime":
        if draft.datetime_issue:
            return False
        return bool(draft.requested_datetime or draft.requested_date_raw)
    if slot == "fulfillment_method":
        return draft.fulfillment_method in {"delivery", "pickup"}
    if slot == "delivery_zone":
        if draft.fulfillment_method == "pickup":
            return True
        return bool((draft.delivery_zone or "").strip()) and not bool(draft.rejected_zone_query)
    if slot == "delivery_address":
        if draft.fulfillment_method == "pickup":
            return True
        return bool((draft.delivery_address or "").strip())
    if slot == "customer_name":
        return draft.has_valid_customer_name()
    if slot == "cake_inscription":
        if not draft.requires_cake_inscription():
            return True
        return bool((draft.cake_inscription or "").strip())
    return False


def assert_slot_not_filled(draft: OrderDraft, slot: str) -> None:
    """Invariant guard: the deterministic gate must NEVER prompt for an already-filled slot."""
    if is_slot_filled(draft, slot):
        raise ValueError(
            f"SlotGate invariant violation: cannot prompt for already-filled slot '{slot}'"
        )


def compute_order_summary_hash(
    draft: OrderDraft,
    pricing: PricingBreakdown,
    resolved_slot_start: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest over canonicalized order fields and quoted totals."""
    effective_dt = (
        draft.requested_datetime
        or resolved_slot_start
        or " ".join(x for x in (draft.requested_date_raw, draft.requested_time_raw) if x)
    )
    payload = {
        "items": [
            {
                "sku": it.sku,
                "quantity": float(it.quantity),
                "servings": it.servings,
                "custom_inscription": (
                    None
                    if it.custom_inscription == CAKE_INSCRIPTION_NONE
                    else it.custom_inscription
                ),
            }
            for it in draft.items
        ],
        "cake_inscription": draft.cake_inscription if draft.requires_cake_inscription() else None,
        "fulfillment_method": draft.fulfillment_method,
        "zone_id": draft.zone_id or draft.delivery_zone_id,
        "delivery_zone": draft.delivery_zone,
        "delivery_address": (draft.delivery_address or "").strip() or None,
        "requested_datetime": effective_dt,
        "customer_name": (draft.customer_name or "").strip(),
        "pricing": {
            "subtotal_jod": round(float(pricing.subtotal_jod), 3),
            "delivery_fee_jod": round(float(pricing.delivery_fee_jod), 3),
            "total_jod": round(float(pricing.total_jod), 3),
            "deposit_required_jod": round(float(pricing.deposit_required_jod), 3),
            "discount_applied_jod": round(float(pricing.discount_applied_jod), 3),
        },
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def is_pure_customer_confirmation(
    raw_text: str,
    *,
    has_extracted_edits: bool,
) -> bool:
    """True only for unambiguous customer confirmation with zero field edits or contrasts."""
    if has_extracted_edits:
        return False
    text = (raw_text or "").strip()
    if not text:
        return False
    if _CONTRAST_OR_EDIT_RE.search(normalize_arabic(text)) or _CONTRAST_OR_EDIT_RE.search(
        text.lower()
    ):
        return False

    low_clean = re.sub(r"[^\w\s]", " ", text.lower())
    low_clean = re.sub(r"\s+", " ", low_clean).strip()
    if low_clean in _PURE_CONFIRM_EN_PHRASES:
        return True

    norm = normalize_arabic(text)
    tokens = [tok for tok in norm.split() if tok]
    if not tokens or len(tokens) > 5:
        return False

    has_confirm_tok = any(tok in _PURE_CONFIRM_AR_TOKENS for tok in tokens)
    all_allowed = all(
        tok in _PURE_CONFIRM_AR_TOKENS or tok in _PURE_CONFIRM_AR_POLITE for tok in tokens
    )
    return has_confirm_tok and all_allowed


def render_unsupported_zone_message(
    raw_zone: str,
    zones: list[DeliveryZone],
    *,
    lang: Literal["ar", "en"],
    ask_count: int = 0,
) -> str:
    """Render an explicit unsupported-area message listing every active zone from `zones`."""
    areas = format_supported_areas(zones, lang)
    if lang == "en":
        areas_str = ", ".join(areas)
        if ask_count >= 1:
            return (
                f"We still cannot deliver to {raw_zone}. Please pick one of our supported areas "
                f"({areas_str}), or reply 'pickup' for free pickup from Tabarbour."
            )
        return (
            f"Sorry, delivery to {raw_zone} is currently unavailable. We only deliver to: {areas_str}. "
            "Which area works for you, or would you prefer free pickup from Tabarbour?"
        )

    areas_str = "، ".join(areas)
    if ask_count >= 1:
        return (
            f"للتذكير، التوصيل إلى {raw_zone} غير متوفر حالياً. "
            f"مناطق التوصيل المتاحة: {areas_str}. "
            "أو اكتب «استلام» للاستلام المجاني من طبربور."
        )
    return (
        f"نعتذر، التوصيل إلى {raw_zone} غير متوفر حالياً. "
        f"مناطق التوصيل عندنا: {areas_str}. "
        "أي منطقة بتناسبك، أو بتحب الاستلام المجاني من المطبخ في طبربور؟"
    )


def render_slot_question(
    slot: str,
    *,
    lang: Literal["ar", "en"],
    ask_count: int = 0,
    draft: OrderDraft | None = None,
    ambiguous_candidates: list[MenuCatalogItem] | None = None,
    supported_zones: list[DeliveryZone] | None = None,
) -> str:
    """Render strictly ONE concise question for a single missing slot (with repeat rephrasing)."""
    if slot == "item_disambiguation":
        cands: list[tuple[str, float]] = []
        if ambiguous_candidates:
            cands = [
                (c.name_en if lang == "en" else c.name_ar, float(c.price_jod))
                for c in ambiguous_candidates[:4]
            ]
        elif draft and draft.ambiguous_candidates:
            cands = [
                (
                    str(c.get("name_en" if lang == "en" else "name_ar") or ""),
                    float(c.get("price_jod") or 0.0),
                )
                for c in draft.ambiguous_candidates[:4]
            ]
        q_label = (draft.ambiguous_item_query if draft else None) or ""
        if lang == "en":
            opts = "\n".join(f"• {name} — {price:.2f} JOD" for name, price in cands)
            header = (
                f"Please pick one specific option for \"{q_label}\":"
                if ask_count >= 1
                else f"Several menu options match \"{q_label}\":"
            )
            tail = "Which exact item would you like?"
            return f"{header}\n\n{opts}\n\n{tail}".strip() if opts else tail
        opts = "\n".join(f"• {name} — {price:.2f} د.أ" for name, price in cands)
        header = (
            "الرجاء اختيار اسم الصنف المحدد من القائمة:"
            if ask_count >= 1
            else "في أكتر من خيار مطابق:"
        )
        tail = "أي صنف تحديداً بتحب تختار؟"
        return f"{header}\n\n{opts}\n\n{tail}".strip() if opts else tail

    if slot == "item":
        if lang == "en":
            return (
                "Please share the exact item name from our menu (for example: Belgian Chocolate Cake or Kunafa)."
                if ask_count >= 1
                else "Which bakery item would you like to order?"
            )
        return (
            "ممكن تكتب اسم الصنف المطلوب تحديداً (مثل: كيكة شوكولاتة أو كنافة ناعمة)؟"
            if ask_count >= 1
            else "شو الصنف اللي بتحب تطلبه اليوم؟"
        )

    if slot == "quantity":
        item_label = ""
        if draft and draft.items:
            it = draft.items[-1]
            item_label = it.name_en if lang == "en" else it.name_ar
        if lang == "en":
            if ask_count >= 1:
                return "Please send the quantity as a number (for example: 1 or 2)."
            return (
                f"How many of {item_label} would you like?"
                if item_label
                else "What quantity would you like?"
            )
        if ask_count >= 1:
            return "يرجى تحديد الكمية برقم واضح (مثلاً: 1 أو 2)."
        return f"كم الكمية المطلوبة من {item_label}؟" if item_label else "كم الكمية المطلوبة؟"

    if slot == "requested_datetime":
        if lang == "en":
            return (
                "Please specify the delivery/pickup day and hour (e.g., tomorrow at 5pm)."
                if ask_count >= 1
                else "What date and time would you like your order ready?"
            )
        return (
            "ممكن تحددلنا اليوم والساعة بالضبط (مثلاً: بكرا الساعة 5 العصر)؟"
            if ask_count >= 1
            else "أي يوم وساعة بتحب تكون الطلبية جاهزة؟"
        )

    if slot == "fulfillment_method":
        if lang == "en":
            return (
                "Please reply with either 'delivery' or 'pickup' (free pickup from Tabarbour)."
                if ask_count >= 1
                else "Would you prefer delivery or free pickup from our Tabarbour kitchen?"
            )
        return (
            "الرجاء اختيار طريقة التسليم: «توصيل» أو «استلام» من المطبخ في طبربور."
            if ask_count >= 1
            else "بتحب يكون التسليم توصيل ولا استلام مجاني من المطبخ في طبربور؟"
        )

    if slot == "delivery_zone":
        areas = format_supported_areas(supported_zones or [], lang)
        areas_hint = (", " if lang == "en" else "، ").join(areas[:6])
        if lang == "en":
            if ask_count >= 1 and areas_hint:
                return f"Please choose a supported delivery area (e.g., {areas_hint}), or reply 'pickup'."
            return "Which area should we deliver to?"
        if ask_count >= 1 and areas_hint:
            return f"يرجى تحديد منطقة التوصيل المتاحة (مثل: {areas_hint}) أو كتابة «استلام»."
        return "لأي منطقة بتحب التوصيل؟"

    if slot == "delivery_address":
        zone_lbl = draft.delivery_zone if (draft and draft.delivery_zone) else ""
        if lang == "en":
            if ask_count >= 1:
                return "Please share your street name and building number (or a nearby landmark)."
            return (
                f"What is your street and building address in {zone_lbl}?"
                if zone_lbl
                else "What is your street and building address?"
            )
        if ask_count >= 1:
            return "ممكن تكتب اسم الشارع ورقم العمارة أو أقرب معلم واضح؟"
        return (
            f"شو تفاصيل العنوان في {zone_lbl} (الشارع ورقم العمارة)؟"
            if zone_lbl
            else "شو تفاصيل العنوان (الشارع ورقم العمارة)؟"
        )

    if slot == "customer_name":
        if lang == "en":
            return (
                "Please reply with your full or first name for the order."
                if ask_count >= 1
                else "May I have your name for the order?"
            )
        return (
            "ممكن تكتبلنا اسمك لتسجيله على الطلبية؟"
            if ask_count >= 1
            else "ممكن اسمك الكريم لتسجيل الطلبية؟"
        )

    if slot == "cake_inscription":
        if lang == "en":
            return (
                "Please send the text to write on the cake, or reply 'no writing' to skip."
                if ask_count >= 1
                else "Would you like any writing on the cake? (Reply with the message, or 'no writing')"
            )
        return (
            "شو بتحب نكتب على الكيكة، أو اكتب «بدون كتابة» إذا ما بدك نص؟"
            if ask_count >= 1
            else "بتحب نكتب عبارة معينة على الكيكة؟ (اكتب العبارة أو «بدون كتابة»)"
        )

    return render_confirmation_reprompt(lang)


def render_confirmation_reprompt(lang: Literal["ar", "en"]) -> str:
    """Short reminder when awaiting customer echo confirmation."""
    if lang == "en":
        return "Please reply 'confirm' to send this order to the owner, or tell me what you'd like to change."
    return "يرجى الرد بـ «تأكيد» لإرسال الطلب للمالك للمراجعة، أو أخبرنا بأي تعديل تريده."


def render_customer_echo_summary(
    draft: OrderDraft,
    lines: list[MatchedOrderLine],
    pricing: PricingBreakdown,
    *,
    lang: Literal["ar", "en"],
    oven_slot: OvenSlotCheckResult | None = None,
    zone: DeliveryZone | None = None,
    extra_notes: list[str] | None = None,
) -> str:
    """Render the deterministic 'here is what we understood from you' confirmation summary."""
    raw_dt = " ".join(x for x in (draft.requested_date_raw, draft.requested_time_raw) if x).strip()
    fallback_slot = (
        (oven_slot.customer_requested_at if oven_slot and oven_slot.customer_requested_at else None)
        or (oven_slot.requested_slot_start if oven_slot else None)
        or str(draft.requested_datetime or "")
    )
    is_default_time_assumed = bool(
        draft.requested_date_raw
        and not draft.requested_time_raw
        and not any(
            kw in (draft.requested_date_raw or "")
            for kw in ("هلا", "هلق", "فورا", "الان", "now", "asap")
        )
    )

    if lang == "en":
        blocks: list[str] = ["Here is your order summary:"]
        item_lines = [f"{ln.quantity:g} × {ln.name_en} — {ln.line_total_jod:.2f} JOD" for ln in lines]
        if draft.requires_cake_inscription():
            insc_txt = (
                "No writing"
                if (draft.cake_inscription or "").strip() == CAKE_INSCRIPTION_NONE
                else str(draft.cake_inscription or "")
            )
            item_lines.append(f"Cake writing: {insc_txt}")
        blocks.append("\n".join(item_lines))

        dt_txt = format_slot_display(fallback_slot, lang="en") if fallback_slot else raw_dt
        if is_slot_blocking(oven_slot) and oven_slot is not None:
            if not oven_slot.lead_time_ok:
                if (oven_slot.conflict_reason or "").startswith("Requested time has already passed"):
                    timing = f"Requested time: {dt_txt} — this time today has already passed"
                else:
                    hours_en = int(round(oven_slot.min_lead_hours_required))
                    timing = (
                        f"Requested time: {dt_txt} — unavailable "
                        f"(needs at least {hours_en}h prep time)"
                    )
            elif not str(oven_slot.requested_slot_start or "").strip():
                timing = "Requested time: missing or invalid — please send a valid date/time"
            elif oven_slot.conflict_reason and oven_slot.available:
                timing = f"Requested time: {dt_txt} — unavailable ({oven_slot.conflict_reason})"
            else:
                timing = f"Requested time: {dt_txt} — oven schedule is full at this time"
            alts = [
                format_slot_display(str(s.get("slot_start") or ""), lang="en")
                for s in oven_slot.suggested_slots[:3]
                if s.get("slot_start")
            ]
            if alts:
                timing += "\nAlternative available times:\n" + "\n".join(
                    f"{idx}) {alt}" for idx, alt in enumerate(alts, 1)
                )
        else:
            timing = f"Time: {dt_txt}"
            if is_default_time_assumed:
                timing += " (default afternoon slot — tell me if you prefer another hour)"
        blocks.append(timing)

        if draft.fulfillment_method == "pickup":
            fulfillment = "Pickup from the Tabarbour kitchen"
        else:
            zone_name = zone.name_en if zone else (draft.delivery_zone or "Delivery")
            fulfillment = f"Delivery to {zone_name} — {pricing.delivery_fee_jod:.2f} JOD"
            if draft.delivery_address:
                fulfillment += f"\nAddress: {draft.delivery_address}"
        blocks.append(fulfillment)

        if draft.customer_name:
            blocks.append(f"Name: {draft.customer_name}")
        total_block = f"Total: {pricing.total_jod:.2f} JOD"
        if pricing.deposit_required_jod > 0:
            total_block += f"\nDeposit on approval: {pricing.deposit_required_jod:.2f} JOD"
        blocks.append(total_block)

        for note in extra_notes or []:
            if note:
                blocks.append(note)
        if is_slot_blocking(oven_slot):
            if is_soft_capacity_conflict(oven_slot):
                blocks.append(
                    "Please pick one of the available alternative times first "
                    '(for example, reply "first" or send a new date/time). '
                    'If you still want to proceed, reply "confirm" to submit it as an exception '
                    "for owner review (the owner may reject it or suggest another time)."
                )
            else:
                blocks.append(
                    "I cannot send this order to the owner with an unavailable time. "
                    'Please choose one of the alternative available times (for example, reply "first") '
                    "or send a new valid date/time to continue."
                )
        else:
            blocks.append(
                "If everything looks right, reply \"confirm\" and I'll send it to the owner."
            )
        return "\n\n".join(blocks)

    blocks = ["هذا ملخص طلبك:"]
    item_lines = [f"{ln.quantity:g} × {ln.name_ar} — {ln.line_total_jod:.2f} د.أ" for ln in lines]
    if draft.requires_cake_inscription():
        insc_txt = (
            "بدون كتابة"
            if (draft.cake_inscription or "").strip() == CAKE_INSCRIPTION_NONE
            else str(draft.cake_inscription or "")
        )
        item_lines.append(f"الكتابة على الكيكة: {insc_txt}")
    blocks.append("\n".join(item_lines))

    dt_txt = format_slot_display(fallback_slot, lang="ar") if fallback_slot else raw_dt
    if is_slot_blocking(oven_slot) and oven_slot is not None:
        if not oven_slot.lead_time_ok:
            if (oven_slot.conflict_reason or "").startswith("Requested time has already passed"):
                timing = f"الموعد المطلوب: {dt_txt} — هذا الوقت اليوم قد مضى"
            else:
                hours_txt = format_hours_ar(oven_slot.min_lead_hours_required)
                timing = (
                    f"الموعد المطلوب: {dt_txt} — غير متاح حالياً "
                    f"(التحضير يحتاج {hours_txt} على الأقل)"
                )
        elif not str(oven_slot.requested_slot_start or "").strip():
            timing = "الموعد المطلوب: غير محدد أو غير صالح — أرسل موعداً صالحاً"
        elif oven_slot.conflict_reason and oven_slot.available:
            timing = f"الموعد المطلوب: {dt_txt} — غير متاح حالياً ({oven_slot.conflict_reason})"
        else:
            timing = f"الموعد المطلوب: {dt_txt} — جدول الفرن مشغول بهذا الوقت"
        alts = [
            format_slot_display(str(s.get("slot_start") or ""), lang="ar")
            for s in oven_slot.suggested_slots[:3]
            if s.get("slot_start")
        ]
        if alts:
            timing += "\nالمواعيد البديلة المتاحة:\n" + "\n".join(
                f"{idx}) {alt}" for idx, alt in enumerate(alts, 1)
            )
    else:
        timing = f"الموعد: {dt_txt}"
        if is_default_time_assumed:
            timing += " (وقت افتراضي — خبرنا إذا بتحب ساعة ثانية)"
    blocks.append(timing)

    if draft.fulfillment_method == "pickup":
        fulfillment = "الاستلام من المطبخ في طبربور"
    else:
        zone_name = zone.name_ar if zone else (draft.delivery_zone or "توصيل")
        fulfillment = f"التوصيل إلى {zone_name} — {pricing.delivery_fee_jod:.2f} د.أ"
        if draft.delivery_address:
            fulfillment += f"\nالعنوان: {draft.delivery_address}"
    blocks.append(fulfillment)

    if draft.customer_name:
        blocks.append(f"الاسم: {draft.customer_name}")
    total_block = f"المجموع: {pricing.total_jod:.2f} د.أ"
    if pricing.deposit_required_jod > 0:
        total_block += f"\nالعربون عند الموافقة: {pricing.deposit_required_jod:.2f} د.أ"
    blocks.append(total_block)

    for note in extra_notes or []:
        if note:
            blocks.append(note)
    if is_slot_blocking(oven_slot):
        if is_soft_capacity_conflict(oven_slot):
            blocks.append(
                "يفضّل اختيار أحد المواعيد البديلة المتاحة أولاً (مثلاً اكتب «الأول» أو أرسل موعداً جديداً). "
                "إذا أردت، اكتب «تأكيد» لرفع الطلب كطلب استثنائي لمراجعة المالك (قد يرفض أو يقترح وقتاً آخر)."
            )
        else:
            blocks.append(
                "لا يمكن إرسال الطلب للمالك بهذا الموعد غير المتاح. "
                "اختر أحد المواعيد البديلة المتاحة (مثلاً اكتب «الأول») أو أرسل موعداً جديداً متاحاً لنكمل."
            )
    else:
        blocks.append("إذا كل شي صحيح، اكتب «تأكيد» وبرفع طلبك للمالك.")
    return "\n\n".join(blocks)


def is_slot_blocking(oven_slot: OvenSlotCheckResult | None) -> bool:
    """Return True when the requested slot is missing, unavailable, too soon, or conflicted."""
    if oven_slot is None:
        return False
    return (
        not str(oven_slot.requested_slot_start or "").strip()
        or not oven_slot.available
        or not oven_slot.lead_time_ok
        or bool(oven_slot.conflict_reason)
    )


def is_soft_capacity_conflict(oven_slot: OvenSlotCheckResult | None) -> bool:
    """True when the ONLY problem with a valid slot is oven capacity being busy/full.

    Soft capacity conflicts may be escalated as an explicit exception for owner review
    after customer confirmation (and overridden explicitly by the owner). Missing, past,
    or short lead-time slots remain hard-blocked on the customer side.
    """
    if oven_slot is None:
        return False
    return (
        bool(str(oven_slot.requested_slot_start or "").strip())
        and not oven_slot.available
        and bool(oven_slot.lead_time_ok)
    )


def evaluate_slot_gate(
    *,
    draft: OrderDraft,
    supported_zones: list[DeliveryZone],
    lang: Literal["ar", "en"],
    current_summary_hash: str | None = None,
    ambiguous_candidates: list[MenuCatalogItem] | None = None,
    forced_target_slot: str | None = None,
    oven_slot: OvenSlotCheckResult | None = None,
) -> SlotGateDecision:
    """Pure deterministic completeness gate deciding the exact next state and single question."""
    if forced_target_slot is not None:
        assert_slot_not_filled(draft, forced_target_slot)

    areas = format_supported_areas(supported_zones, lang)

    if draft.rejected_zone_query and draft.fulfillment_method != "pickup":
        ask_count = int(draft.slot_ask_counts.get("delivery_zone", 0))
        msg = render_unsupported_zone_message(
            draft.rejected_zone_query,
            supported_zones,
            lang=lang,
            ask_count=ask_count,
        )
        return SlotGateDecision(
            action="UNSUPPORTED_ZONE",
            target_slot="delivery_zone",
            missing_slots=[
                "delivery_zone",
                *[s for s in draft.missing_slots() if s != "delivery_zone"],
            ],
            message=msg,
            lang=lang,
            ask_count=ask_count,
            supported_areas=areas,
            rejected_zone_query=draft.rejected_zone_query,
        )

    missing = draft.missing_slots()
    if missing:
        target = missing[0]
        assert_slot_not_filled(draft, target)
        ask_count = int(draft.slot_ask_counts.get(target, 0))
        msg = render_slot_question(
            target,
            lang=lang,
            ask_count=ask_count,
            draft=draft,
            ambiguous_candidates=ambiguous_candidates,
            supported_zones=supported_zones,
        )
        return SlotGateDecision(
            action="ASK_SLOT",
            target_slot=target,  # type: ignore[arg-type]
            missing_slots=missing,
            message=msg,
            lang=lang,
            ask_count=ask_count,
            supported_areas=areas,
        )

    if is_slot_blocking(oven_slot) and not (
        is_soft_capacity_conflict(oven_slot)
        and draft.customer_confirmed
        and (current_summary_hash is None or draft.summary_hash == current_summary_hash)
    ):
        ask_count = int(draft.slot_ask_counts.get("requested_datetime", 0))
        if is_soft_capacity_conflict(oven_slot):
            blocked_msg = (
                "Please pick one of the available alternative times first "
                '(for example, reply "first" or send a new date/time). '
                'Or reply "confirm" to submit it as an exception for owner review '
                "(the owner may reject it or suggest another time)."
                if lang == "en"
                else "يفضّل اختيار أحد المواعيد البديلة المتاحة أولاً (مثلاً اكتب «الأول» أو أرسل موعداً جديداً). "
                "إذا أردت، اكتب «تأكيد» لرفع الطلب كطلب استثنائي لمراجعة المالك (قد يرفض أو يقترح وقتاً آخر)."
            )
        else:
            blocked_msg = (
                "I cannot send this order to the owner with an unavailable time. "
                'Please choose one of the alternative available times (for example, reply "first") '
                "or send a new valid date/time."
                if lang == "en"
                else "لا يمكن إرسال الطلب للمالك بهذا الموعد غير المتاح. "
                "اختر أحد المواعيد البديلة المتاحة (مثلاً اكتب «الأول») أو أرسل موعداً جديداً متاحاً."
            )
        return SlotGateDecision(
            action="NEEDS_CUSTOMER_CONFIRMATION",
            target_slot="requested_datetime",
            missing_slots=[],
            message=blocked_msg,
            lang=lang,
            ask_count=ask_count,
            supported_areas=areas,
            summary_hash=current_summary_hash,
        )

    hash_matches = current_summary_hash is None or draft.summary_hash == current_summary_hash
    if not draft.customer_confirmed or not hash_matches:
        ask_count = int(draft.slot_ask_counts.get("customer_confirmation", 0))
        return SlotGateDecision(
            action="NEEDS_CUSTOMER_CONFIRMATION",
            target_slot="customer_confirmation",
            missing_slots=[],
            message=render_confirmation_reprompt(lang),
            lang=lang,
            ask_count=ask_count,
            supported_areas=areas,
            summary_hash=current_summary_hash,
        )

    return SlotGateDecision(
        action="READY_FOR_OWNER_HITL",
        target_slot="ready_for_hitl",
        missing_slots=[],
        message="",
        lang=lang,
        supported_areas=areas,
        summary_hash=current_summary_hash or draft.summary_hash,
    )
