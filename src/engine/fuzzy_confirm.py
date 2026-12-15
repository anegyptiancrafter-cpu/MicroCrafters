"""Deterministic two-turn 'Did you mean...?' item confirmation state machine.

Zero LLM calls, tenant-scoped via AuditLedger runtime KV + explicit `tenant_id` check,
TTL-bounded (900s default), supports compound replies (affirmative/selection + modifiers),
and always evicted on commands, pivots, or terminal decisions.
"""

from __future__ import annotations

import contextlib
import json
import re
import time
from typing import Any, Literal

from pydantic import BaseModel

from src.audit.ledger import AuditLedger
from src.engine.menu_matcher import (
    ARABIC_DIGITS,
    FuzzyMenuMatchResult,
    MenuMatcher,
    PendingItemConfirmation,
    normalize_arabic_for_matching,
)
from src.engine.scheduler import extract_date_from_text, extract_time_from_text

PENDING_CONFIRM_TTL_SEC = 900

ActionKind = Literal["confirm", "select_1", "select_2", "reject", "escape"]


class ConfirmationClassification(BaseModel):
    """Structured result of classifying a customer's Turn-2 confirmation reply."""

    action: ActionKind
    remainder_text: str = ""


_AFFIRMATIVE_PHRASES: frozenset[str] = frozenset(
    {
        "نعم",
        "آه",
        "اه",
        "أه",
        "ايوه",
        "أيوة",
        "ايوة",
        "ايوا",
        "اي",
        "ايه",
        "أجل",
        "اجل",
        "صح",
        "تمام",
        "مزبوط",
        "مظبوط",
        "هيك",
        "بزبط",
        "يب",
        "يس",
        "yes",
        "ok",
        "اوك",
        "اوكي",
        "ماشي",
        "نعم هذا",
        "اه هو",
        "اه هذا",
        "ايوه هو",
        "بالضبط",
        "بالظبط",
        "موافق",
    }
)
_AFFIRMATIVE_NORM: frozenset[str] = frozenset(
    normalize_arabic_for_matching(p) for p in _AFFIRMATIVE_PHRASES
)

# Leading single/multi-word affirmative tokens allowed in compound replies (longest first)
_COMPOUND_AFFIRMATIVE_TOKENS: tuple[str, ...] = tuple(
    sorted(
        {
            normalize_arabic_for_matching(p)
            for p in (
                "نعم هذا",
                "ايوه هو",
                "اه هذا",
                "اه هو",
                "بالضبط",
                "بالظبط",
                "مزبوط",
                "مظبوط",
                "موافق",
                "ايوه",
                "ايوا",
                "تمام",
                "ماشي",
                "اوكي",
                "بزبط",
                "نعم",
                "اجل",
                "ايه",
                "اوك",
                "هيك",
                "yes",
                "صح",
                "اه",
                "اي",
                "يب",
                "يس",
                "ok",
            )
        },
        key=len,
        reverse=True,
    )
)

_NEGATIVE_PHRASES: frozenset[str] = frozenset(
    {
        "لا",
        "لأ",
        "لاء",
        "لا مش هذا",
        "مش هذا",
        "مو هذا",
        "مش هو",
        "مو هو",
        "مش هيك",
        "مو هيك",
        "غلط",
        "لا غلط",
        "غيره",
        "لا غيره",
        "بطلت",
        "الغيه",
        "الغي",
        "كنسل",
        "no",
        "nope",
    }
)
_NEGATIVE_NORM: frozenset[str] = frozenset(
    normalize_arabic_for_matching(p) for p in _NEGATIVE_PHRASES
)

# Guard A: explicit retraction / item-rejection cues inside a compound remainder
_REJECTION_CUE_PHRASES: tuple[str, ...] = (
    "مش هذا",
    "مو هذا",
    "مش هو",
    "مو هو",
    "مش هيك",
    "مو هيك",
    "مش هاد",
    "مو هاد",
    "لا غلط",
    "لا غيره",
    "غيره",
    "غلط",
    "بطلت",
    "الغيه",
    "الغي",
    "كنسل",
    "cancel",
)
_REJECTION_CUE_TOKENS: frozenset[str] = frozenset({"لا", "لأ", "لاء", "no", "nope"})

_CHOICE_1_WORDS: tuple[str, ...] = ("الاول", "اول", "الأول", "أول", "first", "one")
_CHOICE_2_WORDS: tuple[str, ...] = ("الثاني", "الثانى", "التاني", "ثاني", "تاني", "second", "two")
_CHOICE_1: frozenset[str] = frozenset(
    {"1", *(normalize_arabic_for_matching(w) for w in _CHOICE_1_WORDS)}
)
_CHOICE_2: frozenset[str] = frozenset(
    {"2", *(normalize_arabic_for_matching(w) for w in _CHOICE_2_WORDS)}
)

_CONNECTOR_WORDS: frozenset[str] = frozenset(
    {
        normalize_arabic_for_matching(w)
        for w in (
            "بس",
            "لكن",
            "و",
            "خليها",
            "خليهم",
            "خليه",
            "اعملها",
            "اعملهم",
            "اعمله",
            "بدي",
            "بدنا",
            "عايز",
            "عاوز",
            "ابغاها",
            "ابغى",
            "يا ريت",
            "ياريت",
            "لو سمحت",
        )
    }
)

_WORD_QTY_MAP: dict[str, float] = {
    "نص": 0.5,
    "نصف": 0.5,
    "ربع": 0.25,
    "واحد": 1.0,
    "واحده": 1.0,
    "اثنين": 2.0,
    "اتنين": 2.0,
    "ثنتين": 2.0,
    "تلاته": 3.0,
    "ثلاثه": 3.0,
    "تلات": 3.0,
    "ثلاث": 3.0,
    "اربعه": 4.0,
    "اربع": 4.0,
    "خمسه": 5.0,
    "خمس": 5.0,
}

_DUAL_QTY_UNITS: dict[str, tuple[float, str]] = {
    "صينيتين": (2.0, "صينية"),
    "علبتين": (2.0, "علبة"),
    "حبتين": (2.0, "حبة"),
    "قطعتين": (2.0, "قطعة"),
    "كيلوين": (2.0, "كيلو"),
    "بوكسين": (2.0, "بوكس"),
}

_UNIT_MAP: list[tuple[str, str]] = [
    ("كيلو", "كيلو"),
    ("كيلوغرام", "كيلو"),
    ("كيلوجرام", "كيلو"),
    ("كغ", "كيلو"),
    ("صينيه", "صينية"),
    ("صواني", "صينية"),
    ("بوكس", "بوكس"),
    ("علبه", "علبة"),
    ("قطعه", "قطعة"),
    ("حبه", "حبة"),
    ("دسته", "دستة"),
    ("قالب", "قالب"),
]

_PICKUP_MARKERS: tuple[str, ...] = (
    "استلام",
    "pickup",
    "من المطبخ",
    "من الفرع",
    "من المحل",
    "على المحل",
    "علي المحل",
    "باخده من المحل",
    "باخذها من المحل",
    "اخدها من المحل",
    "استلمه من",
)
_DELIVERY_MARKERS: tuple[str, ...] = ("توصيل", "دليفري", "ديليفري", "delivery")

_MODIFIER_TIME_MARKERS: tuple[str, ...] = (
    "بكره",
    "بكرا",
    "غدا",
    "اليوم",
    "بعد بكره",
    "بعد بكرا",
    "الساعه",
    "ساعه",
    "العصر",
    "المسا",
    "المساء",
    "الظهر",
    "الصبح",
    "الصباح",
    "الليل",
)
_MODIFIER_NOTE_MARKERS: tuple[str, ...] = (
    "الاسم",
    "اسمي",
    "رقمي",
    "هاتفي",
    "تلفوني",
    "العنوان",
    "عنواني",
    "بدون",
    "مع",
    "زياده",
    "اضافه",
    "ملاحظه",
    "اكتب",
    "اكتبوا",
    "خالي",
    "شقه",
    "عماره",
    "شارع",
)
_QUESTION_NOISE_MARKERS: tuple[str, ...] = (
    "وين موقع",
    "فين موقع",
    "شو اخبار",
    "كيف الحال",
    "كم ساعه بتفتحوا",
    "متي بتفتحوا",
    "ساعات العمل",
    "ارقامكم",
    "موقع المحل",
    "الطقس",
)


def pending_confirm_key(thread_id: str) -> str:
    return f"pending_item_confirm:{thread_id}"


def _active_tenant_id() -> str | None:
    from src.tenancy import current_tenant

    return current_tenant()


def save_pending_confirmation(
    ledger: AuditLedger,
    pending: PendingItemConfirmation,
) -> None:
    """Persist pending confirmation scoped to active tenant & thread."""
    key = pending_confirm_key(pending.thread_id)
    payload = pending.model_copy(
        update={
            "tenant_id": pending.tenant_id if pending.tenant_id is not None else _active_tenant_id()
        }
    )
    ledger.set_runtime_kv(key, payload.model_dump_json())


def load_pending_confirmation(
    ledger: AuditLedger,
    thread_id: str,
    *,
    now_epoch: float | None = None,
) -> PendingItemConfirmation | None:
    """Load non-expired, tenant-matching confirmation state (evicts on TTL/mismatch)."""
    key = pending_confirm_key(thread_id)
    raw = ledger.get_runtime_kv(key)
    if not raw:
        return None
    try:
        pending = PendingItemConfirmation.model_validate(json.loads(raw))
    except (ValueError, TypeError):
        ledger.delete_runtime_kv(key)
        return None

    active_tenant = _active_tenant_id()
    if pending.tenant_id != active_tenant:
        return None

    now = now_epoch if now_epoch is not None else time.time()
    if (now - pending.created_at_epoch) > pending.ttl_seconds:
        ledger.delete_runtime_kv(key)
        return None
    return pending


def clear_pending_confirmation(ledger: AuditLedger, thread_id: str) -> None:
    """Evict pending item confirmation safely (idempotent)."""
    with contextlib.suppress(Exception):
        ledger.delete_runtime_kv(pending_confirm_key(thread_id))


def _normalize_quantity_value(val: float | int | None) -> float | int | None:
    if val is None:
        return None
    fval = float(val)
    if fval.is_integer():
        return int(fval)
    return fval


def preserve_turn_slots(raw_text: str, matcher: MenuMatcher) -> dict[str, Any]:
    """Deterministically extract quantity, unit, fulfillment, zone, and time from an utterance."""
    norm = normalize_arabic_for_matching(raw_text)
    tokens = norm.split()
    qty: float | int | None = None
    unit: str | None = None
    fulfillment: str | None = None
    zone_code: str | None = None
    time_parts: list[str] = []

    # Avoid picking the hour after "الساعة 5" as item quantity
    qty_scan_text = re.sub(
        r"(?:الساعه|ساعه|الساعة|ساعة)\s*[0-9٠-٩]{1,2}(?::[0-9٠-٩]{2})?",
        " ",
        (raw_text or "").translate(ARABIC_DIGITS),
    )
    qty_scan_text = re.sub(r"\b\d{1,2}:\d{2}\b", " ", qty_scan_text)
    # Match decimal or integer quantity (e.g. "1.5 كيلو", "2", "3")
    m_num = re.search(r"\b(\d{1,2}(?:\.\d+)?)\b", qty_scan_text)
    if m_num:
        val = float(m_num.group(1))
        if 0.25 <= val <= 50:
            qty = _normalize_quantity_value(val)

    # Dual forms (e.g., صينيتين / علبتين / كيلوين) imply quantity=2 and their unit
    for tok in tokens:
        if tok in _DUAL_QTY_UNITS:
            d_qty, d_unit = _DUAL_QTY_UNITS[tok]
            if qty is None:
                qty = _normalize_quantity_value(d_qty)
            if unit is None:
                unit = d_unit
            break

    if qty is None:
        for tok in tokens:
            if tok in _WORD_QTY_MAP:
                qty = _normalize_quantity_value(_WORD_QTY_MAP[tok])
                break

    if unit is None:
        for tok in tokens:
            for src, dst in _UNIT_MAP:
                if tok == src:
                    unit = dst
                    break
            if unit:
                break

    if any(m in norm for m in _PICKUP_MARKERS):
        fulfillment = "pickup"
    elif any(m in norm for m in _DELIVERY_MARKERS):
        fulfillment = "delivery"

    zones_hit = matcher.search_zones_for_inquiry(raw_text)
    # Honor pickup only when explicitly requested without a competing delivery zone cue
    if zones_hit and (fulfillment != "pickup" or any(m in norm for m in _DELIVERY_MARKERS)):
        zone_code = zones_hit[0].zone_id
        if fulfillment is None:
            fulfillment = "delivery"

    d_raw = extract_date_from_text(norm, raw_text)
    t_raw = extract_time_from_text(norm, raw_text)
    if d_raw:
        time_parts.append(d_raw)
    if t_raw:
        time_parts.append(t_raw)
    time_text = " ".join(time_parts).strip() or None

    return {
        "preserved_quantity": qty,
        "preserved_unit": unit,
        "preserved_fulfillment": fulfillment,
        "preserved_zone_code": zone_code,
        "preserved_time_text": time_text,
    }


def merge_pending_slots(
    pending: PendingItemConfirmation,
    remainder_text: str,
    matcher: MenuMatcher,
) -> dict[str, Any]:
    """Merge Turn-2 delta modifiers over Turn-1 preserved slots deterministically.

    Invariant: flipping fulfillment to `pickup` clears any stale Turn-1 `zone_code`.
    Setting a Turn-2 `zone_code` forces `fulfillment="delivery"`.
    """
    merged: dict[str, Any] = {
        "quantity": _normalize_quantity_value(pending.preserved_quantity),
        "unit": pending.preserved_unit,
        "fulfillment": pending.preserved_fulfillment,
        "zone_code": pending.preserved_zone_code,
        "time_text": pending.preserved_time_text,
        "extra_note": None,
    }
    if not remainder_text or not remainder_text.strip():
        return merged

    delta = preserve_turn_slots(remainder_text, matcher)
    if delta["preserved_quantity"] is not None:
        merged["quantity"] = delta["preserved_quantity"]
    if delta["preserved_unit"] is not None:
        merged["unit"] = delta["preserved_unit"]

    if delta["preserved_fulfillment"] == "pickup":
        merged["fulfillment"] = "pickup"
        merged["zone_code"] = None
    elif delta["preserved_zone_code"] is not None:
        merged["fulfillment"] = "delivery"
        merged["zone_code"] = delta["preserved_zone_code"]
    elif delta["preserved_fulfillment"] == "delivery":
        merged["fulfillment"] = "delivery"

    if delta["preserved_time_text"] is not None:
        merged["time_text"] = delta["preserved_time_text"]

    # Preserve non-conflicting note snippets (e.g., customer name, address, "بدون سكر")
    rem_norm = normalize_arabic_for_matching(remainder_text)
    if any(m in rem_norm for m in _MODIFIER_NOTE_MARKERS):
        merged["extra_note"] = remainder_text.strip()

    return merged


def build_pending_confirmation(
    *,
    thread_id: str,
    heard_text: str,
    result: FuzzyMenuMatchResult,
    matcher: MenuMatcher,
    now_epoch: float | None = None,
) -> PendingItemConfirmation:
    slots = preserve_turn_slots(heard_text, matcher)
    return PendingItemConfirmation(
        thread_id=thread_id,
        tenant_id=_active_tenant_id(),
        heard_text=(heard_text or "").strip(),
        candidates=result.candidates[:2],
        preserved_quantity=slots["preserved_quantity"],
        preserved_unit=slots["preserved_unit"],
        preserved_fulfillment=slots["preserved_fulfillment"],
        preserved_zone_code=slots["preserved_zone_code"],
        preserved_time_text=slots["preserved_time_text"],
        created_at_epoch=now_epoch if now_epoch is not None else time.time(),
        ttl_seconds=PENDING_CONFIRM_TTL_SEC,
    )


def render_fuzzy_confirmation_prompt(
    pending: PendingItemConfirmation,
    *,
    voice_already_echoed: bool = False,
) -> str:
    """Deterministic Jordanian Arabic 'Did you mean...?' prompt with catalog Decimal price."""
    if len(pending.candidates) >= 2:
        c1, c2 = pending.candidates[0], pending.candidates[1]
        return (
            "قصدك أي صنف من هدول؟\n"
            f"1. **{c1.name_ar}** — {c1.price_jod:.2f} د.أ\n"
            f"2. **{c2.name_ar}** — {c2.price_jod:.2f} د.أ\n"
            "اكتب رقم الصنف (1 أو 2)، وإذا ولا واحد منهم طلبك قول «لا» واكتب طلبك يدوياً."
        )
    cand = pending.candidates[0]
    if voice_already_echoed:
        return (
            f"هل تقصد **{cand.name_ar}** ({cand.price_jod:.2f} د.أ)؟\n"
            "إذا هذا هو طلبك قول «نعم»، وإذا مش هذا طلبك يا ريت تكتب طلبك يدوياً."
        )
    return (
        f"سمعتك قلت: «{pending.heard_text}» — هل تقصد **{cand.name_ar}** ({cand.price_jod:.2f} د.أ)؟\n"
        "إذا هذا هو طلبك قول «نعم»، وإذا مش هذا طلبك يا ريت تكتب طلبك يدوياً."
    )


def render_fuzzy_rejection_reply() -> str:
    return (
        "ولا يهمك! إذا مش هذا طلبك، يا ريت تكتب اسم الصنف والكمية يدوياً "
        "(أو اكتب /menu لعرض القائمة كاملة) وأنا بجهزه لك فوراً."
    )


def _strip_leading_connectors(text: str) -> str:
    """Strip punctuation, standalone connectors, and glued leading 'و' from compound remainder."""
    out = text.strip().lstrip("،,.;:!?-—() ").strip()
    changed = True
    while changed and out:
        changed = False
        # Standalone connectors ("بس ", "لكن ", "خليها ", "بدي ", ...)
        for conn in (
            "يا ريت",
            "ياريت",
            "لو سمحت",
            "وخليهم",
            "وخليها",
            "وخليه",
            "خليهم",
            "خليها",
            "خليه",
            "واعملها",
            "واعملهم",
            "اعملها",
            "اعملهم",
            "اعمله",
            "وبدي",
            "وبدنا",
            "وعايز",
            "وعاوز",
            "وابغاها",
            "ابغاها",
            "ابغى",
            "ولكن",
            "وبس",
            "لكن",
            "بس",
            "بدي",
            "بدنا",
            "عايز",
            "عاوز",
            "و",
        ):
            pat = rf"^{re.escape(conn)}(?:\s+|$)"
            m = re.match(pat, out)
            if m:
                out = out[m.end() :].strip().lstrip("،,.;:!?-— ").strip()
                changed = True
                break
        # Glued Arabic conjunction "و" directly attached to modifier word (e.g., "وتوصيل", "وكمان")
        if not changed and out.startswith("و") and len(out) >= 4 and "\u0600" <= out[1] <= "\u06ff":
            # Keep words that genuinely start with "و" (e.g. "وربات", "وين", "واحد")
            first_w = normalize_arabic_for_matching(out.split()[0])
            if not any(
                first_w.startswith(keep) for keep in ("وين", "واحد", "وقت", "وربات", "وسط")
            ):
                out = out[1:].strip()
                changed = True
    return out


def _match_compound_prefix(
    raw_text: str,
    pending: PendingItemConfirmation,
) -> tuple[Literal["confirm", "select_1", "select_2"], str] | None:
    """Detect a leading confirmation or disambiguation selection token plus its remainder."""
    stripped = (raw_text or "").strip().translate(ARABIC_DIGITS)
    if not stripped:
        return None

    # Disambiguation candidates (2 choices): require explicit selection token prefix
    if len(pending.candidates) >= 2:
        # Word ordinals ("الأول بس 2 كيلو", "التاني وتوصيل خلدا")
        for action, words in (
            ("select_1", _CHOICE_1_WORDS),
            ("select_2", _CHOICE_2_WORDS),
        ):
            for w in words:
                m = re.match(rf"^{re.escape(w)}(?:[\s،,.;:!]+(.+))?$", stripped, re.IGNORECASE)
                if m:
                    rem = _strip_leading_connectors(m.group(1) or "")
                    return action, rem  # type: ignore[return-value]
        # Numeric choices ("1 بس 2 كيلو", "2 وتوصيل خلدا", "2، خليها استلام")
        # Require a connector/punctuation after digit so bare "2 كيلو" is NOT treated as pick #2
        for action, digit in (("select_1", "1"), ("select_2", "2")):
            m = re.match(
                rf"^{digit}\s*(?:[،,.;:!]+|\s+(?:و|بس|لكن|خليها|خليهم|بدي|عايز|اعملها|ابغاها|وتوصيل|واستلام|وبس|وخليها|وخليهم|وعلى|وعلي))\s*(.*)$",
                stripped,
            )
            if m:
                # Re-attach glued modifier word when matched directly (e.g. "وتوصيل")
                tail_start = stripped[m.start(0) + len(digit) :].strip()
                rem = _strip_leading_connectors(tail_start)
                return action, rem  # type: ignore[return-value]
        return None

    # Single candidate: match leading affirmative word(s)
    # Use a normalized-to-raw word boundary approach to handle أ/إ/آ/ة/ى cleanly
    parts = re.split(r"([،,.;:!؟?\s]+)", stripped, maxsplit=3)
    if not parts:
        return None
    first_tok_norm = normalize_arabic_for_matching(parts[0])
    # Try two-token affirmative prefix first (e.g., "نعم هذا", "ايوه هو")
    raw_words = stripped.split()
    if len(raw_words) >= 2:
        two_norm = normalize_arabic_for_matching(f"{raw_words[0]} {raw_words[1]}")
        if two_norm in _COMPOUND_AFFIRMATIVE_TOKENS:
            after_two = stripped[len(raw_words[0]) :].lstrip()
            after_two = after_two[len(raw_words[1]) :].strip()
            return "confirm", _strip_leading_connectors(after_two)
    if first_tok_norm in _COMPOUND_AFFIRMATIVE_TOKENS:
        after_one = stripped[len(raw_words[0]) :].strip()
        return "confirm", _strip_leading_connectors(after_one)
    return None


def _has_rejection_cue(rem_norm: str) -> bool:
    """Guard A: detect explicit item rejection/retraction inside compound remainder."""
    if not rem_norm:
        return False
    if rem_norm in _NEGATIVE_NORM:
        return True
    for phrase in _REJECTION_CUE_PHRASES:
        if phrase in rem_norm:
            return True
    toks = rem_norm.split()
    # Explicit "لا" / "لأ" / "no" (never confuses with "بدون" or "بلا")
    return any(t in _REJECTION_CUE_TOKENS for t in toks)


def _matches_different_catalog_item(
    remainder_text: str,
    target_item_id: str,
    matcher: MenuMatcher,
) -> bool:
    """Guard B: return True if remainder deterministically points to a DIFFERENT catalog item."""
    if not remainder_text.strip():
        return False
    from contracts.schemas import ExtractedItem
    from src.engine.menu_matcher import extract_query_content_tokens

    # Strip quantities, units, fulfillment, time, and delivery zones first so
    # modifiers like "2 كيلو" or "توصيل عبدون" never falsely match "(كيلو)" in a product name.
    content_tokens = extract_query_content_tokens(
        remainder_text,
        extra_stop_tokens=matcher._zone_strip_tokens(),
    )
    if not content_tokens:
        return False

    cleaned_query = " ".join(content_tokens)

    # 1. Direct/exact catalog match on cleaned content tokens
    exact = matcher.match_item(ExtractedItem(raw_name=cleaned_query, quantity=1.0))
    if exact is not None and exact.item_id != target_item_id:
        return True

    # 2. Sub-phrase scan against other catalog items' names/aliases
    for item in matcher.catalog:
        if item.item_id == target_item_id:
            continue
        aliases = [item.name_ar, *item.aliases]
        for alias in aliases:
            a_norm = normalize_arabic_for_matching(alias)
            if len(a_norm) >= 4 and a_norm in cleaned_query:
                return True

    # 3. Fuzzy similarity match against catalog
    f_res = matcher.match_menu_fuzzy(cleaned_query)
    if f_res.mode in {"direct", "single_suggestion", "disambiguation"} and f_res.candidates:
        top_id = f_res.candidates[0].item_id
        if top_id != target_item_id:
            return True
    return False


def _has_valid_order_modifier(remainder_text: str, matcher: MenuMatcher | None) -> bool:
    """Guard C: accept compound confirm only when remainder carries an actual order modifier."""
    rem_norm = normalize_arabic_for_matching(remainder_text)
    if not rem_norm:
        return False
    if any(q in rem_norm for q in _QUESTION_NOISE_MARKERS):
        return False
    if "?" in remainder_text or "؟" in remainder_text:
        return False

    # Quantity / digits / unit / dual form
    if re.search(r"\d", rem_norm.translate(ARABIC_DIGITS)):
        return True
    toks = set(rem_norm.split())
    if toks & set(_WORD_QTY_MAP.keys()) or toks & set(_DUAL_QTY_UNITS.keys()):
        return True
    if any(src in toks for src, _ in _UNIT_MAP):
        return True

    # Fulfillment / delivery / pickup
    if any(m in rem_norm for m in _PICKUP_MARKERS) or any(m in rem_norm for m in _DELIVERY_MARKERS):
        return True

    # Delivery zone alias from catalog
    if matcher is not None and matcher.search_zones_for_inquiry(remainder_text):
        return True

    # Date / time expression
    if any(m in rem_norm for m in _MODIFIER_TIME_MARKERS):
        return True

    # Customer note / detail
    return any(m in rem_norm for m in _MODIFIER_NOTE_MARKERS)


def classify_confirmation_reply(
    raw_text: str,
    pending: PendingItemConfirmation,
    matcher: MenuMatcher | None = None,
) -> ConfirmationClassification:
    """Classify the customer's Turn-2 reply strictly in priority order.

    1. Slash command or full-menu browse request -> `escape`.
    2. Pure exact match (`1`/`2`, rejection, affirmative) -> immediate action, empty remainder.
    3. Compound prefix + remainder -> apply Guard A (reject), Guard B (item switch), Guard C (modifier).
    4. Anything else -> `escape` so the customer is never trapped.
    """
    raw = (raw_text or "").strip()
    if not raw:
        return ConfirmationClassification(action="escape")

    # 1. Commands / full-menu browse request (even with filler like "تمام هات المنيو")
    if raw.startswith("/") or "/menu" in raw.lower():
        return ConfirmationClassification(action="escape")
    if matcher is not None and matcher.is_menu_browse_request(raw):
        return ConfirmationClassification(action="escape")

    norm = normalize_arabic_for_matching(raw)
    if not norm:
        return ConfirmationClassification(action="escape")

    # 2. Pure exact matches
    if len(pending.candidates) >= 2:
        if norm in _CHOICE_1:
            return ConfirmationClassification(action="select_1")
        if norm in _CHOICE_2:
            return ConfirmationClassification(action="select_2")

    if norm in _NEGATIVE_NORM:
        return ConfirmationClassification(action="reject")

    if len(pending.candidates) == 1 and norm in _AFFIRMATIVE_NORM:
        return ConfirmationClassification(action="confirm")

    # 3. Compound prefix + remainder extraction
    prefix_hit = _match_compound_prefix(raw, pending)
    if prefix_hit is None:
        return ConfirmationClassification(action="escape")

    action, remainder = prefix_hit
    if not remainder:
        return ConfirmationClassification(action=action)

    # Embedded slash command inside compound text (e.g. "تمام /menu")
    if remainder.startswith("/") or "/menu" in remainder.lower():
        return ConfirmationClassification(action="escape")
    if matcher is not None and matcher.is_menu_browse_request(remainder):
        return ConfirmationClassification(action="escape")

    rem_norm = normalize_arabic_for_matching(remainder)

    # Guard A: Retraction / negation after filler ("آه لا مش هذا", "تمام لأ غيره")
    if _has_rejection_cue(rem_norm):
        return ConfirmationClassification(action="reject")

    # Guard B: Contradictory item switch ("تمام بس بدي صينية كنافة نابلسية")
    pick_idx = 1 if action == "select_2" else 0
    target_item_id = pending.candidates[pick_idx].item_id
    if matcher is not None and _matches_different_catalog_item(remainder, target_item_id, matcher):
        return ConfirmationClassification(action="escape", remainder_text=remainder)

    # Guard C: Valid order modifier check
    if not _has_valid_order_modifier(remainder, matcher):
        return ConfirmationClassification(action="escape", remainder_text=remainder)

    return ConfirmationClassification(action=action, remainder_text=remainder)


def reconstruct_confirmed_order_text(
    chosen_name_ar: str,
    merged_slots: dict[str, Any],
    matcher: MenuMatcher,
) -> str:
    """Synthesize a clean deterministic order utterance with merged Turn-1 + Turn-2 slots."""
    parts = ["بدي"]
    qty = merged_slots.get("quantity")
    if qty is not None:
        parts.append(str(qty))
    unit = merged_slots.get("unit")
    if unit:
        parts.append(str(unit))
    parts.append(chosen_name_ar)

    time_text = merged_slots.get("time_text")
    if time_text:
        parts.append(str(time_text))

    fulfillment = merged_slots.get("fulfillment")
    zone_code = merged_slots.get("zone_code")
    if fulfillment == "pickup":
        parts.append("استلام")
    elif fulfillment == "delivery":
        if zone_code:
            zone = next((z for z in matcher.zones if z.zone_id == zone_code), None)
            if zone is not None:
                parts.append(f"توصيل {zone.name_ar}")
            else:
                parts.append("توصيل")
        else:
            parts.append("توصيل")
    elif zone_code:
        zone = next((z for z in matcher.zones if z.zone_id == zone_code), None)
        if zone is not None:
            parts.append(f"توصيل {zone.name_ar}")

    extra_note = merged_slots.get("extra_note")
    if extra_note:
        parts.append(str(extra_note))

    return " ".join(parts)
