"""Clean, direct order-processing flow: extract -> merge draft -> slot gate -> deterministic quote & HITL card."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from contracts.schemas import (
    DeliveryMode,
    DeliveryZone,
    ExtractedItem,
    IntentRouteResult,
    MenuCatalogItem,
    OrderDraft,
    OrderDraftItem,
    OvenSlotCheckResult,
    OwnerApprovalCard,
    PricingBreakdown,
    is_valid_customer_name,
)
from src.agent.executor import stable_args_hash
from src.agent.trace import WatchdogStopError, WatchdogTracker
from src.engine.display import format_date_display
from src.engine.menu_matcher import normalize_arabic
from src.engine.pricing import PricingEngine
from src.engine.scheduler import (
    OPERATING_END_HOUR,
    OPERATING_START_HOUR,
    REL_TIME_AR_RE,
    REL_TIME_EN_RE,
    is_nearest_slot_request,
)
from src.engine.slot_gate import (
    compute_order_summary_hash,
    evaluate_slot_gate,
    is_pure_customer_confirmation,
    is_slot_blocking,
    is_soft_capacity_conflict,
    render_confirmation_reprompt,
    render_customer_echo_summary,
    render_slot_question,
)
from src.graph.state import MicroCraftState, compute_reply_hash, merge_order_draft
from src.system2.extractor import is_frustration_or_insult
from src.system2.responder import detect_reply_language
from src.system2.response_verifier import safe_abstain_reply

if TYPE_CHECKING:
    from src.graph.nodes import MicroCraftNodes


_ACTIVE_DT_ERRORS = frozenset(
    {
        "past_date",
        "past_time",
        "invalid_date",
        "unparsed_date",
        "too_far_future",
        "invalid_time",
        "unparsed_time",
        "outside_operating_hours",
    }
)
_DATE_ONLY_CLEAR_ERRORS = frozenset(
    {"past_date", "invalid_date", "unparsed_date", "too_far_future"}
)

_ORDINAL_SLOT_PATTERNS: tuple[tuple[int, re.Pattern[str]], ...] = (
    (
        0,
        re.compile(
            r"(?<!\S)(?:الموعد\s+الاول|الخيار\s+الاول|الاول|اول\s+موعد|first|option\s*1|slot\s*1)(?!\S)",
            re.IGNORECASE,
        ),
    ),
    (
        1,
        re.compile(
            r"(?<!\S)(?:الموعد\s+الثاني|الخيار\s+الثاني|الثاني|ثاني\s+موعد|تاني|second|option\s*2|slot\s*2)(?!\S)",
            re.IGNORECASE,
        ),
    ),
    (
        2,
        re.compile(
            r"(?<!\S)(?:الموعد\s+الثالث|الخيار\s+الثالث|الثالث|ثالث\s+موعد|third|option\s*3|slot\s*3)(?!\S)",
            re.IGNORECASE,
        ),
    ),
)
_BARE_SLOT_DIGIT_RE = re.compile(r"^\s*([123])\s*[.!؟]?\s*$")


def _match_suggested_slot_choice(
    raw_text: str,
    suggested_slots: list[dict[str, Any]],
    *,
    awaiting_slot: str | None = None,
) -> dict[str, Any] | None:
    """Resolve an ordinal/digit reply like 'الأول' / '2' / 'first' to a suggested oven slot."""
    if not suggested_slots or not raw_text:
        return None
    norm = normalize_arabic(raw_text)
    low = raw_text.strip().lower()
    for idx, pat in _ORDINAL_SLOT_PATTERNS:
        if idx < len(suggested_slots) and (pat.search(norm) or pat.search(low)):
            return suggested_slots[idx]
    if awaiting_slot in {"customer_confirmation", "requested_datetime"}:
        m = _BARE_SLOT_DIGIT_RE.match(raw_text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")))
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(suggested_slots):
                return suggested_slots[idx]
    return None


def _build_invalid_quantity_reason(note: str) -> tuple[str, str]:
    """Return bilingual explanation for deterministic invalid quantity rejection."""
    if note == "non_positive_quantity":
        return (
            "الكمية يجب أن تكون 1 على الأقل (أو 0.5 للأصناف الموزونة بالكيلو). كم الكمية اللي بتحب تطلبها؟",
            "Quantity must be at least 1 (or 0.5 for items sold by the kilo). How many would you like?",
        )
    if note.startswith("over_limit:"):
        qty_txt = note.split(":", 1)[1]
        return (
            f"الكمية المطلوبة ({qty_txt}) تتجاوز الحد الأقصى للطلب الواحد عبر المحادثة (50). "
            "كم الكمية الدقيقة اللي بتحب نثبّتها؟ وإذا بدك طلبية كبيرة للمناسبات منقدر ننسق مع المالك مباشرة.",
            f"The requested quantity ({qty_txt}) exceeds the single-order limit via chat (50). "
            "What exact quantity should we set, or would you like us to arrange a bulk event order?",
        )
    if note.startswith("fractional_discrete:"):
        parts = note.split(":", 2)
        qty_txt = parts[1] if len(parts) > 1 else ""
        unit = parts[2] if len(parts) > 2 else "unit"
        unit_ar = {"cake": "الكيكات", "tray": "الصواني", "box": "البوكسات"}.get(unit, "هذا الصنف")
        unit_en = {"cake": "cakes", "tray": "trays", "box": "boxes"}.get(unit, "this item")
        return (
            f"{unit_ar} تُطلب بعدد صحيح وليس بكسر ({qty_txt}) — مثلاً: 1 أو 2. كم العدد المطلوب؟",
            f"{unit_en.capitalize()} can only be ordered in whole numbers (not {qty_txt}) — for example, 1 or 2. How many would you like?",
        )
    return (
        "الكمية المدخلة غير صالحة. ممكن توضح العدد المطلوب؟",
        "The entered quantity is invalid. Could you confirm the quantity you'd like?",
    )


def _record_validation_facts(
    nodes: MicroCraftNodes,
    *,
    thread_id: str,
    plan_id: str,
    error_code: str,
    reason_ar: str,
    reason_en: str,
    now_dt: datetime,
    raw_date: str | None = None,
    raw_time: str | None = None,
    raw_qty_note: str | None = None,
    suggested_slots: list[dict[str, Any]] | None = None,
) -> None:
    """Record clock/calendar/limit facts into fact_ledger so numeric grounding allows validation replies."""
    today_ar = format_date_display(now_dt, lang="ar")
    today_en = format_date_display(now_dt, lang="en")
    a_hash = stable_args_hash({"plan": plan_id, "err": error_code})
    rows: list[dict[str, Any]] = [
        {
            "thread_id": thread_id,
            "plan_id": plan_id,
            "fact_key": "today_amman_date",
            "value": {
                "iso": now_dt.date().isoformat(),
                "display_ar": today_ar,
                "display_en": today_en,
                "year": now_dt.year,
                "month": now_dt.month,
                "day": now_dt.day,
            },
            "tool_name": "validate_order_data",
            "args_hash": a_hash,
        },
        {
            "thread_id": thread_id,
            "plan_id": plan_id,
            "fact_key": "current_amman_time",
            "value": now_dt.strftime("%H:%M"),
            "tool_name": "validate_order_data",
            "args_hash": a_hash,
        },
        {
            "thread_id": thread_id,
            "plan_id": plan_id,
            "fact_key": "operating_hours",
            "value": {"start": "08:00", "end": "20:00"},
            "tool_name": "validate_order_data",
            "args_hash": a_hash,
        },
        {
            "thread_id": thread_id,
            "plan_id": plan_id,
            "fact_key": f"validation_error:{error_code}",
            "value": {
                "error_code": error_code,
                "reason_ar": reason_ar,
                "reason_en": reason_en,
                "raw_date": raw_date,
                "raw_time": raw_time,
                "raw_qty_note": raw_qty_note,
                "max_quantity": 50,
                "min_quantity": 1,
                "min_weight_kg": 0.5,
                "max_future_months": 6,
            },
            "tool_name": "validate_order_data",
            "args_hash": a_hash,
        },
    ]
    if error_code != "invalid_quantity":
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": "oven_slot_available",
                "value": {"available": False, "validation_error": error_code},
                "tool_name": "validate_datetime",
                "args_hash": a_hash,
            }
        )
    if suggested_slots:
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": "oven_suggested_slots",
                "value": {"suggested_slots": suggested_slots, "conflict_reason": error_code},
                "tool_name": "nearest_slots",
                "args_hash": a_hash,
            }
        )
    nodes.ledger.record_facts_batch(rows)


def _record_item_and_zone_facts(
    nodes: MicroCraftNodes,
    *,
    thread_id: str,
    plan_id: str,
    matched_lines: list[Any],
    zone: DeliveryZone | None,
    ambig_candidates: list[MenuCatalogItem],
    merged_draft: OrderDraft,
    unmatched_zone_query: str | None,
) -> None:
    matcher = nodes.menu_matcher
    a_hash = stable_args_hash({"plan": plan_id})
    rows: list[dict[str, Any]] = []
    if merged_draft.fulfillment_method == "delivery" and unmatched_zone_query and zone is None:
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": f"unmatched_zone:{stable_args_hash({'query': unmatched_zone_query})}",
                "value": {"name": unmatched_zone_query, "matched": False},
                "tool_name": "lookup_zone_fee",
                "args_hash": stable_args_hash({"query": unmatched_zone_query}),
            }
        )
        rows.extend(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": f"zone:{z.zone_id}",
                "value": {
                    "name_ar": z.name_ar,
                    "name_en": z.name_en,
                    "fee_jod": z.fee_jod,
                    "available": z.available,
                    "estimated_minutes": z.estimated_minutes,
                },
                "tool_name": "read_delivery_zones",
                "args_hash": stable_args_hash({"query": unmatched_zone_query}),
            }
            for z in matcher.zones
            if z.available and z.zone_id != "PICKUP"
        )

    for line in matched_lines:
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": f"item:{line.item_id}",
                "value": {
                    "name_ar": line.name_ar,
                    "name_en": line.name_en,
                    "unit_price_jod": line.unit_price_jod,
                    "line_total_jod": line.line_total_jod,
                    "quantity": line.quantity,
                },
                "tool_name": "match_menu",
                "args_hash": a_hash,
            }
        )

    candidates = merged_draft.ambiguous_candidates or [
        {
            "item_id": c.item_id,
            "name_ar": c.name_ar,
            "name_en": c.name_en,
            "price_jod": c.price_jod,
        }
        for c in ambig_candidates
    ]
    for cand in candidates[:4]:
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": f"cand:{cand['item_id']}",
                "value": {
                    "name_ar": cand["name_ar"],
                    "name_en": cand["name_en"],
                    "price_jod": cand["price_jod"],
                },
                "tool_name": "match_menu",
                "args_hash": a_hash,
            }
        )
    if zone is not None:
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": f"zone:{zone.zone_id}",
                "value": {
                    "name_ar": zone.name_ar,
                    "name_en": zone.name_en,
                    "fee_jod": zone.fee_jod,
                    "available": zone.available,
                },
                "tool_name": "lookup_zone_fee",
                "args_hash": a_hash,
            }
        )
    if merged_draft.delivery_address:
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": "delivery_address",
                "value": merged_draft.delivery_address,
                "tool_name": "order_draft",
                "args_hash": a_hash,
            }
        )
    if merged_draft.requested_datetime or merged_draft.requested_date_raw or merged_draft.requested_time_raw:
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": "draft_datetime",
                "value": {
                    "requested_datetime": merged_draft.requested_datetime,
                    "requested_date_raw": merged_draft.requested_date_raw,
                    "requested_time_raw": merged_draft.requested_time_raw,
                },
                "tool_name": "validate_datetime",
                "args_hash": a_hash,
            }
        )
    if merged_draft.customer_stated_total_jod is not None:
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": "customer_stated_total_jod",
                "value": merged_draft.customer_stated_total_jod,
                "tool_name": "order_draft",
                "args_hash": a_hash,
            }
        )
    if rows:
        nodes.ledger.record_facts_batch(rows)


def _record_quote_facts(
    nodes: MicroCraftNodes,
    *,
    thread_id: str,
    plan_id: str,
    pricing: PricingBreakdown,
    oven_slot: OvenSlotCheckResult,
    lines: list[Any],
    zone: DeliveryZone | None,
    customer_stated_total_jod: float | None = None,
) -> None:
    a_hash = stable_args_hash({"plan": plan_id, "slot": oven_slot.requested_slot_start})
    rows: list[dict[str, Any]] = [
        {
            "thread_id": thread_id,
            "plan_id": plan_id,
            "fact_key": fk,
            "value": val,
            "tool_name": "price_order",
            "args_hash": a_hash,
        }
        for fk, val in (
            ("subtotal_jod", pricing.subtotal_jod),
            ("delivery_fee_jod", pricing.delivery_fee_jod),
            ("total_jod", pricing.total_jod),
            ("deposit_required_jod", pricing.deposit_required_jod),
            ("remaining_on_delivery_jod", pricing.remaining_on_delivery_jod),
            ("discount_applied_jod", pricing.discount_applied_jod),
        )
    ]
    rows.extend(
        {
            "thread_id": thread_id,
            "plan_id": plan_id,
            "fact_key": f"quote_line:{ln.item_id}",
            "value": {
                "quantity": ln.quantity,
                "unit_price_jod": ln.unit_price_jod,
                "line_total_jod": ln.line_total_jod,
            },
            "tool_name": "price_order",
            "args_hash": a_hash,
        }
        for ln in lines
    )
    if zone is not None:
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": f"quote_zone:{zone.zone_id}",
                "value": {"fee_jod": zone.fee_jod, "estimated_minutes": zone.estimated_minutes},
                "tool_name": "lookup_zone_fee",
                "args_hash": a_hash,
            }
        )
    rows.append(
        {
            "thread_id": thread_id,
            "plan_id": plan_id,
            "fact_key": "oven_slot_start",
            "value": oven_slot.requested_slot_start,
            "tool_name": "find_oven_slots",
            "args_hash": a_hash,
        }
    )
    if oven_slot.customer_requested_at:
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": "customer_requested_at",
                "value": oven_slot.customer_requested_at,
                "tool_name": "find_oven_slots",
                "args_hash": a_hash,
            }
        )
    rows.append(
        {
            "thread_id": thread_id,
            "plan_id": plan_id,
            "fact_key": "min_lead_hours_required",
            "value": oven_slot.min_lead_hours_required,
            "tool_name": "find_oven_slots",
            "args_hash": a_hash,
        }
    )
    if customer_stated_total_jod is not None:
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": "customer_stated_total_jod",
                "value": customer_stated_total_jod,
                "tool_name": "order_draft",
                "args_hash": a_hash,
            }
        )
    rows.append(
        {
            "thread_id": thread_id,
            "plan_id": plan_id,
            "fact_key": "oven_slot_available",
            "value": {
                "available": oven_slot.available,
                "requested_slot": oven_slot.requested_slot_start,
            },
            "tool_name": "find_oven_slots",
            "args_hash": a_hash,
        }
    )
    if not oven_slot.available and oven_slot.suggested_slots:
        rows.append(
            {
                "thread_id": thread_id,
                "plan_id": plan_id,
                "fact_key": "oven_suggested_slots",
                "value": {
                    "suggested_slots": oven_slot.suggested_slots,
                    "conflict_reason": oven_slot.conflict_reason,
                },
                "tool_name": "nearest_slots",
                "args_hash": a_hash,
            }
        )
    nodes.ledger.record_facts_batch(rows)


async def run_order_flow(nodes: MicroCraftNodes, state: MicroCraftState) -> dict[str, Any]:
    """Direct, single-pass order flow: extract -> merge draft -> slot gate -> quote -> HITL card."""
    thread_id = state["thread_id"]
    run_id = state["run_id"]
    customer_phone = state["customer_phone"]
    raw_text = state.get("raw_input_text", "")
    chat_history = state.get("chat_history")
    lang = detect_reply_language(raw_text, chat_history)
    route_res = IntentRouteResult.model_validate(state["route_result"])
    plan_id = f"ord-{uuid.uuid4().hex[:10]}"

    watchdog = WatchdogTracker(nodes.settings)
    audit_hashes = list(state.get("audit_hashes") or [])
    trace_events: list[dict[str, Any]] = []
    llm_errors: list[dict[str, Any]] = []
    extraction: Any = None
    prior_draft = nodes._load_order_draft(state)
    matcher = nodes.menu_matcher
    inv_engine = nodes.inventory_engine
    extractor = nodes.s2_extractor

    try:
        watchdog.check_rate_limit(nodes.ledger, thread_id)

        # Bug 3 safety net: never let a full-menu browse request fall into item extraction
        if matcher.is_menu_browse_request(raw_text) and not prior_draft.is_active():
            nodes.ledger.delete_runtime_kv(f"last_rejected_draft:{thread_id}")
            menu_reply = nodes.s2_responder.format_menu_catalog_reply(
                list(matcher.catalog),
                lang=lang,
                is_full_menu=True,
                total_catalog_count=len(matcher.catalog),
                supported_zones=matcher.zones,
            )
            dispatches = await nodes._maybe_send_whatsapp_reply(state, menu_reply)
            return {
                "active_plan_id": plan_id,
                "execution_path": "FAST_INQUIRY",
                "clarification_needed": False,
                "customer_reply": menu_reply,
                "whatsapp_dispatches": dispatches,
                "audit_hashes": audit_hashes,
                "chat_history": [{"role": "assistant", "text": menu_reply}],
                "trace_events": [*trace_events, {"step": "full_menu_shortcut"}],
            }

        # Bug 2 deterministic nearest-slot lookup (same turn, zero fake async promises)
        if is_nearest_slot_request(raw_text):
            from src.engine.display import format_slot_display

            # Restore lightweight rejected draft (TTL 30m) when no active draft exists
            restored_draft_update: dict[str, Any] = {}
            target_draft = prior_draft
            restored_from_rejected = False
            if not prior_draft.is_active():
                raw_rej = nodes.ledger.get_runtime_kv(f"last_rejected_draft:{thread_id}")
                if raw_rej:
                    try:
                        rej_data = json.loads(raw_rej)
                        exp_str = str(rej_data.get("expires_at") or "")
                        if exp_str and datetime.fromisoformat(exp_str) > datetime.now(UTC):
                            rej_draft = OrderDraft.model_validate(rej_data.get("draft") or {})
                            if rej_draft.is_active():
                                target_draft = rej_draft
                                restored_from_rejected = True
                                restored_draft_update = {
                                    "items": rej_draft.items,
                                    "fulfillment_method": rej_draft.fulfillment_method,
                                    "delivery_zone": rej_draft.delivery_zone,
                                    "delivery_address": rej_draft.delivery_address,
                                    "customer_name": rej_draft.customer_name,
                                    "cake_inscription": rej_draft.cake_inscription,
                                }
                    except (ValueError, TypeError):
                        pass

            req_units = 1
            min_lead = 2.0
            if target_draft.is_active():
                try:
                    t_lines = [
                        ln
                        for it in target_draft.items
                        if (ln := matcher.match_item(
                            ExtractedItem(
                                raw_name=it.name_ar or it.sku,
                                quantity=it.quantity,
                                notes=it.notes,
                            )
                        ))
                        is not None
                    ]
                    if t_lines:
                        req_units, min_lead = nodes.scheduler.compute_requirements(t_lines)
                except Exception:  # noqa: BLE001
                    pass

            existing_bookings = await nodes.gateway.list_oven_bookings()
            free_slots = nodes.scheduler.find_next_available_slots(
                existing_bookings,
                req_units=req_units,
                min_lead_hours=min_lead,
                limit=3,
            )
            if free_slots:
                if lang == "en":
                    lines_txt = [
                        f"{idx}. {format_slot_display(str(s.get('slot_start') or ''), lang='en')}"
                        for idx, s in enumerate(free_slots, 1)
                    ]
                    header = (
                        "Here are the next 3 available oven slots right now:"
                        if not restored_from_rejected
                        else "Here are the next 3 available oven slots for your previous order:"
                    )
                    footer = 'Reply "1", "2", or "3" (or "first") and I will apply it immediately.'
                else:
                    lines_txt = [
                        f"{idx}. {format_slot_display(str(s.get('slot_start') or ''), lang='ar')}"
                        for idx, s in enumerate(free_slots, 1)
                    ]
                    header = (
                        "هاي أقرب 3 مواعيد فاضية متاحة حالياً بالفرن:"
                        if not restored_from_rejected
                        else "هاي أقرب 3 مواعيد فاضية متاحة حالياً بالفرن لطلبك السابق:"
                    )
                    footer = "اختر رقم الموعد (مثلاً «1» أو «الأول») وبركّبه على طلبك مباشرةً."
                slot_reply = f"{header}\n\n" + "\n".join(lines_txt) + f"\n\n{footer}"
                restored_draft_update.update(
                    {
                        "suggested_slots": free_slots,
                        "awaiting_slot": "requested_datetime",
                        "record_asked_slot": "requested_datetime",
                        "customer_confirmed": False,
                        "last_bot_reply": slot_reply,
                        "last_bot_reply_hash": compute_reply_hash(slot_reply),
                    }
                )
            else:
                slot_reply = (
                    "There are no free oven slots in the next 7 days for this order size. "
                    "Please try a different date or fewer items."
                    if lang == "en"
                    else "حالياً ما في مواعيد فاضية متاحة بالفرن خلال الأيام السبعة الجاية لهذا الحجم. "
                    "ممكن تجرب تاريخ أبعد أو كمية أقل."
                )
            dispatches = await nodes._maybe_send_whatsapp_reply(state, slot_reply)
            rec = nodes.ledger.append(
                thread_id=thread_id,
                run_id=run_id,
                event_type="nearest_slots_returned",
                actor="scheduler",
                payload={
                    "count": len(free_slots),
                    "restored_from_rejected": restored_from_rejected,
                },
            )
            audit_hashes.append(rec.entry_hash)
            return {
                "active_plan_id": plan_id,
                "execution_path": "ORDER_SLOT_FILL",
                "clarification_needed": True,
                "order_draft": nodes._emit_draft_update(state, prior_draft, restored_draft_update),
                "customer_reply": slot_reply,
                "whatsapp_dispatches": dispatches,
                "audit_hashes": audit_hashes,
                "chat_history": [{"role": "assistant", "text": slot_reply}],
                "trace_events": [
                    *trace_events,
                    {
                        "step": "nearest_slots_lookup",
                        "count": len(free_slots),
                        "restored_from_rejected": restored_from_rejected,
                    },
                ],
            }

        prior_state = None if prior_draft.is_active() else state.get("pending_clarification_state")

        # Two-turn deterministic fuzzy item confirmation state machine (0 extra LLM calls)
        from src.engine.fuzzy_confirm import (
            build_pending_confirmation,
            classify_confirmation_reply,
            clear_pending_confirmation,
            load_pending_confirmation,
            merge_pending_slots,
            reconstruct_confirmed_order_text,
            render_fuzzy_confirmation_prompt,
            render_fuzzy_rejection_reply,
            save_pending_confirmation,
        )
        from src.engine.menu_matcher import normalize_arabic_for_matching
        from src.engine.scheduler import extract_date_from_text, extract_time_from_text

        confirmed_fuzzy_name: str | None = None
        confirmed_merged_slots: dict[str, Any] | None = None
        active_pending_confirm = load_pending_confirmation(nodes.ledger, thread_id)
        if active_pending_confirm is not None:
            confirm_cls = classify_confirmation_reply(raw_text, active_pending_confirm, matcher)
            if confirm_cls.action in {"select_1", "select_2", "confirm"}:
                pick_idx = 1 if confirm_cls.action == "select_2" else 0
                chosen_cand = active_pending_confirm.candidates[pick_idx]
                clear_pending_confirmation(nodes.ledger, thread_id)
                merged_slots = merge_pending_slots(
                    active_pending_confirm, confirm_cls.remainder_text, matcher
                )
                confirmed_fuzzy_name = chosen_cand.name_ar
                confirmed_merged_slots = merged_slots
                raw_text = reconstruct_confirmed_order_text(
                    chosen_cand.name_ar, merged_slots, matcher
                )
                trace_events.append(
                    {
                        "step": "fuzzy_confirm_resolved",
                        "resolution": confirm_cls.action,
                        "compound": bool(confirm_cls.remainder_text),
                        "item_id": chosen_cand.item_id,
                    }
                )
            elif confirm_cls.action == "reject":
                clear_pending_confirmation(nodes.ledger, thread_id)
                rej_reply = render_fuzzy_rejection_reply()
                dispatches = await nodes._maybe_send_whatsapp_reply(state, rej_reply)
                rec = nodes.ledger.append(
                    thread_id=thread_id,
                    run_id=run_id,
                    event_type="fuzzy_menu_confirmation_rejected",
                    actor="menu_matcher",
                    payload={"heard_text": active_pending_confirm.heard_text[:120]},
                )
                audit_hashes.append(rec.entry_hash)
                return {
                    "active_plan_id": plan_id,
                    "execution_path": "ORDER_SLOT_FILL",
                    "clarification_needed": True,
                    "order_draft": nodes._emit_draft_update(
                        state,
                        prior_draft,
                        {
                            "awaiting_slot": "item",
                            "last_bot_reply": rej_reply,
                            "last_bot_reply_hash": compute_reply_hash(rej_reply),
                        },
                    ),
                    "customer_reply": rej_reply,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": rej_reply}],
                    "trace_events": [*trace_events, {"step": "fuzzy_confirm_rejected"}],
                }
            else:
                # Escape hatch: clear pending state immediately so customer is never trapped
                clear_pending_confirmation(nodes.ledger, thread_id)
                if confirm_cls.remainder_text:
                    raw_text = confirm_cls.remainder_text
                trace_events.append({"step": "fuzzy_confirm_escaped"})

        # Trigger deterministic fuzzy similarity BEFORE LLM extraction when exact catalog lookup misses
        if (
            confirmed_fuzzy_name is None
            and not prior_draft.is_active()
            and route_res.intent not in {"repeat_last_order", "edit_existing_order", "cancel_order", "complaint"}
            and not raw_text.strip().startswith("/")
            and not is_frustration_or_insult(raw_text)
            and not matcher.is_ambiguous_item_query(raw_text)
        ):
            det_probe = extractor._deterministic_extract(
                raw_text=raw_text,
                is_repeat_hint=False,
                is_edit_hint=False,
                injection_detected=False,
                discount_ignored=False,
                order_draft=prior_draft.model_dump(),
            )
            det_matched, _ = matcher.match_items(det_probe.items)
            if not det_matched and not det_probe.ambiguous_item_query:
                fuzzy_res = matcher.match_menu_fuzzy(raw_text)
                if fuzzy_res.mode in {"single_suggestion", "disambiguation"} and fuzzy_res.candidates:
                    pending_obj = build_pending_confirmation(
                        thread_id=thread_id,
                        heard_text=raw_text,
                        result=fuzzy_res,
                        matcher=matcher,
                    )
                    save_pending_confirmation(nodes.ledger, pending_obj)
                    voice_already_echoed = (
                        state.get("channel") == "telegram" and state.get("message_kind") == "audio"
                    )
                    fuzzy_reply = render_fuzzy_confirmation_prompt(
                        pending_obj,
                        voice_already_echoed=voice_already_echoed,
                    )
                    dispatches = await nodes._maybe_send_whatsapp_reply(state, fuzzy_reply)
                    rec = nodes.ledger.append(
                        thread_id=thread_id,
                        run_id=run_id,
                        event_type="fuzzy_menu_confirmation_asked",
                        actor="menu_matcher",
                        payload={
                            "mode": fuzzy_res.mode,
                            "candidates": [
                                {"item_id": c.item_id, "score": c.score}
                                for c in pending_obj.candidates
                            ],
                        },
                    )
                    audit_hashes.append(rec.entry_hash)
                    return {
                        "active_plan_id": plan_id,
                        "execution_path": "ORDER_SLOT_FILL",
                        "clarification_needed": True,
                        "order_draft": nodes._emit_draft_update(
                            state,
                            prior_draft,
                            {
                                "awaiting_slot": "item",
                                "last_bot_reply": fuzzy_reply,
                                "last_bot_reply_hash": compute_reply_hash(fuzzy_reply),
                            },
                        ),
                        "customer_reply": fuzzy_reply,
                        "whatsapp_dispatches": dispatches,
                        "audit_hashes": audit_hashes,
                        "chat_history": [{"role": "assistant", "text": fuzzy_reply}],
                        "trace_events": [
                            *trace_events,
                            {
                                "step": "fuzzy_confirm_prompted",
                                "mode": fuzzy_res.mode,
                                "top_item_id": pending_obj.candidates[0].item_id,
                                "top_score": pending_obj.candidates[0].score,
                            },
                        ],
                    }

        audio_bytes, audio_mime = nodes._turn_audio(state)
        try:
            extraction = await asyncio.wait_for(
                asyncio.to_thread(
                    extractor.extract,
                    raw_text=raw_text,
                    is_repeat_hint=(route_res.intent == "repeat_last_order"),
                    is_edit_hint=(route_res.intent == "edit_existing_order"),
                    prior_missing_state=prior_state,
                    audio_bytes=audio_bytes if confirmed_fuzzy_name is None else None,
                    audio_mime=audio_mime if confirmed_fuzzy_name is None else None,
                    order_draft=prior_draft.model_dump(),
                    chat_history=chat_history,
                    reference_now=nodes.scheduler.current_time(),
                ),
                timeout=max(0.05, watchdog.remaining_sec()),
            )
            llm_errors.extend(getattr(extractor, "last_llm_errors", []))
        except TimeoutError as exc:
            raise WatchdogStopError(
                "Wall-clock budget exceeded during extraction",
                {"max_wall_sec": nodes.settings.agent_max_wall_sec},
            ) from exc
        except Exception as exc:  # noqa: BLE001
            llm_errors.append({"stage": "extractor", "error": f"{type(exc).__name__}: {exc}"})
            extraction = await asyncio.to_thread(
                extractor._deterministic_extract,
                raw_text=raw_text,
                is_repeat_hint=(route_res.intent == "repeat_last_order"),
                is_edit_hint=(route_res.intent == "edit_existing_order"),
                injection_detected=False,
                discount_ignored=False,
                order_draft=prior_draft.model_dump(),
            )

        # Guarantee confirmed fuzzy candidate & merged Turn-1 + Turn-2 slots survive extraction intact
        if confirmed_fuzzy_name and confirmed_merged_slots is not None:
            m_qty = confirmed_merged_slots.get("quantity")
            m_unit = confirmed_merged_slots.get("unit")
            m_fulf = confirmed_merged_slots.get("fulfillment")
            m_zone = confirmed_merged_slots.get("zone_code")
            m_time = confirmed_merged_slots.get("time_text")

            matched_now, _ = matcher.match_items(extraction.items)
            if not matched_now:
                qty_val = float(m_qty if m_qty is not None else 1)
                extraction = extraction.model_copy(
                    update={
                        "items": [
                            ExtractedItem(
                                raw_name=confirmed_fuzzy_name,
                                quantity=qty_val,
                                unit=m_unit,
                            )
                        ]
                    }
                )
            elif m_qty is not None:
                first_it = extraction.items[0]
                if first_it.quantity != float(m_qty) or (m_unit and not first_it.unit):
                    extraction = extraction.model_copy(
                        update={
                            "items": [
                                first_it.model_copy(
                                    update={
                                        "quantity": float(m_qty),
                                        "unit": first_it.unit or m_unit,
                                    }
                                ),
                                *extraction.items[1:],
                            ]
                        }
                    )
            ext_updates: dict[str, Any] = {}
            if m_fulf == "pickup":
                # Invariant: pickup clears any stale delivery zone so fee is strictly 0.00
                ext_updates["delivery_mode"] = "pickup"
                ext_updates["delivery_zone_raw"] = None
            elif m_fulf == "delivery" or m_zone:
                ext_updates["delivery_mode"] = "delivery"
                if m_zone:
                    z_obj = next((z for z in matcher.zones if z.zone_id == m_zone), None)
                    if z_obj is not None:
                        ext_updates["delivery_zone_raw"] = z_obj.name_ar
            if m_time:
                t_norm = normalize_arabic_for_matching(m_time)
                if not extraction.requested_date_raw:
                    d_hit = extract_date_from_text(t_norm, m_time)
                    if d_hit:
                        ext_updates["requested_date_raw"] = d_hit
                if not extraction.requested_time_raw:
                    tm_hit = extract_time_from_text(t_norm, m_time)
                    if tm_hit:
                        ext_updates["requested_time_raw"] = tm_hit
            if ext_updates:
                extraction = extraction.model_copy(update=ext_updates)

        # 1. Repeat / Edit existing order hydration
        existing_order: dict[str, Any] | None = None
        repeat_default_date: str | None = None
        if extraction.is_repeat_order or extraction.is_edit_order:
            existing_order = await nodes.gateway.read_customer_last_order(customer_phone)
            if existing_order and not extraction.items:
                rebuilt_items = [
                    ExtractedItem(
                        raw_name=str(prev_line["name_ar"]),
                        quantity=float(prev_line.get("quantity", 1.0)),
                        unit=prev_line.get("unit"),
                        servings=prev_line.get("servings"),
                        custom_inscription=prev_line.get("custom_inscription"),
                    )
                    for prev_line in existing_order.get("lines", [])
                ]
                mode: DeliveryMode = existing_order.get("delivery_mode", "delivery")
                zone_raw = existing_order.get("delivery_zone") or "طبربور"
                repeat_addr = (
                    (
                        str(existing_order.get("delivery_address") or "").strip()
                        or "العنوان المسجل بالطلب السابق"
                    )
                    if mode == "delivery"
                    else None
                )
                repeat_default_date = extraction.requested_date_raw or "اليوم"
                prev_cust_name = (
                    str(existing_order.get("customer_name") or "").strip()
                    if is_valid_customer_name(existing_order.get("customer_name"))
                    else None
                )
                extraction = extraction.model_copy(
                    update={
                        "items": rebuilt_items,
                        "delivery_mode": mode
                        if extraction.delivery_mode == "unknown"
                        else extraction.delivery_mode,
                        "delivery_zone_raw": extraction.delivery_zone_raw or zone_raw,
                        "delivery_address_notes": extraction.delivery_address_notes or repeat_addr,
                        "requested_date_raw": repeat_default_date,
                        "customer_name": extraction.customer_name or prev_cust_name,
                        "target_order_id": existing_order["order_id"],
                        "missing_fields": [],
                        "clarification_question_ar": None,
                    }
                )

        # 2. Bare menu mention on a fresh thread ("كنافة", "تيراميسو") -> quote + open draft
        if (
            not prior_draft.is_active()
            and not extraction.ambiguous_item_query
            and nodes._is_bare_menu_mention(raw_text, extraction)
        ):
            matched_lines, _ = matcher.match_items(extraction.items)
            if matched_lines:
                zone = (
                    matcher.match_zone(extraction.delivery_zone_raw)
                    if extraction.delivery_zone_raw
                    else None
                )
                _record_item_and_zone_facts(
                    nodes,
                    thread_id=thread_id,
                    plan_id=plan_id,
                    matched_lines=matched_lines,
                    zone=zone,
                    ambig_candidates=[],
                    merged_draft=prior_draft,
                    unmatched_zone_query=None,
                )
                if lang == "en":
                    item_lines = [f"{ln.name_en} — {ln.unit_price_jod:.2f} JOD" for ln in matched_lines]
                    delivery_line = (
                        f"Delivery to {zone.name_en} — {zone.fee_jod:.2f} JOD"
                        if zone is not None
                        else "Delivery fee depends on your area, or you can pick up free from the kitchen."
                    )
                    ask_line = "Would you like to order? Send the quantity and whether you want delivery or pickup."
                else:
                    item_lines = [f"{ln.name_ar} — {ln.unit_price_jod:.2f} د.أ" for ln in matched_lines]
                    delivery_line = (
                        f"التوصيل إلى {zone.name_ar} — {zone.fee_jod:.2f} د.أ"
                        if zone is not None
                        else "رسوم التوصيل بتختلف حسب المنطقة، وفي استلام مجاني من المطبخ."
                    )
                    ask_line = "بتحب تطلبها؟ ابعت الكمية وطريقة التسليم: توصيل أو استلام."
                reply = "\n\n".join([*item_lines, delivery_line, ask_line])
                dispatches = await nodes._maybe_send_whatsapp_reply(state, reply)
                bare_update: dict[str, Any] = {
                    "items": [
                        OrderDraftItem(
                            sku=ln.item_id,
                            name_ar=ln.name_ar,
                            name_en=ln.name_en,
                            quantity=ln.quantity,
                            quantity_explicit=False,
                            is_custom_cake=ln.is_custom_cake,
                            servings=ln.servings,
                            custom_inscription=ln.custom_inscription,
                        ).model_dump()
                        for ln in matched_lines
                    ],
                    "quantity_explicit": False,
                    "awaiting_slot": "quantity",
                    "record_asked_slot": "quantity",
                    "last_bot_reply": reply,
                    "last_bot_reply_hash": compute_reply_hash(reply),
                }
                if is_valid_customer_name(state.get("customer_name")):
                    bare_update["customer_name"] = str(state.get("customer_name")).strip()
                if zone is not None and zone.available:
                    bare_update["fulfillment_method"] = "delivery"
                    bare_update["delivery_zone"] = zone.name_ar
                    bare_update["zone_id"] = zone.zone_id
                    bare_update["delivery_zone_id"] = zone.zone_id
                    bare_update["delivery_fee_jod"] = zone.fee_jod
                return {
                    "active_plan_id": plan_id,
                    "extraction_result": extraction.model_dump(),
                    "pending_clarification_state": extraction.model_dump(),
                    "order_draft": nodes._emit_draft_update(state, prior_draft, bare_update),
                    "clarification_needed": False,
                    "execution_path": "AGENT_MENU_INQUIRY",
                    "customer_reply": reply,
                    "matched_lines": [ln.model_dump() for ln in matched_lines],
                    "delivery_zone": zone.model_dump() if zone else None,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": reply}],
                    "trace_events": [
                        {
                            "step": "order_menu_quote",
                            "items": [ln.item_id for ln in matched_lines],
                            "zone": zone.zone_id if zone else None,
                            "llm_errors": llm_errors,
                        }
                    ],
                }

        # 3. Deterministic item & zone matching
        pin_zone_code = str(state.get("resolved_zone_code") or "").strip()
        pin_zone = matcher.match_zone(pin_zone_code) if pin_zone_code else None
        if pin_zone is not None and pin_zone.available and pin_zone.zone_id != "PICKUP":
            turn_zone = pin_zone
        else:
            pin_zone = None
            turn_zone = (
                matcher.match_zone(extraction.delivery_zone_raw)
                if extraction.delivery_zone_raw
                else None
            )
        turn_matched, raw_unmatched = matcher.match_items(extraction.items)
        ambig_query = extraction.ambiguous_item_query
        ambig_candidates: list[MenuCatalogItem] = []
        if ambig_query:
            ambig_candidates = matcher.is_ambiguous_item_query(ambig_query) or []
            if not ambig_candidates:
                probe_matched, probe_unmatched = matcher.match_items(
                    [ExtractedItem(raw_name=ambig_query, quantity=1.0, quantity_explicit=False)]
                )
                if probe_matched:
                    turn_matched.extend(probe_matched)
                elif (
                    probe_unmatched
                    and not is_frustration_or_insult(ambig_query)
                    and len(ambig_query.split()) <= 3
                ):
                    raw_unmatched.extend(probe_unmatched)
                ambig_query = None

        true_unmatched: list[str] = []
        for u in raw_unmatched:
            cand_u = matcher.is_ambiguous_item_query(u)
            if cand_u:
                if not ambig_query:
                    ambig_query = u
                    ambig_candidates = cand_u
            else:
                true_unmatched.append(u)

        if not turn_matched and not ambig_query and not true_unmatched:
            direct_cand = matcher.is_ambiguous_item_query(raw_text)
            if direct_cand:
                ambig_query = normalize_arabic(raw_text) or raw_text.strip()
                ambig_candidates = direct_cand

        # Off-menu item when no confirmed items exist yet
        if true_unmatched and not turn_matched and not prior_draft.items and not ambig_query:
            fuzzy_fallback = matcher.match_menu_fuzzy(" ".join(true_unmatched))
            if fuzzy_fallback.mode == "none":
                fuzzy_fallback = matcher.match_menu_fuzzy(raw_text)
            if fuzzy_fallback.mode in {"single_suggestion", "disambiguation"} and fuzzy_fallback.candidates:
                pending_obj = build_pending_confirmation(
                    thread_id=thread_id,
                    heard_text=raw_text,
                    result=fuzzy_fallback,
                    matcher=matcher,
                )
                save_pending_confirmation(nodes.ledger, pending_obj)
                voice_already_echoed = (
                    state.get("channel") == "telegram" and state.get("message_kind") == "audio"
                )
                fuzzy_reply = render_fuzzy_confirmation_prompt(
                    pending_obj,
                    voice_already_echoed=voice_already_echoed,
                )
                dispatches = await nodes._maybe_send_whatsapp_reply(state, fuzzy_reply)
                return {
                    "active_plan_id": plan_id,
                    "extraction_result": extraction.model_dump(),
                    "pending_clarification_state": None,
                    "order_draft": nodes._emit_draft_update(
                        state,
                        prior_draft,
                        {
                            "awaiting_slot": "item",
                            "last_bot_reply": fuzzy_reply,
                            "last_bot_reply_hash": compute_reply_hash(fuzzy_reply),
                        },
                    ),
                    "matched_lines": [],
                    "unmatched_queries": true_unmatched,
                    "clarification_needed": True,
                    "execution_path": "ORDER_SLOT_FILL",
                    "customer_reply": fuzzy_reply,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": fuzzy_reply}],
                    "trace_events": [
                        *trace_events,
                        {
                            "step": "fuzzy_confirm_post_extract",
                            "mode": fuzzy_fallback.mode,
                            "top_item_id": pending_obj.candidates[0].item_id,
                        },
                    ],
                }
            unmatched_lbl = ", ".join(true_unmatched) if lang == "en" else "، ".join(true_unmatched)
            q_item = render_slot_question(
                "item",
                lang=lang,
                ask_count=int(prior_draft.slot_ask_counts.get("item", 0)),
            )
            reply = (
                f'Sorry, we don\'t offer "{unmatched_lbl}". Type /menu to see our 12 signature items.\n{q_item}'
                if lang == "en"
                else f"عذراً، «{unmatched_lbl}» غير متوفر لدينا حالياً. اكتب /menu لعرض القائمة الكاملة.\n{q_item}"
            )
            nodes.ledger.record_facts_batch(
                [
                    {
                        "thread_id": thread_id,
                        "plan_id": plan_id,
                        "fact_key": f"unmatched_item:{stable_args_hash({'query': item})}",
                        "value": {"name": item, "matched": False},
                        "tool_name": "match_menu",
                        "args_hash": stable_args_hash({"query": item}),
                    }
                    for item in true_unmatched
                ]
            )
            reply = nodes._grounded_reply(reply, safe_abstain_reply(lang), plan_id)
            err_update: dict[str, Any] = {
                "awaiting_slot": "item",
                "record_asked_slot": "item",
                "last_bot_reply": reply,
                "last_bot_reply_hash": compute_reply_hash(reply),
            }
            if extraction.delivery_mode == "pickup":
                err_update["fulfillment_method"] = "pickup"
                err_update["delivery_fee_jod"] = 0.0
                err_update["clear_rejected_zone_query"] = True
            elif turn_zone is not None and turn_zone.available and turn_zone.zone_id != "PICKUP":
                err_update["fulfillment_method"] = "delivery"
                err_update["delivery_zone"] = turn_zone.name_ar
                err_update["zone_id"] = turn_zone.zone_id
                err_update["delivery_zone_id"] = turn_zone.zone_id
                err_update["delivery_fee_jod"] = turn_zone.fee_jod
                err_update["clear_rejected_zone_query"] = True
            elif extraction.delivery_mode == "delivery":
                err_update["fulfillment_method"] = "delivery"
            dispatches = await nodes._maybe_send_whatsapp_reply(state, reply)
            return {
                "active_plan_id": plan_id,
                "extraction_result": extraction.model_dump(),
                "pending_clarification_state": None,
                "order_draft": nodes._emit_draft_update(state, prior_draft, err_update),
                "matched_lines": [],
                "unmatched_queries": true_unmatched,
                "clarification_needed": True,
                "execution_path": "ORDER_SLOT_FILL",
                "customer_reply": reply,
                "whatsapp_dispatches": dispatches,
                "audit_hashes": audit_hashes,
                "chat_history": [{"role": "assistant", "text": reply}],
                "trace_events": [
                    {"step": "process_order", "unmatched": true_unmatched, "llm_errors": llm_errors}
                ],
            }

        # 4. Build incremental OrderDraft update
        draft_update: dict[str, Any] = {}
        unavailable_zone_obj: DeliveryZone | None = None
        if pin_zone is not None:
            draft_update["fulfillment_method"] = "delivery"
            draft_update["delivery_zone"] = pin_zone.name_ar
            draft_update["zone_id"] = pin_zone.zone_id
            draft_update["delivery_zone_id"] = pin_zone.zone_id
            draft_update["delivery_fee_jod"] = pin_zone.fee_jod
            draft_update["clear_rejected_zone_query"] = True
        elif extraction.delivery_mode == "pickup":
            draft_update["fulfillment_method"] = "pickup"
            draft_update["delivery_fee_jod"] = 0.0
            draft_update["clear_rejected_zone_query"] = True
        elif turn_zone is not None and turn_zone.available and turn_zone.zone_id != "PICKUP":
            draft_update["fulfillment_method"] = "delivery"
            draft_update["delivery_zone"] = turn_zone.name_ar
            draft_update["zone_id"] = turn_zone.zone_id
            draft_update["delivery_zone_id"] = turn_zone.zone_id
            draft_update["delivery_fee_jod"] = turn_zone.fee_jod
            draft_update["clear_rejected_zone_query"] = True
        elif extraction.delivery_zone_raw and (turn_zone is None or not turn_zone.available):
            draft_update["fulfillment_method"] = "delivery"
            if turn_zone is not None and not turn_zone.available:
                unavailable_zone_obj = turn_zone
                draft_update["rejected_zone_query"] = (
                    turn_zone.name_en if lang == "en" else turn_zone.name_ar
                )
                nodes.ledger.record_facts_batch(
                    [
                        {
                            "thread_id": thread_id,
                            "plan_id": plan_id,
                            "fact_key": f"zone:{turn_zone.zone_id}",
                            "value": {
                                "name_ar": turn_zone.name_ar,
                                "name_en": turn_zone.name_en,
                                "fee_jod": turn_zone.fee_jod,
                                "available": False,
                            },
                            "tool_name": "lookup_zone_fee",
                            "args_hash": stable_args_hash({"zone": turn_zone.zone_id}),
                        }
                    ]
                )
            else:
                draft_update["rejected_zone_query"] = extraction.delivery_zone_raw.strip()
        elif extraction.delivery_mode == "delivery":
            draft_update["fulfillment_method"] = "delivery"

        if (
            extraction.delivery_address_notes
            and draft_update.get("fulfillment_method") != "pickup"
            and (
                draft_update.get("fulfillment_method") == "delivery"
                or prior_draft.fulfillment_method != "pickup"
            )
        ):
            draft_update["delivery_address"] = extraction.delivery_address_notes

        now_dt = nodes.scheduler.current_time()
        chosen_slot: dict[str, Any] | None = None
        if (
            prior_draft.suggested_slots
            and not extraction.requested_date_raw
            and not extraction.requested_time_raw
        ):
            chosen_slot = _match_suggested_slot_choice(
                raw_text,
                prior_draft.suggested_slots,
                awaiting_slot=prior_draft.awaiting_slot,
            )

        if chosen_slot and chosen_slot.get("slot_start"):
            chosen_dt = datetime.fromisoformat(str(chosen_slot["slot_start"]))
            draft_update["requested_date_raw"] = chosen_dt.date().isoformat()
            draft_update["requested_time_raw"] = chosen_dt.strftime("%H:%M")
            draft_update["requested_datetime"] = chosen_dt.isoformat()
            draft_update["clear_datetime_issue"] = True
            draft_update["clear_suggested_slots"] = True
        else:
            if extraction.requested_date_raw:
                draft_update["requested_date_raw"] = extraction.requested_date_raw
                if (
                    prior_draft.requested_date_raw
                    and extraction.requested_date_raw != prior_draft.requested_date_raw
                ):
                    draft_update["clear_requested_datetime"] = True
                    if (
                        not extraction.requested_time_raw
                        and prior_draft.requested_time_raw
                        and (
                            REL_TIME_AR_RE.search(normalize_arabic(prior_draft.requested_time_raw))
                            or REL_TIME_EN_RE.search(prior_draft.requested_time_raw.lower())
                        )
                    ):
                        draft_update["clear_requested_time_raw"] = True
            if extraction.requested_time_raw:
                draft_update["requested_time_raw"] = extraction.requested_time_raw
                if (
                    prior_draft.requested_time_raw
                    and extraction.requested_time_raw != prior_draft.requested_time_raw
                ):
                    draft_update["clear_requested_datetime"] = True
                norm_t = normalize_arabic(extraction.requested_time_raw)
                if not extraction.requested_date_raw and (
                    REL_TIME_AR_RE.search(norm_t)
                    or REL_TIME_EN_RE.search(extraction.requested_time_raw.lower())
                ):
                    draft_update["requested_date_raw"] = now_dt.date().isoformat()
                    draft_update["clear_requested_datetime"] = True
            if repeat_default_date and not draft_update.get("requested_date_raw") and not prior_draft.requested_date_raw:
                draft_update["requested_date_raw"] = repeat_default_date

        if extraction.customer_stated_total_jod is not None:
            draft_update["customer_stated_total_jod"] = float(extraction.customer_stated_total_jod)
        elif (
            prior_draft.customer_stated_total_jod is not None
            and (
                turn_matched
                or turn_zone is not None
                or extraction.delivery_mode != "unknown"
            )
        ):
            draft_update["clear_customer_stated_total_jod"] = True

        if extraction.customer_name and is_valid_customer_name(extraction.customer_name):
            draft_update["customer_name"] = extraction.customer_name.strip()
        elif (
            (turn_matched or prior_draft.items)
            and not prior_draft.has_valid_customer_name()
            and is_valid_customer_name(state.get("customer_name"))
        ):
            draft_update["customer_name"] = str(state.get("customer_name")).strip()

        if extraction.customer_phone:
            draft_update["customer_phone"] = extraction.customer_phone

        if extraction.cake_inscription and str(extraction.cake_inscription).strip():
            draft_update["cake_inscription"] = str(extraction.cake_inscription).strip()
        else:
            for ln in turn_matched:
                if ln.is_custom_cake and ln.custom_inscription:
                    draft_update["cake_inscription"] = ln.custom_inscription
                    break

        if extraction.injection_detected:
            draft_update["injection_detected"] = True
        if extraction.discount_request_ignored:
            draft_update["discount_request_ignored"] = True

        norm_raw = normalize_arabic(raw_text)
        low_raw = raw_text.lower()
        has_cancel_in_compound = route_res.is_compound and any(
            w in norm_raw or w in low_raw for w in ("الغي", "الغاء", "كنسل", "cancel")
        )
        if has_cancel_in_compound:
            draft_update["cancel_requested"] = True

        is_item_replacement = any(
            w in norm_raw or w in low_raw
            for w in ("بدل", "بديل", "instead", "غيرت رايي", "changed my mind")
        )

        if turn_matched:
            qty_exp_by_idx = [bool(it.quantity_explicit) for it in extraction.items]
            invalid_qty_note = extraction.invalid_quantity_note
            draft_items_payload = []
            for idx, ln in enumerate(turn_matched):
                item_qty = ln.quantity
                item_exp = qty_exp_by_idx[idx] if idx < len(qty_exp_by_idx) else True
                if invalid_qty_note and (
                    item_qty <= 0
                    or item_qty > 50
                    or (ln.unit in {"cake", "tray", "box"} and not float(item_qty).is_integer())
                    or (
                        invalid_qty_note.startswith("fractional_discrete:")
                        and invalid_qty_note.endswith(f":{ln.unit}")
                    )
                    or len(turn_matched) == 1
                ):
                    item_qty = 1.0
                    item_exp = False
                draft_items_payload.append(
                    OrderDraftItem(
                        sku=ln.item_id,
                        name_ar=ln.name_ar,
                        name_en=ln.name_en,
                        quantity=item_qty,
                        quantity_explicit=item_exp,
                        is_custom_cake=ln.is_custom_cake,
                        servings=ln.servings,
                        custom_inscription=ln.custom_inscription,
                    ).model_dump()
                )
            draft_update["items"] = draft_items_payload
            if is_item_replacement:
                draft_update["replace_items"] = True
            draft_update["quantity_explicit"] = all(
                bool(it["quantity_explicit"]) for it in draft_items_payload
            )
        elif prior_draft.items and not ambig_query and not extraction.invalid_quantity_note:
            has_unit_token = bool(
                re.search(
                    r"(?<!\S)(?:كيلو|كغ|صينيه|حبه|علبه|بوكس|سدر|kg|kilo|tray|trays|box)(?!\S)",
                    norm_raw,
                    re.IGNORECASE,
                )
            )
            if (
                not prior_draft.quantity_explicit
                or prior_draft.awaiting_slot == "quantity"
                or is_item_replacement
                or has_unit_token
                or extraction.self_correction_resolved
            ):
                qty_override = nodes._extract_quantity_fragment(
                    raw_text,
                    address_notes=extraction.delivery_address_notes,
                    date_raw=extraction.requested_date_raw,
                    time_raw=extraction.requested_time_raw,
                )
                if qty_override is not None:
                    updated_last = prior_draft.items[-1].model_copy(
                        update={"quantity": qty_override, "quantity_explicit": True}
                    )
                    replaced_list = [*prior_draft.items[:-1], updated_last]
                    draft_update["items"] = [it.model_dump() for it in replaced_list]
                    draft_update["replace_items"] = True
                    draft_update["quantity_explicit"] = all(
                        it.quantity_explicit for it in replaced_list
                    )

        if prior_draft.ambiguous_item_query and not prior_draft.ambiguous_candidates:
            draft_update["clear_ambiguous_item"] = True
        if ambig_query and ambig_candidates and not turn_matched:
            draft_update["ambiguous_item_query"] = ambig_query
            draft_update["ambiguous_candidates"] = [
                {
                    "item_id": c.item_id,
                    "name_ar": c.name_ar,
                    "name_en": c.name_en,
                    "price_jod": c.price_jod,
                }
                for c in ambig_candidates[:4]
            ]

        merged_dict = merge_order_draft(prior_draft.model_dump(), draft_update) or {}
        merged_draft = OrderDraft.model_validate(merged_dict)
        merged_lines = nodes._materialize_matched_lines(merged_draft)

        resolved_zone: DeliveryZone | None = None
        if merged_draft.fulfillment_method == "pickup":
            resolved_zone = matcher.get_zone("PICKUP")
        elif merged_draft.zone_id:
            resolved_zone = matcher.get_zone(merged_draft.zone_id)
        elif merged_draft.delivery_zone:
            resolved_zone = matcher.match_zone(merged_draft.delivery_zone)

        merged_delivery_mode: DeliveryMode = (
            merged_draft.fulfillment_method
            if merged_draft.fulfillment_method in {"delivery", "pickup"}
            else "unknown"
        )

        # 4a. Deterministic date & time logical validation (preserve valid fields, reject bad date/time early)
        if merged_draft.requested_date_raw or merged_draft.requested_time_raw:
            dt_val = nodes.scheduler.validate_datetime(
                date_raw=merged_draft.requested_date_raw,
                time_raw=merged_draft.requested_time_raw,
                reference_now=now_dt,
            )
            if dt_val.valid:
                resolved_dt = dt_val.customer_requested_at or dt_val.slot_start
                if resolved_dt and (
                    merged_draft.requested_datetime != resolved_dt
                    or merged_draft.datetime_issue is not None
                ):
                    draft_update["requested_datetime"] = resolved_dt
                    draft_update.pop("clear_requested_datetime", None)
                    draft_update["clear_datetime_issue"] = True
                    draft_update.pop("datetime_issue", None)
                    merged_dict = merge_order_draft(prior_draft.model_dump(), draft_update) or {}
                    merged_draft = OrderDraft.model_validate(merged_dict)
            elif dt_val.error_code in _ACTIVE_DT_ERRORS:
                raw_bad_date = merged_draft.requested_date_raw
                raw_bad_time = merged_draft.requested_time_raw
                if dt_val.error_code in _DATE_ONLY_CLEAR_ERRORS:
                    draft_update["clear_requested_date_raw"] = True
                    draft_update.pop("requested_date_raw", None)
                    if (merged_draft.requested_time_raw or "").strip():
                        p_t = nodes.scheduler._parse_time_part(
                            date_raw=None,
                            time_raw=merged_draft.requested_time_raw,
                            now=now_dt,
                        )
                        dec_t = p_t.hour + (p_t.minute / 60.0)
                        if (
                            p_t.invalid_clock
                            or not p_t.matched
                            or dec_t < OPERATING_START_HOUR
                            or dec_t > OPERATING_END_HOUR
                        ):
                            draft_update["clear_requested_time_raw"] = True
                            draft_update.pop("requested_time_raw", None)
                else:
                    draft_update["clear_requested_time_raw"] = True
                    draft_update.pop("requested_time_raw", None)
                draft_update["clear_requested_datetime"] = True
                draft_update.pop("requested_datetime", None)
                draft_update["datetime_issue"] = dt_val.error_code
                draft_update.pop("clear_datetime_issue", None)
                draft_update["customer_confirmed"] = False

                val_slots: list[dict[str, Any]] = []
                if merged_lines:
                    bookings = await nodes.gateway.list_oven_bookings()
                    cat_lookup = {c.item_id: c for c in matcher.catalog}
                    req_units, min_lead = nodes.scheduler.compute_requirements(
                        merged_lines, cat_lookup
                    )
                    val_slots = nodes.scheduler._find_nearest_available_slots(
                        start_from=now_dt + timedelta(hours=min_lead),
                        req_units=req_units,
                        min_lead_hours=min_lead,
                        existing_bookings=bookings,
                        now=now_dt,
                        limit=3,
                    )
                if val_slots:
                    draft_update["suggested_slots"] = val_slots
                    draft_update.pop("clear_suggested_slots", None)
                else:
                    draft_update["clear_suggested_slots"] = True
                    draft_update.pop("suggested_slots", None)

                merged_dict = merge_order_draft(prior_draft.model_dump(), draft_update) or {}
                merged_draft = OrderDraft.model_validate(merged_dict)
                merged_lines = nodes._materialize_matched_lines(merged_draft)

                if not extraction.invalid_quantity_note and not true_unmatched:
                    _record_item_and_zone_facts(
                        nodes,
                        thread_id=thread_id,
                        plan_id=plan_id,
                        matched_lines=merged_lines,
                        zone=resolved_zone,
                        ambig_candidates=ambig_candidates,
                        merged_draft=merged_draft,
                        unmatched_zone_query=extraction.delivery_zone_raw or merged_draft.delivery_zone,
                    )
                    _record_validation_facts(
                        nodes,
                        thread_id=thread_id,
                        plan_id=plan_id,
                        error_code=dt_val.error_code or "invalid_datetime",
                        reason_ar=dt_val.reason_ar or "الموعد غير صالح.",
                        reason_en=dt_val.reason_en or "The requested date/time is invalid.",
                        now_dt=now_dt,
                        raw_date=raw_bad_date,
                        raw_time=raw_bad_time,
                        suggested_slots=val_slots,
                    )
                    item_prices = {ln.item_id: ln.unit_price_jod for ln in merged_lines}
                    val_reply = nodes.s2_responder.format_validation_reply(
                        error_code=dt_val.error_code or "invalid_datetime",
                        reason_ar=dt_val.reason_ar or "الموعد غير صالح.",
                        reason_en=dt_val.reason_en or "The requested date/time is invalid.",
                        lang=lang,
                        raw_customer_text=raw_text,
                        draft=merged_draft,
                        today_display=format_date_display(now_dt, lang=lang),
                        current_time_hhmm=now_dt.strftime("%H:%M"),
                        suggested_slots=val_slots,
                        item_prices=item_prices,
                        zone_fee_jod=resolved_zone.fee_jod if resolved_zone else None,
                        chat_history=chat_history,
                    )
                    fallback_msg = dt_val.reason_en if lang == "en" else dt_val.reason_ar
                    reply = nodes._grounded_reply(val_reply, fallback_msg or safe_abstain_reply(lang), plan_id)
                    draft_update["awaiting_slot"] = "requested_datetime"
                    draft_update["record_asked_slot"] = "requested_datetime"
                    draft_update["last_bot_reply"] = reply
                    draft_update["last_bot_reply_hash"] = compute_reply_hash(reply)
                    dispatches = await nodes._maybe_send_whatsapp_reply(state, reply)
                    return {
                        "active_plan_id": plan_id,
                        "extraction_result": extraction.model_dump(),
                        "pending_clarification_state": extraction.model_dump(),
                        "order_draft": nodes._emit_draft_update(state, prior_draft, draft_update),
                        "matched_lines": [ln.model_dump() for ln in merged_lines],
                        "unmatched_queries": true_unmatched,
                        "delivery_zone": resolved_zone.model_dump() if resolved_zone else None,
                        "clarification_needed": True,
                        "execution_path": "ORDER_SLOT_FILL",
                        "customer_reply": reply,
                        "existing_order": existing_order,
                        "whatsapp_dispatches": dispatches,
                        "audit_hashes": audit_hashes,
                        "chat_history": [{"role": "assistant", "text": reply}],
                        "trace_events": [
                            *trace_events,
                            {
                                "step": "validate_datetime",
                                "valid": False,
                                "error_code": dt_val.error_code,
                                "llm_errors": llm_errors,
                            },
                        ],
                    }
            elif dt_val.error_code == "missing_date":
                draft_update["clear_requested_datetime"] = True
                draft_update.pop("requested_datetime", None)
                draft_update["clear_datetime_issue"] = True
                draft_update.pop("datetime_issue", None)
                merged_dict = merge_order_draft(prior_draft.model_dump(), draft_update) or {}
                merged_draft = OrderDraft.model_validate(merged_dict)
                merged_lines = nodes._materialize_matched_lines(merged_draft)
                dt_is_next = merged_draft.missing_slots()[:1] == ["requested_datetime"]
                if (
                    dt_is_next
                    and not extraction.invalid_quantity_note
                    and not true_unmatched
                ):
                    _record_item_and_zone_facts(
                        nodes,
                        thread_id=thread_id,
                        plan_id=plan_id,
                        matched_lines=merged_lines,
                        zone=resolved_zone,
                        ambig_candidates=ambig_candidates,
                        merged_draft=merged_draft,
                        unmatched_zone_query=extraction.delivery_zone_raw or merged_draft.delivery_zone,
                    )
                    _record_validation_facts(
                        nodes,
                        thread_id=thread_id,
                        plan_id=plan_id,
                        error_code="missing_date",
                        reason_ar=dt_val.reason_ar or "بأي يوم بتحب تكون الطلبية جاهزة؟",
                        reason_en=dt_val.reason_en or "Which date would you like your order ready?",
                        now_dt=now_dt,
                        raw_time=merged_draft.requested_time_raw,
                    )
                    item_prices = {ln.item_id: ln.unit_price_jod for ln in merged_lines}
                    val_reply = nodes.s2_responder.format_validation_reply(
                        error_code="missing_date",
                        reason_ar=dt_val.reason_ar or "بأي يوم بتحب تكون الطلبية جاهزة؟",
                        reason_en=dt_val.reason_en or "Which date would you like your order ready?",
                        lang=lang,
                        raw_customer_text=raw_text,
                        draft=merged_draft,
                        today_display=format_date_display(now_dt, lang=lang),
                        current_time_hhmm=now_dt.strftime("%H:%M"),
                        item_prices=item_prices,
                        zone_fee_jod=resolved_zone.fee_jod if resolved_zone else None,
                        chat_history=chat_history,
                    )
                    fallback_msg = dt_val.reason_en if lang == "en" else dt_val.reason_ar
                    reply = nodes._grounded_reply(val_reply, fallback_msg or safe_abstain_reply(lang), plan_id)
                    draft_update["awaiting_slot"] = "requested_datetime"
                    draft_update["record_asked_slot"] = "requested_datetime"
                    draft_update["last_bot_reply"] = reply
                    draft_update["last_bot_reply_hash"] = compute_reply_hash(reply)
                    dispatches = await nodes._maybe_send_whatsapp_reply(state, reply)
                    return {
                        "active_plan_id": plan_id,
                        "extraction_result": extraction.model_dump(),
                        "pending_clarification_state": extraction.model_dump(),
                        "order_draft": nodes._emit_draft_update(state, prior_draft, draft_update),
                        "matched_lines": [ln.model_dump() for ln in merged_lines],
                        "unmatched_queries": true_unmatched,
                        "delivery_zone": resolved_zone.model_dump() if resolved_zone else None,
                        "clarification_needed": True,
                        "execution_path": "ORDER_SLOT_FILL",
                        "customer_reply": reply,
                        "existing_order": existing_order,
                        "whatsapp_dispatches": dispatches,
                        "audit_hashes": audit_hashes,
                        "chat_history": [{"role": "assistant", "text": reply}],
                        "trace_events": [
                            *trace_events,
                            {
                                "step": "validate_datetime",
                                "valid": False,
                                "error_code": "missing_date",
                                "llm_errors": llm_errors,
                            },
                        ],
                    }

        # 4b. Deterministic invalid quantity validation
        if extraction.invalid_quantity_note and not true_unmatched:
            q_reason_ar, q_reason_en = _build_invalid_quantity_reason(extraction.invalid_quantity_note)
            _record_item_and_zone_facts(
                nodes,
                thread_id=thread_id,
                plan_id=plan_id,
                matched_lines=merged_lines,
                zone=resolved_zone,
                ambig_candidates=ambig_candidates,
                merged_draft=merged_draft,
                unmatched_zone_query=extraction.delivery_zone_raw or merged_draft.delivery_zone,
            )
            _record_validation_facts(
                nodes,
                thread_id=thread_id,
                plan_id=plan_id,
                error_code="invalid_quantity",
                reason_ar=q_reason_ar,
                reason_en=q_reason_en,
                now_dt=now_dt,
                raw_qty_note=extraction.invalid_quantity_note,
            )
            item_prices = {ln.item_id: ln.unit_price_jod for ln in merged_lines}
            val_reply = nodes.s2_responder.format_validation_reply(
                error_code="invalid_quantity",
                reason_ar=q_reason_ar,
                reason_en=q_reason_en,
                lang=lang,
                raw_customer_text=raw_text,
                draft=merged_draft,
                today_display=format_date_display(now_dt, lang=lang),
                current_time_hhmm=now_dt.strftime("%H:%M"),
                item_prices=item_prices,
                zone_fee_jod=resolved_zone.fee_jod if resolved_zone else None,
                chat_history=chat_history,
            )
            fallback_msg = q_reason_en if lang == "en" else q_reason_ar
            reply = nodes._grounded_reply(val_reply, fallback_msg, plan_id)
            draft_update["awaiting_slot"] = "quantity"
            draft_update["record_asked_slot"] = "quantity"
            draft_update["last_bot_reply"] = reply
            draft_update["last_bot_reply_hash"] = compute_reply_hash(reply)
            dispatches = await nodes._maybe_send_whatsapp_reply(state, reply)
            return {
                "active_plan_id": plan_id,
                "extraction_result": extraction.model_dump(),
                "pending_clarification_state": extraction.model_dump(),
                "order_draft": nodes._emit_draft_update(state, prior_draft, draft_update),
                "matched_lines": [ln.model_dump() for ln in merged_lines],
                "unmatched_queries": true_unmatched,
                "delivery_zone": resolved_zone.model_dump() if resolved_zone else None,
                "clarification_needed": True,
                "execution_path": "ORDER_SLOT_FILL",
                "customer_reply": reply,
                "existing_order": existing_order,
                "whatsapp_dispatches": dispatches,
                "audit_hashes": audit_hashes,
                "chat_history": [{"role": "assistant", "text": reply}],
                "trace_events": [
                    *trace_events,
                    {
                        "step": "validate_quantity",
                        "valid": False,
                        "note": extraction.invalid_quantity_note,
                        "llm_errors": llm_errors,
                    },
                ],
            }

        missing_slots = merged_draft.missing_slots()

        user_gave_new_info = (
            [it.model_dump() for it in merged_draft.items]
            != [it.model_dump() for it in prior_draft.items]
            or merged_draft.ambiguous_item_query != prior_draft.ambiguous_item_query
            or merged_draft.fulfillment_method != prior_draft.fulfillment_method
            or merged_draft.delivery_zone != prior_draft.delivery_zone
            or merged_draft.zone_id != prior_draft.zone_id
            or merged_draft.delivery_address != prior_draft.delivery_address
            or merged_draft.requested_date_raw != prior_draft.requested_date_raw
            or merged_draft.requested_time_raw != prior_draft.requested_time_raw
            or merged_draft.requested_datetime != prior_draft.requested_datetime
            or (bool(extraction.customer_name) and merged_draft.customer_name != prior_draft.customer_name)
            or merged_draft.cake_inscription != prior_draft.cake_inscription
            or merged_draft.injection_detected != prior_draft.injection_detected
            or merged_draft.quantity_explicit != prior_draft.quantity_explicit
        )

        # Customer Echo Confirmation check
        if (
            prior_draft.awaiting_slot == "customer_confirmation"
            and not missing_slots
            and not merged_draft.rejected_zone_query
            and is_pure_customer_confirmation(raw_text, has_extracted_edits=user_gave_new_info)
        ):
            draft_update["customer_confirmed"] = True
            merged_dict = merge_order_draft(prior_draft.model_dump(), draft_update) or {}
            merged_draft = OrderDraft.model_validate(merged_dict)
            merged_lines = nodes._materialize_matched_lines(merged_draft)

        prev_ext = state.get("extraction_result") or state.get("pending_clarification_state") or {}
        merged_extraction = extraction.model_copy(
            update={
                "items": [
                    ExtractedItem(
                        raw_name=ln.name_ar,
                        quantity=ln.quantity,
                        unit=ln.unit,
                        servings=ln.servings,
                        custom_inscription=ln.custom_inscription,
                    )
                    for ln in merged_lines
                ],
                "ambiguous_item_query": merged_draft.ambiguous_item_query,
                "delivery_mode": merged_delivery_mode,
                "delivery_zone_raw": (
                    resolved_zone.name_ar if resolved_zone else merged_draft.delivery_zone
                ),
                "delivery_address_notes": merged_draft.delivery_address,
                "requested_date_raw": merged_draft.requested_date_raw,
                "requested_time_raw": merged_draft.requested_time_raw,
                "customer_name": merged_draft.customer_name,
                "customer_phone": merged_draft.customer_phone,
                "cake_inscription": merged_draft.cake_inscription,
                "missing_fields": [],
                "clarification_question_ar": None,
                "injection_detected": merged_draft.injection_detected,
                "discount_request_ignored": merged_draft.discount_request_ignored,
                "is_repeat_order": extraction.is_repeat_order
                or bool(prev_ext.get("is_repeat_order")),
                "is_edit_order": extraction.is_edit_order
                or bool(prev_ext.get("is_edit_order")),
            }
        )

        _record_item_and_zone_facts(
            nodes,
            thread_id=thread_id,
            plan_id=plan_id,
            matched_lines=merged_lines,
            zone=resolved_zone,
            ambig_candidates=ambig_candidates,
            merged_draft=merged_draft,
            unmatched_zone_query=extraction.delivery_zone_raw or merged_draft.delivery_zone,
        )

        extra_notes: list[str] = []
        if merged_draft.injection_detected or merged_draft.discount_request_ignored:
            extra_notes.append(
                "Note: Catalog prices are fixed and cannot be altered via chat."
                if lang == "en"
                else "ملاحظة: الأسعار ثابتة حسب القائمة الرسمية ولا يمكن تعديلها عبر المحادثة."
            )
        if has_cancel_in_compound or merged_draft.cancel_requested:
            extra_notes.append(
                "Note: if you want to cancel a previous order, I'll forward it to the bakery owner for review."
                if lang == "en"
                else "ملاحظة: إذا بتحب تلغي الطلب القديم، رح نحوّل طلب الإلغاء للمالك للمراجعة قبل أي إجراء."
            )
        extra_ctx = "\n".join(extra_notes).strip()

        # 5. Deterministic quote & oven slot check when all required slots are filled
        quote_pricing: PricingBreakdown | None = None
        quote_oven_slot: OvenSlotCheckResult | None = None
        current_summary_hash: str | None = None
        if not missing_slots and not merged_draft.rejected_zone_query and merged_lines and not true_unmatched:
            quote_pricing = PricingEngine.calculate(merged_lines, merged_delivery_mode, resolved_zone)
            bookings = await nodes.gateway.list_oven_bookings()
            cat_lookup = {c.item_id: c for c in matcher.catalog}
            quote_oven_slot = nodes.scheduler.evaluate_slot(
                lines=merged_lines,
                catalog_lookup=cat_lookup,
                date_raw=merged_draft.requested_date_raw,
                time_raw=merged_draft.requested_time_raw,
                existing_bookings=bookings,
                reference_now=now_dt,
            )
            resolved_dt_val = (
                quote_oven_slot.customer_requested_at or quote_oven_slot.requested_slot_start
            )
            if merged_draft.requested_datetime != resolved_dt_val:
                draft_update["requested_datetime"] = resolved_dt_val
                merged_draft = merged_draft.model_copy(
                    update={"requested_datetime": resolved_dt_val}
                )
            if is_slot_blocking(quote_oven_slot) and quote_oven_slot.suggested_slots:
                draft_update["suggested_slots"] = quote_oven_slot.suggested_slots
                merged_draft = merged_draft.model_copy(
                    update={"suggested_slots": quote_oven_slot.suggested_slots}
                )
            elif not is_slot_blocking(quote_oven_slot) and (
                merged_draft.suggested_slots or prior_draft.suggested_slots
            ):
                draft_update["clear_suggested_slots"] = True
                merged_draft = merged_draft.model_copy(update={"suggested_slots": []})

            if (
                merged_draft.customer_stated_total_jod is not None
                and abs(merged_draft.customer_stated_total_jod - quote_pricing.total_jod) > 0.01
                and not (merged_draft.injection_detected or merged_draft.discount_request_ignored)
            ):
                stated = merged_draft.customer_stated_total_jod
                if (
                    abs(stated - quote_pricing.subtotal_jod) <= 0.01
                    and quote_pricing.delivery_fee_jod > 0
                    and resolved_zone is not None
                ):
                    extra_notes.append(
                        f"Note: the {stated:.2f} JOD mentioned is for the items subtotal; "
                        f"including delivery to {resolved_zone.name_en} ({quote_pricing.delivery_fee_jod:.2f} JOD), "
                        f"the total is {quote_pricing.total_jod:.2f} JOD."
                        if lang == "en"
                        else f"ملاحظة: المبلغ المذكور ({stated:.2f} د.أ) هو للأصناف فقط؛ مع رسوم التوصيل إلى {resolved_zone.name_ar} "
                        f"({quote_pricing.delivery_fee_jod:.2f} د.أ) يصبح الإجمالي {quote_pricing.total_jod:.2f} د.أ."
                    )
                else:
                    extra_notes.append(
                        f"Note: based on our official catalog prices, the total is {quote_pricing.total_jod:.2f} JOD "
                        f"(not {stated:.2f} JOD)."
                        if lang == "en"
                        else f"ملاحظة: حسب الأسعار الرسمية بالقائمة، الإجمالي الفعلي هو {quote_pricing.total_jod:.2f} د.أ "
                        f"(وليس {stated:.2f} د.أ)."
                    )

            # Keep soft capacity conflicts escalatable AFTER explicit customer confirmation,
            # while hard-blocking missing, past, or short lead-time slots.
            hard_blocked = is_slot_blocking(quote_oven_slot) and not is_soft_capacity_conflict(
                quote_oven_slot
            )
            if hard_blocked:
                draft_update["customer_confirmed"] = False
                merged_draft = merged_draft.model_copy(update={"customer_confirmed": False})

            current_summary_hash = compute_order_summary_hash(
                merged_draft,
                quote_pricing,
                resolved_slot_start=resolved_dt_val,
            )
            if (
                not hard_blocked
                and merged_draft.customer_confirmed
                and merged_draft.summary_hash is None
                and prior_draft.last_echoed_summary_hash == current_summary_hash
            ):
                draft_update["summary_hash"] = current_summary_hash
                merged_draft = merged_draft.model_copy(update={"summary_hash": current_summary_hash})
            _record_quote_facts(
                nodes,
                thread_id=thread_id,
                plan_id=plan_id,
                pricing=quote_pricing,
                oven_slot=quote_oven_slot,
                lines=merged_lines,
                zone=resolved_zone,
                customer_stated_total_jod=merged_draft.customer_stated_total_jod,
            )

        # 6. Deterministic slot gate (ask missing slot OR echo summary for customer confirmation)
        if not true_unmatched:
            gate_decision = evaluate_slot_gate(
                draft=merged_draft,
                supported_zones=matcher.zones,
                lang=lang,
                current_summary_hash=current_summary_hash,
                ambiguous_candidates=ambig_candidates,
                oven_slot=quote_oven_slot,
            )
            trace_events.append(
                {
                    "step": "slot_gate",
                    "action": gate_decision.action,
                    "target_slot": gate_decision.target_slot,
                    "missing_slots": gate_decision.missing_slots,
                    "ask_count": gate_decision.ask_count,
                }
            )

            if gate_decision.action in {"UNSUPPORTED_ZONE", "ASK_SLOT"}:
                item_prices = {ln.item_id: ln.unit_price_jod for ln in merged_lines}
                effective_extra = extra_ctx
                frustrated_empty = (
                    is_frustration_or_insult(raw_text) and not turn_matched and not user_gave_new_info
                )
                if frustrated_empty:
                    apology = (
                        'Sorry for the confusion! Let\'s sort your order quickly (or type /menu to see all items).'
                        if lang == "en"
                        else "آسف على اللخبطة! خلينا نرتب طلبك بشكل سريع (أو اكتب /menu لعرض القائمة)."
                    )
                    effective_extra = f"{apology}\n{effective_extra}".strip() if effective_extra else apology
                slot_reply = nodes.s2_responder.format_gate_reply(
                    decision=gate_decision,
                    draft=merged_draft,
                    zone_fee_jod=resolved_zone.fee_jod if resolved_zone else None,
                    item_prices=item_prices,
                    extra_context=effective_extra,
                    include_ack=bool(user_gave_new_info) and not frustrated_empty,
                    raw_customer_text=raw_text,
                    chat_history=chat_history,
                )
                grounded_slot = nodes._grounded_reply(slot_reply, gate_decision.message, plan_id)
                reply, repeated_guarded = nodes._apply_anti_repetition_guard(
                    candidate_reply=grounded_slot,
                    prior_draft=prior_draft,
                    merged_draft=merged_draft,
                    raw_text=raw_text,
                    user_gave_new_info=user_gave_new_info,
                    missing_slots=gate_decision.missing_slots,
                    zone_fee_jod=resolved_zone.fee_jod if resolved_zone else None,
                    item_prices=item_prices,
                    chat_history=chat_history,
                    gate_decision=gate_decision,
                    supported_zones=matcher.zones,
                    ambiguous_candidates=ambig_candidates,
                )
                if gate_decision.target_slot:
                    draft_update["awaiting_slot"] = gate_decision.target_slot
                    draft_update["record_asked_slot"] = gate_decision.target_slot
                draft_update["last_bot_reply"] = reply
                draft_update["last_bot_reply_hash"] = compute_reply_hash(reply)
                dispatches = await nodes._maybe_send_whatsapp_reply(state, reply)
                zone_out = (
                    unavailable_zone_obj.model_dump()
                    if unavailable_zone_obj is not None
                    else (resolved_zone.model_dump() if resolved_zone else None)
                )
                return {
                    "active_plan_id": plan_id,
                    "extraction_result": merged_extraction.model_dump(),
                    "pending_clarification_state": merged_extraction.model_dump(),
                    "order_draft": nodes._emit_draft_update(state, prior_draft, draft_update),
                    "matched_lines": [ln.model_dump() for ln in merged_lines],
                    "unmatched_queries": true_unmatched,
                    "delivery_zone": zone_out,
                    "clarification_needed": True,
                    "execution_path": "ORDER_SLOT_FILL",
                    "customer_reply": reply,
                    "existing_order": existing_order,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": reply}],
                    "trace_events": [
                        *trace_events,
                        {
                            "step": "process_order",
                            "gate_action": gate_decision.action,
                            "target_slot": gate_decision.target_slot,
                            "anti_repetition_triggered": repeated_guarded,
                            "llm_errors": llm_errors,
                        },
                    ],
                }

            if (
                gate_decision.action == "NEEDS_CUSTOMER_CONFIRMATION"
                and quote_pricing is not None
                and quote_oven_slot is not None
                and current_summary_hash is not None
            ):
                already_echoed = prior_draft.last_echoed_summary_hash == current_summary_hash
                same_run_sent = any(
                    r.event_type == "customer_echo_summary_sent"
                    and r.run_id == run_id
                    and r.payload.get("summary_hash") == current_summary_hash
                    for r in nodes.ledger.get_thread_records(thread_id)
                )
                slot_blocked = is_slot_blocking(quote_oven_slot)
                hard_slot_blocked = slot_blocked and not is_soft_capacity_conflict(quote_oven_slot)
                if same_run_sent:
                    echo_reply = ""
                    dispatches = list(state.get("whatsapp_dispatches") or [])
                elif already_echoed and not hard_slot_blocked:
                    echo_reply = render_confirmation_reprompt(lang)
                    dispatches = await nodes._maybe_send_whatsapp_reply(state, echo_reply)
                else:
                    echo_raw = render_customer_echo_summary(
                        merged_draft,
                        merged_lines,
                        quote_pricing,
                        lang=lang,
                        oven_slot=quote_oven_slot,
                        zone=resolved_zone,
                        extra_notes=extra_notes,
                    )
                    echo_reply = nodes._grounded_reply(echo_raw, echo_raw, plan_id)
                    if not already_echoed:
                        echo_rec = nodes.ledger.append(
                            thread_id=thread_id,
                            run_id=run_id,
                            event_type="customer_echo_summary_sent",
                            actor="slot_gate",
                            payload={
                                "summary_hash": current_summary_hash,
                                "total_jod": quote_pricing.total_jod,
                                "deposit_jod": quote_pricing.deposit_required_jod,
                                "slot_blocked": slot_blocked,
                                "soft_capacity_conflict": is_soft_capacity_conflict(quote_oven_slot),
                            },
                        )
                        audit_hashes.append(echo_rec.entry_hash)
                    dispatches = await nodes._maybe_send_whatsapp_reply(state, echo_reply)

                next_awaiting = (
                    "requested_datetime" if hard_slot_blocked else "customer_confirmation"
                )
                draft_update["summary_hash"] = current_summary_hash
                draft_update["last_echoed_summary_hash"] = current_summary_hash
                draft_update["customer_confirmed"] = False
                draft_update["awaiting_slot"] = next_awaiting
                draft_update["record_asked_slot"] = next_awaiting
                if echo_reply:
                    draft_update["last_bot_reply"] = echo_reply
                    draft_update["last_bot_reply_hash"] = compute_reply_hash(echo_reply)
                return {
                    "active_plan_id": plan_id,
                    "extraction_result": merged_extraction.model_dump(),
                    "pending_clarification_state": merged_extraction.model_dump(),
                    "order_draft": nodes._emit_draft_update(state, prior_draft, draft_update),
                    "matched_lines": [ln.model_dump() for ln in merged_lines],
                    "unmatched_queries": true_unmatched,
                    "delivery_zone": resolved_zone.model_dump() if resolved_zone else None,
                    "pricing": quote_pricing.model_dump(),
                    "oven_slot": quote_oven_slot.model_dump(),
                    "clarification_needed": True,
                    "execution_path": "ORDER_CUSTOMER_CONFIRM",
                    "customer_reply": echo_reply,
                    "existing_order": existing_order,
                    "whatsapp_dispatches": dispatches,
                    "audit_hashes": audit_hashes,
                    "chat_history": [{"role": "assistant", "text": echo_reply}] if echo_reply else [],
                    "trace_events": [
                        *trace_events,
                        {
                            "step": "customer_echo_summary",
                            "summary_hash": current_summary_hash,
                            "echo_summary_suppressed_replay": same_run_sent,
                        },
                    ],
                }

        # Partial unmatched items check
        if true_unmatched:
            alts = [c.name_ar for c in matcher.search_menu_for_inquiry(true_unmatched[0], top_k=2)]
            alt_txt = f" (هل تقصد: {' أو '.join(alts)}؟)" if alts else ""
            critic_msg = (
                f"تم التعرّف على جزء من طلبك، لكن تعذر مطابقة: «{'، '.join(true_unmatched)}»{alt_txt}. "
                "ممكن توضّح الاسم الدقيق أو تأكد إذا نكمل بالمتوفر فقط؟"
            )
            draft_update["last_bot_reply"] = critic_msg
            draft_update["last_bot_reply_hash"] = compute_reply_hash(critic_msg)
            dispatches = await nodes._maybe_send_whatsapp_reply(state, critic_msg)
            return {
                "active_plan_id": plan_id,
                "extraction_result": merged_extraction.model_dump(),
                "pending_clarification_state": merged_extraction.model_dump(),
                "order_draft": nodes._emit_draft_update(state, prior_draft, draft_update),
                "matched_lines": [ln.model_dump() for ln in merged_lines],
                "delivery_zone": resolved_zone.model_dump() if resolved_zone else None,
                "unmatched_queries": true_unmatched,
                "clarification_needed": True,
                "execution_path": "ORDER_SLOT_FILL",
                "customer_reply": critic_msg,
                "whatsapp_dispatches": dispatches,
                "audit_hashes": audit_hashes,
                "chat_history": [{"role": "assistant", "text": critic_msg}],
                "trace_events": [{"step": "partial_unmatched", "unmatched": true_unmatched}],
            }

        # 7. Customer confirmed! Compute authoritative pricing, BOM inventory, and oven slot.
        pricing = quote_pricing or PricingEngine.calculate(
            merged_lines, merged_delivery_mode, resolved_zone
        )
        stock, bookings = await asyncio.gather(
            nodes.gateway.read_inventory(),
            nodes.gateway.list_oven_bookings(),
        )
        inv_check = inv_engine.check_bom(merged_lines, current_stock=stock)
        oven_slot = quote_oven_slot or nodes.scheduler.evaluate_slot(
            lines=merged_lines,
            catalog_lookup={c.item_id: c for c in matcher.catalog},
            date_raw=merged_extraction.requested_date_raw,
            time_raw=merged_extraction.requested_time_raw,
            existing_bookings=bookings,
            reference_now=now_dt,
        )
        _record_quote_facts(
            nodes,
            thread_id=thread_id,
            plan_id=plan_id,
            pricing=pricing,
            oven_slot=oven_slot,
            lines=merged_lines,
            zone=resolved_zone,
            customer_stated_total_jod=merged_draft.customer_stated_total_jod,
        )

        # Hard slot gate (defense-in-depth): NEVER escalate to the owner with a missing,
        # conflicted-blackout, past, or short lead-time slot. Soft capacity conflicts
        # (`not available and lead_time_ok`) ARE allowed as an explicit exception card
        # marked `slot_conflict=True` so the owner can approve with override or reschedule.
        if is_slot_blocking(oven_slot) and not is_soft_capacity_conflict(oven_slot):
            echo_raw = render_customer_echo_summary(
                merged_draft,
                merged_lines,
                pricing,
                lang=lang,
                oven_slot=oven_slot,
                zone=resolved_zone,
                extra_notes=extra_notes,
            )
            blocked_reply = nodes._grounded_reply(echo_raw, echo_raw, plan_id)
            dispatches = await nodes._maybe_send_whatsapp_reply(state, blocked_reply)
            draft_update["customer_confirmed"] = False
            draft_update["awaiting_slot"] = "requested_datetime"
            draft_update["record_asked_slot"] = "requested_datetime"
            if oven_slot.suggested_slots:
                draft_update["suggested_slots"] = oven_slot.suggested_slots
            draft_update["last_bot_reply"] = blocked_reply
            draft_update["last_bot_reply_hash"] = compute_reply_hash(blocked_reply)
            blocked_rec = nodes.ledger.append(
                thread_id=thread_id,
                run_id=run_id,
                event_type="hitl_blocked_invalid_slot",
                actor="slot_gate",
                payload={
                    "requested_slot": oven_slot.requested_slot_start,
                    "available": oven_slot.available,
                    "lead_time_ok": oven_slot.lead_time_ok,
                    "conflict_reason": oven_slot.conflict_reason,
                },
            )
            audit_hashes.append(blocked_rec.entry_hash)
            return {
                "active_plan_id": plan_id,
                "extraction_result": merged_extraction.model_dump(),
                "pending_clarification_state": merged_extraction.model_dump(),
                "order_draft": nodes._emit_draft_update(state, prior_draft, draft_update),
                "matched_lines": [ln.model_dump() for ln in merged_lines],
                "unmatched_queries": true_unmatched,
                "delivery_zone": resolved_zone.model_dump() if resolved_zone else None,
                "pricing": pricing.model_dump(),
                "oven_slot": oven_slot.model_dump(),
                "approval_card": None,
                "hitl_dispatched": False,
                "clarification_needed": True,
                "execution_path": "ORDER_CUSTOMER_CONFIRM",
                "customer_reply": blocked_reply,
                "existing_order": existing_order,
                "whatsapp_dispatches": dispatches,
                "audit_hashes": audit_hashes,
                "chat_history": [{"role": "assistant", "text": blocked_reply}],
                "trace_events": [
                    *trace_events,
                    {
                        "step": "slot_gate_hard_block",
                        "available": oven_slot.available,
                        "lead_time_ok": oven_slot.lead_time_ok,
                        "conflict_reason": oven_slot.conflict_reason,
                    },
                ],
            }

        verified_existing_order_id: str | None = None
        has_cancel_effective = has_cancel_in_compound or merged_draft.cancel_requested
        if merged_extraction.target_order_id or has_cancel_effective:
            owner_last = existing_order or await nodes.gateway.read_customer_last_order(customer_phone)
            if owner_last and (
                not merged_extraction.target_order_id
                or owner_last.get("order_id") == merged_extraction.target_order_id
            ):
                verified_existing_order_id = str(owner_last["order_id"])
                existing_order = owner_last

        security_banner: str | None = None
        if (
            merged_extraction.injection_detected
            or merged_extraction.discount_request_ignored
            or merged_draft.injection_detected
            or merged_draft.discount_request_ignored
        ):
            security_banner = (
                "🛡️ تنبيه أمان: حاول العميل فرض خصم/تجاوز السعر أو حقن تعليمات؛ "
                "تم تجاهله وتطبيق تسعير الكتالوج الحتمي (خصم = 0.00 دينار)."
            )

        approval_id = f"ORD-{uuid.uuid4().hex[:8].upper()}"
        evidence_bundle = nodes.ledger.build_evidence_bundle(approval_id, plan_id)
        if merged_extraction.is_repeat_order:
            card_type: Any = "repeat_order"
        elif merged_extraction.is_edit_order:
            card_type = "edit_order"
        else:
            card_type = "new_order"

        resolved_name = merged_draft.customer_name or (
            state.get("customer_name")
            if is_valid_customer_name(state.get("customer_name"))
            else "عميل"
        )
        resolved_phone = merged_draft.customer_phone or customer_phone
        items_summary = "، ".join(f"{ln.quantity:g}x {ln.name_ar}" for ln in merged_lines)
        slot_status = (
            "متاح ✅" if oven_slot.available else f"مضغوط/تعارض ⚠️ ({oven_slot.conflict_reason})"
        )
        inv_status = (
            "المكونات متوفرة ✅"
            if inv_check.sufficient
            else f"نقص في {len(inv_check.shortages)} مكونات ⚠️"
        )
        cancel_section = (
            f"\n🔄 طلب إلغاء مرفق: {verified_existing_order_id or 'لا يوجد طلب مسجل سابقاً'}"
            if has_cancel_effective
            else ""
        )
        addr_line = (
            f"\nالعنوان: {merged_draft.delivery_address}"
            if merged_draft.delivery_address and merged_delivery_mode == "delivery"
            else ""
        )
        slot_display = oven_slot.customer_requested_at or oven_slot.requested_slot_start
        summary_ar = (
            f"العميل: {resolved_name} ({resolved_phone})\n"
            f"الأصناف: {items_summary}\n"
            f"التسليم: {resolved_zone.name_ar if resolved_zone else merged_delivery_mode}{addr_line}\n"
            f"الموعد: {slot_display} ({slot_status})\n"
            f"المخزون: {inv_status}\n"
            f"الإجمالي: {pricing.total_jod:.2f} د.أ"
            + (f" | العربون: {pricing.deposit_required_jod:.2f} د.أ" if pricing.deposit_required_jod > 0 else "")
            + f"{cancel_section}"
        )
        summary_en = (
            f"{items_summary} | Total: {pricing.total_jod:.2f} JOD | "
            + (f"Deposit: {pricing.deposit_required_jod:.2f} JOD | " if pricing.deposit_required_jod > 0 else "")
            + f"Slot OK: {oven_slot.available}"
        )
        chosen_t = (
            slot_display[11:16]
            if len(slot_display) >= 16
            else slot_display
        )
        considered_summary = (
            f"تم اختيار {chosen_t} (متاح)"
            if oven_slot.available
            else f"المطلوب {chosen_t} غير متاح ({oven_slot.conflict_reason or 'تعارض'})"
        )
        if not oven_slot.available and oven_slot.suggested_slots:
            alts_txt = "، ".join(
                s.get("slot_start", "")[11:16]
                for s in oven_slot.suggested_slots[:2]
                if s.get("slot_start")
            )
            if alts_txt:
                considered_summary += f"؛ بدائل: {alts_txt}"

        has_slot_conflict = not oven_slot.available
        slot_conflict_reason = (
            (oven_slot.conflict_reason or "الفرن مشغول في هذا الموعد")
            if has_slot_conflict
            else None
        )
        if has_slot_conflict:
            conflict_banner = f"⚠️ الفرن مشغول في هذا الموعد ({slot_conflict_reason}) — طلب استثنائي للمراجعة"
            security_banner = (
                f"{security_banner}\n{conflict_banner}" if security_banner else conflict_banner
            )
            nodes.ledger.delete_runtime_kv(f"last_rejected_draft:{thread_id}")
        else:
            nodes.ledger.delete_runtime_kv(f"last_rejected_draft:{thread_id}")

        card = OwnerApprovalCard(
            approval_id=approval_id,
            run_id=run_id,
            thread_id=thread_id,
            card_type=card_type,
            customer_phone=resolved_phone,
            customer_name=resolved_name or "عميل",
            security_banner=security_banner,
            summary_ar=summary_ar,
            summary_en=summary_en,
            lines=merged_lines,
            pricing=pricing,
            inventory=inv_check,
            oven_slot=oven_slot,
            procurement_items=inv_check.shortages if not inv_check.sufficient else [],
            existing_order_id=verified_existing_order_id,
            delivery_mode=merged_delivery_mode,
            delivery_zone=resolved_zone.name_ar if resolved_zone else None,
            delivery_address=merged_draft.delivery_address,
            channel=state.get("channel", "whatsapp"),  # type: ignore[arg-type]
            plan_id=plan_id,
            evidence_bundle=evidence_bundle,
            considered_summary=considered_summary,
            plan_trace_summary="extract → price_order → check_bom → check_oven",
            missing_info=[],
            slot_conflict=has_slot_conflict,
            slot_conflict_reason=slot_conflict_reason,
            created_at=datetime.now(UTC).isoformat(),
        )

        nodes.broadcaster.emit(
            event_type="order_computed",
            thread_id=thread_id,
            run_id=run_id,
            plan_id=plan_id,
            model_id=merged_extraction.model_used,
            payload={
                "approval_id": approval_id,
                "total_jod": pricing.total_jod,
                "deposit_jod": pricing.deposit_required_jod,
                "oven_slot_available": oven_slot.available,
                "inventory_sufficient": inv_check.sufficient,
            },
        )
        det_rec = nodes.ledger.append(
            thread_id=thread_id,
            run_id=run_id,
            event_type="deterministic_engine_computed",
            actor="deterministic_engine",
            payload={
                "plan_id": plan_id,
                "total_jod": pricing.total_jod,
                "deposit_jod": pricing.deposit_required_jod,
                "inventory_sufficient": inv_check.sufficient,
                "oven_slot_available": oven_slot.available,
                "security_banner": bool(security_banner),
                "llm_errors": llm_errors,
            },
        )
        audit_hashes.append(det_rec.entry_hash)

        draft_update["requested_datetime"] = oven_slot.customer_requested_at or oven_slot.requested_slot_start
        draft_update["awaiting_slot"] = "ready_for_hitl"

        return {
            "active_plan_id": plan_id,
            "evidence_bundle": evidence_bundle,
            "execution_path": "FULL_ORDER",
            "extraction_result": merged_extraction.model_dump(),
            "pending_clarification_state": None,
            "order_draft": nodes._emit_draft_update(state, prior_draft, draft_update),
            "clarification_needed": False,
            "customer_reply": "",
            "matched_lines": [ln.model_dump() for ln in merged_lines],
            "unmatched_queries": [],
            "delivery_zone": resolved_zone.model_dump() if resolved_zone else None,
            "pricing": pricing.model_dump(),
            "inventory_check": inv_check.model_dump(),
            "oven_slot": oven_slot.model_dump(),
            "existing_order": existing_order,
            "approval_card": card.model_dump(),
            "audit_hashes": audit_hashes,
            "trace_events": [
                *trace_events,
                {
                    "step": "deterministic_engine",
                    "total_jod": pricing.total_jod,
                    "deposit_jod": pricing.deposit_required_jod,
                    "inventory_sufficient": inv_check.sufficient,
                    "oven_slot_available": oven_slot.available,
                    "security_banner": security_banner,
                },
            ],
        }

    except WatchdogStopError as stop_err:
        nodes.broadcaster.emit(
            event_type="watchdog_stop",
            thread_id=thread_id,
            run_id=run_id,
            plan_id=plan_id,
            model_id="deterministic",
            payload={"reason": str(stop_err), **getattr(stop_err, "details", {})},
        )
        esc_card = OwnerApprovalCard(
            approval_id=f"ESC-{uuid.uuid4().hex[:8].upper()}",
            run_id=run_id,
            thread_id=thread_id,
            card_type="complaint_escalation",
            customer_phone=customer_phone,
            customer_name=state.get("customer_name") or "عميل",
            security_banner=f"⚠️ توقف الوكيل تلقائياً (watchdog): {stop_err}",
            summary_ar=f"تصعيد لمالك المخبز:\nالرسالة: {raw_text[:300]}\nالسبب: {stop_err}",
            summary_en=f"Watchdog escalation: {stop_err}",
            channel=state.get("channel", "whatsapp"),  # type: ignore[arg-type]
            plan_id=plan_id,
            created_at=datetime.now(UTC).isoformat(),
        )
        customer_notice = (
            "We're a little busy right now — I've forwarded your request to the bakery owner."
            if lang == "en"
            else "صار في ضغط بسيط على النظام وحوّلنا طلبك للمالك للمراجعة. جرّب مرة تانية بعد لحظات."
        )
        return {
            "active_plan_id": plan_id,
            "execution_path": "OWNER_ESCALATE",
            "clarification_needed": False,
            "customer_reply": customer_notice,
            "approval_card": esc_card.model_dump(),
            "pending_clarification_state": state.get("pending_clarification_state"),
            "audit_hashes": audit_hashes,
            "trace_events": [{"step": "watchdog_stop", "reason": str(stop_err)}],
        }
