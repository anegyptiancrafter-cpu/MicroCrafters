"""Clean, direct order-processing flow: extract -> merge draft -> slot gate -> deterministic quote & HITL card."""

from __future__ import annotations

import asyncio
import re
import uuid
from datetime import UTC, datetime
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
from src.engine.menu_matcher import normalize_arabic
from src.engine.pricing import PricingEngine
from src.engine.slot_gate import (
    compute_order_summary_hash,
    evaluate_slot_gate,
    is_pure_customer_confirmation,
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
        prior_state = None if prior_draft.is_active() else state.get("pending_clarification_state")
        audio_bytes, audio_mime = nodes._turn_audio(state)
        try:
            extraction = await asyncio.wait_for(
                asyncio.to_thread(
                    extractor.extract,
                    raw_text=raw_text,
                    is_repeat_hint=(route_res.intent == "repeat_last_order"),
                    is_edit_hint=(route_res.intent == "edit_existing_order"),
                    prior_missing_state=prior_state,
                    audio_bytes=audio_bytes,
                    audio_mime=audio_mime,
                    order_draft=prior_draft.model_dump(),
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
        if extraction.delivery_mode == "pickup":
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

        if extraction.requested_date_raw:
            draft_update["requested_date_raw"] = extraction.requested_date_raw
            if prior_draft.requested_date_raw and extraction.requested_date_raw != prior_draft.requested_date_raw:
                draft_update["clear_requested_datetime"] = True
        if extraction.requested_time_raw:
            draft_update["requested_time_raw"] = extraction.requested_time_raw
            if prior_draft.requested_time_raw and extraction.requested_time_raw != prior_draft.requested_time_raw:
                draft_update["clear_requested_datetime"] = True
        if repeat_default_date and not draft_update.get("requested_date_raw"):
            draft_update["requested_date_raw"] = repeat_default_date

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
            draft_items_payload = [
                OrderDraftItem(
                    sku=ln.item_id,
                    name_ar=ln.name_ar,
                    name_en=ln.name_en,
                    quantity=ln.quantity,
                    quantity_explicit=(
                        qty_exp_by_idx[idx] if idx < len(qty_exp_by_idx) else True
                    ),
                    is_custom_cake=ln.is_custom_cake,
                    servings=ln.servings,
                    custom_inscription=ln.custom_inscription,
                ).model_dump()
                for idx, ln in enumerate(turn_matched)
            ]
            draft_update["items"] = draft_items_payload
            if is_item_replacement:
                draft_update["replace_items"] = True
            draft_update["quantity_explicit"] = all(
                bool(it["quantity_explicit"]) for it in draft_items_payload
            )
        elif prior_draft.items and not ambig_query:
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
            )
            if not merged_draft.requested_datetime:
                draft_update["requested_datetime"] = quote_oven_slot.requested_slot_start
                merged_draft = merged_draft.model_copy(
                    update={"requested_datetime": quote_oven_slot.requested_slot_start}
                )
            current_summary_hash = compute_order_summary_hash(
                merged_draft,
                quote_pricing,
                resolved_slot_start=quote_oven_slot.requested_slot_start,
            )
            if (
                merged_draft.customer_confirmed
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
            )

        # 6. Deterministic slot gate (ask missing slot OR echo summary for customer confirmation)
        if not true_unmatched:
            gate_decision = evaluate_slot_gate(
                draft=merged_draft,
                supported_zones=matcher.zones,
                lang=lang,
                current_summary_hash=current_summary_hash,
                ambiguous_candidates=ambig_candidates,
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
                if same_run_sent:
                    echo_reply = ""
                    dispatches = list(state.get("whatsapp_dispatches") or [])
                elif already_echoed:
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
                    echo_rec = nodes.ledger.append(
                        thread_id=thread_id,
                        run_id=run_id,
                        event_type="customer_echo_summary_sent",
                        actor="slot_gate",
                        payload={
                            "summary_hash": current_summary_hash,
                            "total_jod": quote_pricing.total_jod,
                            "deposit_jod": quote_pricing.deposit_required_jod,
                        },
                    )
                    audit_hashes.append(echo_rec.entry_hash)
                    dispatches = await nodes._maybe_send_whatsapp_reply(state, echo_reply)

                draft_update["summary_hash"] = current_summary_hash
                draft_update["last_echoed_summary_hash"] = current_summary_hash
                draft_update["customer_confirmed"] = False
                draft_update["awaiting_slot"] = "customer_confirmation"
                draft_update["record_asked_slot"] = "customer_confirmation"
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
        )
        _record_quote_facts(
            nodes,
            thread_id=thread_id,
            plan_id=plan_id,
            pricing=pricing,
            oven_slot=oven_slot,
            lines=merged_lines,
            zone=resolved_zone,
        )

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
        summary_ar = (
            f"العميل: {resolved_name} ({resolved_phone})\n"
            f"الأصناف: {items_summary}\n"
            f"التسليم: {resolved_zone.name_ar if resolved_zone else merged_delivery_mode}{addr_line}\n"
            f"الموعد: {oven_slot.requested_slot_start} ({slot_status})\n"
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
            oven_slot.requested_slot_start[11:16]
            if len(oven_slot.requested_slot_start) >= 16
            else oven_slot.requested_slot_start
        )
        considered_summary = (
            f"تم اختيار {chosen_t} (متاح)"
            if oven_slot.available
            else f"المطلوب {chosen_t} غير متاح ({oven_slot.conflict_reason or 'تعارض'})"
        )
        if not oven_slot.available and oven_slot.suggested_slots:
            alts = "، ".join(
                s.get("slot_start", "")[11:16]
                for s in oven_slot.suggested_slots[:2]
                if s.get("slot_start")
            )
            if alts:
                considered_summary += f"؛ بدائل: {alts}"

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

        draft_update["requested_datetime"] = oven_slot.requested_slot_start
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
