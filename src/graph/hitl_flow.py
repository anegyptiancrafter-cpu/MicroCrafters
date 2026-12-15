"""Replay-safe Owner HITL nodes: dispatch, interrupt, edit-recompute, commit & reject."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import html
import re
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from langgraph.types import interrupt

from contracts.mcp_contracts import (
    FinalizeTelegramCardRequest,
    SendTelegramCardRequest,
    SendTelegramTextRequest,
    SendWhatsAppCardRequest,
    SendWhatsAppTextRequest,
    UpsertOrderRequest,
)
from contracts.schemas import (
    IngredientRequirement,
    MatchedOrderLine,
    OwnerApprovalCard,
    OwnerDecision,
    PricingBreakdown,
)
from src.agent.executor import stable_args_hash
from src.audit.ledger import EffectInProgressError
from src.channels.cards import (
    _build_considered_line,
    render_finalized_card_html,
    render_telegram_approval_card_html,
    telegram_card_keyboard,
)
from src.channels.privacy import PseudonymService
from src.engine.display import display_order_ref
from src.engine.money import quantize_jod, to_decimal
from src.engine.pricing import PricingEngine
from src.graph.state import MicroCraftState, compute_reply_hash
from src.system2.responder import detect_reply_language

if TYPE_CHECKING:
    from src.graph.nodes import MicroCraftNodes


async def finalize_telegram_card_if_sent(
    nodes: MicroCraftNodes,
    card: OwnerApprovalCard,
    status_label: str,
    actor: str,
    note: str | None = None,
) -> None:
    if card.channel != "telegram":
        return
    rec = nodes.ledger.get_dispatch_record(card.run_id)
    if not rec or not rec.get("delivery_message_id") or not rec.get("owner_target"):
        return
    updated_html = render_finalized_card_html(
        card, status_label=status_label, actor=actor, note=note
    )
    await nodes.gateway.finalize_telegram_approval_card(
        FinalizeTelegramCardRequest(
            chat_id=str(rec["owner_target"]),
            message_id=str(rec["delivery_message_id"]),
            updated_html=updated_html,
            thread_id=card.thread_id,
        )
    )


def resolve_telegram_customer_chat_id(
    nodes: MicroCraftNodes, state: MicroCraftState, card: OwnerApprovalCard
) -> str | None:
    chat_id = state.get("chat_id")
    if chat_id:
        return str(chat_id)
    return PseudonymService(nodes.ledger, nodes.settings).lookup_chat_id_by_ref(
        "telegram", card.customer_phone
    )


async def run_dispatch_approval_card(
    nodes: MicroCraftNodes, state: MicroCraftState
) -> dict[str, Any]:
    """HITL Node 1: Idempotently dispatch Owner Approval Card (guarded by run_id)."""
    card = OwnerApprovalCard.model_validate(state["approval_card"])
    is_first_dispatch = nodes.ledger.register_hitl_dispatch(
        run_id=card.run_id,
        approval_id=card.approval_id,
        thread_id=card.thread_id,
        card_payload=card.model_dump(),
        channel=card.channel,
        card_version=card.card_version,
        supersedes_approval_id=card.supersedes_approval_id,
    )

    dispatches = list(state.get("whatsapp_dispatches") or [])
    audit_hashes = list(state.get("audit_hashes") or [])
    pending_reply = state.get("customer_reply") or ""
    llm_errors: list[dict[str, Any]] = []

    if is_first_dispatch:
        if card.channel == "telegram":
            owner_chat_id = (
                PseudonymService(nodes.ledger, nodes.settings).resolve_owner_telegram_chat_id()
                or "telegram_owner_mirror"
            )
            card_resp = await nodes.gateway.send_telegram_approval_card(
                SendTelegramCardRequest(
                    chat_id=owner_chat_id,
                    approval_id=card.approval_id,
                    run_id=card.run_id,
                    thread_id=card.thread_id,
                    body_html=render_telegram_approval_card_html(card),
                    buttons=telegram_card_keyboard(card.approval_id),
                )
            )
            nodes.ledger.record_card_delivery(
                card.run_id, owner_chat_id, str(card_resp.get("message_id", ""))
            )
            dispatches.append(card_resp)
        else:
            card_resp = await nodes.gateway.send_interactive_approval_card(
                SendWhatsAppCardRequest(
                    to_phone=nodes.settings.owner_whatsapp_number,
                    approval_id=card.approval_id,
                    run_id=card.run_id,
                    thread_id=card.thread_id,
                    header_text=f"طلب موافقة مالك ({card.approval_id})",
                    body_text=card.summary_ar,
                )
            )
            nodes.ledger.record_card_delivery(
                card.run_id,
                nodes.settings.owner_whatsapp_number,
                str(card_resp.get("message_id", "")),
            )
            dispatches.append(card_resp)

        if card.card_type != "owner_ops_procurement" and card.card_version == 1:
            if not pending_reply:
                audio_bytes, audio_mime = nodes._turn_audio(state)
                try:
                    pending_reply = await asyncio.to_thread(
                        nodes.s2_responder.format_pending_owner_reply,
                        card,
                        raw_customer_text=state.get("raw_input_text", ""),
                        audio_bytes=audio_bytes,
                        audio_mime=audio_mime,
                        chat_history=state.get("chat_history"),
                    )
                    llm_errors.extend(getattr(nodes.s2_responder, "last_llm_errors", []))
                except Exception as exc:  # noqa: BLE001
                    llm_errors.append(
                        {"stage": "pending_owner_reply", "error": f"{type(exc).__name__}: {exc}"}
                    )
                    lang = detect_reply_language(
                        state.get("raw_input_text", ""), state.get("chat_history")
                    )
                    total = card.pricing.total_jod if card.pricing else 0.0
                    order_ref = display_order_ref(card.approval_id)
                    pending_reply = (
                        f"Your order {order_ref} is ready and sent to the bakery owner for approval.\n\nTotal: {total:.2f} JOD"
                        if lang == "en"
                        else f"تم تجهيز طلبك ورفعته للمالك للموافقة.\n\nرقم الطلب: {order_ref}\nالمجموع: {total:.2f} د.أ"
                    )
            if state.get("channel") == "whatsapp" and card.card_version == 1 and pending_reply:
                cust_resp = await nodes.gateway.send_text_message(
                    SendWhatsAppTextRequest(
                        to_phone=card.customer_phone,
                        body=pending_reply,
                        thread_id=card.thread_id,
                    )
                )
                dispatches.append(cust_resp)
        elif card.card_type == "owner_ops_procurement":
            pending_reply = (
                f"تم تجهيز مسودة قائمة المشتريات وجدول التحضير ({card.approval_id}) "
                "بانتظار اعتماد المالك."
            )

        rec = nodes.ledger.append(
            thread_id=card.thread_id,
            run_id=card.run_id,
            event_type="hitl_card_dispatched",
            actor="hitl_dispatcher",
            payload={
                "approval_id": card.approval_id,
                "card_type": card.card_type,
                "card_version": card.card_version,
                "channel": card.channel,
                "llm_errors": llm_errors,
            },
        )
        audit_hashes.append(rec.entry_hash)

    out: dict[str, Any] = {
        "hitl_dispatched": True,
        "customer_reply": pending_reply,
        "whatsapp_dispatches": dispatches,
        "audit_hashes": audit_hashes,
        "chat_history": [{"role": "assistant", "text": pending_reply}] if pending_reply else [],
        "trace_events": [
            {
                "step": "dispatch_approval_card",
                "approval_id": card.approval_id,
                "card_version": card.card_version,
                "first_dispatch": is_first_dispatch,
                "llm_errors": llm_errors,
            }
        ],
    }
    if pending_reply and state.get("order_draft"):
        out["order_draft"] = {
            "last_bot_reply": pending_reply,
            "last_bot_reply_hash": compute_reply_hash(pending_reply),
        }
    return out


async def run_await_owner_decision(state: MicroCraftState) -> dict[str, Any]:
    """HITL Node 2: contains ONLY interrupt() plus post-resume validation."""
    card_payload = state["approval_card"]
    resume_payload = interrupt(
        {
            "approval_id": card_payload.get("approval_id"),
            "thread_id": card_payload.get("thread_id"),
            "card_version": card_payload.get("card_version", 1),
        }
    )
    decision = OwnerDecision.model_validate(resume_payload)
    return {
        "owner_decision": decision.model_dump(),
        "trace_events": [
            {
                "step": "await_owner_decision",
                "action": decision.action,
                "decided_by": decision.decided_by,
                "recompute_only": decision.recompute_only,
            }
        ],
    }


async def run_recompute_hitl_patch(
    nodes: MicroCraftNodes, state: MicroCraftState
) -> dict[str, Any]:
    """Recompute order deterministically after an owner ForceReply edit and emit v+1 card."""
    old_card = OwnerApprovalCard.model_validate(state["approval_card"])
    decision = OwnerDecision.model_validate(state["owner_decision"])
    matcher = nodes.menu_matcher

    updated_lines = list(old_card.lines)
    instr = (decision.edit_instruction or "").strip()
    qty_match = re.search(
        r"(?:الكمية|كمية|خليهم|خليها|qty)\s*[:=]?\s*(-?\d+(?:\.\d+)?)", instr, re.IGNORECASE
    )
    if qty_match and updated_lines:
        new_qty = float(qty_match.group(1))
        if not (0 < new_qty <= 1000):
            raise ValueError(f"invalid_edit_quantity: {new_qty} (must be between 0 and 1000)")

    nodes.ledger.supersede_hitl_card(old_card.approval_id)
    if old_card.plan_id:
        nodes.ledger.supersede_plan_facts(old_card.plan_id)

    next_version = old_card.card_version + 1
    base_approval = old_card.approval_id.split("-v")[0]
    base_run = old_card.run_id.split("-v")[0]
    new_approval_id = f"{base_approval}-v{next_version}"
    new_run_id = f"{base_run}-v{next_version}"
    new_plan_id = (
        "ord-patch-"
        + hashlib.sha256(f"{old_card.approval_id}:v{next_version}".encode()).hexdigest()[:8]
    )

    await finalize_telegram_card_if_sent(
        nodes,
        old_card,
        status_label=f"مستبدلة بنسخة أحدث (v{next_version})",
        actor=decision.decided_by,
        note=decision.edit_instruction or decision.edited_notes,
    )

    if qty_match and updated_lines:
        new_qty = float(qty_match.group(1))
        target_idx = 0
        idx_match = re.search(r"(?:السطر|سطر|line|item)\s*#?\s*(\d+)", instr, re.IGNORECASE)
        if idx_match:
            candidate_idx = int(idx_match.group(1)) - 1
            if 0 <= candidate_idx < len(updated_lines):
                target_idx = candidate_idx
        else:
            instr_low = instr.lower()
            for i, ln in enumerate(updated_lines):
                if (ln.name_ar and ln.name_ar in instr) or (
                    ln.name_en and ln.name_en.lower() in instr_low
                ):
                    target_idx = i
                    break
        target_line = updated_lines[target_idx]
        updated_lines[target_idx] = target_line.model_copy(update={"quantity": new_qty})
        updated_lines = [
            ln.model_copy(
                update={
                    "line_total_jod": max(
                        0.001,
                        float(quantize_jod(to_decimal(ln.unit_price_jod) * to_decimal(ln.quantity))),
                    )
                }
            )
            for ln in updated_lines
        ]

    delivery_mode = decision.edited_delivery_mode or old_card.delivery_mode
    zone_obj = matcher.match_zone(old_card.delivery_zone) if old_card.delivery_zone else None
    if delivery_mode == "pickup":
        zone_obj = matcher.get_zone("PICKUP")

    pricing = (
        PricingEngine.calculate(updated_lines, delivery_mode, zone_obj)
        if updated_lines
        else old_card.pricing
    )
    if pricing is not None and (
        decision.edited_total_jod is not None or decision.edited_deposit_jod is not None
    ):
        new_total = (
            decision.edited_total_jod if decision.edited_total_jod is not None else pricing.total_jod
        )
        new_dep = (
            decision.edited_deposit_jod
            if decision.edited_deposit_jod is not None
            else pricing.deposit_required_jod
        )
        pricing = pricing.model_copy(
            update={
                "total_jod": round(new_total, 2),
                "deposit_required_jod": round(new_dep, 2),
                "remaining_on_delivery_jod": round(max(0.0, new_total - new_dep), 2),
                "discount_applied_jod": round(max(0.0, pricing.total_jod - new_total), 2),
            }
        )

    stock = await nodes.gateway.read_inventory()
    inv_check = (
        nodes.inventory_engine.check_bom(updated_lines, current_stock=stock)
        if updated_lines
        else old_card.inventory
    )
    oven_slot = old_card.oven_slot
    if updated_lines:
        bookings = await nodes.gateway.list_oven_bookings()
        cat_lookup = {item.item_id: item for item in matcher.catalog}
        date_arg = (
            decision.edited_slot_start[:10]
            if decision.edited_slot_start
            else (old_card.oven_slot.requested_slot_start[:10] if old_card.oven_slot else None)
        )
        time_arg = (
            decision.edited_slot_start[11:16]
            if decision.edited_slot_start and len(decision.edited_slot_start) >= 16
            else (old_card.oven_slot.requested_slot_start[11:16] if old_card.oven_slot else None)
        )
        oven_slot = nodes.scheduler.evaluate_slot(
            lines=updated_lines,
            catalog_lookup=cat_lookup,
            date_raw=date_arg,
            time_raw=time_arg,
            existing_bookings=bookings,
        )

    a_hash = stable_args_hash({"patch": instr, "approval_id": new_approval_id})
    patch_facts: list[dict[str, Any]] = []
    if pricing is not None:
        for fk in ("subtotal_jod", "delivery_fee_jod", "total_jod", "deposit_required_jod"):
            patch_facts.append(
                {
                    "thread_id": old_card.thread_id,
                    "plan_id": new_plan_id,
                    "fact_key": fk,
                    "value": getattr(pricing, fk),
                    "tool_name": "price_order_patch",
                    "args_hash": a_hash,
                }
            )
    for ln in updated_lines:
        patch_facts.append(
            {
                "thread_id": old_card.thread_id,
                "plan_id": new_plan_id,
                "fact_key": f"item:{ln.item_id}",
                "value": {
                    "name_ar": ln.name_ar,
                    "quantity": ln.quantity,
                    "line_total_jod": ln.line_total_jod,
                },
                "tool_name": "patch_recompute",
                "args_hash": a_hash,
            }
        )
    if patch_facts and not nodes.ledger.get_facts_for_plan(new_plan_id):
        nodes.ledger.record_facts_batch(patch_facts)
    evidence_bundle = nodes.ledger.build_evidence_bundle(new_approval_id, new_plan_id)

    items_summary = "، ".join(f"{ln.quantity:g}x {ln.name_ar}" for ln in updated_lines)
    summary_ar = old_card.summary_ar
    if pricing is not None and oven_slot is not None:
        summary_ar = (
            f"العميل: {old_card.customer_name} ({old_card.customer_phone})\n"
            f"الأصناف: {items_summary}\n"
            f"التسليم: {zone_obj.name_ar if zone_obj else delivery_mode}\n"
            f"الموعد: {oven_slot.requested_slot_start}\n"
            f"الإجمالي: {pricing.total_jod:.2f} د.أ"
            + (f" | العربون: {pricing.deposit_required_jod:.2f} د.أ" if pricing.deposit_required_jod > 0 else "")
            + "\n"
            f"تعديل المالك: {decision.edited_notes or instr}"
        )

    new_card = old_card.model_copy(
        update={
            "approval_id": new_approval_id,
            "run_id": new_run_id,
            "card_version": next_version,
            "supersedes_approval_id": old_card.approval_id,
            "lines": updated_lines,
            "pricing": pricing,
            "inventory": inv_check,
            "oven_slot": oven_slot,
            "delivery_mode": delivery_mode,
            "delivery_zone": zone_obj.name_ar if zone_obj else old_card.delivery_zone,
            "summary_ar": summary_ar,
            "plan_id": new_plan_id,
            "evidence_bundle": evidence_bundle,
            "considered_summary": _build_considered_line(
                old_card.model_copy(update={"oven_slot": oven_slot})
            ),
            "plan_trace_summary": (old_card.plan_trace_summary or "") + f" → patch_v{next_version}",
            "created_at": datetime.now(UTC).isoformat(),
        }
    )

    audit_hashes = list(state.get("audit_hashes") or [])
    rec = nodes.ledger.append(
        thread_id=old_card.thread_id,
        run_id=new_run_id,
        event_type="hitl_card_superseded_and_recomputed",
        actor=decision.decided_by,
        payload={
            "old_approval_id": old_card.approval_id,
            "new_approval_id": new_approval_id,
            "card_version": next_version,
            "edit_instruction": instr,
            "new_plan_id": new_plan_id,
        },
    )
    audit_hashes.append(rec.entry_hash)

    return {
        "run_id": new_run_id,
        "active_plan_id": new_plan_id,
        "evidence_bundle": evidence_bundle,
        "matched_lines": [ln.model_dump() for ln in updated_lines],
        "pricing": pricing.model_dump() if pricing else state.get("pricing"),
        "inventory_check": inv_check.model_dump() if inv_check else state.get("inventory_check"),
        "oven_slot": oven_slot.model_dump() if oven_slot else state.get("oven_slot"),
        "approval_card": new_card.model_dump(),
        "hitl_dispatched": False,
        "owner_decision": None,
        "audit_hashes": audit_hashes,
        "trace_events": [
            {
                "step": "recompute_hitl_patch",
                "old_approval_id": old_card.approval_id,
                "new_approval_id": new_approval_id,
                "card_version": next_version,
            }
        ],
    }


async def run_execute_approved_writes(
    nodes: MicroCraftNodes, state: MicroCraftState
) -> dict[str, Any]:
    """Execute post-approval MCP writes via DryRun, idempotent effects & Verification."""
    card = OwnerApprovalCard.model_validate(state["approval_card"])
    decision = OwnerDecision.model_validate(state["owner_decision"])
    dispatches = list(state.get("whatsapp_dispatches") or [])
    audit_hashes = list(state.get("audit_hashes") or [])

    if nodes.ledger.get_runtime_kv("system_paused") == "true":
        paused_msg = "الاستقبال متوقف مؤقتاً، بس طلبك محفوظ ورح يتابع معك فريق المخبز قريباً."
        nodes.ledger.release_hitl_claim(card.run_id)
        nodes.ledger.append(
            thread_id=card.thread_id,
            run_id=card.run_id,
            event_type="writes_blocked_by_pause",
            actor="kill_switch",
            payload={"approval_id": card.approval_id},
        )
        if card.channel == "telegram":
            owner_chat = PseudonymService(nodes.ledger, nodes.settings).resolve_owner_telegram_chat_id()
            if owner_chat:
                with contextlib.suppress(Exception):
                    dispatches.append(
                        await nodes.gateway.send_telegram_text(
                            SendTelegramTextRequest(
                                chat_id=owner_chat,
                                text=html.escape(
                                    f"⏸️ تعذر تنفيذ اعتماد البطاقة {card.approval_id} لأن النظام متوقف مؤقتاً (/pause). "
                                    "أُعيدت البطاقة لحالة معلّقة — أرسل /resume ثم أعد الاعتماد."
                                ),
                                thread_id=card.thread_id,
                            )
                        )
                    )
        return {
            "customer_reply": paused_msg,
            "whatsapp_dispatches": dispatches,
            "dry_run_report": {"approval_id": card.approval_id, "passed": False, "paused": True},
            "trace_events": [{"step": "execute_approved_writes", "blocked_by_pause": True}],
        }

    # Owner Ops Procurement Dispatch
    if card.card_type == "owner_ops_procurement":
        nodes.ledger.mark_hitl_decision(card.run_id, decision.model_dump())
        items = [IngredientRequirement.model_validate(i) for i in card.procurement_items]
        est_cost = card.inventory.procurement_estimated_cost_jod if card.inventory else 0.0
        eff_st = nodes.ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="record_procurement_list",
            compensating_action="cancel_procurement_list",
        )
        if eff_st == "in_progress":
            raise EffectInProgressError(
                f"Effect 'record_procurement_list' for {card.approval_id} is already in progress"
            )
        if eff_st == "already_committed":
            proc_res = (
                nodes.ledger.get_effect(card.approval_id, "record_procurement_list") or {}
            ).get("payload") or {}
        else:
            proc_res = await nodes.gateway.record_procurement_list_async(
                procurement_id=card.approval_id,
                target_date=datetime.now(UTC).date().isoformat(),
                items=items,
                estimated_cost_jod=est_cost,
            )
            nodes.ledger.mark_effect_committed(
                approval_id=card.approval_id,
                effect_key="record_procurement_list",
                external_id=card.approval_id,
                payload=proc_res,
            )
        try:
            reply = await asyncio.to_thread(
                nodes.s2_responder.format_owner_ops_summary,
                procurement_count=len(items),
                estimated_cost=est_cost,
                approved=True,
            )
        except Exception:  # noqa: BLE001
            reply = (
                f"تم اعتماد قائمة المشتريات ({len(items)} مكونات، "
                f"التكلفة التقديرية {est_cost:.2f} د.أ) وتسجيلها ✅"
            )
        if card.channel == "telegram":
            owner_chat = (
                PseudonymService(nodes.ledger, nodes.settings).resolve_owner_telegram_chat_id()
                or "telegram_owner_mirror"
            )
            dispatches.append(
                await nodes.gateway.send_telegram_text(
                    SendTelegramTextRequest(
                        chat_id=owner_chat,
                        text=html.escape(f"{reply}\n{card.summary_ar}"),
                        thread_id=card.thread_id,
                    )
                )
            )
            await finalize_telegram_card_if_sent(
                nodes, card, status_label="معتمد ومنفذ ✅", actor=decision.decided_by
            )
        else:
            dispatches.append(
                await nodes.gateway.send_text_message(
                    SendWhatsAppTextRequest(
                        to_phone=nodes.settings.owner_whatsapp_number,
                        body=f"{reply}\n{card.summary_ar}",
                        thread_id=card.thread_id,
                    )
                )
            )
        rec = nodes.ledger.append(
            thread_id=card.thread_id,
            run_id=card.run_id,
            event_type="owner_ops_approved",
            actor=decision.decided_by,
            payload=proc_res,
        )
        audit_hashes.append(rec.entry_hash)
        return {
            "order_record": proc_res,
            "customer_reply": reply,
            "whatsapp_dispatches": dispatches,
            "audit_hashes": audit_hashes,
            "trace_events": [{"step": "execute_approved_writes", "mode": "owner_ops"}],
        }

    # Cancel / Complaint Escalations
    if card.card_type in {"cancel_escalation", "complaint_escalation"}:
        nodes.ledger.mark_hitl_decision(card.run_id, decision.model_dump())
        order_rec: dict[str, Any] | None = None
        if (
            card.card_type == "cancel_escalation"
            and card.existing_order_id
            and state.get("existing_order")
        ):
            eff_c = nodes.ledger.claim_effect(
                run_id=card.run_id,
                approval_id=card.approval_id,
                effect_key="cancel_order",
                compensating_action="restore_order_confirmed",
            )
            if eff_c == "in_progress":
                raise EffectInProgressError(
                    f"Effect 'cancel_order' for {card.approval_id} is already in progress"
                )
            if eff_c == "already_committed":
                order_rec = (nodes.ledger.get_effect(card.approval_id, "cancel_order") or {}).get(
                    "payload"
                )
            else:
                prev = state["existing_order"]
                order_rec = await nodes.gateway.upsert_order(
                    UpsertOrderRequest(
                        order_id=card.existing_order_id,
                        thread_id=card.thread_id,
                        customer_phone=card.customer_phone,
                        customer_name=card.customer_name,
                        status="cancelled",
                        delivery_mode=prev.get("delivery_mode", "delivery"),
                        delivery_zone=prev.get("delivery_zone"),
                        scheduled_slot_start=prev.get("scheduled_slot_start"),
                        scheduled_slot_end=prev.get("scheduled_slot_end"),
                        lines=[MatchedOrderLine.model_validate(ln) for ln in prev["lines"]],
                        pricing=PricingBreakdown.model_validate(prev["pricing"]),
                        owner_notes=decision.edited_notes
                        or decision.owner_reason
                        or "Approved cancel",
                    )
                )
                await nodes.gateway.cancel_oven_slot(card.existing_order_id)
                nodes.ledger.mark_effect_committed(
                    approval_id=card.approval_id,
                    effect_key="cancel_order",
                    external_id=card.existing_order_id,
                    payload=order_rec,
                )

        try:
            reply = await asyncio.to_thread(
                nodes.s2_responder.format_post_decision_customer_reply,
                card=card,
                decision=decision,
                final_pricing=None,
                chat_history=state.get("chat_history"),
                raw_customer_text=state.get("raw_input_text", ""),
            )
        except Exception:  # noqa: BLE001
            reply = f"تم اعتماد قرار المالك بخصوص طلبك {display_order_ref(card.existing_order_id or card.approval_id)}. سيتابع فريقنا معك."
        if card.channel == "telegram":
            cust_chat = resolve_telegram_customer_chat_id(nodes, state, card)
            if cust_chat:
                dispatches.append(
                    await nodes.gateway.send_telegram_text(
                        SendTelegramTextRequest(
                            chat_id=cust_chat,
                            text=html.escape(reply),
                            thread_id=card.thread_id,
                        )
                    )
                )
            await finalize_telegram_card_if_sent(
                nodes, card, status_label="معتمد ومنفذ ✅", actor=decision.decided_by
            )
        else:
            dispatches.append(
                await nodes.gateway.send_text_message(
                    SendWhatsAppTextRequest(
                        to_phone=card.customer_phone,
                        body=reply,
                        thread_id=card.thread_id,
                    )
                )
            )
        rec = nodes.ledger.append(
            thread_id=card.thread_id,
            run_id=card.run_id,
            event_type="owner_escalation_approved",
            actor=decision.decided_by,
            payload={"card_type": card.card_type, "order_id": card.existing_order_id},
        )
        audit_hashes.append(rec.entry_hash)
        return {
            "order_record": order_rec,
            "order_draft": {"reset_draft": True},
            "customer_reply": reply,
            "whatsapp_dispatches": dispatches,
            "audit_hashes": audit_hashes,
            "trace_events": [{"step": "execute_approved_writes", "mode": card.card_type}],
        }

    # Confirmed Order Writes
    final_pricing = card.pricing or PricingBreakdown(
        subtotal_jod=0.0,
        delivery_fee_jod=0.0,
        total_jod=0.0,
        deposit_required_jod=0.0,
        deposit_reason="Default",
        remaining_on_delivery_jod=0.0,
    )
    if decision.action == "edit":
        new_total = (
            decision.edited_total_jod
            if decision.edited_total_jod is not None
            else final_pricing.total_jod
        )
        new_deposit = (
            decision.edited_deposit_jod
            if decision.edited_deposit_jod is not None
            else final_pricing.deposit_required_jod
        )
        final_pricing = final_pricing.model_copy(
            update={
                "total_jod": round(new_total, 2),
                "deposit_required_jod": round(new_deposit, 2),
                "remaining_on_delivery_jod": round(max(0.0, new_total - new_deposit), 2),
                "discount_applied_jod": round(max(0.0, final_pricing.total_jod - new_total), 2),
            }
        )

    if decision.edited_slot_start:
        slot_start = decision.edited_slot_start
        try:
            slot_end = (datetime.fromisoformat(slot_start) + timedelta(hours=2)).isoformat()
        except ValueError:
            slot_end = card.oven_slot.requested_slot_end if card.oven_slot else slot_start
    else:
        slot_start = (
            card.oven_slot.requested_slot_start if card.oven_slot else datetime.now(UTC).isoformat()
        )
        slot_end = card.oven_slot.requested_slot_end if card.oven_slot else slot_start
    delivery_mode = decision.edited_delivery_mode or card.delivery_mode

    dry_run = await nodes.executor.run_dry_run(
        card=card,
        decision=decision,
        slot_start=slot_start,
        slot_end=slot_end,
        final_pricing=final_pricing,
        gateway=nodes.gateway,
    )
    nodes.broadcaster.emit(
        event_type="dry_run_report",
        thread_id=card.thread_id,
        run_id=card.run_id,
        plan_id=card.plan_id or "direct",
        model_id="deterministic",
        payload=dry_run.model_dump(),
    )
    if not dry_run.passed:
        import json as _json

        only_capacity_conflict = bool(dry_run.errors) and all(
            "Oven capacity" in e for e in dry_run.errors
        )
        err_summary = "; ".join(dry_run.errors)[:240]
        if only_capacity_conflict and not decision.force_override:
            # Soft capacity conflict: keep the card pending for the owner to override or reschedule!
            # NEVER auto-reject the customer silently.
            nodes.ledger.release_hitl_claim(card.run_id)
            nodes.ledger.append(
                thread_id=card.thread_id,
                run_id=card.run_id,
                event_type="dry_run_soft_capacity_warning",
                actor="dry_run_executor",
                payload=dry_run.model_dump(),
            )
            owner_warn = (
                f"⚠️ الفرن مشغول في موعد البطاقة {card.approval_id} ({err_summary}). "
                "لم يتم رفض العميل تلقائياً — يمكنك اعتماد الطلب مع «موافقة رغم ضغط الفرن» "
                "أو تعديل الموعد من لوحة التحكم."
            )
            if card.channel == "telegram":
                owner_chat = PseudonymService(nodes.ledger, nodes.settings).resolve_owner_telegram_chat_id()
                if owner_chat:
                    with contextlib.suppress(Exception):
                        dispatches.append(
                            await nodes.gateway.send_telegram_text(
                                SendTelegramTextRequest(
                                    chat_id=owner_chat,
                                    text=html.escape(owner_warn),
                                    thread_id=card.thread_id,
                                )
                            )
                        )
            return {
                "dry_run_report": {**dry_run.model_dump(), "soft_conflict": True},
                "customer_reply": "طلبك ما زال بانتظار قرار المالك بخصوص موعد الفرن.",
                "audit_hashes": audit_hashes,
                "whatsapp_dispatches": dispatches,
                "trace_events": [
                    {"step": "dry_run_soft_capacity_warning", "errors": dry_run.errors}
                ],
            }

        alert_msg = "صار في مشكلة بسيطة وما قدرنا نكمل الطلب هلأ. فريق المخبز رح يتواصل معك قريباً."
        if any("Oven capacity" in e for e in dry_run.errors):
            alert_msg = (
                "للأسف الموعد المطلوب صار ممتلئ بالفرن، وما قدرنا نثبّت طلبك. "
                "فريق المخبز رح يتواصل معك لترتيب موعد ثاني."
            )
        nodes.ledger.append(
            thread_id=card.thread_id,
            run_id=card.run_id,
            event_type="dry_run_blocked",
            actor="dry_run_executor",
            payload=dry_run.model_dump(),
        )
        # Terminal hard blocker: close the claim, clear active draft, and save short-TTL rejected draft.
        nodes.ledger.close_claimed_hitl(card.run_id, "blocked:dry_run")
        with contextlib.suppress(Exception):
            from src.engine.fuzzy_confirm import clear_pending_confirmation

            clear_pending_confirmation(nodes.ledger, card.thread_id)
        if card.lines:
            with contextlib.suppress(Exception):
                expires_at = (datetime.now(UTC) + timedelta(minutes=30)).isoformat()
                nodes.ledger.set_runtime_kv(
                    f"last_rejected_draft:{card.thread_id}",
                    _json.dumps(
                        {
                            "expires_at": expires_at,
                            "order_ref": card.existing_order_id or card.approval_id,
                            "draft": {
                                "items": [
                                    {
                                        "sku": ln.item_id,
                                        "name_ar": ln.name_ar,
                                        "name_en": ln.name_en,
                                        "quantity": ln.quantity,
                                        "is_custom_cake": bool(ln.custom_inscription),
                                    }
                                    for ln in card.lines
                                ],
                                "fulfillment_method": card.delivery_mode,
                                "delivery_zone": card.delivery_zone,
                                "delivery_address": card.delivery_address,
                                "customer_name": card.customer_name,
                            },
                        },
                        ensure_ascii=False,
                    ),
                )
        if card.channel == "telegram":
            owner_chat = PseudonymService(nodes.ledger, nodes.settings).resolve_owner_telegram_chat_id()
            if owner_chat:
                with contextlib.suppress(Exception):
                    dispatches.append(
                        await nodes.gateway.send_telegram_text(
                            SendTelegramTextRequest(
                                chat_id=owner_chat,
                                text=html.escape(
                                    f"⚠️ تعذر تنفيذ البطاقة {card.approval_id} — فشل التحقق المسبق (dry-run):\n"
                                    f"{err_summary}"
                                ),
                                thread_id=card.thread_id,
                            )
                        )
                    )
            with contextlib.suppress(Exception):
                await finalize_telegram_card_if_sent(
                    nodes,
                    card,
                    status_label="موقوف — فشل التحقق المسبق ⚠️",
                    actor="dry_run_executor",
                    note=err_summary or None,
                )
            blocked_chat = resolve_telegram_customer_chat_id(nodes, state, card)
            if blocked_chat:
                with contextlib.suppress(Exception):  # the ledger still records the block
                    dispatches.append(
                        await nodes.gateway.send_telegram_text(
                            SendTelegramTextRequest(
                                chat_id=blocked_chat,
                                text=html.escape(alert_msg),
                                thread_id=card.thread_id,
                            )
                        )
                    )
        else:
            with contextlib.suppress(Exception):
                await nodes.gateway.send_text_message(
                    SendWhatsAppTextRequest(
                        to_phone=nodes.settings.owner_whatsapp_number,
                        body=f"⚠️ تعذر تنفيذ البطاقة {card.approval_id} — فشل التحقق المسبق: {err_summary}",
                        thread_id=card.thread_id,
                    )
                )
        return {
            "order_draft": {"reset_draft": True},
            "pending_clarification_state": None,
            "dry_run_report": dry_run.model_dump(),
            "customer_reply": alert_msg,
            "audit_hashes": audit_hashes,
            "whatsapp_dispatches": dispatches,
            "trace_events": [{"step": "dry_run_blocked", "errors": dry_run.errors}],
        }

    if nodes.ledger.get_runtime_kv("system_paused") == "true":
        paused_msg = "الاستقبال متوقف مؤقتاً، بس طلبك محفوظ ورح يتابع معك فريق المخبز قريباً."
        nodes.ledger.release_hitl_claim(card.run_id)
        nodes.ledger.append(
            thread_id=card.thread_id,
            run_id=card.run_id,
            event_type="writes_blocked_by_pause_after_dry_run",
            actor="kill_switch",
            payload={"approval_id": card.approval_id},
        )
        if card.channel == "telegram":
            owner_chat = PseudonymService(nodes.ledger, nodes.settings).resolve_owner_telegram_chat_id()
            if owner_chat:
                with contextlib.suppress(Exception):
                    dispatches.append(
                        await nodes.gateway.send_telegram_text(
                            SendTelegramTextRequest(
                                chat_id=owner_chat,
                                text=html.escape(
                                    f"⏸️ تعذر تنفيذ اعتماد البطاقة {card.approval_id} لأن النظام متوقف مؤقتاً (/pause). "
                                    "أُعيدت البطاقة لحالة معلّقة — أرسل /resume ثم أعد الاعتماد."
                                ),
                                thread_id=card.thread_id,
                            )
                        )
                    )
        return {
            "dry_run_report": {**dry_run.model_dump(), "passed": False, "paused": True},
            "customer_reply": paused_msg,
            "whatsapp_dispatches": dispatches,
            "audit_hashes": audit_hashes,
            "trace_events": [{"step": "execute_approved_writes", "blocked_by_pause": True}],
        }

    nodes.ledger.mark_hitl_decision(card.run_id, decision.model_dump())

    def _safe_reply_builder(
        *,
        card: OwnerApprovalCard,
        decision: OwnerDecision,
        final_pricing: PricingBreakdown | None,
        invoice_url: str | None = None,
    ) -> str:
        try:
            return nodes.s2_responder.format_post_decision_customer_reply(
                card=card,
                decision=decision,
                final_pricing=final_pricing,
                invoice_url=invoice_url,
                chat_history=state.get("chat_history"),
                raw_customer_text=state.get("raw_input_text", ""),
            )
        except Exception:  # noqa: BLE001
            total = final_pricing.total_jod if final_pricing else 0.0
            order_ref = display_order_ref(card.existing_order_id or card.approval_id)
            lang = detect_reply_language(state.get("raw_input_text", ""), state.get("chat_history"))
            return (
                f"Order {order_ref} is confirmed.\n\nTotal: {total:.2f} JOD"
                if lang == "en"
                else f"تم تأكيد طلبك.\n\nرقم الطلب: {order_ref}\nالمجموع: {total:.2f} د.أ"
            )

    cust_chat = (
        resolve_telegram_customer_chat_id(nodes, state, card) if card.channel == "telegram" else None
    )
    commit_out = await nodes.executor.execute_approved_effects(
        card=card,
        decision=decision,
        final_pricing=final_pricing,
        slot_start=slot_start,
        slot_end=slot_end,
        delivery_mode=delivery_mode,
        gateway=nodes.gateway,
        reply_builder=_safe_reply_builder,
        customer_chat_id=cust_chat,
        simulate_crash_after_effect=state.get("simulate_crash_after_effect"),
    )
    order_id = commit_out["order_id"]
    invoice_res = commit_out["invoice_result"]
    order_res = commit_out["order_record"]
    cal_res = commit_out["calendar_booking"]
    reply = commit_out["customer_reply"]
    dispatches.extend(commit_out["dispatches"])

    if card.channel == "telegram":
        await finalize_telegram_card_if_sent(
            nodes,
            card,
            status_label="معتمد ومنفذ ✅",
            actor=decision.decided_by,
            note=f"رقم الطلب: {order_id}",
        )

    ver_report = await nodes.executor.verify_committed_effects(
        approval_id=card.approval_id,
        order_id=order_id,
        invoice_result=invoice_res,
        gateway=nodes.gateway,
    )
    nodes.broadcaster.emit(
        event_type="verification_done",
        thread_id=card.thread_id,
        run_id=card.run_id,
        plan_id=card.plan_id or "direct",
        model_id="deterministic",
        payload=ver_report.model_dump(),
    )
    if not ver_report.verified and card.channel == "telegram":
        owner_alert = (
            f"⚠️ فشل التحقق اللاحق للطلب {order_id}: "
            + "; ".join(ver_report.failures)
            + "\nإجراء تعويضي مقترح: "
            + "; ".join(ver_report.compensating_actions)
        )
        owner_chat = PseudonymService(nodes.ledger, nodes.settings).resolve_owner_telegram_chat_id()
        if owner_chat:
            await nodes.gateway.send_telegram_text(
                SendTelegramTextRequest(
                    chat_id=owner_chat,
                    text=html.escape(owner_alert),
                    thread_id=card.thread_id,
                )
            )

    nodes.memory_store.upsert_profile(
        customer_ref=card.customer_phone,
        preferred_delivery_mode=delivery_mode,
        preferred_zone=card.delivery_zone,
        last_order_summary=card.summary_en,
        source=f"confirmed_order:{order_id}",
    )

    rec = nodes.ledger.append(
        thread_id=card.thread_id,
        run_id=card.run_id,
        event_type="owner_approved_writes",
        actor=decision.decided_by,
        payload={
            "order_id": order_id,
            "action": decision.action,
            "final_total_jod": final_pricing.total_jod,
            "invoice_sha256": (invoice_res or {}).get("sha256_digest"),
            "calendar_event_id": (cal_res or {}).get("event_id"),
            "verified": ver_report.verified,
            "dry_run_passed": dry_run.passed,
        },
    )
    audit_hashes.append(rec.entry_hash)

    with contextlib.suppress(Exception):
        from src.engine.fuzzy_confirm import clear_pending_confirmation

        nodes.ledger.delete_runtime_kv(f"last_rejected_draft:{card.thread_id}")
        clear_pending_confirmation(nodes.ledger, card.thread_id)

    return {
        "pricing": final_pricing.model_dump(),
        "order_record": order_res,
        "order_draft": {"reset_draft": True},
        "pending_clarification_state": None,
        "calendar_booking": cal_res,
        "invoice_result": invoice_res,
        "dry_run_report": dry_run.model_dump(),
        "verification_report": ver_report.model_dump(),
        "customer_reply": reply,
        "whatsapp_dispatches": dispatches,
        "audit_hashes": audit_hashes,
        "chat_history": [{"role": "assistant", "text": reply}],
        "trace_events": [
            {
                "step": "execute_approved_writes",
                "order_id": order_id,
                "invoice_url": (invoice_res or {}).get("pdf_url"),
                "calendar_event_id": (cal_res or {}).get("event_id"),
                "dry_run_passed": dry_run.passed,
                "verified": ver_report.verified,
                "audit_hash": rec.entry_hash,
            }
        ],
    }


async def run_handle_rejected(nodes: MicroCraftNodes, state: MicroCraftState) -> dict[str, Any]:
    """Handle explicit Owner rejection with zero inventory/calendar/invoice side effects."""
    card = OwnerApprovalCard.model_validate(state["approval_card"])
    decision = OwnerDecision.model_validate(state["owner_decision"])
    nodes.ledger.mark_hitl_decision(card.run_id, decision.model_dump())
    with contextlib.suppress(Exception):
        from src.engine.fuzzy_confirm import clear_pending_confirmation

        clear_pending_confirmation(nodes.ledger, card.thread_id)

    dispatches = list(state.get("whatsapp_dispatches") or [])
    audit_hashes = list(state.get("audit_hashes") or [])

    if card.card_type == "owner_ops_procurement":
        try:
            reply = await asyncio.to_thread(
                nodes.s2_responder.format_owner_ops_summary,
                procurement_count=len(card.procurement_items),
                estimated_cost=0.0,
                approved=False,
            )
        except Exception:  # noqa: BLE001
            reply = "تم إلغاء اعتماد مسودة المشتريات من قبل المالك ❌"
        if card.channel == "telegram":
            await finalize_telegram_card_if_sent(
                nodes, card, status_label="مرفوض ❌", actor=decision.decided_by, note=decision.owner_reason
            )
    else:
        try:
            reply = await asyncio.to_thread(
                nodes.s2_responder.format_post_decision_customer_reply,
                card=card,
                decision=decision,
                final_pricing=None,
                chat_history=state.get("chat_history"),
                raw_customer_text=state.get("raw_input_text", ""),
            )
        except Exception:  # noqa: BLE001
            order_ref = display_order_ref(card.existing_order_id or card.approval_id)
            reply = f"نعتذر، ما تم اعتماد طلبك {order_ref} من قبل المالك." + (
                f"\n\nالسبب: {decision.owner_reason}" if decision.owner_reason else ""
            )
        if card.channel == "telegram":
            cust_chat = resolve_telegram_customer_chat_id(nodes, state, card)
            if cust_chat:
                dispatches.append(
                    await nodes.gateway.send_telegram_text(
                        SendTelegramTextRequest(
                            chat_id=cust_chat,
                            text=html.escape(reply),
                            thread_id=card.thread_id,
                        )
                    )
                )
            await finalize_telegram_card_if_sent(
                nodes, card, status_label="مرفوض ❌", actor=decision.decided_by, note=decision.owner_reason
            )
        else:
            dispatches.append(
                await nodes.gateway.send_text_message(
                    SendWhatsAppTextRequest(
                        to_phone=card.customer_phone,
                        body=reply,
                        thread_id=card.thread_id,
                    )
                )
            )

    rec = nodes.ledger.append(
        thread_id=card.thread_id,
        run_id=card.run_id,
        event_type="owner_rejected",
        actor=decision.decided_by,
        payload={"approval_id": card.approval_id, "reason": decision.owner_reason or ""},
    )
    audit_hashes.append(rec.entry_hash)

    # Save a lightweight rejected-draft pointer (TTL 30m) so an immediate "غير الوقت لأي وقت فاضي"
    # can re-attach the order; cleared automatically on /start, /reset, menu, or fresh order.
    if card.lines:
        import json as _json

        with contextlib.suppress(Exception):
            expires_at = (datetime.now(UTC) + timedelta(minutes=30)).isoformat()
            nodes.ledger.set_runtime_kv(
                f"last_rejected_draft:{card.thread_id}",
                _json.dumps(
                    {
                        "expires_at": expires_at,
                        "order_ref": card.existing_order_id or card.approval_id,
                        "draft": {
                            "items": [
                                {
                                    "sku": ln.item_id,
                                    "name_ar": ln.name_ar,
                                    "name_en": ln.name_en,
                                    "quantity": ln.quantity,
                                    "is_custom_cake": bool(ln.custom_inscription),
                                }
                                for ln in card.lines
                            ],
                            "fulfillment_method": card.delivery_mode,
                            "delivery_zone": card.delivery_zone,
                            "delivery_address": card.delivery_address,
                            "customer_name": card.customer_name,
                        },
                    },
                    ensure_ascii=False,
                ),
            )

    return {
        "order_draft": {"reset_draft": True},
        "pending_clarification_state": None,
        "customer_reply": reply,
        "whatsapp_dispatches": dispatches,
        "audit_hashes": audit_hashes,
        "chat_history": [{"role": "assistant", "text": reply}],
        "trace_events": [
            {
                "step": "handle_rejected",
                "approval_id": card.approval_id,
                "zero_writes_enforced": True,
            }
        ],
    }
