"""Shared channel protocol, HITL resume parity, and unified handle_inbound entrypoint."""

from __future__ import annotations

import asyncio
import contextlib
import html
import logging
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol

from contracts.mcp_contracts import (
    FinalizeTelegramCardRequest,
    SendTelegramTextRequest,
    SendWhatsAppTextRequest,
)
from contracts.schemas import InboundMessage, MenuCatalogItem, OwnerApprovalCard, OwnerDecision
from src.channels.cards import render_finalized_card_html
from src.channels.privacy import PseudonymService
from src.engine.display import display_order_ref, format_slot_display
from src.observability.tracing import redact_secrets, trace_inbound, traced_span
from src.tenancy import current_tenant

if TYPE_CHECKING:
    from src.graph.workflow import MicroCraftWorkflowEngine

logger = logging.getLogger(__name__)

_RESUME_LOCKS: dict[str, asyncio.Lock] = {}


class ChannelAdapter(Protocol):
    """Protocol implemented by every messaging channel adapter."""

    channel_name: str

    async def send_text(self, chat_id: str, text: str, *, thread_id: str) -> dict[str, Any]:
        """Deliver a plain or escaped conversational reply to the user."""
        ...


async def resume_hitl_decision(
    engine: MicroCraftWorkflowEngine,
    identifier: str,
    decision: OwnerDecision,
    *,
    is_approval_id: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Shared atomic HITL resume function used by Console (/api/hitl/resume), Telegram, and WhatsApp.

    Returns (claimed_and_executed, payload_dict). Serialized per thread inside the process;
    cross-process double taps remain guarded by the SQLite CAS in `try_claim_hitl_decision`.
    """
    async with traced_span(
        "hitl_resume",
        tracer_name="microcraft.hitl",
        attributes={"action": decision.action},
    ) as span:
        claimed, result = await _resume_hitl_decision(
            engine,
            identifier,
            decision,
            is_approval_id=is_approval_id,
        )
        span.set_attribute("claimed", claimed)
        outcome = result.get("status")
        if isinstance(outcome, str):
            span.set_attribute("outcome", redact_secrets(outcome))
        return claimed, result


async def _resume_hitl_decision(
    engine: MicroCraftWorkflowEngine,
    identifier: str,
    decision: OwnerDecision,
    *,
    is_approval_id: bool = False,
) -> tuple[bool, dict[str, Any]]:
    ledger = engine.nodes.ledger
    rec = (
        ledger.get_dispatch_by_approval_id(identifier)
        if is_approval_id
        else ledger.get_dispatch_record(identifier)
    )
    raw_lock_key = str(rec["thread_id"]) if rec else identifier
    lock_key = f"{current_tenant() or 'shared'}:{raw_lock_key}"
    lock = _RESUME_LOCKS.get(lock_key)
    if lock is None:
        lock = asyncio.Lock()
        _RESUME_LOCKS[lock_key] = lock
    try:
        async with lock:
            return await _resume_hitl_decision_locked(
                engine, identifier, decision, is_approval_id=is_approval_id
            )
    finally:
        # Event-loop single-threaded: safe to evict an idle lock with no waiters.
        if not lock.locked() and not getattr(lock, "_waiters", None):
            _RESUME_LOCKS.pop(lock_key, None)


async def _resume_hitl_decision_locked(
    engine: MicroCraftWorkflowEngine,
    identifier: str,
    decision: OwnerDecision,
    *,
    is_approval_id: bool,
) -> tuple[bool, dict[str, Any]]:
    ledger = engine.nodes.ledger
    rec = (
        ledger.get_dispatch_by_approval_id(identifier)
        if is_approval_id
        else ledger.get_dispatch_record(identifier)
    )
    if rec is None:
        # Console /api/hitl/resume passes thread_id directly; resolve latest pending card
        pending = [p for p in ledger.list_pending_approvals() if p["thread_id"] == identifier]
        if pending:
            rec = pending[0]
        else:
            state_now = await engine.get_thread_state(identifier)
            if not state_now["interrupted"]:
                return False, {
                    "error": "not_interrupted",
                    "detail": f"Thread {identifier} is not awaiting HITL approval",
                }
            next_nodes = state_now.get("next_nodes") or []
            if next_nodes and next_nodes[0] != "await_owner_decision":
                # Durable mid-node crash after the decision: continue the graph.
                res = await engine.resume_hitl(thread_id=identifier, decision=decision)
                return True, res
            # A concurrent decision already claimed the card (it no longer appears as
            # pending) or the durable card row is gone. Never blind-resume: doing so
            # bypassed the CAS and ran two graph turns concurrently on one thread.
            return False, {
                "error": "already_decided",
                "detail": (
                    f"Thread {identifier} is interrupted but has no pending approval card; "
                    "refusing blind resume (card already claimed or expired)."
                ),
            }

    # Recovery for a crash after the card was claimed/superseded but before the graph
    # checkpointed the next node: continue the durable graph instead of refusing forever.
    if (
        decision.action in {"approve", "edit"}
        and (
            rec.get("decision_status") == "superseded"
            or str(rec.get("decision_status") or "").startswith("claiming:")
        )
    ):
        state_now = await engine.get_thread_state(rec["thread_id"])
        next_nodes = state_now.get("next_nodes") or []
        if next_nodes and next_nodes[0] != "await_owner_decision":
            res = await engine.resume_hitl(thread_id=rec["thread_id"], decision=decision)
            return True, res

    # A claim whose process died mid-execution (serverless timeout) would hide the order
    # forever. Effects are idempotent, so release a stale claim and run the decision again.
    if (
        decision.action in {"approve", "edit"}
        and str(rec.get("decision_status") or "").startswith("claiming:")
        and any(r.get("run_id") == rec["run_id"] for r in ledger.list_stale_claims())
    ):
        ledger.release_hitl_claim(rec["run_id"])
        rec["decision_status"] = "pending"

    if decision.action == "edit" and decision.recompute_only:
        if rec.get("decision_status") != "pending":
            return False, {
                "error": "already_decided",
                "status": rec.get("decision_status"),
                "approval_id": rec.get("approval_id"),
            }
        res = await engine.resume_hitl(thread_id=rec["thread_id"], decision=decision)
        return True, res

    if decision.action == "edit" and (
        (rec.get("card") or {}).get("card_type") == "deposit_followup"
    ):
        return False, {
            "error": "edit_not_supported",
            "status": "edit_not_supported",
            "approval_id": rec.get("approval_id"),
            "detail": "deposit_followup cards only support approve or reject.",
        }

    if decision.action == "approve" and (
        (rec.get("card") or {}).get("card_type") == "deposit_followup"
    ) and ledger.get_runtime_kv("system_paused") == "true":
        return False, {
            "error": "system_paused",
            "status": "paused",
            "approval_id": rec.get("approval_id"),
            "detail": "System is paused via /pause; resume before dispatching deposit reminders.",
        }

    claimed, current_rec = ledger.try_claim_hitl_decision(
        rec["run_id"],
        {
            "action": f"claiming:{decision.action}",
            "decided_by": decision.decided_by,
            "claimed_at": datetime.now(UTC).isoformat(),
        },
    )
    if not claimed:
        status_now = (current_rec or rec).get("decision_status", "decided")
        return False, {
            "error": "already_decided",
            "status": status_now,
            "approval_id": (current_rec or rec).get("approval_id"),
            "thread_id": (current_rec or rec).get("thread_id"),
        }

    try:
        card_dict = rec.get("card") or {}
        if card_dict.get("card_type") == "deposit_followup":
            return await _execute_deposit_followup_decision(engine, rec, decision)
        res = await engine.resume_hitl(thread_id=rec["thread_id"], decision=decision)
        return True, res
    except Exception as exc:  # noqa: BLE001
        logger.exception("HITL resume failed for %s: %s", rec["run_id"], redact_secrets(str(exc)))
        # Roll the CAS back only when no external effect was committed, otherwise the
        # card stays claimed and requires explicit owner reconciliation.
        committed = any(
            e.get("status") == "committed"
            for e in ledger.list_effects(approval_id=rec.get("approval_id"))
        )
        if not committed:
            ledger.release_hitl_claim(rec["run_id"])
        raise


async def _execute_deposit_followup_decision(
    engine: MicroCraftWorkflowEngine,
    rec: dict[str, Any],
    decision: OwnerDecision,
) -> tuple[bool, dict[str, Any]]:
    """Execute or reject a proactive deposit follow-up HITL card via guarded effects."""
    ledger = engine.nodes.ledger
    gateway = engine.nodes.gateway
    card = OwnerApprovalCard.model_validate(rec["card"])

    if decision.action == "approve" and ledger.get_runtime_kv("system_paused") == "true":
        ledger.release_hitl_claim(card.run_id)
        if card.channel == "telegram":
            owner_chat = PseudonymService(ledger, engine.settings).resolve_owner_telegram_chat_id()
            if owner_chat:
                with contextlib.suppress(Exception):
                    await gateway.send_telegram_text(
                        SendTelegramTextRequest(
                            chat_id=owner_chat,
                            text=html.escape(
                                f"⏸️ تم إيقاف إرسال تذكير العربون للبطاقة {card.approval_id} مؤقتاً "
                                "لأن النظام متوقف (/pause). البطاقة ما زالت معلقة — استخدم /resume للمتابعة."
                            ),
                            thread_id=card.thread_id,
                        )
                    )
        return False, {
            "error": "system_paused",
            "status": "paused",
            "approval_id": card.approval_id,
            "detail": "System is paused via /pause; resume before dispatching deposit reminders.",
        }

    dispatched: list[dict[str, Any]] = []
    if decision.action == "approve":
        eff_state = ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="send_deposit_followup_reminder",
            compensating_action="owner_manual_followup",
        )
        if eff_state == "in_progress":
            return False, {
                "error": "effect_in_progress",
                "status": "in_progress",
                "approval_id": card.approval_id,
                "detail": "Deposit follow-up reminder is already in progress.",
            }
        if eff_state != "already_committed":
            reminder_text = (
                f"مرحباً {card.customer_name}، تذكير لطيف بخصوص العربون للطلب/المرجع "
                f"({card.existing_order_id or card.approval_id}) لتثبيت موعد التحضير بالفرن."
            )
            privacy = PseudonymService(ledger, engine.settings)
            if card.channel == "telegram":
                cust_chat = privacy.lookup_chat_id_by_ref("telegram", card.customer_phone)
                if not cust_chat:
                    ledger.mark_effect_failed(
                        approval_id=card.approval_id,
                        effect_key="send_deposit_followup_reminder",
                        error_msg="missing_telegram_chat_id",
                    )
                    ledger.close_claimed_hitl(card.run_id, "failed:missing_chat_id")
                    ledger.append(
                        thread_id=card.thread_id,
                        run_id=card.run_id,
                        event_type="deposit_followup_missing_chat_id",
                        actor=decision.decided_by,
                        payload={
                            "approval_id": card.approval_id,
                            "order_id": card.existing_order_id,
                        },
                    )
                    owner_chat = privacy.resolve_owner_telegram_chat_id()
                    if owner_chat:
                        with contextlib.suppress(Exception):
                            await gateway.send_telegram_text(
                                SendTelegramTextRequest(
                                    chat_id=owner_chat,
                                    text=html.escape(
                                        f"⚠️ تعذر إرسال تذكير العربون للطلب "
                                        f"{card.existing_order_id or card.approval_id}: "
                                        "لا يوجد معرّف تيليجرام للعميل في الخزنة (لم يُرسل عبر واتساب)."
                                    ),
                                    thread_id=card.thread_id,
                                )
                            )
                    if rec.get("delivery_message_id") and rec.get("owner_target"):
                        with contextlib.suppress(Exception):
                            await gateway.finalize_telegram_approval_card(
                                FinalizeTelegramCardRequest(
                                    chat_id=str(rec["owner_target"]),
                                    message_id=str(rec["delivery_message_id"]),
                                    updated_html=render_finalized_card_html(
                                        card,
                                        "تعذر الإرسال — معرّف العميل مفقود ⚠️",
                                        decision.decided_by,
                                    ),
                                    thread_id=card.thread_id,
                                )
                            )
                    return False, {
                        "error": "missing_telegram_chat_id",
                        "status": "failed",
                        "approval_id": card.approval_id,
                        "detail": "Telegram customer chat_id not found in vault; WhatsApp fallback refused.",
                    }
                d_res = await gateway.send_telegram_text(
                    SendTelegramTextRequest(
                        chat_id=cust_chat,
                        text=html.escape(reminder_text),
                        thread_id=card.thread_id,
                    )
                )
            else:
                d_res = await gateway.send_text_message(
                    SendWhatsAppTextRequest(
                        to_phone=card.customer_phone or engine.settings.owner_whatsapp_number,
                        body=reminder_text,
                        thread_id=card.thread_id,
                    )
                )
            dispatched.append(d_res)
            ledger.mark_effect_committed(
                approval_id=card.approval_id,
                effect_key="send_deposit_followup_reminder",
                external_id=str(d_res.get("message_id", card.approval_id)),
                payload=d_res,
            )
        reply = f"✅ تم إرسال تذكير العربون للطلب {card.existing_order_id or card.approval_id}."
        final_label = "معتمد وتم إرسال التذكير ✅"
    else:
        reply = f"❌ تم رفض/إلغاء متابعة العربون ({card.approval_id}). لم يتم مراسلة العميل."
        final_label = "مرفوض ❌"

    if rec.get("delivery_message_id") and rec.get("owner_target"):
        await gateway.finalize_telegram_approval_card(
            FinalizeTelegramCardRequest(
                chat_id=str(rec["owner_target"]),
                message_id=str(rec["delivery_message_id"]),
                updated_html=render_finalized_card_html(card, final_label, decision.decided_by),
                thread_id=card.thread_id,
            )
        )

    ledger.append(
        thread_id=card.thread_id,
        run_id=card.run_id,
        event_type="proactive_followup_decision",
        actor=decision.decided_by,
        payload={"approval_id": card.approval_id, "action": decision.action},
    )
    return True, {
        "thread_id": card.thread_id,
        "run_id": card.run_id,
        "status": "completed",
        "interrupted": False,
        "execution_path": "PROACTIVE_FOLLOWUP_RESUMED",
        "owner_decision": decision.model_dump(),
        "customer_reply": reply,
        "whatsapp_dispatches": dispatched,
    }


async def _status_summary_ar(engine: MicroCraftWorkflowEngine, user_ref: str) -> str:
    last = await engine.nodes.gateway.read_customer_last_order(user_ref)
    if not last:
        return "ما عندك طلبيات مسجلة حالياً. ابعت طلبك كتابة أو بصوت وأنا بجهزه لك."
    pricing = last.get("pricing") or {}
    status_map = {
        "confirmed": "مؤكد",
        "pending_owner": "بانتظار موافقة المالك",
        "rejected": "مرفوض",
        "cancelled": "ملغي",
        "completed": "منفذ",
    }
    order_ref = display_order_ref(str(last.get("order_id") or ""))
    slot_raw = last.get("scheduled_slot_start")
    slot = format_slot_display(slot_raw, lang="ar") if slot_raw else "غير محدد"
    status_val = str(last.get("status") or "")
    return (
        f"آخر طلب لك: {order_ref}\n\n"
        f"الحالة: {status_map.get(status_val, status_val)}\n"
        f"المجموع: {float(pricing.get('total_jod', 0.0)):.2f} د.أ\n"
        f"الموعد: {slot}"
    )


async def handle_inbound(
    message: InboundMessage,
    engine: MicroCraftWorkflowEngine,
    *,
    registry: Any = None,
    resolved_zone_code: str | None = None,
) -> dict[str, Any]:
    """Unified inbound message entrypoint across Telegram, WhatsApp, Console, and CLI."""
    return await trace_inbound(
        channel=message.channel,
        message_kind=message.kind,
        operation=lambda: _handle_inbound(
            message,
            engine,
            registry=registry,
            resolved_zone_code=resolved_zone_code,
        ),
    )


async def _handle_inbound(
    message: InboundMessage,
    engine: MicroCraftWorkflowEngine,
    *,
    registry: Any = None,
    resolved_zone_code: str | None = None,
) -> dict[str, Any]:
    settings = engine.settings
    ledger = engine.nodes.ledger
    privacy = PseudonymService(ledger, settings)
    thread_id = message.thread_id or f"{message.channel}:{message.user_ref}"
    run_id = f"run-{uuid.uuid4().hex[:12]}"
    if resolved_zone_code:
        ledger.append(
            thread_id=thread_id,
            run_id=run_id,
            event_type="location_zone_resolved",
            actor=f"{message.channel}:{message.user_ref}",
            payload={"zone_code": resolved_zone_code},
        )

    max_chars = settings.telegram_max_text_chars
    clean_text = (message.text or "").strip()
    if len(clean_text) > max_chars:
        return {
            "thread_id": thread_id,
            "run_id": run_id,
            "status": "completed",
            "interrupted": False,
            "execution_path": "TEXT_TOO_LONG",
            "customer_reply": (
                f"رسالتك طويلة شوي (أكثر من {max_chars} حرف). "
                "لطفاً اختصر طلبك أو اقسمه على رسالتين عشان نضمن دقة كل التفاصيل."
            ),
        }

    # Handle commands consistently
    if message.kind == "command" or clean_text.startswith("/"):
        from src.engine.fuzzy_confirm import clear_pending_confirmation

        parts = clean_text.split(maxsplit=1)
        cmd = parts[0].lower().split("@")[0] if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"/start", "/reset", "/menu", "/help", "/forget"}:
            with contextlib.suppress(Exception):
                clear_pending_confirmation(engine.nodes.ledger, thread_id)

        if cmd == "/start":
            from src.tenancy import bakery_name_for_tenant, current_tenant

            # Clear stale/completed/rejected thread context so /start gives a fresh slate
            # (preserve an actively pending HITL card if one is awaiting owner action).
            with contextlib.suppress(Exception):
                engine.nodes.ledger.delete_runtime_kv(f"last_rejected_draft:{thread_id}")
            pending_card = None
            with contextlib.suppress(Exception):
                pending_card = engine.nodes.ledger.get_pending_approval_for_thread(thread_id)
            if pending_card is None:
                with contextlib.suppress(Exception):
                    await engine.clear_thread_draft(thread_id, raw_sender_id=message.chat_id)

            _t = current_tenant()
            shop = (
                bakery_name_for_tenant(settings.sqlite_db_file, _t) if _t else None
            ) or settings.bakery_name_ar
            reply = (
                f"أهلاً وسهلاً في {shop}.\n\n"
                "ابعتلي طلبك أو استفسارك كتابة أو بصوت، وأنا بجهزه لك.\n"
                "• اكتب /menu لعرض القائمة الكاملة (3 أقسام · 12 صنف).\n"
                "• مثال: «بدي صينية كنافة لبكرا العصر توصيل عبدون» أو «قديش كيلو المعمول؟».\n\n"
                "ملاحظة: هاي نسخة تجريبية ببيانات صناعية، فما تبعت معلومات شخصية حقيقية."
            )
            return {
                "thread_id": thread_id,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_START",
                "customer_reply": reply,
            }

        if cmd == "/menu":
            try:
                catalog_raw = await engine.nodes.gateway.read_menu_catalog()
                catalog_items = [MenuCatalogItem.model_validate(item) for item in catalog_raw]
                lang = "en" if arg.lower() in {"en", "english"} else "ar"
                reply = engine.nodes.s2_responder.format_menu_catalog_reply(
                    catalog_items,
                    lang=lang,
                    is_full_menu=True,
                    total_catalog_count=len(catalog_items),
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Command /menu failed [thread=%s]: %s", thread_id, redact_secrets(str(exc)))
                reply = "عذراً، تعذر تحميل القائمة حالياً. جرّب مرة ثانية بعد لحظات."
            return {
                "thread_id": thread_id,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_MENU",
                "customer_reply": reply,
            }

        if cmd == "/help":
            reply = (
                "الأوامر المتاحة:\n\n"
                "/menu لعرض القائمة الكاملة والأسعار\n"
                "/start للترحيب\n"
                "/status لمتابعة آخر طلب\n"
                "/reset لمسح المحادثة والبدء من جديد\n"
                "/forget لحذف هويتك وبياناتك\n"
                "/cancel لطلب إلغاء يُحوّل للمالك\n\n"
                "أو ابعت طلبك مباشرة كتابة أو بصوت."
            )
            return {
                "thread_id": thread_id,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_HELP",
                "customer_reply": reply,
            }

        if cmd == "/status":
            reply = await _status_summary_ar(engine, message.user_ref)
            return {
                "thread_id": thread_id,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_STATUS",
                "customer_reply": reply,
            }

        if cmd == "/reset":
            try:
                await engine.clear_thread_draft(thread_id, raw_sender_id=message.chat_id)
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "Command /reset failed [thread=%s]: %s",
                    thread_id,
                    redact_secrets(str(exc)),
                )
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "COMMAND_RESET_RECOVERY",
                    "customer_reply": "تم تصفير الجلسة محلياً. تقدر تبدأ طلب جديد الآن.",
                }
            return {
                "thread_id": thread_id,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_RESET",
                "customer_reply": "مسحت المسودة الحالية بالكامل. ابدأ طلب جديد وقت ما تحب، أو اكتب /menu لعرض القائمة.",
            }

        if cmd == "/forget":
            try:
                wiped_tid = privacy.forget_user(message.channel, message.chat_id)
                target_tid = wiped_tid or thread_id
                await engine.clear_thread_draft(target_tid, raw_sender_id=message.chat_id)
                engine.nodes.ledger.expire_thread_pending_cards(target_tid, reason="forgotten")
                with contextlib.suppress(Exception):
                    clear_pending_confirmation(engine.nodes.ledger, target_tid)
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "Command /forget failed [thread=%s]: %s",
                    thread_id,
                    redact_secrets(str(exc)),
                )
                target_tid = thread_id
            return {
                "thread_id": target_tid,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_FORGET",
                "customer_reply": "حذفت هويتك ومسوداتك وذاكرتك، وبقي سجل التدقيق مجهول الهوية.",
            }

        if cmd == "/become_owner":
            if not settings.demo_mode:
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "COMMAND_DENIED",
                    "customer_reply": "هذا الأمر غير متاح حالياً في هذه النسخة.",
                }
            if privacy.elevate_demo_owner(message.channel, message.chat_id, arg):
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "COMMAND_DEMO_OWNER",
                    "customer_reply": "فعّلت صلاحية المالك التجريبية لهذا الحساب. بطاقات الاعتماد رح توصلك هنا.",
                }
            return {
                "thread_id": thread_id,
                "run_id": run_id,
                "status": "completed",
                "interrupted": False,
                "execution_path": "COMMAND_DENIED",
                "customer_reply": "رمز المالك التجريبي غلط.",
            }

        if cmd == "/cancel":
            cancel_text = arg or "أرغب بإلغاء الطلب الحالي واسترجاع العربون"
            return await engine.process_message(
                thread_id=thread_id,
                customer_phone=message.user_ref,
                customer_name=message.display_name,
                text=cancel_text,
                channel=message.channel,
                message_kind="text",
                run_id=run_id,
                chat_id=message.chat_id,
                is_owner=message.is_owner,
            )

        # Owner-only commands
        if cmd in {
            "/pending",
            "/today",
            "/procurement",
            "/pause",
            "/resume",
            "/digest_now",
            "/followups_now",
        }:
            is_owner = message.is_owner or privacy.is_verified_owner(
                message.channel, message.chat_id
            )
            if not is_owner:
                ledger.append(
                    thread_id=thread_id,
                    run_id=run_id,
                    event_type="unauthorized_owner_command",
                    actor=f"{message.channel}:{message.user_ref}",
                    payload={"command": cmd},
                )
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "COMMAND_UNAUTHORIZED",
                    "customer_reply": "هذا الأمر خاص بحساب المالك المعتمد.",
                }

            if cmd == "/pending":
                pending = ledger.list_pending_approvals()
                if not pending:
                    reply = "لا توجد بطاقات موافقة معلقة حالياً."
                else:
                    display_cap = 10
                    lines = [
                        f"• {p['approval_id']} ({p['card'].get('card_type')}) — {p['dispatched_at'][:16]}"
                        for p in pending[:display_cap]
                    ]
                    reply = f"البطاقات المعلقة ({len(pending)}):\n" + "\n".join(lines)
                    if len(pending) > display_cap:
                        reply += f"\n… وهناك {len(pending) - display_cap} بطاقة أخرى. اعرض الباقي من لوحة التحكم."
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "OWNER_CMD_PENDING",
                    "customer_reply": reply,
                }

            if cmd == "/today":
                from datetime import timedelta, timezone
                from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

                try:
                    tz = ZoneInfo(settings.timezone)
                except ZoneInfoNotFoundError:
                    tz = timezone(timedelta(hours=3))
                today_iso = datetime.now(tz).date().isoformat()

                def _is_today(raw_ts: Any) -> bool:
                    s = str(raw_ts or "").strip()
                    if not s:
                        return False
                    try:
                        dt = datetime.fromisoformat(s)
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=UTC)
                        return dt.astimezone(tz).date().isoformat() == today_iso
                    except ValueError:
                        return s[:10] == today_iso

                orders = [
                    o
                    for o in await engine.nodes.gateway.list_orders(status="confirmed")
                    if _is_today(o.get("scheduled_slot_start") or o.get("updated_at"))
                ]
                bookings = [
                    b
                    for b in await engine.nodes.gateway.list_oven_bookings()
                    if _is_today(b.get("slot_start"))
                ]
                reply = (
                    f"📊 ملخص اليوم ({today_iso}):\n"
                    f"• طلبيات مؤكدة اليوم: {len(orders)}\n"
                    f"• حجوزات الفرن اليوم: {len(bookings)}"
                )
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "OWNER_CMD_TODAY",
                    "customer_reply": reply,
                }

            if cmd == "/pause":
                ledger.set_runtime_kv("system_paused", "true")
                ledger.append(
                    thread_id=thread_id,
                    run_id=run_id,
                    event_type="kill_switch_paused",
                    actor="owner",
                    payload={"paused": True},
                )
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "OWNER_CMD_PAUSE",
                    "customer_reply": "⏸️ تم إيقاف تنفيذ الكتابات والوظائف المجدولة مؤقتاً (/pause). الاستفسارات القرائية مستمرة.",
                }

            if cmd == "/resume":
                ledger.set_runtime_kv("system_paused", "false")
                ledger.append(
                    thread_id=thread_id,
                    run_id=run_id,
                    event_type="kill_switch_resumed",
                    actor="owner",
                    payload={"paused": False},
                )
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "OWNER_CMD_RESUME",
                    "customer_reply": "▶️ تم استئناف تنفيذ الكتابات والوظائف المجدولة (/resume).",
                }

            if cmd == "/procurement":
                return await engine.process_message(
                    thread_id=thread_id,
                    customer_phone=message.user_ref,
                    customer_name=message.display_name,
                    text="جهّزلي طلبيات اليوم وقائمة المشتريات",
                    channel=message.channel,
                    message_kind="text",
                    run_id=run_id,
                    chat_id=message.chat_id,
                    is_owner=True,
                )

            if cmd in {"/digest_now", "/followups_now"}:
                if registry and getattr(registry, "scheduler_trigger", None):
                    res = await registry.scheduler_trigger(cmd)
                    return res
                orders = await engine.nodes.gateway.list_orders(status="confirmed")
                pending_cards = ledger.list_pending_approvals()
                return {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "status": "completed",
                    "interrupted": False,
                    "execution_path": "OWNER_CMD_SCHEDULER_PREVIEW",
                    "customer_reply": (
                        f"ملخص فوري ({cmd}): {len(orders)} طلبيات مؤكدة، "
                        f"{len(pending_cards)} بطاقة معلقة."
                    ),
                }

    if message.kind == "text" and not clean_text:
        return {
            "thread_id": thread_id,
            "run_id": run_id,
            "status": "completed",
            "interrupted": False,
            "execution_path": "EMPTY_INPUT",
            "customer_reply": "رسالتك فارغة. يمكنك كتابة طلبك أو إرسال رسالة صوتية وسأساعدك فوراً.",
        }

    try:
        return await engine.process_message(
            thread_id=thread_id,
            customer_phone=message.user_ref,
            customer_name=message.display_name,
            text=clean_text,
            channel=message.channel,
            message_kind="audio" if message.kind == "audio" else "text",
            audio_filename=message.audio_filename,
            audio_bytes_b64=message.audio_bytes_b64,
            transcript_hint=message.transcript_hint,
            stt_provider_override=message.stt_provider_override,
            run_id=run_id,
            chat_id=message.chat_id,
            is_owner=message.is_owner,
            resolved_zone_code=resolved_zone_code,
        )
    except Exception as exc:  # noqa: BLE001
        safe_err = redact_secrets(str(exc))[:240]
        logger.exception("Inbound pipeline recovery [thread=%s]: %s", thread_id, safe_err)
        ledger.append(
            thread_id=thread_id,
            run_id=run_id,
            event_type="inbound_error_recovery",
            actor="handle_inbound_boundary",
            payload={"error_type": type(exc).__name__, "detail": safe_err},
        )
        from src.system2.responder import detect_reply_language

        lang = detect_reply_language(clean_text)
        recovery_reply = (
            "I hit a brief hiccup processing that message — could you please repeat what you'd like to order or ask?"
            if lang == "en"
            else "صار عطل بسيط أثناء معالجة رسالتك، ممكن تعيد توضيح طلبك أو استفسارك وبساعدك فوراً؟"
        )
        return {
            "thread_id": thread_id,
            "run_id": run_id,
            "status": "completed",
            "interrupted": False,
            "execution_path": "ERROR_RECOVERY",
            "clarification_needed": True,
            "customer_reply": recovery_reply,
            "trace_events": [
                {
                    "step": "error_recovery",
                    "error_type": type(exc).__name__,
                    "detail": safe_err,
                }
            ],
        }
