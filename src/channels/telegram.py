"""Primary Telegram Bot API channel adapter, polling runner, HITL handler, and reminder sweep."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import html
import logging
import os
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx

from contracts.mcp_contracts import (
    AnswerTelegramCallbackRequest,
    FinalizeTelegramCardRequest,
    SendTelegramTextRequest,
)
from contracts.schemas import InboundMessage, OwnerApprovalCard, OwnerDecision
from src.channels.base import handle_inbound, resume_hitl_decision
from src.channels.cards import parse_telegram_edit_reply, render_finalized_card_html
from src.channels.privacy import PseudonymService
from src.config import Settings
from src.mcp_servers.telegram_server import (
    TelegramBackend,
    TelegramConflictError,
    set_telegram_transport,
)
from src.observability.tracing import redact_secrets
from src.tenancy import (
    bakery_name_for_tenant,
    bind_route,
    consume_owner_link_token,
    current_tenant,
    ensure_tenant,
    list_active_tenants,
    lookup_route,
    tenant_scope,
    valid_tenant,
)

if TYPE_CHECKING:
    from src.graph.workflow import MicroCraftWorkflowEngine

logger = logging.getLogger(__name__)


class TelegramAdapter:
    """Primary channel adapter translating Telegram Updates into normalized InboundMessages."""

    channel_name = "telegram"

    def __init__(
        self,
        engine: MicroCraftWorkflowEngine,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
    ) -> None:
        self.engine = engine
        self.settings = settings
        if transport is not None:
            set_telegram_transport(transport)
        self.backend = TelegramBackend(settings, transport=transport)
        self.privacy = PseudonymService(engine.nodes.ledger, settings)
        self._chat_locks: dict[str, asyncio.Lock] = {}

    def _get_chat_lock(self, chat_id: str) -> asyncio.Lock:
        lock = self._chat_locks.get(chat_id)
        if lock is None:
            if len(self._chat_locks) > 128:
                for key in [
                    k
                    for k, candidate in self._chat_locks.items()
                    if not candidate.locked() and not getattr(candidate, "_waiters", None)
                ][:64]:
                    self._chat_locks.pop(key, None)
            lock = asyncio.Lock()
            self._chat_locks[chat_id] = lock
        return lock

    async def send_text(
        self,
        chat_id: str,
        text: str,
        *,
        thread_id: str,
        reply_to_message_id: int | None = None,
        force_reply: bool = False,
    ) -> dict[str, Any]:
        """Send HTML-escaped message via Telegram FastMCP tool."""
        return await self.engine.nodes.gateway.send_telegram_text(
            SendTelegramTextRequest(
                chat_id=chat_id,
                text=html.escape(text),
                thread_id=thread_id,
                reply_to_message_id=reply_to_message_id,
                force_reply=force_reply,
                parse_mode="HTML",
            )
        )

    async def process_update(
        self, update: dict[str, Any], *, registry: Any = None
    ) -> dict[str, Any]:
        """Route the update to its bakery's data space, then handle it."""
        chat_id = self._extract_chat_id(update)
        tenant: str | None = None
        if chat_id:
            db_path = self.engine.settings.sqlite_db_file
            msg_obj = update.get("message") or {}
            text = str(msg_obj.get("text") or "")
            parts = text.split(maxsplit=1)
            is_start = bool(parts) and parts[0].split("@")[0].lower() == "/start"
            payload = parts[1].strip() if is_start and len(parts) > 1 else ""
            if is_start and payload.startswith("link_"):
                raw_link_token = payload[len("link_") :]
                chat_type = str((msg_obj.get("chat") or {}).get("type", "private"))
                if chat_type != "private":
                    return {"status": "ignored", "reason": "owner_link_requires_private_chat"}
                linked_tenant = await asyncio.to_thread(
                    consume_owner_link_token, db_path, raw_link_token
                )
                if linked_tenant and await asyncio.to_thread(
                    bakery_name_for_tenant, db_path, linked_tenant
                ):
                    await asyncio.to_thread(ensure_tenant, self.engine, linked_tenant)
                    with tenant_scope(linked_tenant):
                        await asyncio.to_thread(
                            self.engine.nodes.ledger.set_runtime_kv,
                            "owner_telegram_chat_id",
                            chat_id,
                        )
                        _, owner_thread_id = await asyncio.to_thread(
                            self.privacy.resolve_identity, "telegram", chat_id
                        )
                    await asyncio.to_thread(
                        bind_route, db_path, "telegram", chat_id, linked_tenant, allow_overwrite=True
                    )
                    await self.send_text(
                        chat_id,
                        "✅ تم ربط هذه المحادثة كحساب المالك لهذا المخبز بنجاح. ستصلك بطاقات اعتماد الطلبات هنا.",
                        thread_id=owner_thread_id,
                    )
                    return {"status": "owner_linked", "tenant": linked_tenant}
                await self.send_text(
                    chat_id,
                    "⚠️ رمز ربط المالك غير صالح أو منتهي الصلاحية. اطلب رابطاً جديداً من لوحة التحكم.",
                    thread_id="telegram:owner-link",
                )
                return {"status": "invalid_owner_link"}
            tenant = await asyncio.to_thread(self._resolve_tenant, db_path, chat_id, payload)
            if tenant:
                await asyncio.to_thread(ensure_tenant, self.engine, tenant)
        with tenant_scope(tenant):
            return await self._process_update_routed(update, registry=registry)

    @staticmethod
    def _resolve_tenant(db_path: Any, chat_id: str, payload: str) -> str | None:
        existing = lookup_route(db_path, "telegram", chat_id)
        if valid_tenant(payload) and bakery_name_for_tenant(db_path, payload):
            if existing is not None and existing != payload:
                logger.warning(
                    "Refusing silent tenant route overwrite for Telegram chat (existing=%s requested=%s)",
                    existing,
                    payload,
                )
                return existing
            if existing is None:
                bind_route(db_path, "telegram", chat_id, payload)
            return payload
        return existing

    async def _process_update_routed(
        self, update: dict[str, Any], *, registry: Any = None
    ) -> dict[str, Any]:
        """Handle a single Telegram Update with dedup, per-chat lock, and exception safety."""
        update_id_raw = update.get("update_id")
        chat_id = self._extract_chat_id(update)
        if not chat_id:
            return {"status": "ignored", "reason": "no_chat_id"}

        chat_hash = await asyncio.to_thread(self.privacy._lookup_key, "telegram", chat_id)
        if update_id_raw is not None:
            uid = int(update_id_raw)
            claimed = await asyncio.to_thread(
                self.engine.nodes.ledger.claim_telegram_update, uid, chat_hash
            )
            if not claimed:
                logger.info("Skipping duplicate Telegram update_id=%s", uid)
                return {"status": "duplicate", "update_id": uid}
        else:
            uid = -1

        lock = self._get_chat_lock(chat_id)
        async with lock:
            try:
                result = await self._process_update_locked(update, chat_id, registry=registry)
                if uid >= 0:
                    await asyncio.to_thread(
                        self.engine.nodes.ledger.complete_telegram_update, uid, "done"
                    )
                return result
            except Exception as exc:  # noqa: BLE001
                trace_id = uuid.uuid4().hex[:8]
                logger.exception(
                    "Telegram update error [trace=%s]: %s",
                    trace_id,
                    redact_secrets(str(exc)),
                )
                if uid >= 0:
                    await asyncio.to_thread(
                        self.engine.nodes.ledger.complete_telegram_update, uid, "error"
                    )
                _, thread_id = await asyncio.to_thread(
                    self.privacy.resolve_identity, "telegram", chat_id
                )
                with contextlib.suppress(Exception):
                    await self.send_text(
                        chat_id,
                        "صار في مشكلة مؤقتة، جرّب تبعت رسالتك كمان مرة بعد لحظات.",
                        thread_id=thread_id,
                    )
                return {"status": "error", "trace_id": trace_id}

    @staticmethod
    def _extract_chat_id(update: dict[str, Any]) -> str:
        msg = update.get("message") or update.get("edited_message")
        if isinstance(msg, dict) and isinstance(msg.get("chat"), dict):
            return str(msg["chat"].get("id", ""))
        cb = update.get("callback_query")
        if isinstance(cb, dict):
            cb_msg = cb.get("message") or {}
            if isinstance(cb_msg.get("chat"), dict):
                return str(cb_msg["chat"].get("id", ""))
            if isinstance(cb.get("from"), dict):
                return str(cb["from"].get("id", ""))
        return ""

    async def _process_update_locked(
        self, update: dict[str, Any], chat_id: str, *, registry: Any = None
    ) -> dict[str, Any]:
        # 1. Handle edited_message politely (rate-limited like normal inbound messages)
        if "edited_message" in update:
            _, thread_id = self.privacy.resolve_identity("telegram", chat_id)
            if not self.privacy.check_rate_limit("telegram", chat_id):
                return {"status": "rate_limited", "thread_id": thread_id}
            chat_type = (update["edited_message"].get("chat") or {}).get("type", "private")
            if chat_type == "private":
                await self.send_text(
                    chat_id,
                    "وصلني تعديلك، بس لحفظ دقة الطلب منحتسب آخر رسالة كاملة بتبعتلي إياها. ابعتلي الطلب من جديد لو سمحت.",
                    thread_id=thread_id,
                )
            return {"status": "edited_ignored", "thread_id": thread_id}

        # 2. Handle inline callback_query (`hitl:{approval_id}:{a|e|r}`)
        if "callback_query" in update:
            return await self._handle_callback_query(update["callback_query"])

        msg = update.get("message")
        if not isinstance(msg, dict):
            return {"status": "ignored", "reason": "unsupported_update_shape"}

        chat = msg.get("chat") or {}
        chat_type = str(chat.get("type", "private"))
        user_ref, thread_id = self.privacy.resolve_identity("telegram", chat_id)

        # 3. Private chats only
        if chat_type != "private":
            if self.privacy.mark_group_notified_if_needed("telegram", chat_id):
                await self.send_text(
                    chat_id,
                    "هذا البوت بيشتغل بالمحادثة الخاصة فقط حفاظاً على خصوصية طلبك.",
                    thread_id=thread_id,
                )
            return {"status": "group_rejected", "thread_id": thread_id}

        # 4. Per-chat rate limit (20 msgs/min)
        if not self.privacy.check_rate_limit("telegram", chat_id):
            await self.send_text(
                chat_id,
                "بعتت رسائل كتير بوقت قصير. جرّب بعد دقيقة.",
                thread_id=thread_id,
            )
            return {"status": "rate_limited", "thread_id": thread_id}

        from_user = msg.get("from") or {}
        raw_sender_id = str(from_user.get("id") or chat_id)
        is_owner = self.privacy.is_verified_owner("telegram", raw_sender_id)
        msg_id = str(msg.get("message_id") or "")
        reply_to = str((msg.get("reply_to_message") or {}).get("message_id") or "") or None
        ts = datetime.now(UTC).isoformat()

        # 5. Check pending Owner ForceReply edit flow (bound to prompt_message_id)
        text = str(msg.get("text") or "").strip()
        if is_owner and text.startswith("/"):
            cmd_head = text.split(maxsplit=1)[0].lower().split("@")[0]
            if cmd_head in {"/reset", "/forget", "/cancel"}:
                self.engine.nodes.ledger.delete_runtime_kv(f"tg_pending_edit:{raw_sender_id}")
        if is_owner and text and not text.startswith("/"):
            pending_raw = self.engine.nodes.ledger.get_runtime_kv(
                f"tg_pending_edit:{raw_sender_id}"
            )
            if pending_raw:
                import json

                prompt_msg_id: str | None = None
                pending_edit_approval = pending_raw
                try:
                    parsed = json.loads(pending_raw)
                    if isinstance(parsed, dict) and parsed.get("approval_id"):
                        pending_edit_approval = str(parsed["approval_id"])
                        prompt_msg_id = (
                            str(parsed["prompt_message_id"])
                            if parsed.get("prompt_message_id")
                            else None
                        )
                except (ValueError, TypeError):
                    pass
                # Only consume pending edit when the owner actually replies to the ForceReply prompt.
                if prompt_msg_id is None or reply_to == prompt_msg_id:
                    self.engine.nodes.ledger.delete_runtime_kv(f"tg_pending_edit:{raw_sender_id}")
                    return await self._apply_owner_edit_reply(
                        chat_id=chat_id,
                        approval_id=pending_edit_approval,
                        edit_text=text,
                        actor=f"owner_telegram:{user_ref}",
                    )

        # 6. Voice / audio messages
        voice_or_audio = msg.get("voice") or msg.get("audio")
        if isinstance(voice_or_audio, dict):
            await self.backend.send_chat_action(chat_id, "typing")
            return await self._handle_voice_or_audio(
                msg=msg,
                media=voice_or_audio,
                chat_id=chat_id,
                user_ref=user_ref,
                thread_id=thread_id,
                is_owner=is_owner,
                registry=registry,
            )

        # 6b. Location pin -> deterministic delivery zone lookup (never log/persist raw GPS coords)
        location = msg.get("location")
        if isinstance(location, dict):
            await self.backend.send_chat_action(chat_id, "typing")
            return await self._handle_location(
                msg_id=msg_id,
                location=location,
                chat_id=chat_id,
                user_ref=user_ref,
                thread_id=thread_id,
                reply_to=reply_to,
                ts=ts,
                is_owner=is_owner,
                registry=registry,
            )

        # 7. Unsupported media types (photo, sticker, video, contact, document, etc.)
        unsupported_keys = (
            "photo",
            "sticker",
            "video",
            "video_note",
            "contact",
            "document",
            "animation",
            "poll",
        )
        if any(k in msg for k in unsupported_keys):
            await self.send_text(
                chat_id,
                "أقدر أساعدك بالرسائل النصية أو الصوتية. ابعتلي طلبك كتابة أو بصوت وأنا بجهزه لك.",
                thread_id=thread_id,
            )
            return {"status": "unsupported_media", "thread_id": thread_id}

        # 8. Plain text / command
        await self.backend.send_chat_action(chat_id, "typing")
        kind = "command" if text.startswith("/") else "text"
        inbound = InboundMessage(
            channel="telegram",
            user_ref=user_ref,
            chat_id=chat_id,
            message_id=msg_id,
            kind=kind,  # type: ignore[arg-type]
            text=text,
            timestamp=ts,
            reply_to=reply_to,
            display_name="عميل تيليجرام",  # Untrusted Telegram profile names are never injected into prompts
            is_private=True,
            is_owner=is_owner,
            thread_id=thread_id,
        )
        res = await handle_inbound(inbound, self.engine, registry=registry)
        reply_text = str(res.get("customer_reply") or "").strip()
        if reply_text:
            await self.send_text(chat_id, reply_text, thread_id=thread_id)
        return res

    async def _handle_location(
        self,
        *,
        msg_id: str,
        location: dict[str, Any],
        chat_id: str,
        user_ref: str,
        thread_id: str,
        reply_to: str | None,
        ts: str,
        is_owner: bool,
        registry: Any,
    ) -> dict[str, Any]:
        """Resolve a Telegram location pin deterministically to a delivery zone.

        Privacy invariant: never log, pass into prompts, or persist raw GPS coordinates.
        """
        from src.engine.geo_zones import resolve_zone_from_coords

        try:
            lat = float(location["latitude"])
            lng = float(location["longitude"])
        except (KeyError, TypeError, ValueError):
            await self.send_text(
                chat_id,
                "تعذّر قراءة الموقع. ممكن تبعته مرة ثانية أو تكتب اسم المنطقة؟",
                thread_id=thread_id,
            )
            return {"status": "invalid_location", "thread_id": thread_id}

        zones = await self.engine.nodes.gateway.read_delivery_zones()
        match = resolve_zone_from_coords(lat, lng, zones)
        if match is None or not match.available:
            await self.send_text(
                chat_id,
                "للأسف هذا الموقع خارج نطاق مناطق التوصيل الحالية. بتقدر تختار استلام من المحل (طبربور) مجاناً، أو تكتب اسم منطقة قريبة مشمولة بالتوصيل.",
                thread_id=thread_id,
            )
            return {
                "status": "out_of_coverage",
                "thread_id": thread_id,
                "zone_code": match.zone_code if match else None,
            }

        fee_label = f"{match.delivery_fee_jod:g}"
        confirm_msg = (
            f"📍 تم تحديد منطقتك: {match.zone_name_ar} — رسوم التوصيل {fee_label} دينار"
        )
        await self.send_text(chat_id, confirm_msg, thread_id=thread_id)

        inbound = InboundMessage(
            channel="telegram",
            user_ref=user_ref,
            chat_id=chat_id,
            message_id=msg_id,
            kind="text",
            text=f"موقعي للتوصيل: {match.zone_name_ar} ({match.zone_code})",
            timestamp=ts,
            reply_to=reply_to,
            display_name="عميل تيليجرام",
            is_private=True,
            is_owner=is_owner,
            thread_id=thread_id,
        )
        res = await handle_inbound(
            inbound,
            self.engine,
            registry=registry,
            resolved_zone_code=match.zone_code,
        )
        reply_text = str(res.get("customer_reply") or "").strip()
        if reply_text:
            await self.send_text(chat_id, reply_text, thread_id=thread_id)
        return {**res, "zone_code": match.zone_code, "delivery_fee_jod": match.delivery_fee_jod}

    async def _handle_voice_or_audio(
        self,
        *,
        msg: dict[str, Any],
        media: dict[str, Any],
        chat_id: str,
        user_ref: str,
        thread_id: str,
        is_owner: bool,
        registry: Any,
    ) -> dict[str, Any]:
        duration = int(media.get("duration") or 0)
        file_size = int(media.get("file_size") or 0)
        if duration > self.settings.telegram_max_audio_duration_sec:
            await self.send_text(
                chat_id,
                "التسجيل طويل شوي. ابعتلي تسجيل أقصر أو اكتب طلبك، وأنا بجهزه لك.",
                thread_id=thread_id,
            )
            return {"status": "audio_too_long", "thread_id": thread_id}
        if file_size > self.settings.telegram_max_audio_bytes:
            await self.send_text(
                chat_id,
                "حجم التسجيل كبير شوي. جرّب تسجيل أقصر أو اكتب طلبك.",
                thread_id=thread_id,
            )
            return {"status": "audio_too_large", "thread_id": thread_id}

        file_id = str(media.get("file_id") or "")
        inline_b64 = media.get("bytes_b64")
        if inline_b64:
            # Estimate decoded length before allocating memory for base64 decode
            est_size = (len(str(inline_b64)) * 3) // 4
            if est_size > self.settings.telegram_max_audio_bytes:
                await self.send_text(
                    chat_id,
                    "حجم التسجيل كبير شوي. جرّب تسجيل أقصر أو اكتب طلبك.",
                    thread_id=thread_id,
                )
                return {"status": "audio_too_large", "thread_id": thread_id}
            audio_bytes = base64.b64decode(inline_b64)
            if len(audio_bytes) > self.settings.telegram_max_audio_bytes:
                await self.send_text(
                    chat_id,
                    "حجم التسجيل كبير شوي. جرّب تسجيل أقصر أو اكتب طلبك.",
                    thread_id=thread_id,
                )
                return {"status": "audio_too_large", "thread_id": thread_id}
            filename = str(media.get("file_name") or "telegram_voice.ogg")
            audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
        else:
            audio_bytes, filename = await self.backend.get_file_and_download(
                file_id, max_bytes=self.settings.telegram_max_audio_bytes
            )
            audio_b64 = base64.b64encode(audio_bytes).decode("ascii")

        inbound = InboundMessage(
            channel="telegram",
            user_ref=user_ref,
            chat_id=chat_id,
            message_id=str(msg.get("message_id") or ""),
            kind="audio",
            media_ref=file_id or None,
            timestamp=datetime.now(UTC).isoformat(),
            display_name="عميل تيليجرام",
            audio_filename=filename,
            audio_bytes_b64=audio_b64,
            is_private=True,
            is_owner=is_owner,
            thread_id=thread_id,
        )
        res = await handle_inbound(inbound, self.engine, registry=registry)
        reply_text = str(res.get("customer_reply") or "").strip()
        heard = str(((res.get("stt_result") or {}).get("transcript")) or "").strip()
        if reply_text and heard and res.get("execution_path") != "LOW_CONFIDENCE_STT":
            # Show what was understood from the voice note so the customer can spot a misheard word.
            reply_text = f"🎙️ سمعتك: «{heard[:200]}»\n\n{reply_text}"
        if reply_text:
            await self.send_text(chat_id, reply_text, thread_id=thread_id)
        return res

    async def _handle_callback_query(self, cb: dict[str, Any]) -> dict[str, Any]:
        cb_id = str(cb.get("id") or "")
        data = str(cb.get("data") or "")
        from_user = cb.get("from") or {}
        raw_sender_id = str(from_user.get("id") or "")
        cb_msg = cb.get("message") or {}
        chat_id = str((cb_msg.get("chat") or {}).get("id") or raw_sender_id)
        gateway = self.engine.nodes.gateway
        ledger = self.engine.nodes.ledger

        async def _ack(text: str, *, show_alert: bool = False) -> None:
            if cb_id:
                await gateway.answer_telegram_callback(
                    AnswerTelegramCallbackRequest(
                        callback_query_id=cb_id, text=text, show_alert=show_alert
                    )
                )

        # Strict owner-only enforcement
        if not self.privacy.is_verified_owner("telegram", raw_sender_id):
            ledger.append(
                thread_id="telegram:security",
                run_id="security-cb",
                event_type="unauthorized_telegram_callback",
                actor="non_owner_telegram",
                payload={"callback_data": data[:64]},
            )
            await _ack("غير مصرح لك بهذا الإجراء — للمالك فقط.", show_alert=True)
            return {"status": "unauthorized_callback"}

        parts = data.split(":")
        if len(parts) != 3 or parts[0] != "hitl" or parts[2] not in {"a", "e", "r"}:
            await _ack("بيانات الزر غير صالحة.")
            return {"status": "invalid_callback"}

        approval_id, op = parts[1], parts[2]
        rec = ledger.get_dispatch_by_approval_id(approval_id)
        if rec is None:
            await _ack("البطاقة غير موجودة.", show_alert=True)
            return {"status": "card_not_found"}

        if rec.get("decision_status") != "pending":
            await _ack(f"تمت معالجة البطاقة مسبقاً ({rec.get('decision_status')}).")
            return {"status": "already_decided", "approval_id": approval_id}

        owner_ref, _ = self.privacy.resolve_identity("telegram", raw_sender_id)
        if op == "e":
            import json

            card_type = str((rec.get("card") or {}).get("card_type") or "")
            if card_type == "deposit_followup":
                await _ack("التعديل غير متاح لبطاقات متابعة العربون.", show_alert=True)
                return {"status": "edit_not_supported", "approval_id": approval_id}
            await _ack("أرسل التعديل المطلوب في الرد التالي.")
            prompt_resp = await self.send_text(
                chat_id,
                f"✏️ لتعديل البطاقة {approval_id}، أرسل التعديل المطلوب في رسالة رد "
                "(مثلاً: الكمية 2 أو السعر 30 العربون 9 استلام):",
                thread_id=rec["thread_id"],
                force_reply=True,
            )
            prompt_msg_id = str((prompt_resp or {}).get("message_id") or "")
            ledger.set_runtime_kv(
                f"tg_pending_edit:{raw_sender_id}",
                json.dumps({"approval_id": approval_id, "prompt_message_id": prompt_msg_id}),
            )
            return {
                "status": "awaiting_edit_reply",
                "approval_id": approval_id,
                "prompt_message_id": prompt_msg_id,
            }

        action = "approve" if op == "a" else "reject"
        rec_card = rec.get("card") or {}
        rec_oven = rec_card.get("oven_slot") or {}
        has_slot_conflict = bool(
            rec_card.get("slot_conflict")
            or (rec_oven and rec_oven.get("available") is False)
        )
        await _ack("جاري التنفيذ..." if op == "a" else "تم تسجيل الرفض...")
        claimed, outcome = await resume_hitl_decision(
            self.engine,
            approval_id,
            OwnerDecision(
                action=action,  # type: ignore[arg-type]
                owner_reason="رفض من المالك عبر تيليجرام" if op == "r" else None,
                decided_by=f"owner_telegram:{owner_ref}",
                force_override=bool(op == "a" and has_slot_conflict),
            ),
            is_approval_id=True,
        )
        if not claimed:
            await self.send_text(
                chat_id,
                f"تمت معالجة البطاقة ({approval_id}) مسبقاً: {outcome.get('status')}.",
                thread_id=rec["thread_id"],
            )
            return {"status": "already_decided", "approval_id": approval_id}
        return outcome

    async def _apply_owner_edit_reply(
        self, *, chat_id: str, approval_id: str, edit_text: str, actor: str
    ) -> dict[str, Any]:
        rec = self.engine.nodes.ledger.get_dispatch_by_approval_id(approval_id)
        if rec is None or rec.get("decision_status") != "pending":
            await self.send_text(
                chat_id,
                f"البطاقة {approval_id} لم تعد معلقة للتعديل.",
                thread_id=rec["thread_id"] if rec else "telegram:owner",
            )
            return {"status": "not_pending"}

        card = OwnerApprovalCard.model_validate(rec["card"])
        if card.card_type == "deposit_followup":
            await self.send_text(
                chat_id,
                "التعديل غير متاح لبطاقات متابعة العربون؛ استخدم اعتماد أو رفض.",
                thread_id=card.thread_id,
            )
            return {"status": "edit_not_supported", "approval_id": approval_id}
        try:
            decision = parse_telegram_edit_reply(
                edit_text, card, timezone_name=self.settings.timezone
            ).model_copy(update={"recompute_only": True, "decided_by": actor})
        except ValueError as exc:
            await self.send_text(
                chat_id,
                f"⚠️ تعذر تطبيق التعديل: {exc}",
                thread_id=card.thread_id,
            )
            return {"status": "invalid_edit", "approval_id": approval_id, "detail": str(exc)}
        claimed, outcome = await resume_hitl_decision(
            self.engine, approval_id, decision, is_approval_id=True
        )
        if not claimed:
            await self.send_text(
                chat_id,
                f"تعذر تطبيق التعديل على {approval_id}.",
                thread_id=card.thread_id,
            )
        return outcome


async def _run_approval_reminder_sweep_scoped(
    engine: MicroCraftWorkflowEngine, settings: Settings
) -> dict[str, int]:
    """Send non-auto-approving owner reminders & handle 24h expired HITL cards inside active scope."""
    ledger = engine.nodes.ledger
    due_remind, due_expire = ledger.list_due_approval_reminders(settings.approval_reminder_min)
    reminded = 0
    expired = 0
    privacy = PseudonymService(ledger, settings)
    owner_chat_id = privacy.resolve_owner_telegram_chat_id()

    for rec in due_remind:
        if rec.get("channel") == "telegram" and owner_chat_id:
            await engine.nodes.gateway.send_telegram_text(
                SendTelegramTextRequest(
                    chat_id=owner_chat_id,
                    text=html.escape(
                        f"⏰ تذكير: البطاقة {rec['approval_id']} ما زالت بانتظار قرارك منذ أكثر من {settings.approval_reminder_min} دقيقة."
                    ),
                    thread_id=rec["thread_id"],
                )
            )
            ledger.mark_reminder_sent(rec["approval_id"])
            reminded += 1

    for rec in due_expire:
        if ledger.mark_approval_expired(rec["approval_id"]):
            expired += 1
            card = OwnerApprovalCard.model_validate(rec["card"])
            if rec.get("channel") == "telegram":
                if rec.get("delivery_message_id") and rec.get("owner_target"):
                    await engine.nodes.gateway.finalize_telegram_approval_card(
                        FinalizeTelegramCardRequest(
                            chat_id=str(rec["owner_target"]),
                            message_id=str(rec["delivery_message_id"]),
                            updated_html=render_finalized_card_html(
                                card, "منتهية الصلاحية (24 ساعة)", "system"
                            ),
                            thread_id=card.thread_id,
                        )
                    )
                cust_chat = privacy.lookup_chat_id_by_ref("telegram", card.customer_phone)
                if cust_chat:
                    await engine.nodes.gateway.send_telegram_text(
                        SendTelegramTextRequest(
                            chat_id=cust_chat,
                            text="نعتذر عن التأخير، سيتابع فريق المخبز طلبك معك مباشرة قريباً.",
                            thread_id=card.thread_id,
                        )
                    )

    return {"reminded": reminded, "expired": expired}


async def run_approval_reminder_sweep(
    engine: MicroCraftWorkflowEngine, settings: Settings
) -> dict[str, int]:
    """Sweep approval reminders & expirations across shared space and all active tenants."""
    if current_tenant() is not None:
        return await _run_approval_reminder_sweep_scoped(engine, settings)

    total = {"reminded": 0, "expired": 0, "errors": 0}
    scopes: list[str | None] = [
        None,
        *await asyncio.to_thread(list_active_tenants, settings.sqlite_db_file),
    ]
    for tenant in scopes:
        try:
            if tenant is not None:
                await asyncio.to_thread(ensure_tenant, engine, tenant)
            with tenant_scope(tenant):
                part = await _run_approval_reminder_sweep_scoped(engine, settings)
                total["reminded"] += part["reminded"]
                total["expired"] += part["expired"]
        except Exception as exc:  # noqa: BLE001
            total["errors"] += 1
            logger.warning(
                "Approval reminder sweep failed for tenant=%s: %s",
                tenant or "shared",
                redact_secrets(str(exc)),
            )
    return total


class TelegramPoller:
    """Lifecycle-managed Telegram long-polling loop with reload guard and 409 backoff."""

    def __init__(
        self,
        adapter: TelegramAdapter,
        settings: Settings,
        *,
        registry: Any = None,
    ) -> None:
        self.adapter = adapter
        self.settings = settings
        self.registry = registry
        self.instance_id = f"poller-{uuid.uuid4().hex[:10]}"
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._offset: int | None = None
        self._error_retries: dict[int, int] = {}
        self._max_error_retries = 5

    async def start(self) -> bool:
        """Start polling if configured, using SQLite lease to prevent duplicate pollers."""
        if not (self.settings.telegram_bot_token or "").strip():
            return False
        if self.settings.telegram_mode.lower() != "polling":
            return False
        ledger = self.adapter.engine.nodes.ledger
        if not ledger.acquire_poller_lease("telegram_polling", self.instance_id, os.getpid()):
            logger.warning("Another Telegram poller instance holds active lease; skipping duplicate start.")
            return False

        # Telegram requires deleteWebhook before getUpdates
        try:
            await self.adapter.backend.delete_webhook(drop_pending_updates=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("deleteWebhook on polling start failed: %s", redact_secrets(str(exc)))

        self._stop_event.clear()
        self._task = asyncio.create_task(self._poll_loop(), name="telegram-poller")
        return True

    async def poll_once(self) -> int:
        """Fetch and process one batch concurrently across chats while preserving FIFO per chat."""
        updates = await self.adapter.backend.get_updates(
            offset=self._offset,
            timeout=25,
            allowed_updates=["message", "edited_message", "callback_query"],
        )
        if not updates:
            return 0

        by_chat: dict[str, list[dict[str, Any]]] = {}
        all_uids: list[int] = []
        for upd in updates:
            uid = int(upd.get("update_id", 0))
            all_uids.append(uid)
            chat_key = self.adapter._extract_chat_id(upd) or f"__no_chat__:{uid}"
            by_chat.setdefault(chat_key, []).append(upd)

        sem = asyncio.Semaphore(8)
        retry_uids: list[int] = []
        processed = 0

        async def _run_chat_batch(batch: list[dict[str, Any]]) -> int:
            nonlocal processed
            chat_done = 0
            async with sem:
                for upd in batch:
                    uid = int(upd.get("update_id", 0))
                    try:
                        result = await self.adapter.process_update(upd, registry=self.registry)
                        failed = isinstance(result, dict) and result.get("status") == "error"
                    except Exception:
                        logger.exception("Unhandled exception polling Telegram update_id=%s", uid)
                        failed = True
                    if failed:
                        retries = self._error_retries.get(uid, 0) + 1
                        self._error_retries[uid] = retries
                        if retries < self._max_error_retries:
                            logger.warning(
                                "Telegram update_id=%s failed (attempt %d/%d); holding offset for retry.",
                                uid,
                                retries,
                                self._max_error_retries,
                            )
                            retry_uids.append(uid)
                            break
                        logger.error(
                            "Telegram update_id=%s exhausted %d error retries; advancing offset.",
                            uid,
                            retries,
                        )
                        self._error_retries.pop(uid, None)
                    else:
                        self._error_retries.pop(uid, None)
                    chat_done += 1
            return chat_done

        results = await asyncio.gather(*[_run_chat_batch(b) for b in by_chat.values()])
        processed = sum(results)

        if retry_uids:
            next_offset = min(retry_uids)
            if self._offset is None or next_offset > self._offset:
                self._offset = next_offset
        elif all_uids:
            max_uid = max(all_uids)
            if self._offset is None or max_uid >= self._offset:
                self._offset = max_uid + 1
        return processed

    async def _poll_loop(self) -> None:
        ledger = self.adapter.engine.nodes.ledger
        backoff = 1.0
        try:
            while not self._stop_event.is_set():
                if not ledger.acquire_poller_lease(
                    "telegram_polling", self.instance_id, os.getpid()
                ):
                    logger.warning(
                        "Lost Telegram polling lease to another instance; stopping poll loop."
                    )
                    break
                try:
                    await self.poll_once()
                    backoff = 1.0
                except TelegramConflictError as exc:
                    logger.error(
                        "Telegram 409 Conflict (%s). Backing off %.1fs without crashing.",
                        exc,
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 30.0)
                    continue
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Telegram poll iteration error (%s); retrying in %.1fs",
                        redact_secrets(str(exc)),
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2.0, 15.0)
                    continue
                try:
                    await run_approval_reminder_sweep(self.adapter.engine, self.settings)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Approval reminder sweep error (polling unaffected): %s",
                        redact_secrets(str(exc)),
                    )
        finally:
            ledger.release_poller_lease("telegram_polling", self.instance_id)

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self.adapter.engine.nodes.ledger.release_poller_lease(
            "telegram_polling", self.instance_id
        )
