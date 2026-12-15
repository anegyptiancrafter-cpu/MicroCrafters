"""WhatsApp Cloud API channel adapter preserving webhook parity and owner checks."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import ipaddress
import logging
import socket
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx

from contracts.mcp_contracts import SendWhatsAppTextRequest
from contracts.schemas import InboundMessage, OwnerDecision
from src.channels.base import handle_inbound, resume_hitl_decision
from src.config import Settings
from src.observability.tracing import redact_secrets

if TYPE_CHECKING:
    from src.graph.workflow import MicroCraftWorkflowEngine

logger = logging.getLogger(__name__)

_WA_ALLOWED_HOST_SUFFIXES = (".fbcdn.net", ".fbsbx.com", ".facebook.com", ".whatsapp.net")
_WA_CLIENT_LOCK = asyncio.Lock()
_WA_CLIENTS: dict[int, httpx.AsyncClient] = {}
_WA_MEDIA_MAX_BYTES = 20 * 1024 * 1024


def _is_safe_meta_media_url(raw_url: str) -> bool:
    """Allow only HTTPS downloads from Meta/WhatsApp CDNs, rejecting private/loopback IPs."""
    try:
        parsed = urlparse(raw_url.strip())
    except ValueError:
        return False
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower().rstrip(".")
    if not any(host == s.lstrip(".") or host.endswith(s) for s in _WA_ALLOWED_HOST_SUFFIXES):
        return False
    try:
        ip = ipaddress.ip_address(host)
        return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved)
    except ValueError:
        pass
    try:
        for info in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM):
            addr = ipaddress.ip_address(info[4][0])
            if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved:
                return False
    except OSError:
        # In offline environments DNS may fail; hostname allowlist still protects against SSRF.
        return True
    return True


async def _get_wa_client() -> httpx.AsyncClient:
    loop_id = id(asyncio.get_running_loop())
    async with _WA_CLIENT_LOCK:
        client = _WA_CLIENTS.get(loop_id)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(timeout=15.0)
            _WA_CLIENTS[loop_id] = client
        return client


def wa_audio_filename(audio_meta: dict[str, Any]) -> str:
    """Resolve an accurate audio filename extension from WhatsApp media metadata."""
    explicit = str(audio_meta.get("filename") or "").strip()
    if explicit:
        return explicit
    mime = str(audio_meta.get("mime_type") or "").lower()
    if "ogg" in mime or "opus" in mime:
        return "whatsapp_voice.ogg"
    if "mpeg" in mime or "mp3" in mime:
        return "whatsapp_voice.mp3"
    if "mp4" in mime or "aac" in mime or "m4a" in mime:
        return "whatsapp_voice.m4a"
    if "webm" in mime:
        return "whatsapp_voice.webm"
    if "amr" in mime:
        return "whatsapp_voice.amr"
    return "whatsapp_voice.wav"


async def download_whatsapp_media_b64(
    media_id: str,
    api_version: str,
    access_token: str,
    *,
    max_bytes: int = _WA_MEDIA_MAX_BYTES,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str | None:
    """Download incoming WhatsApp voice note bytes via Meta Graph API with SSRF & size guards."""
    headers = {"Authorization": f"Bearer {access_token}"}
    meta_url = f"https://graph.facebook.com/{api_version}/{media_id}"
    try:
        if transport is not None:
            client_ctx: Any = httpx.AsyncClient(timeout=15.0, transport=transport)
            own_client = True
        else:
            client_ctx = await _get_wa_client()
            own_client = False
        try:
            if own_client:
                client = await client_ctx.__aenter__()
            else:
                client = client_ctx
            meta_resp = await client.get(meta_url, headers=headers)
            meta_resp.raise_for_status()
            download_url = str(meta_resp.json().get("url") or "").strip()
            if not download_url or not _is_safe_meta_media_url(download_url):
                logger.warning("Rejected unsafe WhatsApp media URL for %s", redact_secrets(media_id))
                return None
            chunks: list[bytes] = []
            total = 0
            async with client.stream("GET", download_url, headers=headers) as media_resp:
                media_resp.raise_for_status()
                cl = media_resp.headers.get("content-length")
                if cl:
                    with contextlib.suppress(ValueError):
                        if int(cl) > max_bytes:
                            logger.warning(
                                "WhatsApp media %s exceeds max bytes (%s)",
                                redact_secrets(media_id),
                                cl,
                            )
                            return None
                async for chunk in media_resp.aiter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > max_bytes:
                        logger.warning(
                            "WhatsApp media %s exceeded streaming cap (%d bytes)",
                            redact_secrets(media_id),
                            max_bytes,
                        )
                        return None
                    chunks.append(chunk)
            return base64.b64encode(b"".join(chunks)).decode("ascii")
        finally:
            if own_client:
                await client_ctx.__aexit__(None, None, None)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed downloading WhatsApp audio media %s: %s",
            redact_secrets(media_id),
            redact_secrets(str(exc)),
        )
        return None


class WhatsAppAdapter:
    """Secondary channel adapter handling Meta WhatsApp Cloud API webhooks."""

    channel_name = "whatsapp"

    def __init__(self, engine: MicroCraftWorkflowEngine, settings: Settings) -> None:
        self.engine = engine
        self.settings = settings

    async def send_text(self, chat_id: str, text: str, *, thread_id: str) -> dict[str, Any]:
        return await self.engine.nodes.gateway.send_text_message(
            SendWhatsAppTextRequest(to_phone=chat_id, body=text, thread_id=thread_id)
        )

    @staticmethod
    def _normalize_local_phone(sender: str) -> str:
        return (
            "0" + sender[3:]
            if sender.startswith("962") and len(sender) == 12
            else sender
        )

    async def process_webhook_payload(
        self, payload: dict[str, Any], *, registry: Any = None
    ) -> dict[str, Any]:
        """Process Meta WhatsApp webhook payload with dedup, owner authz, and handle_inbound parity."""
        processed: list[dict[str, Any]] = []
        gateway = self.engine.nodes.gateway
        ledger = self.engine.nodes.ledger

        for entry in payload.get("entry", []):
            for change in entry.get("changes", []):
                value = change.get("value", {})
                contacts = {
                    c.get("wa_id"): c.get("profile", {}).get("name", "عميل واتساب")
                    for c in value.get("contacts", [])
                }
                for msg in value.get("messages", []):
                    msg_id = str(msg.get("id", "")).strip()
                    raw_sender = str(msg.get("from") or "").strip()
                    if not raw_sender:
                        logger.warning("Skipping WhatsApp message missing sender 'from' field")
                        continue
                    local_phone = self._normalize_local_phone(raw_sender)
                    sender_name = contacts.get(raw_sender, "عميل واتساب")
                    msg_type = msg.get("type", "text")
                    thread_id = f"wa-{local_phone}"
                    from src.tenancy import current_tenant

                    configured_owner = (
                        (ledger.get_runtime_kv("owner_whatsapp_number") or "").strip()
                        if current_tenant() is not None
                        else (self.settings.owner_whatsapp_number or "").strip()
                    )
                    is_owner = bool(configured_owner) and hmac.compare_digest(
                        local_phone, configured_owner
                    )

                    if msg_id and not ledger.claim_whatsapp_message(msg_id, local_phone):
                        logger.info("Skipping duplicate WhatsApp message %s", msg_id)
                        continue
                    wa_status = "done"
                    try:
                        # Owner interactive button/list click
                        if msg_type == "interactive":
                            interactive = msg.get("interactive", {})
                            btn_reply = (
                                interactive.get("button_reply")
                                or interactive.get("list_reply")
                                or {}
                            )
                            btn_id = str(btn_reply.get("id", ""))
                            if ":" in btn_id:
                                action_str, run_id = btn_id.split(":", 1)
                                rec = ledger.get_dispatch_record(run_id)
                                if rec:
                                    if not is_owner:
                                        ledger.append(
                                            thread_id=rec["thread_id"],
                                            run_id=run_id,
                                            event_type="unauthorized_whatsapp_callback",
                                            actor=local_phone,
                                            payload={"action": action_str},
                                        )
                                        await gateway.send_text_message(
                                            SendWhatsAppTextRequest(
                                                to_phone=local_phone,
                                                body="عذراً، اعتماد أو تعديل الطلبات مخصص لرقم المالك فقط.",
                                                thread_id=rec["thread_id"],
                                            )
                                        )
                                        continue

                                    if action_str in {"approve", "reject"}:
                                        claimed, outcome = await resume_hitl_decision(
                                            self.engine,
                                            run_id,
                                            OwnerDecision(
                                                action=action_str,  # type: ignore[arg-type]
                                                decided_by=f"owner_whatsapp:{local_phone}",
                                            ),
                                            is_approval_id=False,
                                        )
                                        if not claimed:
                                            await gateway.send_text_message(
                                                SendWhatsAppTextRequest(
                                                    to_phone=local_phone,
                                                    body=f"تمت معالجة البطاقة ({rec['approval_id']}) مسبقاً: {outcome.get('status')}.",
                                                    thread_id=rec["thread_id"],
                                                )
                                            )
                                            continue
                                        processed.append(outcome)
                                        continue

                                    if action_str == "edit":
                                        await gateway.send_text_message(
                                            SendWhatsAppTextRequest(
                                                to_phone=local_phone,
                                                body=(
                                                    f"لتعديل البطاقة {rec['approval_id']} (Run: {run_id}) "
                                                    "افتح لوحة التحكم /console لتطبيق التعديل أو الاعتماد."
                                                ),
                                                thread_id=rec["thread_id"],
                                            )
                                        )
                                        continue

                        if msg_type == "text":
                            text_body = str(msg.get("text", {}).get("body", ""))
                            inbound = InboundMessage(
                                channel="whatsapp",
                                user_ref=local_phone,
                                chat_id=local_phone,
                                message_id=msg_id or f"wa-{datetime.now(UTC).timestamp()}",
                                kind="text",
                                text=text_body,
                                timestamp=datetime.now(UTC).isoformat(),
                                display_name=sender_name,
                                is_owner=is_owner,
                                thread_id=thread_id,
                            )
                            res = await handle_inbound(inbound, self.engine, registry=registry)
                            processed.append(res)
                        elif msg_type == "audio":
                            audio_meta = msg.get("audio", {})
                            hint = str(audio_meta.get("transcript_hint", ""))
                            b64_audio = audio_meta.get("bytes_b64")
                            media_id = audio_meta.get("id")
                            if not b64_audio and media_id and self.settings.whatsapp_access_token:
                                b64_audio = await download_whatsapp_media_b64(
                                    str(media_id),
                                    self.settings.whatsapp_api_version,
                                    self.settings.whatsapp_access_token,
                                )
                            if not b64_audio:
                                await gateway.send_text_message(
                                    SendWhatsAppTextRequest(
                                        to_phone=local_phone,
                                        body="عذراً، تعذّر تحميل الرسالة الصوتية حالياً. ممكن تعيد إرسالها أو تكتب طلبك نصاً؟",
                                        thread_id=thread_id,
                                    )
                                )
                                continue
                            inbound = InboundMessage(
                                channel="whatsapp",
                                user_ref=local_phone,
                                chat_id=local_phone,
                                message_id=msg_id or f"wa-aud-{datetime.now(UTC).timestamp()}",
                                kind="audio",
                                media_ref=str(media_id) if media_id else None,
                                timestamp=datetime.now(UTC).isoformat(),
                                display_name=sender_name,
                                audio_filename=wa_audio_filename(audio_meta),
                                audio_bytes_b64=b64_audio,
                                transcript_hint=hint or None,
                                is_owner=is_owner,
                                thread_id=thread_id,
                            )
                            res = await handle_inbound(inbound, self.engine, registry=registry)
                            processed.append(res)
                        else:
                            await gateway.send_text_message(
                                SendWhatsAppTextRequest(
                                    to_phone=local_phone,
                                    body="أهلاً بك! نرجو إرسال رسالة نصية أو رسالة صوتية لطلبك أو استفسارك.",
                                    thread_id=thread_id,
                                )
                            )
                    except Exception:
                        wa_status = "error"
                        raise
                    finally:
                        if msg_id:
                            ledger.complete_whatsapp_message(msg_id, wa_status)

        return {"status": "ok", "processed_count": len(processed), "results": processed}
