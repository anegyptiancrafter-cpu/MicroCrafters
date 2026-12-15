"""FastMCP Server 5: Telegram Bot API (thin async httpx client) + local mirror."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import html
import json
import logging
import re
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastmcp import FastMCP

from contracts.mcp_contracts import (
    AnswerTelegramCallbackRequest,
    FinalizeTelegramCardRequest,
    SendTelegramCardRequest,
    SendTelegramDocumentRequest,
    SendTelegramMessageResponse,
    SendTelegramTextRequest,
)
from src.config import Settings, get_active_settings
from src.observability.tracing import redact_secrets
from src.sqlite_utils import connect_sqlite, ensure_wal_mode

logger = logging.getLogger(__name__)

_CUSTOM_TRANSPORT: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None


def set_telegram_transport(
    transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None,
) -> None:
    """Override httpx transport for Telegram API calls (used by MockTransport tests)."""
    global _CUSTOM_TRANSPORT
    _CUSTOM_TRANSPORT = transport
    with _CACHE_LOCK:
        _BACKEND_CACHE.clear()


def get_telegram_transport() -> httpx.AsyncBaseTransport | httpx.BaseTransport | None:
    """Return active test transport override if configured."""
    return _CUSTOM_TRANSPORT


class TelegramApiError(RuntimeError):
    """Telegram Bot API error with redacted message and HTTP status code."""

    def __init__(self, message: str, status_code: int = 0) -> None:
        super().__init__(redact_secrets(message))
        self.status_code = status_code


class TelegramConflictError(TelegramApiError):
    """Raised on 409 Conflict (another poller or webhook active)."""


_HTML_TAG_RE = re.compile(r"<(/?)([a-zA-Z0-9_-]+)(?:\s[^>]*)?>")
_VOID_HTML_TAGS = frozenset({"br", "hr", "img"})


def _truncate_html(text: str, max_len: int = 4096) -> str:
    """Truncate HTML safely without cutting mid-tag/entity and close any open tags."""
    if len(text) <= max_len:
        return text
    cut = max_len
    last_lt = text.rfind("<", 0, cut)
    last_gt = text.rfind(">", 0, cut)
    if last_lt > last_gt:
        cut = last_lt
    last_amp = text.rfind("&", 0, cut)
    last_semi = text.rfind(";", 0, cut)
    if last_amp > last_semi and (cut - last_amp) <= 10:
        cut = last_amp
    snippet = text[:cut].rstrip()
    open_stack: list[str] = []
    for m in _HTML_TAG_RE.finditer(snippet):
        is_close, tag = bool(m.group(1)), m.group(2).lower()
        if tag in _VOID_HTML_TAGS:
            continue
        if is_close:
            if open_stack and open_stack[-1] == tag:
                open_stack.pop()
            elif tag in open_stack:
                while open_stack and open_stack[-1] != tag:
                    open_stack.pop()
                if open_stack:
                    open_stack.pop()
        else:
            open_stack.append(tag)
    closing = "".join(f"</{t}>" for t in reversed(open_stack))
    if len(snippet) + len(closing) > max_len:
        trim = len(snippet) + len(closing) - max_len
        snippet = snippet[: max(0, len(snippet) - trim)].rstrip()
        last_lt = snippet.rfind("<")
        last_gt = snippet.rfind(">")
        if last_lt > last_gt:
            snippet = snippet[:last_lt].rstrip()
        open_stack = []
        for m in _HTML_TAG_RE.finditer(snippet):
            is_close, tag = bool(m.group(1)), m.group(2).lower()
            if tag in _VOID_HTML_TAGS:
                continue
            if is_close:
                if tag in open_stack:
                    while open_stack and open_stack[-1] != tag:
                        open_stack.pop()
                    if open_stack:
                        open_stack.pop()
            else:
                open_stack.append(tag)
        closing = "".join(f"</{t}>" for t in reversed(open_stack))
    return snippet + closing


def _strip_html_tags(text: str) -> str:
    """Convert Telegram HTML chunk back to plain text without double-escaping entities."""
    return html.unescape(_HTML_TAG_RE.sub("", text))


def split_telegram_text(text: str, max_len: int = 4096) -> list[str]:
    """Split HTML text into <= max_len chunks with balanced paired tags across boundaries."""
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    remaining = text
    carry_open: list[tuple[str, str]] = []

    while remaining:
        prefix = "".join(open_tag for _, open_tag in carry_open)
        full = prefix + remaining
        if len(full) <= max_len:
            chunks.append(full)
            break

        budget = max(64, max_len - len(prefix) - 64)
        split_at = remaining.rfind("\n", 0, budget)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, budget)
        if split_at <= 0:
            split_at = budget

        last_lt = remaining.rfind("<", 0, split_at)
        last_gt = remaining.rfind(">", 0, split_at)
        if last_lt > last_gt and last_lt > 0:
            split_at = last_lt
        last_amp = remaining.rfind("&", 0, split_at)
        last_semi = remaining.rfind(";", 0, split_at)
        if last_amp > last_semi and last_amp > 0 and (split_at - last_amp) <= 10:
            split_at = last_amp

        body = remaining[:split_at].rstrip()
        if not body:
            body = remaining[:budget]
            split_at = len(body)

        stack = list(carry_open)
        for m in _HTML_TAG_RE.finditer(body):
            is_close, tag = bool(m.group(1)), m.group(2).lower()
            if tag in _VOID_HTML_TAGS:
                continue
            if is_close:
                for i in range(len(stack) - 1, -1, -1):
                    if stack[i][0] == tag:
                        del stack[i]
                        break
            else:
                stack.append((tag, m.group(0)))

        closing = "".join(f"</{t}>" for t, _ in reversed(stack))
        chunk = prefix + body + closing
        if len(chunk) > max_len:
            chunk = _truncate_html(chunk, max_len)
        chunks.append(chunk)
        carry_open = stack
        remaining = remaining[split_at:].lstrip("\n")

    return chunks or [_truncate_html(text, max_len)]


def _chat_hash(chat_id: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{chat_id}".encode()).hexdigest()[:24]


class TelegramBackend:
    """Thin async Telegram Bot API client with SQLite mirror fallback."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.transport = transport if transport is not None else get_telegram_transport()
        self.db_path = settings.sqlite_db_file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._http_client: httpx.AsyncClient | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None
        self._init_schema()

    def _get_http_client(self, timeout_sec: float) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if (
            self._http_client is None
            or self._http_client.is_closed
            or self._http_loop is not loop
        ):
            kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(timeout_sec, connect=min(timeout_sec, 10.0)),
                "limits": httpx.Limits(max_connections=20, max_keepalive_connections=10),
            }
            if self.transport is not None:
                kwargs["transport"] = self.transport
            self._http_client = httpx.AsyncClient(**kwargs)
            self._http_loop = loop
        return self._http_client

    async def aclose(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
        self._http_client = None
        self._http_loop = None

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path)

    def _init_schema(self) -> None:
        with contextlib.closing(self._connect()) as conn:
            ensure_wal_mode(conn)
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS telegram_outbox (
                    message_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    chat_hash TEXT NOT NULL,
                    message_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dispatched_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_tg_outbox_thread
                    ON telegram_outbox(thread_id, dispatched_at);
                """
            )
            conn.commit()

    def _has_token(self) -> bool:
        return bool((self.settings.telegram_bot_token or "").strip())

    def _endpoint(self, method: str) -> str:
        base = self.settings.telegram_api_base_url.rstrip("/")
        token = self.settings.telegram_bot_token.strip()
        return f"{base}/bot{token}/{method}"

    def _file_url(self, file_path: str) -> str:
        base = self.settings.telegram_api_base_url.rstrip("/")
        token = self.settings.telegram_bot_token.strip()
        return f"{base}/file/bot{token}/{file_path.lstrip('/')}"

    def _client_kwargs(self, timeout_sec: float) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"timeout": timeout_sec}
        if self.transport is not None:
            kwargs["transport"] = self.transport
        return kwargs

    async def api_call(
        self,
        method: str,
        *,
        json_payload: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        timeout_sec: float = 15.0,
        max_retries: int = 2,
        idempotent: bool = False,
    ) -> Any:
        """Execute a Telegram Bot API request with safe retry rules and token redaction.

        Mutating calls (``idempotent=False``) only retry errors that prove Telegram never
        executed the request (``ConnectError``/``ConnectTimeout``/``PoolTimeout`` and HTTP 429).
        Ambiguous errors (``ReadTimeout``, ``WriteTimeout``, ``RemoteProtocolError``, HTTP 5xx)
        are retried only when ``idempotent=True``.
        """
        if not self._has_token():
            raise TelegramApiError("TELEGRAM_BOT_TOKEN is not configured")

        url = self._endpoint(method)
        attempt = 0
        net_attempt = 0
        while True:
            try:
                client = self._get_http_client(timeout_sec)
                if files is not None:
                    resp = await client.post(
                        url, data=data or {}, files=files, timeout=timeout_sec
                    )
                elif json_payload is not None:
                    resp = await client.post(url, json=json_payload, timeout=timeout_sec)
                else:
                    resp = await client.post(url, json={}, timeout=timeout_sec)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
                if net_attempt < max_retries:
                    net_attempt += 1
                    logger.warning(
                        "Telegram connect error on %s (%s); retry %d/%d",
                        method,
                        type(exc).__name__,
                        net_attempt,
                        max_retries,
                    )
                    await asyncio.sleep(0.6 * net_attempt)
                    continue
                raise TelegramApiError(
                    f"Telegram HTTP transport error on {method}: {type(exc).__name__} {exc}"
                ) from exc
            except httpx.HTTPError as exc:
                if idempotent and net_attempt < max_retries:
                    net_attempt += 1
                    logger.warning(
                        "Telegram transport error on idempotent %s (%s); retry %d/%d",
                        method,
                        type(exc).__name__,
                        net_attempt,
                        max_retries,
                    )
                    await asyncio.sleep(0.6 * net_attempt)
                    continue
                raise TelegramApiError(
                    f"Telegram HTTP transport error on {method}: {type(exc).__name__} {exc}"
                ) from exc

            if resp.status_code == 429 and attempt < max_retries:
                retry_after = 1.0
                try:
                    body = resp.json()
                    retry_after = float(
                        body.get("parameters", {}).get("retry_after", 1.0)
                    )
                except Exception:  # noqa: BLE001
                    retry_after = 1.0
                wait_sec = max(0.05, min(retry_after, 10.0))
                logger.warning("Telegram 429 on %s; sleeping %.2fs", method, wait_sec)
                await asyncio.sleep(wait_sec)
                attempt += 1
                continue

            if 500 <= resp.status_code < 600 and idempotent and attempt < max_retries:
                wait_sec = 0.6 * (attempt + 1)
                logger.warning(
                    "Telegram %d on idempotent %s; retrying in %.2fs (%d/%d)",
                    resp.status_code,
                    method,
                    wait_sec,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(wait_sec)
                attempt += 1
                continue

            if resp.status_code == 409:
                raise TelegramConflictError(
                    f"Telegram 409 Conflict on {method}: another poller or webhook is active",
                    status_code=409,
                )

            try:
                payload = resp.json()
            except Exception as exc:  # noqa: BLE001
                raise TelegramApiError(
                    f"Telegram invalid JSON ({resp.status_code}) on {method}",
                    status_code=resp.status_code,
                ) from exc

            if resp.status_code >= 400 or not payload.get("ok"):
                desc = redact_secrets(str(payload.get("description", resp.text[:200])))
                raise TelegramApiError(
                    f"Telegram API error {resp.status_code} on {method}: {desc}",
                    status_code=resp.status_code,
                )
            return payload.get("result")

    async def get_me(self) -> dict[str, Any]:
        res = await self.api_call("getMe", timeout_sec=10.0, idempotent=True)
        return dict(res or {})

    async def get_webhook_info(self) -> dict[str, Any]:
        res = await self.api_call("getWebhookInfo", timeout_sec=10.0, idempotent=True)
        return dict(res or {})

    async def delete_webhook(self, drop_pending_updates: bool = False) -> bool:
        res = await self.api_call(
            "deleteWebhook",
            json_payload={"drop_pending_updates": drop_pending_updates},
            timeout_sec=10.0,
            idempotent=True,
        )
        return bool(res)

    async def set_webhook(
        self,
        url: str,
        secret_token: str,
        allowed_updates: list[str] | None = None,
    ) -> bool:
        updates = allowed_updates or ["message", "edited_message", "callback_query"]
        res = await self.api_call(
            "setWebhook",
            json_payload={
                "url": url,
                "secret_token": secret_token,
                "allowed_updates": updates,
            },
            timeout_sec=10.0,
            idempotent=True,
        )
        return bool(res)

    async def get_updates(
        self,
        offset: int | None = None,
        timeout: int = 25,
        allowed_updates: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "timeout": timeout,
            "allowed_updates": allowed_updates or ["message", "edited_message", "callback_query"],
        }
        if offset is not None:
            payload["offset"] = offset
        res = await self.api_call(
            "getUpdates",
            json_payload=payload,
            timeout_sec=float(timeout + 10),
            max_retries=1,
            idempotent=True,
        )
        return list(res or [])

    async def send_chat_action(self, chat_id: str, action: str = "typing") -> bool:
        if not self._has_token():
            return False
        try:
            res = await self.api_call(
                "sendChatAction",
                json_payload={"chat_id": chat_id, "action": action},
                timeout_sec=5.0,
                max_retries=0,
            )
            return bool(res)
        except Exception as exc:  # noqa: BLE001
            logger.debug("sendChatAction failed (non-fatal): %s", redact_secrets(str(exc)))
            return False

    async def get_file_and_download(
        self, file_id: str, max_bytes: int
    ) -> tuple[bytes, str]:
        """Download Telegram media file by file_id without ever logging the token URL."""
        meta = await self.api_call(
            "getFile", json_payload={"file_id": file_id}, timeout_sec=10.0, idempotent=True
        )
        if not isinstance(meta, dict) or not meta.get("file_path"):
            raise TelegramApiError("Telegram getFile did not return file_path")
        declared_size = int(meta.get("file_size") or 0)
        if declared_size > max_bytes:
            raise TelegramApiError(
                f"Audio file size {declared_size} exceeds limit {max_bytes}"
            )
        file_path = str(meta["file_path"])
        url = self._file_url(file_path)
        try:
            client = self._get_http_client(20.0)
            resp = await client.get(url, timeout=20.0)
            resp.raise_for_status()
            content = resp.content
        except httpx.HTTPError as exc:
            raise TelegramApiError(f"Telegram file download failed: {exc}") from exc
        if len(content) > max_bytes:
            raise TelegramApiError(
                f"Downloaded audio size {len(content)} exceeds limit {max_bytes}"
            )
        filename = Path(file_path).name or "voice.ogg"
        return content, filename

    def _outbox_salt(self) -> str:
        env_salt = (self.settings.pseudonym_salt or "").strip()
        if env_salt:
            return env_salt
        with contextlib.closing(self._connect()) as conn:
            try:
                row = conn.execute(
                    "SELECT value FROM runtime_kv WHERE key = 'server_pseudonym_salt'"
                ).fetchone()
                if row and row["value"]:
                    return str(row["value"])
            except sqlite3.Error:
                pass
        return "microcraft-outbox"

    def _record_outbox(
        self,
        *,
        message_id: str,
        thread_id: str,
        chat_id: str,
        message_type: str,
        payload: dict[str, Any],
        backend: str,
        status: str,
    ) -> str:
        now_iso = datetime.now(UTC).isoformat()
        c_hash = _chat_hash(chat_id, self._outbox_salt())
        with contextlib.closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO telegram_outbox (
                    message_id, thread_id, chat_hash, message_type,
                    payload_json, backend, status, dispatched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    thread_id,
                    c_hash,
                    message_type,
                    json.dumps(payload, ensure_ascii=False),
                    backend,
                    status,
                    now_iso,
                ),
            )
            conn.commit()
        return now_iso

    async def send_text_message(
        self, req: SendTelegramTextRequest
    ) -> SendTelegramMessageResponse:
        chunks = split_telegram_text(req.text, max_len=4096)
        last_msg_id = ""
        backend = "telegram_bot_api"
        status = "sent"
        dispatched_at = datetime.now(UTC).isoformat()

        for idx, chunk in enumerate(chunks):
            payload: dict[str, Any] = {
                "chat_id": req.chat_id,
                "text": chunk,
                "parse_mode": req.parse_mode,
            }
            if idx == 0 and req.reply_to_message_id is not None:
                payload["reply_to_message_id"] = req.reply_to_message_id
            if idx == len(chunks) - 1 and req.force_reply:
                payload["reply_markup"] = {"force_reply": True, "selective": True}

            if self._has_token():
                try:
                    res = await self.api_call("sendMessage", json_payload=payload)
                except TelegramApiError as exc:
                    # Fallback to plain text (without double-escaping HTML entities) on 400 parse error.
                    if exc.status_code == 400 and req.parse_mode == "HTML":
                        safe_payload = {
                            k: v for k, v in payload.items() if k != "parse_mode"
                        }
                        safe_payload["text"] = _strip_html_tags(chunk)[:4096]
                        try:
                            res = await self.api_call("sendMessage", json_payload=safe_payload)
                        except TelegramApiError as inner_exc:
                            if not self.settings.local_fallback:
                                raise
                            logger.warning(
                                "Telegram sendMessage plain retry failed (%s); falling back to mirror",
                                inner_exc,
                            )
                            res = None
                    elif self.settings.local_fallback:
                        logger.warning("Telegram sendMessage failed (%s); falling back to mirror", exc)
                        res = None
                    else:
                        raise
                if isinstance(res, dict) and res.get("message_id") is not None:
                    last_msg_id = str(res["message_id"])
                    backend = "telegram_bot_api"
                    status = "sent"
                else:
                    logger.warning(
                        "Telegram sendMessage downgraded to local mirror for thread=%s",
                        req.thread_id,
                    )
                    last_msg_id = f"mirror-tg-{uuid.uuid4().hex[:12]}"
                    backend = "telegram_mirror"
                    status = "queued_mirror"
            elif self.settings.local_fallback:
                logger.debug("TELEGRAM_BOT_TOKEN absent; queuing message in local mirror.")
                last_msg_id = f"mirror-tg-{uuid.uuid4().hex[:12]}"
                backend = "telegram_mirror"
                status = "queued_mirror"
            else:
                raise RuntimeError("TELEGRAM_BOT_TOKEN missing and LOCAL_FALLBACK=false")

            sanitized_payload = {k: v for k, v in payload.items() if k != "chat_id"}
            dispatched_at = self._record_outbox(
                message_id=last_msg_id,
                thread_id=req.thread_id,
                chat_id=req.chat_id,
                message_type="text",
                payload=sanitized_payload,
                backend=backend,
                status=status,
            )

        return SendTelegramMessageResponse(
            message_id=last_msg_id,
            chat_id=req.chat_id,
            status=status,
            backend=backend,
            dispatched_at=dispatched_at,
        )

    async def send_document(
        self, req: SendTelegramDocumentRequest
    ) -> SendTelegramMessageResponse:
        doc_path = Path(req.document_path)
        mime_type = (
            "text/calendar; charset=utf-8"
            if req.filename.lower().endswith(".ics")
            else "application/pdf"
        )
        if self._has_token():
            if not doc_path.exists():
                raise FileNotFoundError(f"Document not found: {doc_path}")
            doc_bytes = doc_path.read_bytes()
            try:
                res = await self.api_call(
                    "sendDocument",
                    data={
                        "chat_id": req.chat_id,
                        "caption": req.caption[:1024],
                        "parse_mode": "HTML",
                    },
                    files={"document": (req.filename, doc_bytes, mime_type)},
                    timeout_sec=20.0,
                )
                msg_id = str((res or {}).get("message_id") or uuid.uuid4().hex[:12])
                backend = "telegram_bot_api"
                status = "sent"
            except TelegramApiError as exc:
                if not self.settings.local_fallback:
                    raise
                logger.warning("Telegram sendDocument failed (%s); using mirror", exc)
                msg_id = f"mirror-tgdoc-{uuid.uuid4().hex[:12]}"
                backend = "telegram_mirror"
                status = "queued_mirror"
        elif self.settings.local_fallback:
            msg_id = f"mirror-tgdoc-{uuid.uuid4().hex[:12]}"
            backend = "telegram_mirror"
            status = "queued_mirror"
        else:
            raise RuntimeError("TELEGRAM_BOT_TOKEN missing and LOCAL_FALLBACK=false")

        dispatched_at = self._record_outbox(
            message_id=msg_id,
            thread_id=req.thread_id,
            chat_id=req.chat_id,
            message_type="document",
            payload={
                "filename": req.filename,
                "caption": req.caption,
                "document_path": str(doc_path),
            },
            backend=backend,
            status=status,
        )
        return SendTelegramMessageResponse(
            message_id=msg_id,
            chat_id=req.chat_id,
            status=status,
            backend=backend,
            dispatched_at=dispatched_at,
        )

    async def send_approval_card(
        self, req: SendTelegramCardRequest
    ) -> SendTelegramMessageResponse:
        keyboard = req.buttons or [
            [
                {"text": "✅ اعتماد", "callback_data": f"hitl:{req.approval_id}:a"},
                {"text": "✏️ تعديل", "callback_data": f"hitl:{req.approval_id}:e"},
                {"text": "❌ رفض", "callback_data": f"hitl:{req.approval_id}:r"},
            ]
        ]
        # Guarantee Telegram's 64-byte callback_data limit
        for row in keyboard:
            for btn in row:
                cb = str(btn.get("callback_data", ""))
                if len(cb.encode("utf-8")) > 64:
                    raise ValueError(f"Telegram callback_data exceeds 64 bytes: {cb}")

        body_html = _truncate_html(req.body_html, 4096)
        payload = {
            "chat_id": req.chat_id,
            "text": body_html,
            "parse_mode": "HTML",
            "reply_markup": {"inline_keyboard": keyboard},
        }
        if self._has_token():
            try:
                res = await self.api_call("sendMessage", json_payload=payload)
                msg_id = str((res or {}).get("message_id") or uuid.uuid4().hex[:12])
                backend = "telegram_bot_api"
                status = "sent"
            except TelegramApiError as exc:
                if not self.settings.local_fallback:
                    raise
                logger.warning("Telegram send_approval_card failed (%s); using mirror", exc)
                msg_id = f"mirror-tgcard-{uuid.uuid4().hex[:12]}"
                backend = "telegram_mirror"
                status = "queued_mirror"
        elif self.settings.local_fallback:
            msg_id = f"mirror-tgcard-{uuid.uuid4().hex[:12]}"
            backend = "telegram_mirror"
            status = "queued_mirror"
        else:
            raise RuntimeError("TELEGRAM_BOT_TOKEN missing and LOCAL_FALLBACK=false")

        dispatched_at = self._record_outbox(
            message_id=msg_id,
            thread_id=req.thread_id,
            chat_id=req.chat_id,
            message_type="approval_card",
            payload={
                "approval_id": req.approval_id,
                "run_id": req.run_id,
                "text": body_html,
                "inline_keyboard": keyboard,
            },
            backend=backend,
            status=status,
        )
        return SendTelegramMessageResponse(
            message_id=msg_id,
            chat_id=req.chat_id,
            status=status,
            backend=backend,
            dispatched_at=dispatched_at,
        )

    async def finalize_approval_card(
        self, req: FinalizeTelegramCardRequest
    ) -> SendTelegramMessageResponse:
        updated_html = _truncate_html(req.updated_html, 4096)
        if self._has_token() and not str(req.message_id).startswith("mirror-"):
            try:
                await self.api_call(
                    "editMessageText",
                    json_payload={
                        "chat_id": req.chat_id,
                        "message_id": int(req.message_id) if str(req.message_id).isdigit() else req.message_id,
                        "text": updated_html,
                        "parse_mode": "HTML",
                        "reply_markup": {"inline_keyboard": []},
                    },
                )
                backend = "telegram_bot_api"
                status = "finalized"
            except TelegramApiError as exc:
                if not self.settings.local_fallback:
                    raise
                logger.warning("Telegram editMessageText failed (%s); updating mirror", exc)
                backend = "telegram_mirror"
                status = "finalized_mirror"
        elif self.settings.local_fallback:
            backend = "telegram_mirror"
            status = "finalized_mirror"
        else:
            raise RuntimeError("TELEGRAM_BOT_TOKEN missing and LOCAL_FALLBACK=false")

        dispatched_at = self._record_outbox(
            message_id=f"final-{req.message_id}-{uuid.uuid4().hex[:6]}",
            thread_id=req.thread_id,
            chat_id=req.chat_id,
            message_type="card_finalized",
            payload={"original_message_id": req.message_id, "text": updated_html},
            backend=backend,
            status=status,
        )
        return SendTelegramMessageResponse(
            message_id=str(req.message_id),
            chat_id=req.chat_id,
            status=status,
            backend=backend,
            dispatched_at=dispatched_at,
        )

    async def answer_callback(
        self, req: AnswerTelegramCallbackRequest
    ) -> SendTelegramMessageResponse:
        if self._has_token():
            try:
                await self.api_call(
                    "answerCallbackQuery",
                    json_payload={
                        "callback_query_id": req.callback_query_id,
                        "text": req.text[:200],
                        "show_alert": req.show_alert,
                    },
                    timeout_sec=10.0,
                    max_retries=1,
                    idempotent=True,
                )
                return SendTelegramMessageResponse(
                    message_id=req.callback_query_id,
                    chat_id="callback",
                    status="answered",
                    backend="telegram_bot_api",
                    dispatched_at=datetime.now(UTC).isoformat(),
                )
            except TelegramApiError as exc:
                if not self.settings.local_fallback:
                    raise
                logger.warning("Telegram answerCallbackQuery failed (%s)", exc)
        return SendTelegramMessageResponse(
            message_id=req.callback_query_id,
            chat_id="callback",
            status="answered_mirror",
            backend="telegram_mirror",
            dispatched_at=datetime.now(UTC).isoformat(),
        )

    def list_outbox(self, thread_id: str | None = None) -> list[dict[str, Any]]:
        with contextlib.closing(self._connect()) as conn:
            if thread_id:
                rows = conn.execute(
                    "SELECT * FROM telegram_outbox WHERE thread_id = ? ORDER BY dispatched_at ASC",
                    (thread_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM telegram_outbox ORDER BY dispatched_at DESC LIMIT 100"
                ).fetchall()
        return [
            {
                "message_id": r["message_id"],
                "thread_id": r["thread_id"],
                "chat_hash": r["chat_hash"],
                "message_type": r["message_type"],
                "payload": json.loads(r["payload_json"]),
                "backend": r["backend"],
                "status": r["status"],
                "dispatched_at": r["dispatched_at"],
            }
            for r in rows
        ]


telegram_mcp = FastMCP("microcraft-telegram-mcp")

_BACKEND_CACHE: dict[tuple[Any, ...], TelegramBackend] = {}
_CACHE_LOCK = threading.Lock()


def _backend() -> TelegramBackend:
    from src.tenancy import current_tenant

    s = get_active_settings()
    transport = get_telegram_transport()
    if transport is not None:
        # Never cache ephemeral/mock transports by id(transport) to avoid reuse collisions.
        return TelegramBackend(s, transport=transport)
    token_hash = hashlib.sha256((s.telegram_bot_token or "").encode("utf-8")).hexdigest()[:16]
    key = (
        current_tenant(),
        str(s.sqlite_db_path),
        s.database_url,
        token_hash,
        s.telegram_api_base_url,
        s.local_fallback,
    )
    backend = _BACKEND_CACHE.get(key)
    if backend is None:
        with _CACHE_LOCK:
            backend = _BACKEND_CACHE.get(key)
            if backend is None:
                if len(_BACKEND_CACHE) > 32:
                    _BACKEND_CACHE.clear()
                backend = TelegramBackend(s, transport=None)
                _BACKEND_CACHE[key] = backend
    return backend


@telegram_mcp.tool
async def send_text_message(request: SendTelegramTextRequest) -> SendTelegramMessageResponse:
    """Send an HTML-escaped Telegram message to a customer or owner."""
    return await _backend().send_text_message(request)


@telegram_mcp.tool
async def send_document(request: SendTelegramDocumentRequest) -> SendTelegramMessageResponse:
    """Send a generated Arabic PDF invoice document via Telegram."""
    return await _backend().send_document(request)


@telegram_mcp.tool
async def send_approval_card(request: SendTelegramCardRequest) -> SendTelegramMessageResponse:
    """Send an interactive Owner Approval Card to the owner on Telegram."""
    return await _backend().send_approval_card(request)


@telegram_mcp.tool
async def finalize_approval_card(
    request: FinalizeTelegramCardRequest,
) -> SendTelegramMessageResponse:
    """Edit an existing Telegram approval card with decision outcome and remove inline buttons."""
    return await _backend().finalize_approval_card(request)


@telegram_mcp.tool
async def answer_callback(
    request: AnswerTelegramCallbackRequest,
) -> SendTelegramMessageResponse:
    """Acknowledge a Telegram callback_query so the client spinner stops."""
    return await _backend().answer_callback(request)


if __name__ == "__main__":
    telegram_mcp.run()
