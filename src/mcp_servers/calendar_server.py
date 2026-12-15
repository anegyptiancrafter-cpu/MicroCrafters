"""FastMCP Server 2: Google Calendar API + SQLite mirror for Oven Slot Capacity & Booking."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from contracts.mcp_contracts import (
    BookOvenSlotRequest,
    BookOvenSlotResponse,
    CalendarSlotCheckRequest,
    CalendarSlotCheckResponse,
)
from src.config import Settings, get_active_settings
from src.observability.tracing import redact_secrets
from src.sqlite_utils import connect_sqlite, ensure_wal_mode

logger = logging.getLogger(__name__)


class CalendarBackend:
    """Google Calendar API v3 client paired with local SQLite oven booking mirror."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db_path = settings.sqlite_db_file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path)

    def _init_schema(self) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            ensure_wal_mode(conn)
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS oven_bookings (
                    event_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    customer_name TEXT NOT NULL,
                    slot_start TEXT NOT NULL,
                    slot_end TEXT NOT NULL,
                    required_oven_units INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'confirmed',
                    backend TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_oven_slots
                    ON oven_bookings(slot_start, slot_end, status);

                CREATE INDEX IF NOT EXISTS idx_oven_confirmed_slot
                    ON oven_bookings(slot_start) WHERE status = 'confirmed';
                """
            )

    def _get_gcal_service(self) -> Any | None:
        raw_creds = (self.settings.google_calendar_credentials_json or "").strip()
        sa_path = (self.settings.google_service_account_json or "").strip()
        if not raw_creds and (not sa_path or not Path(sa_path).exists()):
            return None
        try:
            from google.oauth2.service_account import Credentials
            from googleapiclient.discovery import build

            if raw_creds:
                info = json.loads(raw_creds)
                creds = Credentials.from_service_account_info(
                    info,
                    scopes=["https://www.googleapis.com/auth/calendar"],
                )
            else:
                creds = Credentials.from_service_account_file(
                    sa_path,
                    scopes=["https://www.googleapis.com/auth/calendar"],
                )
            return build("calendar", "v3", credentials=creds, cache_discovery=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Google Calendar API unavailable (%s); using local mirror.",
                redact_secrets(str(exc)),
            )
            return None

    def list_bookings(self) -> list[dict[str, Any]]:
        """List all active oven bookings from local mirror."""
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM oven_bookings WHERE status = 'confirmed' ORDER BY slot_start ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def check_oven_availability(
        self,
        req: CalendarSlotCheckRequest,
    ) -> CalendarSlotCheckResponse:
        """Check overlapping oven bookings for the requested window."""
        bookings = self.list_bookings()
        req_start = datetime.fromisoformat(req.slot_start)
        req_end = datetime.fromisoformat(req.slot_end)
        overlapping: list[dict[str, Any]] = []
        used = 0
        for b in bookings:
            b_start = datetime.fromisoformat(str(b["slot_start"]))
            b_end = datetime.fromisoformat(str(b["slot_end"]))
            if b_start < req_end and b_end > req_start:
                overlapping.append(b)
                used += int(b["required_oven_units"])

        max_units = self.settings.max_oven_units_per_slot
        return CalendarSlotCheckResponse(
            slot_start=req.slot_start,
            slot_end=req.slot_end,
            used_oven_units=used,
            max_oven_units=max_units,
            available=(used + req.required_oven_units) <= max_units,
            existing_bookings=overlapping,
        )

    def book_oven_slot(self, req: BookOvenSlotRequest) -> BookOvenSlotResponse:
        """Book an oven slot in Google Calendar (when configured) and SQLite mirror."""
        now_iso = datetime.now(UTC).isoformat()
        event_id = f"CAL-{req.order_id}"
        backend = "sqlite_local_mirror"
        calendar_link = f"/api/calendar/events/{event_id}"
        summary_text = req.summary
        description_text = req.description
        if req.force_override:
            if "[تجاوز سعة الفرن]" not in summary_text:
                summary_text = f"{summary_text} [تجاوز سعة الفرن]"
            override_note = (
                "Over-capacity override approved explicitly by the bakery owner "
                "(تجاوز سعة الفرن بموافقة صريحة من المالك)."
            )
            description_text = (
                f"{description_text}\n{override_note}".strip()
                if description_text
                else override_note
            )

        service = self._get_gcal_service()
        if service is not None:
            from src.tenancy import current_tenant

            ical_uid = f"{req.order_id}@wasla.local"
            try:
                created = (
                    service.events()
                    .insert(
                        calendarId=self.settings.google_calendar_id,
                        body={
                            "iCalUID": ical_uid,
                            "summary": summary_text,
                            "description": description_text,
                            "start": {
                                "dateTime": req.slot_start,
                                "timeZone": self.settings.timezone,
                            },
                            "end": {
                                "dateTime": req.slot_end,
                                "timeZone": self.settings.timezone,
                            },
                            "extendedProperties": {
                                "private": {
                                    "order_id": req.order_id,
                                    "tenant": current_tenant() or "default",
                                    "force_override": "true" if req.force_override else "false",
                                }
                            },
                        },
                    )
                    .execute()
                )
                event_id = str(created.get("id", event_id))
                calendar_link = str(created.get("htmlLink", calendar_link))
                backend = "google_calendar+sqlite"
            except Exception as exc:  # noqa: BLE001
                err_text = str(exc)
                if "409" in err_text or "duplicate" in err_text.lower() or "already exists" in err_text.lower():
                    logger.info("Google Calendar event for %s already exists (idempotent).", req.order_id)
                    backend = "google_calendar+sqlite"
                else:
                    logger.warning(
                        "Google Calendar insert failed (%s); persisting local mirror.",
                        redact_secrets(err_text),
                    )
        elif not self.settings.local_fallback:
            raise RuntimeError("Google Calendar credentials missing and LOCAL_FALLBACK=false")

        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO oven_bookings (
                    event_id, order_id, customer_name, slot_start, slot_end,
                    required_oven_units, summary, status, backend, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'confirmed', ?, ?)
                """,
                (
                    event_id,
                    req.order_id,
                    req.customer_name,
                    req.slot_start,
                    req.slot_end,
                    req.required_oven_units,
                    summary_text,
                    backend,
                    now_iso,
                ),
            )
            conn.commit()

        return BookOvenSlotResponse(
            event_id=event_id,
            order_id=req.order_id,
            slot_start=req.slot_start,
            slot_end=req.slot_end,
            backend=backend,
            calendar_link=calendar_link,
        )

    def cancel_oven_slot(self, order_id: str) -> bool:
        """Cancel an oven booking in local mirror (called only after Owner approval)."""
        with contextlib.closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE oven_bookings SET status = 'cancelled' WHERE order_id = ?",
                (order_id,),
            )
            conn.commit()
            return cur.rowcount > 0


calendar_mcp = FastMCP("microcraft-calendar-mcp")

_BACKEND_CACHE: dict[tuple[Any, ...], CalendarBackend] = {}
_CACHE_LOCK = threading.Lock()


def _backend() -> CalendarBackend:
    from src.tenancy import current_tenant

    s = get_active_settings()
    creds_hash = (
        hashlib.sha256(s.google_calendar_credentials_json.encode("utf-8")).hexdigest()[:16]
        if s.google_calendar_credentials_json
        else ""
    )
    key = (
        current_tenant(),
        str(s.sqlite_db_path),
        s.database_url,
        s.google_calendar_id,
        s.google_service_account_json,
        creds_hash,
        s.max_oven_units_per_slot,
        s.local_fallback,
    )
    backend = _BACKEND_CACHE.get(key)
    if backend is None:
        with _CACHE_LOCK:
            backend = _BACKEND_CACHE.get(key)
            if backend is None:
                if len(_BACKEND_CACHE) > 32:
                    _BACKEND_CACHE.clear()
                backend = CalendarBackend(s)
                _BACKEND_CACHE[key] = backend
    return backend


@calendar_mcp.tool
def list_oven_bookings() -> list[dict[str, Any]]:
    """List confirmed oven production slots."""
    return _backend().list_bookings()


@calendar_mcp.tool
def check_oven_availability(request: CalendarSlotCheckRequest) -> CalendarSlotCheckResponse:
    """Check oven capacity for a 2-hour production window."""
    return _backend().check_oven_availability(request)


@calendar_mcp.tool
def book_oven_slot(request: BookOvenSlotRequest) -> BookOvenSlotResponse:
    """Reserve an oven capacity slot after explicit Owner approval."""
    return _backend().book_oven_slot(request)


@calendar_mcp.tool
def cancel_oven_slot(order_id: str) -> bool:
    """Cancel an oven slot after explicit Owner approval."""
    return _backend().cancel_oven_slot(order_id)


if __name__ == "__main__":
    calendar_mcp.run()
