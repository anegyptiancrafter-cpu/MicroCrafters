"""Dependency-free RFC 5545 (.ics) calendar invite builder for approved bakery orders."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def _escape_ical_text(value: str) -> str:
    """Escape text values according to RFC 5545 section 3.3.11."""
    return (
        value.replace("\\", "\\\\")
        .replace("\r\n", "\\n")
        .replace("\r", "\\n")
        .replace("\n", "\\n")
        .replace(";", "\\;")
        .replace(",", "\\,")
    )


def _fold_ical_line(line: str, limit_octets: int = 75) -> str:
    """Fold a content line to <= 75 UTF-8 octets using CRLF + single space continuation."""
    raw = line.encode("utf-8")
    if len(raw) <= limit_octets:
        return line
    chunks: list[str] = []
    cur = ""
    cur_bytes = 0
    for ch in line:
        ch_bytes = len(ch.encode("utf-8"))
        max_len = limit_octets if not chunks else limit_octets - 1
        if cur and cur_bytes + ch_bytes > max_len:
            chunks.append(cur)
            cur = ch
            cur_bytes = ch_bytes
        else:
            cur += ch
            cur_bytes += ch_bytes
    if cur:
        chunks.append(cur)
    return "\r\n ".join(chunks)


def _parse_slot_utc(raw_iso: str | None, tz_name: str) -> datetime | None:
    """Parse an ISO-8601 slot string into UTC, returning None if missing or unparseable."""
    text = str(raw_iso or "").strip()
    if not text:
        return None
    try:
        tz: ZoneInfo | object = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        tz = UTC
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)  # type: ignore[arg-type]
    return dt.astimezone(UTC)


def _to_utc_stamp(raw_iso: str, tz_name: str, fallback: datetime | None = None) -> str:
    dt = _parse_slot_utc(raw_iso, tz_name) or fallback
    if dt is None:
        raise ValueError(f"Unparseable calendar timestamp: {raw_iso!r}")
    return dt.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def build_order_ics(
    *,
    order_id: str,
    slot_start: str,
    slot_end: str | None = None,
    delivery_mode: str = "pickup",
    delivery_zone: str | None = None,
    items_summary: str = "",
    total_jod: float | None = None,
    bakery_name: str = "WASLA Bakery",
    timezone_name: str = "Asia/Amman",
    reminder_minutes: int = 60,
    dtstamp: datetime | None = None,
) -> bytes:
    """Build an RFC 5545 .ics invite containing NO customer PII or phone numbers."""
    start_dt = _parse_slot_utc(slot_start, timezone_name)
    if start_dt is None:
        raise ValueError("Missing or unparseable slot_start for .ics invite")
    now_utc = (dtstamp or datetime.now(UTC)).astimezone(UTC)
    stamp = now_utc.strftime("%Y%m%dT%H%M%SZ")
    start_str = start_dt.strftime("%Y%m%dT%H%M%SZ")
    parsed_end = _parse_slot_utc(slot_end, timezone_name) if slot_end else None
    if parsed_end is None or parsed_end <= start_dt:
        parsed_end = start_dt + timedelta(hours=2)
    end_str = parsed_end.strftime("%Y%m%dT%H%M%SZ")

    mode_lower = (delivery_mode or "pickup").lower()
    if mode_lower == "delivery":
        summary = f"توصيل طلب {order_id}"
        fulfillment_label = "توصيل"
        location = (delivery_zone or "").strip() or bakery_name
    else:
        summary = f"استلام طلب {order_id}"
        fulfillment_label = "استلام من المحل"
        location = bakery_name

    desc_parts = [f"الطلب: {order_id}", f"النوع: {fulfillment_label}"]
    if items_summary.strip():
        desc_parts.append(f"الأصناف: {items_summary.strip()}")
    if total_jod is not None:
        desc_parts.append(f"المجموع: {total_jod:.2f} دينار")
    description = "\n".join(desc_parts)

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//WASLA//MicroCraft Bakery//AR",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "BEGIN:VEVENT",
        f"UID:{_escape_ical_text(order_id)}@wasla.local",
        f"DTSTAMP:{stamp}",
        f"DTSTART:{start_str}",
        f"DTEND:{end_str}",
        f"SUMMARY:{_escape_ical_text(summary)}",
        f"DESCRIPTION:{_escape_ical_text(description)}",
        f"LOCATION:{_escape_ical_text(location)}",
        "STATUS:CONFIRMED",
        "BEGIN:VALARM",
        "ACTION:DISPLAY",
        f"TRIGGER:-PT{max(1, int(reminder_minutes))}M",
        f"DESCRIPTION:{_escape_ical_text(f'تذكير بموعد طلب {order_id}')}",
        "END:VALARM",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    folded = [_fold_ical_line(line) for line in lines]
    return ("\r\n".join(folded) + "\r\n").encode("utf-8")
