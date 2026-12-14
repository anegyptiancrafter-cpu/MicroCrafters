"""Customer-facing display helpers: short order references and calm date/time text."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Literal

_AR_MONTHS: tuple[str, ...] = (
    "كانون الثاني",
    "شباط",
    "آذار",
    "نيسان",
    "أيار",
    "حزيران",
    "تموز",
    "آب",
    "أيلول",
    "تشرين الأول",
    "تشرين الثاني",
    "كانون الأول",
)


def display_order_ref(order_id: str | None) -> str:
    """Short, stable, human-friendly customer reference derived from the internal order id."""
    ref = (order_id or "").strip()
    if not ref:
        return ""
    prefix = ref.split("-", 1)[0].upper()
    if prefix not in {"ORD", "APR", "ESC", "OPS", "CAL"}:
        prefix = "ORD"
    digest = hashlib.sha256(ref.encode("utf-8")).hexdigest()
    return f"{prefix}-{int(digest[:8], 16) % 10000:04d}"


def format_slot_display(slot_value: str | None, *, lang: Literal["ar", "en"]) -> str:
    """Render an ISO slot as calm date/time text without slashes or raw T separators."""
    raw = (slot_value or "").strip()
    if not raw:
        return ""
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return raw.replace("T", " ").strip()
    if lang == "en":
        return f"{parsed.day} {parsed.strftime('%B')} at {parsed.strftime('%H:%M')}"
    return f"{parsed.day} {_AR_MONTHS[parsed.month - 1]} الساعة {parsed.strftime('%H:%M')}"


def format_date_display(dt_value: datetime | str | None, *, lang: Literal["ar", "en"]) -> str:
    """Format a date/datetime nicely as '25 كانون الأول 2026' or '25 December 2026'."""
    if dt_value is None:
        return ""
    if isinstance(dt_value, str):
        raw = dt_value.strip()
        if not raw:
            return ""
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return raw
    else:
        parsed = dt_value
    if lang == "en":
        return f"{parsed.day} {parsed.strftime('%B')} {parsed.year}"
    return f"{parsed.day} {_AR_MONTHS[parsed.month - 1]} {parsed.year}"


def format_hours_ar(hours: float | int) -> str:
    """Natural Jordanian Arabic duration for whole hours."""
    n = int(round(float(hours)))
    if n <= 1:
        return "ساعة واحدة"
    if n == 2:
        return "ساعتين"
    if 3 <= n <= 10:
        return f"{n} ساعات"
    return f"{n} ساعة"
