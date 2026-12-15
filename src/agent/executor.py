"""Trusted post-approval executor: numeric grounding, dry-run, idempotent effects & verification."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import html
import inspect
import json
import re
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from contracts.mcp_contracts import (
    BookOvenSlotRequest,
    DeductInventoryRequest,
    GenerateInvoiceRequest,
    SendTelegramDocumentRequest,
    SendTelegramTextRequest,
    SendWhatsAppDocumentRequest,
    SendWhatsAppTextRequest,
    UpsertOrderRequest,
)
from contracts.schemas import (
    DeliveryMode,
    OwnerApprovalCard,
    OwnerDecision,
    PricingBreakdown,
)
from src.agent.trace import TraceBroadcaster
from src.audit.ledger import AuditLedger, EffectInProgressError
from src.config import Settings
from src.engine.menu_matcher import ARABIC_DIGITS


def stable_args_hash(payload: dict[str, Any]) -> str:
    """Deterministic short SHA-256 digest of a tool-argument mapping."""
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class DryRunReport(BaseModel):
    """Pre-commit dry-run validation report."""

    approval_id: str
    passed: bool
    paused: bool = False
    checks: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    pdf_bytes_preview: int = 0


class VerificationReport(BaseModel):
    """Post-execution read-back verification report."""

    approval_id: str
    order_id: str
    verified: bool
    checks: list[dict[str, Any]] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    compensating_actions: list[str] = Field(default_factory=list)


_AR_NUMBER_WORDS: dict[str, float] = {
    "واحد": 1,
    "واحدة": 1,
    "اثنين": 2,
    "ثنتين": 2,
    "اتنين": 2,
    "ثلاث": 3,
    "ثلاثة": 3,
    "اربعة": 4,
    "أربعة": 4,
    "خمسة": 5,
    "ستة": 6,
    "سبعة": 7,
    "ثمانية": 8,
    "تسعة": 9,
    "عشرة": 10,
    "عشرين": 20,
    "ثلاثين": 30,
    "اربعين": 40,
    "أربعين": 40,
    "خمسين": 50,
    "مية": 100,
    "مئة": 100,
}

_CURRENCY_UNIT_CONTEXT = re.compile(
    r"(?:د\.أ|دينار|دنانير|جود|jod|عربون|إجمالي|اجمالي|مجموع|سعر|توصيل|متبقي|صينية|صواني|كيلو|حبة|حبات|سدر|كيكة|قطعة|×|x\b)",
    re.IGNORECASE,
)
_NUM_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_NUM_GROUP_RE = re.compile(r"\b(\d+(?:\.\d+)?)\b")
_CLOCK_RE = re.compile(r"(?<!\d)\d{2}:\d{2}(?!\d)")
_CLOCK_LOOSE_RE = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)")
_ISO_DATE_RE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
_ISO_DATETIME_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:?\d{2}|Z)?"
)
_APPROVAL_ID_RE = re.compile(r"\b(?:ORD|APR|ESC|OPS|CAL)-[A-Za-z0-9\-]+\b")
_INVOICE_URL_RE = re.compile(r"/api/invoices/[^\s]+")
_AR_NUMBER_WORD_PATTERNS: list[tuple[str, float, re.Pattern[str]]] = [
    (
        word,
        val,
        re.compile(rf"(?<!\S){re.escape(word)}\s+(?:د\.أ|دينار|دنانير|صواني|صينية|كيلو)"),
    )
    for word, val in _AR_NUMBER_WORDS.items()
]


def _normalize_numeric_str(val: float) -> set[str]:
    out = {f"{val:.2f}", f"{val:g}"}
    if float(val).is_integer():
        out.add(str(int(val)))
    return out


def _collect_iso_datetime_tokens(text: str, sink: set[str]) -> None:
    for iso in _ISO_DATETIME_RE.findall(text):
        for digits in re.findall(r"\d+", iso):
            sink.add(digits)
            sink |= _normalize_numeric_str(float(digits))


def verify_numeric_grounding(
    reply: str,
    fact_rows: list[dict[str, Any]],
) -> tuple[bool, list[str]]:
    """Verify every numeric price, fee, quantity, date, and time in `reply` against `fact_ledger`."""
    if not reply.strip():
        return True, []

    active_facts = [f for f in fact_rows if not f.get("superseded")]
    grounded_tokens: set[str] = set()
    for fact in active_facts:
        val = fact.get("value")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            grounded_tokens |= _normalize_numeric_str(float(val))
        elif isinstance(val, str):
            norm_v = val.translate(ARABIC_DIGITS)
            grounded_tokens.add(norm_v)
            for m in _NUM_TOKEN_RE.findall(norm_v):
                grounded_tokens.add(m)
                grounded_tokens |= _normalize_numeric_str(float(m))
            for t in _CLOCK_RE.findall(norm_v):
                grounded_tokens.add(t)
            for d in _ISO_DATE_RE.findall(norm_v):
                grounded_tokens.add(d)
            _collect_iso_datetime_tokens(norm_v, grounded_tokens)
        elif isinstance(val, (list, dict)):
            dumped = str(val).translate(ARABIC_DIGITS)
            for m in _NUM_TOKEN_RE.findall(dumped):
                grounded_tokens.add(m)
                grounded_tokens |= _normalize_numeric_str(float(m))
            for t in _CLOCK_RE.findall(dumped):
                grounded_tokens.add(t)
            for d in _ISO_DATE_RE.findall(dumped):
                grounded_tokens.add(d)
            _collect_iso_datetime_tokens(dumped, grounded_tokens)

    reply_clean = reply.translate(ARABIC_DIGITS)
    scrubbed = _APPROVAL_ID_RE.sub(" ", reply_clean)
    scrubbed = _INVOICE_URL_RE.sub(" ", scrubbed)
    ungrounded: list[str] = []

    for d in _ISO_DATE_RE.findall(scrubbed):
        if d not in grounded_tokens:
            ungrounded.append(d)

    for t in _CLOCK_LOOSE_RE.findall(scrubbed):
        if t.zfill(5) not in grounded_tokens and t not in grounded_tokens:
            ungrounded.append(t)

    for m in _NUM_GROUP_RE.finditer(scrubbed):
        num_str = m.group(1)
        start, end = max(0, m.start() - 28), min(len(scrubbed), m.end() + 28)
        window = scrubbed[start:end]
        if (
            _ISO_DATE_RE.search(window)
            and num_str in window
            and any(num_str in dt for dt in _ISO_DATE_RE.findall(window) if dt in grounded_tokens)
        ):
            continue
        if _CLOCK_LOOSE_RE.search(window) and any(
            num_str in tm
            for tm in _CLOCK_LOOSE_RE.findall(window)
            if tm.zfill(5) in grounded_tokens or tm in grounded_tokens
        ):
            continue
        if _CURRENCY_UNIT_CONTEXT.search(window) and not (
            _normalize_numeric_str(float(num_str)) & grounded_tokens
        ):
            ungrounded.append(num_str)

    for word, val, pattern in _AR_NUMBER_WORD_PATTERNS:
        if pattern.search(scrubbed) and not (_normalize_numeric_str(val) & grounded_tokens):
            ungrounded.append(word)

    return len(ungrounded) == 0, ungrounded


class OrderExecutor:
    """Trusted executor handling pre-commit dry-runs, idempotent effects & post-write verification."""

    def __init__(
        self,
        *,
        settings: Settings,
        ledger: AuditLedger,
        broadcaster: TraceBroadcaster,
    ) -> None:
        self.settings = settings
        self.ledger = ledger
        self.broadcaster = broadcaster
        self.on_bom_deducted: Any = None

    async def _oven_used(
        self, card: OwnerApprovalCard, gateway: Any, start: datetime, end: datetime
    ) -> int:
        order_id = card.existing_order_id or card.approval_id
        used = 0
        for b in await gateway.list_oven_bookings():
            if b.get("order_id") == order_id:
                continue
            try:
                bs = datetime.fromisoformat(str(b["slot_start"]))
                be = datetime.fromisoformat(str(b["slot_end"]))
            except (KeyError, ValueError):
                continue
            if bs < end and start < be:
                used += int(b.get("required_oven_units", b.get("required_units", 1)))
        return used

    async def oven_capacity_error(
        self,
        card: OwnerApprovalCard,
        gateway: Any,
        slot_start: str | None = None,
        *,
        force_override: bool = False,
    ) -> str | None:
        """Return a message when the oven slot is already full, else None.

        With `slot_start` the check is for an owner-chosen time (2h window, like the commit).
        When `force_override=True`, the owner explicitly accepts the over-capacity booking.
        """
        if force_override or card.oven_slot is None:
            return None
        prev = self.ledger.get_effect(card.approval_id, "book_oven_slot")
        if prev and prev.get("status") == "committed":
            return None
        try:
            if slot_start:
                req_start = datetime.fromisoformat(slot_start)
                req_end = req_start + timedelta(hours=2)
            else:
                req_start = datetime.fromisoformat(card.oven_slot.requested_slot_start)
                req_end = datetime.fromisoformat(card.oven_slot.requested_slot_end)
        except ValueError:
            return None
        used = await self._oven_used(card, gateway, req_start, req_end)
        cap = self.settings.max_oven_units_per_slot
        need = card.oven_slot.required_oven_units
        if used + need > cap:
            return f"oven_full:{used}+{need}/{cap}"
        return None

    async def next_free_oven_slot(self, card: OwnerApprovalCard, gateway: Any) -> str | None:
        """Nearest later start (hourly steps, up to 3 days) whose 2h window has capacity."""
        if card.oven_slot is None:
            return None
        try:
            base = datetime.fromisoformat(card.oven_slot.requested_slot_start)
        except ValueError:
            return None
        cap = self.settings.max_oven_units_per_slot
        need = card.oven_slot.required_oven_units
        for step in range(1, 73):
            start = base + timedelta(hours=step)
            if not 8 <= start.hour <= 20:
                continue
            used = await self._oven_used(card, gateway, start, start + timedelta(hours=2))
            if used + need <= cap:
                return start.isoformat()
        return None

    async def run_dry_run(
        self,
        *,
        card: OwnerApprovalCard,
        decision: OwnerDecision,
        slot_start: str,
        slot_end: str,
        final_pricing: PricingBreakdown,
        gateway: Any,
    ) -> DryRunReport:
        """Validate pause state, pricing integrity, oven capacity, inventory & PDF layout."""
        checks: list[dict[str, Any]] = []
        errors: list[str] = []

        if self.ledger.get_runtime_kv("system_paused") == "true":
            return DryRunReport(
                approval_id=card.approval_id,
                passed=False,
                paused=True,
                checks=[{"check": "system_paused", "ok": False}],
                errors=["System is currently paused via /pause"],
            )
        checks.append({"check": "system_paused", "ok": True})

        if final_pricing.total_jod < 0 or final_pricing.deposit_required_jod < 0:
            errors.append("Negative pricing/deposit value rejected by dry-run")
        checks.append({"check": "pricing_non_negative", "ok": len(errors) == 0})

        order_id = card.existing_order_id or card.approval_id
        existing_cal_eff = self.ledger.get_effect(card.approval_id, "book_oven_slot")
        already_booked = bool(existing_cal_eff and existing_cal_eff.get("status") == "committed")

        if not already_booked and card.oven_slot is not None:
            try:
                bookings = await gateway.list_oven_bookings()
                req_start = datetime.fromisoformat(slot_start)
                req_end = datetime.fromisoformat(slot_end)
                used = 0
                for b in bookings:
                    if b.get("order_id") == order_id:
                        continue
                    try:
                        bs = datetime.fromisoformat(str(b["slot_start"]))
                        be = datetime.fromisoformat(str(b["slot_end"]))
                        if bs < req_end and req_start < be:
                            used += int(b.get("required_oven_units", b.get("required_units", 1)))
                    except (KeyError, ValueError):
                        continue
                req_units = card.oven_slot.required_oven_units
                slot_ok = (used + req_units) <= self.settings.max_oven_units_per_slot
                override_allowed = bool(decision.force_override)
                checks.append(
                    {
                        "check": "live_oven_capacity",
                        "ok": slot_ok or override_allowed,
                        "used": used,
                        "required": req_units,
                        "max": self.settings.max_oven_units_per_slot,
                        "soft_conflict": "oven_slot_busy" if not slot_ok else None,
                        "overridden": bool(not slot_ok and override_allowed),
                    }
                )
                if not slot_ok and not override_allowed:
                    errors.append(
                        f"Oven capacity exceeded at commit time ({used}+{req_units}/{self.settings.max_oven_units_per_slot})"
                    )
            except ValueError as exc:
                checks.append({"check": "live_oven_capacity", "ok": False, "error": str(exc)})
        else:
            checks.append(
                {"check": "live_oven_capacity", "ok": True, "replayed_already_committed": True}
            )

        stock = await gateway.read_inventory()
        checks.append({"check": "live_inventory_read", "ok": len(stock) > 0, "items": len(stock)})

        pdf_preview_bytes = 0
        if card.lines:
            try:
                from src.mcp_servers.invoice_server import InvoiceBackend

                inv_req = GenerateInvoiceRequest(
                    order_id=order_id,
                    bakery_name_ar=self.settings.bakery_name_ar,
                    bakery_name_en=self.settings.bakery_name_en,
                    customer_name=card.customer_name,
                    customer_phone=card.customer_phone,
                    delivery_mode=decision.edited_delivery_mode or card.delivery_mode,
                    delivery_zone=card.delivery_zone,
                    delivery_address=card.delivery_address,
                    scheduled_slot_start=slot_start,
                    lines=card.lines,
                    pricing=final_pricing,
                    owner_notes=decision.edited_notes,
                )
                with tempfile.TemporaryDirectory() as tmp_inv_dir:
                    tmp_settings = self.settings.model_copy(
                        update={"invoice_output_dir": tmp_inv_dir}
                    )
                    tmp_res = await asyncio.to_thread(
                        InvoiceBackend(tmp_settings).generate_arabic_pdf, inv_req
                    )
                    pdf_preview_bytes = tmp_res.file_size_bytes
                checks.append(
                    {
                        "check": "pdf_in_memory_render",
                        "ok": pdf_preview_bytes > 500,
                        "bytes": pdf_preview_bytes,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"PDF dry-run render failed: {exc}")
                checks.append({"check": "pdf_in_memory_render", "ok": False})

        return DryRunReport(
            approval_id=card.approval_id,
            passed=len(errors) == 0,
            paused=False,
            checks=checks,
            errors=errors,
            pdf_bytes_preview=pdf_preview_bytes,
        )

    async def execute_approved_effects(
        self,
        *,
        card: OwnerApprovalCard,
        decision: OwnerDecision,
        final_pricing: PricingBreakdown,
        slot_start: str,
        slot_end: str,
        delivery_mode: DeliveryMode,
        gateway: Any,
        reply_builder: Any,
        customer_chat_id: str | None,
        simulate_crash_after_effect: str | None = None,
    ) -> dict[str, Any]:
        """Execute approved write effects idempotently through the `effects` table."""
        order_id = card.existing_order_id or card.approval_id
        invoice_res: dict[str, Any] | None = None
        order_res: dict[str, Any] | None = None
        cal_res: dict[str, Any] | None = None
        dispatches: list[dict[str, Any]] = []

        async def _compensate_committed(reason: str) -> None:
            up_eff = self.ledger.get_effect(card.approval_id, "upsert_order")
            if up_eff and up_eff.get("status") == "committed":
                await gateway.upsert_order(
                    UpsertOrderRequest(
                        order_id=order_id,
                        thread_id=card.thread_id,
                        customer_phone=card.customer_phone,
                        customer_name=card.customer_name,
                        status="cancelled_pending_owner",
                        delivery_mode=delivery_mode,
                        delivery_zone=card.delivery_zone,
                        delivery_address=card.delivery_address,
                        scheduled_slot_start=slot_start,
                        scheduled_slot_end=slot_end,
                        lines=card.lines,
                        pricing=final_pricing,
                        owner_notes=f"Auto-compensated: {reason}",
                    )
                )
                self.ledger.mark_effect_compensated(
                    approval_id=card.approval_id,
                    effect_key="upsert_order",
                    info={"compensated_reason": reason},
                )
            cal_eff = self.ledger.get_effect(card.approval_id, "book_oven_slot")
            if cal_eff and cal_eff.get("status") == "committed":
                await gateway.cancel_oven_slot(order_id)
                self.ledger.mark_effect_compensated(
                    approval_id=card.approval_id,
                    effect_key="book_oven_slot",
                    info={"compensated_reason": reason},
                )

        # Effect 1: Generate Arabic PDF invoice
        eff1_state = self.ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="generate_invoice",
            compensating_action="unlink_invoice_pdf",
        )
        if eff1_state == "in_progress":
            raise EffectInProgressError(
                f"Effect 'generate_invoice' for {card.approval_id} is already in progress"
            )
        if eff1_state == "already_committed":
            prev = self.ledger.get_effect(card.approval_id, "generate_invoice")
            invoice_res = (prev or {}).get("payload")
        else:
            invoice_res = await gateway.generate_arabic_pdf_invoice(
                GenerateInvoiceRequest(
                    order_id=order_id,
                    bakery_name_ar=self.settings.bakery_name_ar,
                    bakery_name_en=self.settings.bakery_name_en,
                    customer_name=card.customer_name,
                    customer_phone=card.customer_phone,
                    delivery_mode=delivery_mode,
                    delivery_zone=card.delivery_zone,
                    delivery_address=card.delivery_address,
                    scheduled_slot_start=slot_start,
                    lines=card.lines,
                    pricing=final_pricing,
                    owner_notes=decision.edited_notes,
                )
            )
            self.ledger.mark_effect_committed(
                approval_id=card.approval_id,
                effect_key="generate_invoice",
                external_id=str(invoice_res["sha256_digest"]),
                payload=invoice_res,
            )

        if simulate_crash_after_effect == "generate_invoice":
            raise RuntimeError("Simulated crash after generate_invoice for recovery test")

        # Effect 2: Upsert order record
        eff2_state = self.ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="upsert_order",
            compensating_action="mark_order_cancelled_pending_owner",
        )
        if eff2_state == "in_progress":
            raise EffectInProgressError(
                f"Effect 'upsert_order' for {card.approval_id} is already in progress"
            )
        if eff2_state == "already_committed":
            prev = self.ledger.get_effect(card.approval_id, "upsert_order")
            order_res = (prev or {}).get("payload")
        else:
            order_res = await gateway.upsert_order(
                UpsertOrderRequest(
                    order_id=order_id,
                    thread_id=card.thread_id,
                    customer_phone=card.customer_phone,
                    customer_name=card.customer_name,
                    status="confirmed",
                    delivery_mode=delivery_mode,
                    delivery_zone=card.delivery_zone,
                    delivery_address=card.delivery_address,
                    scheduled_slot_start=slot_start,
                    scheduled_slot_end=slot_end,
                    lines=card.lines,
                    pricing=final_pricing,
                    owner_notes=decision.edited_notes,
                    invoice_path=(invoice_res or {}).get("pdf_path"),
                )
            )
            self.ledger.mark_effect_committed(
                approval_id=card.approval_id,
                effect_key="upsert_order",
                external_id=str(order_res["sheet_row_id"]),
                payload=order_res,
            )

        if simulate_crash_after_effect == "upsert_order":
            raise RuntimeError("Simulated crash after upsert_order for recovery test")

        # Effect 3: Deduct BOM inventory
        if card.inventory and card.inventory.requirements:
            eff3_state = self.ledger.claim_effect(
                run_id=card.run_id,
                approval_id=card.approval_id,
                effect_key="deduct_inventory_bom",
                compensating_action="restore_inventory_bom",
            )
            if eff3_state == "in_progress":
                # Crash-window recovery: deduct_inventory_bom commits its marker in the
                # same SQLite txn as the stock update. If already recorded, heal the
                # effects row instead of aborting or double-deducting.
                prior_ded = self.ledger.get_inventory_deduction(order_id)
                if prior_ded is None:
                    raise EffectInProgressError(
                        f"Effect 'deduct_inventory_bom' for {card.approval_id} is already in progress"
                    )
                self.ledger.mark_effect_committed(
                    approval_id=card.approval_id,
                    effect_key="deduct_inventory_bom",
                    external_id=order_id,
                    payload=prior_ded,
                )
            elif eff3_state != "already_committed":
                ded_res = await gateway.deduct_inventory_bom(
                    DeductInventoryRequest(
                        order_id=order_id,
                        requirements=card.inventory.requirements,
                    )
                )
                self.ledger.mark_effect_committed(
                    approval_id=card.approval_id,
                    effect_key="deduct_inventory_bom",
                    external_id=order_id,
                    payload=ded_res,
                )
                if self.on_bom_deducted is not None:
                    with contextlib.suppress(Exception):
                        await self.on_bom_deducted(ded_res)

        if simulate_crash_after_effect == "deduct_inventory_bom":
            raise RuntimeError("Simulated crash after deduct_inventory_bom for recovery test")

        # Effect 4: Book oven slot
        eff4_state = self.ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="book_oven_slot",
            compensating_action="cancel_oven_slot",
        )
        if eff4_state == "in_progress":
            raise EffectInProgressError(
                f"Effect 'book_oven_slot' for {card.approval_id} is already in progress"
            )
        if eff4_state == "already_committed":
            prev = self.ledger.get_effect(card.approval_id, "book_oven_slot")
            cal_res = (prev or {}).get("payload")
        else:
            try:
                cal_res = await gateway.book_oven_slot(
                    BookOvenSlotRequest(
                        order_id=order_id,
                        customer_name=card.customer_name,
                        slot_start=slot_start,
                        slot_end=slot_end,
                        required_oven_units=card.oven_slot.required_oven_units
                        if card.oven_slot
                        else 1,
                        summary=f"{order_id} - {card.customer_name}",
                        description=card.summary_en,
                        force_override=bool(decision.force_override),
                    )
                )
                self.ledger.mark_effect_committed(
                    approval_id=card.approval_id,
                    effect_key="book_oven_slot",
                    external_id=str(cal_res["event_id"]),
                    payload=cal_res,
                )
            except Exception as exc:  # noqa: BLE001
                self.ledger.mark_effect_failed(
                    approval_id=card.approval_id,
                    effect_key="book_oven_slot",
                    error_msg=str(exc),
                )
                await _compensate_committed(str(exc))
                raise

        if simulate_crash_after_effect == "book_oven_slot":
            raise RuntimeError("Simulated crash after book_oven_slot for recovery test")

        # Effect 5 & 6: Customer notification + Invoice PDF send
        raw_invoice_url = (invoice_res or {}).get("pdf_url")
        reply_invoice_url = (
            None
            if (
                card.channel == "telegram"
                and raw_invoice_url
                and not str(raw_invoice_url).startswith(("http://", "https://"))
            )
            else raw_invoice_url
        )
        if inspect.iscoroutinefunction(reply_builder):
            reply = await reply_builder(
                card=card,
                decision=decision,
                final_pricing=final_pricing,
                invoice_url=reply_invoice_url,
            )
        else:
            reply = await asyncio.to_thread(
                reply_builder,
                card=card,
                decision=decision,
                final_pricing=final_pricing,
                invoice_url=reply_invoice_url,
            )
        eff5_state = self.ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="send_customer_confirmation",
            compensating_action="send_correction_notice_and_alert_owner",
        )
        if eff5_state == "in_progress":
            raise EffectInProgressError(
                f"Effect 'send_customer_confirmation' for {card.approval_id} is already in progress"
            )
        if eff5_state == "already_committed":
            prev5 = self.ledger.get_effect(card.approval_id, "send_customer_confirmation")
            if prev5 and prev5.get("payload"):
                dispatches.append(prev5["payload"])
        else:
            if card.channel == "telegram":
                if customer_chat_id:
                    d_txt = await gateway.send_telegram_text(
                        SendTelegramTextRequest(
                            chat_id=customer_chat_id,
                            text=html.escape(reply),
                            thread_id=card.thread_id,
                        )
                    )
                    dispatches.append(d_txt)
                    self.ledger.mark_effect_committed(
                        approval_id=card.approval_id,
                        effect_key="send_customer_confirmation",
                        external_id=str(d_txt.get("message_id", "")),
                        payload=d_txt,
                    )
                else:
                    self.ledger.mark_effect_committed(
                        approval_id=card.approval_id,
                        effect_key="send_customer_confirmation",
                        external_id="no_active_chat_id",
                        payload={"skipped": True},
                    )
            else:
                d_txt = await gateway.send_text_message(
                    SendWhatsAppTextRequest(
                        to_phone=card.customer_phone,
                        body=reply,
                        thread_id=card.thread_id,
                    )
                )
                dispatches.append(d_txt)
                self.ledger.mark_effect_committed(
                    approval_id=card.approval_id,
                    effect_key="send_customer_confirmation",
                    external_id=str(d_txt.get("message_id", "")),
                    payload=d_txt,
                )

        eff6_state = self.ledger.claim_effect(
            run_id=card.run_id,
            approval_id=card.approval_id,
            effect_key="send_invoice_pdf",
            compensating_action="send_correction_notice_and_alert_owner",
        )
        if eff6_state == "in_progress":
            raise EffectInProgressError(
                f"Effect 'send_invoice_pdf' for {card.approval_id} is already in progress"
            )
        if eff6_state == "already_committed":
            prev6 = self.ledger.get_effect(card.approval_id, "send_invoice_pdf")
            if prev6 and prev6.get("payload"):
                dispatches.append(prev6["payload"])
        else:
            if card.channel == "telegram":
                if customer_chat_id and invoice_res:
                    d_doc = await gateway.send_telegram_document(
                        SendTelegramDocumentRequest(
                            chat_id=customer_chat_id,
                            document_path=invoice_res["pdf_path"],
                            caption=html.escape(f"فاتورة طلب رقم {order_id}"),
                            filename=f"{order_id}.pdf",
                            thread_id=card.thread_id,
                        )
                    )
                    dispatches.append(d_doc)
                    self.ledger.mark_effect_committed(
                        approval_id=card.approval_id,
                        effect_key="send_invoice_pdf",
                        external_id=str(d_doc.get("message_id", "")),
                        payload=d_doc,
                    )
                else:
                    self.ledger.mark_effect_committed(
                        approval_id=card.approval_id,
                        effect_key="send_invoice_pdf",
                        external_id="no_active_chat_id",
                        payload={"skipped": True},
                    )
            else:
                d_doc = await gateway.send_document_media(
                    SendWhatsAppDocumentRequest(
                        to_phone=card.customer_phone,
                        document_path=(invoice_res or {})["pdf_path"],
                        caption=f"فاتورة طلب رقم {order_id}",
                        filename=f"{order_id}.pdf",
                        thread_id=card.thread_id,
                    )
                )
                dispatches.append(d_doc)
                self.ledger.mark_effect_committed(
                    approval_id=card.approval_id,
                    effect_key="send_invoice_pdf",
                    external_id=str(d_doc.get("message_id", "")),
                    payload=d_doc,
                )

        # Effect 7 (non-blocking UX enhancement): one-tap .ics calendar invite for Telegram orders
        if card.channel == "telegram" and slot_start:
            await self._dispatch_order_ics_invites(
                card=card,
                order_id=order_id,
                slot_start=slot_start,
                slot_end=slot_end,
                delivery_mode=delivery_mode,
                final_pricing=final_pricing,
                customer_chat_id=customer_chat_id,
                gateway=gateway,
                dispatches=dispatches,
            )

        return {
            "order_id": order_id,
            "invoice_result": invoice_res,
            "order_record": order_res,
            "calendar_booking": cal_res,
            "customer_reply": reply,
            "dispatches": dispatches,
        }

    async def _dispatch_order_ics_invites(
        self,
        *,
        card: OwnerApprovalCard,
        order_id: str,
        slot_start: str,
        slot_end: str | None,
        delivery_mode: str,
        final_pricing: PricingBreakdown,
        customer_chat_id: str | None,
        gateway: Any,
        dispatches: list[dict[str, Any]],
    ) -> None:
        import logging

        from src.channels.privacy import PseudonymService
        from src.engine.ics_builder import build_order_ics
        from src.observability.tracing import redact_secrets

        log = logging.getLogger(__name__)
        if not str(slot_start or "").strip():
            log.info("Skipping .ics invite for %s: missing slot_start", order_id)
            return

        items_summary = "، ".join(
            f"{ln.quantity:g} {ln.name_ar}" for ln in card.lines if getattr(ln, "name_ar", "")
        )
        try:
            ics_bytes = build_order_ics(
                order_id=order_id,
                slot_start=slot_start,
                slot_end=slot_end,
                delivery_mode=delivery_mode,
                delivery_zone=card.delivery_zone,
                items_summary=items_summary,
                total_jod=float(final_pricing.total_jod),
                bakery_name=self.settings.bakery_name_ar or "WASLA Bakery",
                timezone_name=self.settings.timezone,
            )
        except ValueError:
            log.warning("Skipping .ics invite for %s: unparseable slot_start", order_id)
            return

        targets: list[tuple[str, str]] = []
        if customer_chat_id:
            targets.append((f"send_ics:{order_id}", customer_chat_id))
        owner_chat_id = PseudonymService(self.ledger, self.settings).resolve_owner_telegram_chat_id()
        if owner_chat_id and owner_chat_id != customer_chat_id:
            targets.append((f"send_ics_owner:{order_id}", owner_chat_id))
        if not targets:
            return

        pending_targets: list[tuple[str, str]] = []
        for eff_key, chat_id in targets:
            st = self.ledger.claim_effect(
                run_id=card.run_id,
                approval_id=card.approval_id,
                effect_key=eff_key,
                compensating_action="none_calendar_invite",
            )
            if st == "already_committed":
                prev = self.ledger.get_effect(card.approval_id, eff_key)
                if prev and prev.get("payload"):
                    dispatches.append(prev["payload"])
            elif st == "in_progress":
                continue
            else:
                pending_targets.append((eff_key, chat_id))
        if not pending_targets:
            return

        filename = f"order-{order_id}.ics"
        caption = html.escape(f"📅 أضف موعد الطلب {order_id} إلى تقويمك (تذكير قبل ساعة)")
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f"ics-{order_id}-", suffix=".ics", delete=False
            ) as tmp:
                tmp.write(ics_bytes)
                tmp_path = Path(tmp.name)
            for eff_key, chat_id in pending_targets:
                try:
                    d_ics = await gateway.send_telegram_document(
                        SendTelegramDocumentRequest(
                            chat_id=chat_id,
                            document_path=str(tmp_path),
                            caption=caption,
                            filename=filename,
                            thread_id=card.thread_id,
                        )
                    )
                    dispatches.append(d_ics)
                    self.ledger.mark_effect_committed(
                        approval_id=card.approval_id,
                        effect_key=eff_key,
                        external_id=str(d_ics.get("message_id", "")),
                        payload=d_ics,
                    )
                except Exception as exc:  # noqa: BLE001
                    self.ledger.mark_effect_failed(
                        approval_id=card.approval_id,
                        effect_key=eff_key,
                        error_msg=redact_secrets(str(exc)),
                    )
                    log.warning(
                        "Non-fatal .ics dispatch failed for %s (%s): %s",
                        order_id,
                        eff_key,
                        redact_secrets(str(exc)),
                    )
        except Exception as exc:  # noqa: BLE001
            for eff_key, _chat_id in pending_targets:
                with contextlib.suppress(Exception):
                    self.ledger.mark_effect_failed(
                        approval_id=card.approval_id,
                        effect_key=eff_key,
                        error_msg=redact_secrets(str(exc)),
                    )
            log.warning(
                "Non-fatal .ics creation failed for %s: %s",
                order_id,
                redact_secrets(str(exc)),
            )
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()

    async def verify_committed_effects(
        self,
        *,
        approval_id: str,
        order_id: str,
        invoice_result: dict[str, Any] | None,
        gateway: Any,
    ) -> VerificationReport:
        """Post-execution read-back verification across Orders, Calendar, Invoice & Messaging."""
        checks: list[dict[str, Any]] = []
        failures: list[str] = []
        compensating: list[str] = []

        orders, bookings = await asyncio.gather(gateway.list_orders(), gateway.list_oven_bookings())
        found_order = next((o for o in orders if o.get("order_id") == order_id), None)
        if found_order and found_order.get("status") == "confirmed":
            checks.append({"target": "orders_store", "ok": True, "order_id": order_id})
        else:
            failures.append(f"Order {order_id} missing or not confirmed in orders_store")
            checks.append({"target": "orders_store", "ok": False})
            compensating.append(f"Retry upsert_order for {order_id}")

        found_booking = next((b for b in bookings if b.get("order_id") == order_id), None)
        if found_booking:
            checks.append(
                {
                    "target": "oven_calendar",
                    "ok": True,
                    "event_id": found_booking.get("event_id"),
                }
            )
        else:
            failures.append(f"Oven calendar booking missing for {order_id}")
            checks.append({"target": "oven_calendar", "ok": False})
            compensating.append(f"Re-book oven slot for {order_id} or notify owner")

        if invoice_result and invoice_result.get("pdf_path"):
            pdf_p = Path(str(invoice_result["pdf_path"]))
            if pdf_p.exists() and pdf_p.stat().st_size > 500:
                actual_sha = hashlib.sha256(pdf_p.read_bytes()).hexdigest()
                sha_ok = actual_sha == invoice_result.get("sha256_digest")
                checks.append(
                    {"target": "arabic_pdf_invoice", "ok": sha_ok, "sha256": actual_sha[:16]}
                )
                if not sha_ok:
                    failures.append(f"Invoice SHA-256 mismatch for {order_id}")
                    compensating.append("Regenerate Arabic PDF invoice")
            else:
                failures.append(f"Invoice PDF missing on disk for {order_id}")
                checks.append({"target": "arabic_pdf_invoice", "ok": False})
                compensating.append("Regenerate Arabic PDF invoice")

        msg_eff = self.ledger.get_effect(approval_id, "send_customer_confirmation")
        if msg_eff and msg_eff.get("status") == "committed" and msg_eff.get("external_id"):
            checks.append(
                {
                    "target": "customer_notification",
                    "ok": True,
                    "message_id": msg_eff["external_id"],
                }
            )
        else:
            failures.append("Customer notification delivery proof missing")
            checks.append({"target": "customer_notification", "ok": False})
            compensating.append("Resend customer confirmation message")

        return VerificationReport(
            approval_id=approval_id,
            order_id=order_id,
            verified=len(failures) == 0,
            checks=checks,
            failures=failures,
            compensating_actions=compensating,
        )


PlanExecutor = OrderExecutor
