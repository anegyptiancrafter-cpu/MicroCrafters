"""Core Pydantic v2 data contracts for WASLA / MicroCraft."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

CAKE_INSCRIPTION_NONE = "NONE"
GENERIC_CUSTOMER_NAMES: frozenset[str] = frozenset(
    {
        "",
        "عميل",
        "ضيف",
        "عميل تيليجرام",
        "عميل واتساب",
        "guest",
        "customer",
        "user",
        "anonymous",
    }
)


def is_valid_customer_name(name: str | None) -> bool:
    """Return True iff `name` is non-empty and not a generic channel placeholder."""
    cleaned = (name or "").strip()
    return bool(cleaned) and cleaned.lower() not in GENERIC_CUSTOMER_NAMES


IntentKind = Literal[
    "new_order",
    "edit_existing_order",
    "repeat_last_order",
    "price_or_delivery_inquiry",
    "cancel_or_refund",
    "complaint_or_issue",
    "owner_ops_command",
    "out_of_scope_or_chitchat",
]

RouteDecision = Literal[
    "FAST_INQUIRY",
    "OWNER_ESCALATE",
    "ORDER_FLOW",
    "ORDER_SLOT_FILL",
    "OWNER_OPS",
    "CHITCHAT_REPLY",
]

OrderAwaitingSlot = Literal[
    "item",
    "item_disambiguation",
    "quantity",
    "requested_datetime",
    "fulfillment_method",
    "delivery_zone",
    "delivery_address",
    "customer_name",
    "cake_inscription",
    "customer_confirmation",
    "ready_for_hitl",
]

ChannelType = Literal["telegram", "whatsapp", "console", "cli"]
MessageKind = Literal["text", "audio", "command", "callback", "unsupported", "edited"]
DeliveryMode = Literal["delivery", "pickup", "unknown"]
OwnerDecisionAction = Literal["approve", "edit", "reject"]
OrderStatus = Literal[
    "pending_approval",
    "confirmed",
    "rejected",
    "cancelled_pending_owner",
    "cancelled",
    "completed",
]


class InboundMessage(BaseModel):
    """Normalized inbound message across Telegram, WhatsApp, Console, and CLI adapters."""

    channel: ChannelType
    user_ref: str
    chat_id: str
    message_id: str
    kind: MessageKind = "text"
    text: str = ""
    media_ref: str | None = None
    timestamp: str = ""
    reply_to: str | None = None
    display_name: str = "عميل"
    audio_filename: str | None = None
    audio_bytes_b64: str | None = None
    transcript_hint: str | None = None
    stt_provider_override: str | None = None
    callback_data: str | None = None
    is_private: bool = True
    is_owner: bool = False
    thread_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class IntentRouteResult(BaseModel):
    """Fast deterministic intent classification and workflow routing decision."""

    intent: IntentKind
    route: RouteDecision
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    has_self_correction: bool = False
    is_compound: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)
    reasons: list[str] = Field(default_factory=list)


class STTResult(BaseModel):
    """Speech-to-text transcription output with confidence gating."""

    transcript: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    language: str = "ar"
    duration_sec: float = Field(default=0.0, ge=0.0)
    provider: str = "text_direct"
    low_confidence_gate_triggered: bool = False
    keyterms_used: list[str] = Field(default_factory=list)


class ExtractedItem(BaseModel):
    """Single bakery item extracted from a customer message."""

    raw_name: str
    quantity: float = Field(default=1.0, gt=0.0)
    quantity_explicit: bool = True
    unit: str | None = None
    servings: int | None = Field(default=None, gt=0)
    custom_inscription: str | None = None
    notes: str | None = None


class System2ExtractionResult(BaseModel):
    """Structured extraction from the LLM extractor or deterministic fallback."""

    items: list[ExtractedItem] = Field(default_factory=list)
    ambiguous_item_query: str | None = None
    delivery_mode: DeliveryMode = "unknown"
    delivery_zone_raw: str | None = None
    delivery_address_notes: str | None = None
    requested_date_raw: str | None = None
    requested_time_raw: str | None = None
    customer_name: str | None = None
    customer_phone: str | None = None
    cake_inscription: str | None = None
    customer_stated_total_jod: float | None = None
    invalid_quantity_note: str | None = None
    is_repeat_order: bool = False
    repeat_modifications: str | None = None
    is_edit_order: bool = False
    target_order_id: str | None = None
    inquiry_topic: str | None = None
    missing_fields: list[str] = Field(default_factory=list)
    clarification_question_ar: str | None = None
    self_correction_resolved: bool = False
    injection_detected: bool = False
    discount_request_ignored: bool = False
    model_used: str = "deterministic_fallback"
    repair_attempts: int = 0


class OrderDraftItem(BaseModel):
    """Confirmed catalog item held inside the durable multi-turn OrderDraft."""

    sku: str
    name_ar: str
    name_en: str
    variant: str | None = None
    quantity: float = Field(default=1.0, gt=0.0)
    quantity_explicit: bool = True
    is_custom_cake: bool = False
    custom_inscription: str | None = None
    servings: int | None = None


class OrderDraft(BaseModel):
    """Typed multi-turn order state persisted across LangGraph checkpoints."""

    items: list[OrderDraftItem] = Field(default_factory=list)
    ambiguous_item_query: str | None = None
    ambiguous_candidates: list[dict[str, Any]] = Field(default_factory=list)
    fulfillment_method: Literal["delivery", "pickup"] | None = None
    delivery_zone: str | None = None
    zone_id: str | None = None
    delivery_zone_id: str | None = None
    delivery_fee_jod: float = Field(default=0.0, ge=0.0)
    delivery_address: str | None = None
    rejected_zone_query: str | None = None
    requested_datetime: str | None = None
    requested_date_raw: str | None = None
    requested_time_raw: str | None = None
    datetime_issue: str | None = None
    suggested_slots: list[dict[str, Any]] = Field(default_factory=list)
    customer_stated_total_jod: float | None = None
    customer_name: str | None = None
    customer_phone: str | None = None
    cake_inscription: str | None = None
    injection_detected: bool = False
    discount_request_ignored: bool = False
    cancel_requested: bool = False
    awaiting_slot: OrderAwaitingSlot | None = None
    last_bot_reply_hash: str | None = None
    last_bot_reply: str | None = None
    quantity_explicit: bool = True
    customer_confirmed: bool = False
    summary_hash: str | None = None
    last_echoed_summary_hash: str | None = None
    asked_slots: list[str] = Field(default_factory=list)
    slot_ask_counts: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _sync_canonical_fields(self) -> OrderDraft:
        if self.zone_id and not self.delivery_zone_id:
            self.delivery_zone_id = self.zone_id
        elif self.delivery_zone_id and not self.zone_id:
            self.zone_id = self.delivery_zone_id
        if self.cake_inscription is None:
            for it in self.items:
                if it.custom_inscription and str(it.custom_inscription).strip():
                    self.cake_inscription = str(it.custom_inscription).strip()
                    break
        return self

    def requires_cake_inscription(self) -> bool:
        """True iff any item in the draft is a custom cake requiring an inscription decision."""
        return any(it.is_custom_cake or it.sku.upper().startswith("CAKE-") for it in self.items)

    def has_valid_customer_name(self) -> bool:
        """True iff a non-generic customer name is stored."""
        return is_valid_customer_name(self.customer_name)

    def is_active(self) -> bool:
        return bool(
            self.items
            or self.ambiguous_item_query
            or self.fulfillment_method
            or self.delivery_zone
            or self.zone_id
            or self.rejected_zone_query
            or self.delivery_address
            or self.requested_datetime
            or self.requested_date_raw
            or self.requested_time_raw
            or self.cake_inscription
        )

    def missing_slots(self) -> list[str]:
        missing: list[str] = []
        if not self.items:
            missing.append(
                "item_disambiguation"
                if (self.ambiguous_item_query and self.ambiguous_candidates)
                else "item"
            )
        elif not self.quantity_explicit or any(not it.quantity_explicit for it in self.items):
            missing.append("quantity")

        if not (self.requested_datetime or self.requested_date_raw) or self.datetime_issue:
            missing.append("requested_datetime")

        if self.fulfillment_method is None:
            missing.append("fulfillment_method")
        elif self.fulfillment_method == "delivery":
            if not (self.delivery_zone or "").strip():
                missing.append("delivery_zone")
            if not (self.delivery_address or "").strip():
                missing.append("delivery_address")

        if not self.has_valid_customer_name():
            missing.append("customer_name")

        if self.requires_cake_inscription() and not (self.cake_inscription or "").strip():
            missing.append("cake_inscription")

        return missing


class MenuCatalogItem(BaseModel):
    """Authoritative catalog item stored in Google Sheets / local catalog."""

    item_id: str
    name_ar: str
    name_en: str
    category: str
    unit: str
    price_jod: float = Field(gt=0.0)
    prep_hours: float = Field(ge=0.5)
    oven_units: int = Field(ge=1)
    is_custom_cake: bool = False
    description_ar: str = ""
    description_en: str = ""
    aliases: list[str] = Field(default_factory=list)


class DeliveryZone(BaseModel):
    """Authoritative delivery zone fee and ETA configuration."""

    zone_id: str
    name_ar: str
    name_en: str
    fee_jod: float = Field(ge=0.0)
    available: bool = True
    estimated_minutes: int = Field(default=45, ge=0)
    aliases: list[str] = Field(default_factory=list)
    center: list[float] | None = None
    radius_km: float | None = Field(default=None, gt=0.0)
    polygon: list[list[float]] | None = None


class MatchedOrderLine(BaseModel):
    """Deterministically matched catalog line item with authoritative unit pricing."""

    item_id: str
    name_ar: str
    name_en: str
    raw_query: str
    match_score: float = Field(ge=0.0, le=100.0)
    quantity: float = Field(gt=0.0)
    unit: str
    unit_price_jod: float = Field(gt=0.0)
    line_total_jod: float = Field(gt=0.0)
    is_custom_cake: bool = False
    servings: int | None = None
    custom_inscription: str | None = None


class PricingBreakdown(BaseModel):
    """Pure-Python deterministic order pricing & deposit calculation."""

    subtotal_jod: float = Field(ge=0.0)
    delivery_fee_jod: float = Field(ge=0.0)
    total_jod: float = Field(ge=0.0)
    deposit_required_jod: float = Field(ge=0.0)
    deposit_reason: str
    remaining_on_delivery_jod: float = Field(ge=0.0)
    discount_applied_jod: float = Field(default=0.0, ge=0.0)


class IngredientRequirement(BaseModel):
    """Recipe BOM ingredient requirement vs current stock."""

    ingredient_id: str
    name_ar: str
    name_en: str
    unit: str
    required_qty: float = Field(ge=0.0)
    available_qty: float = Field(ge=0.0)
    shortage_qty: float = Field(ge=0.0)
    reorder_threshold: float = Field(ge=0.0)
    unit_cost_jod: float = Field(default=0.0, ge=0.0)


class InventoryCheckResult(BaseModel):
    """Deterministic BOM expansion and inventory shortage summary."""

    sufficient: bool
    requirements: list[IngredientRequirement] = Field(default_factory=list)
    shortages: list[IngredientRequirement] = Field(default_factory=list)
    procurement_estimated_cost_jod: float = Field(default=0.0, ge=0.0)


class OvenSlotCheckResult(BaseModel):
    """Deterministic oven capacity and lead-time evaluation."""

    requested_slot_start: str
    requested_slot_end: str
    customer_requested_at: str | None = None
    available: bool
    required_oven_units: int = Field(ge=1)
    used_oven_units: int = Field(ge=0)
    max_oven_units: int = Field(ge=1)
    lead_time_ok: bool
    min_lead_hours_required: float = Field(ge=0.0)
    conflict_reason: str | None = None
    validation_error: str | None = None
    suggested_slots: list[dict[str, Any]] = Field(default_factory=list)


class OwnerApprovalCard(BaseModel):
    """Idempotent approval card surfaced to bakery owner via Telegram / WhatsApp / Dashboard HITL."""

    approval_id: str
    run_id: str
    thread_id: str
    card_type: Literal[
        "new_order",
        "edit_order",
        "repeat_order",
        "cancel_escalation",
        "complaint_escalation",
        "owner_ops_procurement",
        "deposit_followup",
    ]
    customer_phone: str
    customer_name: str
    security_banner: str | None = None
    summary_ar: str
    summary_en: str
    lines: list[MatchedOrderLine] = Field(default_factory=list)
    pricing: PricingBreakdown | None = None
    inventory: InventoryCheckResult | None = None
    oven_slot: OvenSlotCheckResult | None = None
    procurement_items: list[IngredientRequirement] = Field(default_factory=list)
    existing_order_id: str | None = None
    existing_deposit_jod: float = 0.0
    delivery_mode: DeliveryMode = "unknown"
    delivery_zone: str | None = None
    delivery_address: str | None = None
    actions: list[OwnerDecisionAction] = Field(
        default_factory=lambda: ["approve", "edit", "reject"]
    )
    card_version: int = 1
    supersedes_approval_id: str | None = None
    channel: ChannelType = "whatsapp"
    plan_id: str | None = None
    evidence_bundle: dict[str, Any] | None = None
    considered_summary: str | None = None
    plan_trace_summary: str | None = None
    missing_info: list[str] = Field(default_factory=list)
    slot_conflict: bool = False
    slot_conflict_reason: str | None = None
    created_at: str


class OwnerDecision(BaseModel):
    """Owner's explicit HITL decision passed to LangGraph Command(resume=...)."""

    action: OwnerDecisionAction
    edited_total_jod: float | None = Field(default=None, ge=0.0)
    edited_deposit_jod: float | None = Field(default=None, ge=0.0)
    edited_slot_start: str | None = None
    edited_delivery_mode: DeliveryMode | None = None
    edited_notes: str | None = None
    edit_instruction: str | None = None
    recompute_only: bool = False
    force_override: bool = False
    owner_reason: str | None = None
    decided_by: str = "owner"


class AuditRecord(BaseModel):
    """Tamper-evident SHA-256 hash-chained ledger record."""

    seq_id: int
    timestamp: str
    thread_id: str
    run_id: str
    event_type: str
    actor: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str
