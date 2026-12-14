"""Unit tests for Pydantic v2 contracts and MCP schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from contracts.schemas import (
    ExtractedItem,
    IntentRouteResult,
    MenuCatalogItem,
    OwnerDecision,
    System2ExtractionResult,
)


def test_intent_route_result_defaults() -> None:
    route = IntentRouteResult(intent="new_order", route="ORDER_FLOW", reason="order cue")
    assert route.intent == "new_order"
    assert route.route == "ORDER_FLOW"
    assert route.latency_ms == 0.0


def test_extracted_item_rejects_non_positive_quantity() -> None:
    with pytest.raises(ValidationError):
        ExtractedItem(raw_name="معمول", quantity=0.0)


def test_menu_catalog_item_accepts_descriptions() -> None:
    item = MenuCatalogItem(
        item_id="TEST-1",
        name_ar="صنف تجريبي",
        name_en="Test Dish",
        description_ar="وصف عربي مختصر",
        description_en="Short English description",
        category="arabic_sweets",
        unit="tray",
        price_jod=15.0,
        prep_hours=4.0,
        oven_units=2,
    )
    assert item.description_ar == "وصف عربي مختصر"


def test_system2_extraction_roundtrip() -> None:
    ext = System2ExtractionResult(
        items=[ExtractedItem(raw_name="كيكة شوكو", quantity=1, servings=20)],
        delivery_mode="delivery",
        delivery_zone_raw="عبدون",
        requested_date_raw="بكرا",
        requested_time_raw="العصر",
    )
    restored = System2ExtractionResult.model_validate_json(ext.model_dump_json())
    assert restored.items[0].servings == 20
    assert restored.delivery_zone_raw == "عبدون"


def test_owner_decision_actions() -> None:
    dec = OwnerDecision(action="edit", edited_total_jod=30.0, edited_deposit_jod=10.0)
    assert dec.action == "edit"
    with pytest.raises(ValidationError):
        OwnerDecision(action="auto_confirm")  # type: ignore[arg-type]
