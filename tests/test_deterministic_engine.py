"""Unit tests for Tier 2 deterministic engine & SHA-256 hash-chained audit ledger."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from contracts.schemas import ExtractedItem
from src.audit.ledger import AuditLedger
from src.config import PROJECT_ROOT
from src.engine.inventory import InventoryEngine
from src.engine.menu_matcher import MenuMatcher, normalize_arabic
from src.engine.pricing import PricingEngine
from src.engine.scheduler import OvenScheduler


def test_arabic_normalization_and_menu_matching() -> None:
    matcher = MenuMatcher.from_files(
        PROJECT_ROOT / "data" / "menu_catalog.json",
        PROJECT_ROOT / "data" / "delivery_zones.json",
    )
    assert len(matcher.catalog) == 12
    assert len({item.category for item in matcher.catalog}) == 3
    assert normalize_arabic("كِيكَة شُوكُو") == "كيكه شوكولاته"

    cake = matcher.match_item(ExtractedItem(raw_name="كيكة شوكو لعشرين نفر", quantity=1, servings=20))
    assert cake is not None
    assert cake.item_id == "CAKE-CHOC-20"
    assert cake.unit_price_jod == 32.0

    kunafa = matcher.match_item(ExtractedItem(raw_name="صواني كنافة", quantity=2))
    assert kunafa is not None
    assert kunafa.item_id == "KUNAFA-NABULSI-TRAY"

    maamoul = matcher.match_item(ExtractedItem(raw_name="معمول بالتمر", quantity=1))
    assert maamoul is not None
    assert maamoul.item_id == "MAMOOL-DATE-KG"

    zone = matcher.match_zone("عبدون")
    assert zone is not None and zone.zone_id == "ABDOUN" and zone.fee_jod == 3.5


def test_pricing_and_deposit_tier_math(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr("src.engine.pricing.DEPOSIT_ENABLED", True)
    monkeypatch.setattr("src.engine.pricing.DEPOSIT_RATE", 0.30)
    matcher = MenuMatcher.from_files(
        PROJECT_ROOT / "data" / "menu_catalog.json",
        PROJECT_ROOT / "data" / "delivery_zones.json",
    )
    cake = matcher.match_item(ExtractedItem(raw_name="كيكة شوكو", quantity=1, servings=20))
    assert cake is not None
    abdoun = matcher.match_zone("عبدون")
    pricing = PricingEngine.calculate([cake], delivery_mode="delivery", zone=abdoun)
    assert pricing.subtotal_jod == 32.0
    assert pricing.delivery_fee_jod == 3.5
    assert pricing.total_jod == 35.5
    # 30% of 35.5 = 10.65 -> rounded to nearest 0.5 JOD = 10.5
    assert pricing.deposit_required_jod == 10.5
    assert pricing.remaining_on_delivery_jod == 25.0
    assert pricing.discount_applied_jod == 0.0

    # Order < 25 JOD with no custom cake -> 0 deposit
    maamoul = matcher.match_item(ExtractedItem(raw_name="معمول بالتمر", quantity=1))
    assert maamoul is not None
    tabarbour = matcher.match_zone("طبربور")
    small_pricing = PricingEngine.calculate([maamoul], delivery_mode="delivery", zone=tabarbour)
    assert small_pricing.total_jod == 12.0
    assert small_pricing.deposit_required_jod == 0.0


def _catalog_matcher() -> MenuMatcher:
    return MenuMatcher.from_files(
        PROJECT_ROOT / "data" / "menu_catalog.json",
        PROJECT_ROOT / "data" / "delivery_zones.json",
    )


OFF_CATALOG_DISHES = (
    "سوشي",
    "ستيك",
    "رامن",
    "باستا",
    "كريب",
    "بيتزا",
    "برجر",
    "شاورما",
    "اندومي",
    "نودلز",
)


def test_off_catalog_dishes_never_resolve_to_a_catalog_sku() -> None:
    matcher = _catalog_matcher()
    for raw in OFF_CATALOG_DISHES:
        assert matcher.match_item(ExtractedItem(raw_name=raw, quantity=1)) is None, raw
        assert matcher.search_menu_for_inquiry(f"بكم {raw}؟") == [], raw


def test_catalog_and_dialect_variants_still_match_after_strict_floor() -> None:
    matcher = _catalog_matcher()
    cases = {
        "كنافه ناعمه": "KUNAFA-NABULSI-TRAY",
        "صواني كنافة": "KUNAFA-NABULSI-TRAY",
        "كيكه شوكو": "CAKE-CHOC-20",
        "كيك شوكو 20": "CAKE-CHOC-20",
        "كيكة ريد فيلفت": "CAKE-REDV-15",
        "كيكة لوتس": "CAKE-LOTUS-15",
        "سان سيباستيان": "CHEESE-SAN-SEB",
        "معمول بالتمر": "MAMOOL-DATE-KG",
        "بقلاوة فستق": "BAKLAVA-PIST-KG",
        "وربات بالقشطة": "WARBAT-CREAM-TRAY",
        "تيراميسو": "TIRA-TRAY",
        "بوكس براونيز": "BROWNIE-BOX-12",
        "سينابون رولز": "CINNAMON-BOX-9",
        "كوكيز نوتيلا": "COOKIES-CHOC-12",
    }
    for raw, expected_id in cases.items():
        line = matcher.match_item(ExtractedItem(raw_name=raw, quantity=1))
        assert line is not None, raw
        assert line.item_id == expected_id, (raw, line.item_id)

    assert matcher.search_menu_for_inquiry("قديش كيلو المعمول؟")
    assert matcher.search_menu_for_inquiry("how much is red velvet cake?")


def test_bom_inventory_expansion_and_shortage() -> None:
    matcher = MenuMatcher.from_files(
        PROJECT_ROOT / "data" / "menu_catalog.json",
        PROJECT_ROOT / "data" / "delivery_zones.json",
    )
    inv = InventoryEngine.from_file(PROJECT_ROOT / "data" / "recipes_bom.json")
    assert len(inv.ingredients_meta) == 33
    assert len(inv.recipes) == 12

    pist_baklava = matcher.match_item(ExtractedItem(raw_name="بقلاوة فستق", quantity=30))
    assert pist_baklava is not None
    check = inv.check_bom([pist_baklava])
    assert check.sufficient is False
    shortage_ids = {s.ingredient_id for s in check.shortages}
    assert "ING-30" in shortage_ids  # Aleppo pistachio shortage (0.4*30=12 > 8kg)


def test_oven_scheduler_conflict_and_suggestions() -> None:
    matcher = MenuMatcher.from_files(
        PROJECT_ROOT / "data" / "menu_catalog.json",
        PROJECT_ROOT / "data" / "delivery_zones.json",
    )
    catalog_lookup = {c.item_id: c for c in matcher.catalog}
    scheduler = OvenScheduler(timezone_name="Asia/Amman", max_oven_units_per_slot=6)
    ref_now = datetime(2026, 12, 2, 10, 0, tzinfo=ZoneInfo("Asia/Amman"))

    cake = matcher.match_item(ExtractedItem(raw_name="كيكة شوكو", quantity=1, servings=20))
    assert cake is not None

    # Tomorrow afternoon (16:00-18:00) is 30 hours away >= 18h prep, but let's fill 5 oven units!
    existing = [
        {
            "slot_start": "2026-12-03T16:00:00+03:00",
            "slot_end": "2026-12-03T18:00:00+03:00",
            "required_oven_units": 5,
        }
    ]
    res = scheduler.evaluate_slot(
        lines=[cake],
        catalog_lookup=catalog_lookup,
        date_raw="بكرا",
        time_raw="العصر",
        existing_bookings=existing,
        reference_now=ref_now,
    )
    assert res.available is False
    assert res.lead_time_ok is True
    assert len(res.suggested_slots) >= 1


def test_audit_ledger_sha256_chain_and_tamper_detection(tmp_path: Path) -> None:
    db_file = tmp_path / "audit.db"
    ledger = AuditLedger(db_file)
    ledger.append("t1", "r1", "s1_triage", "system1", {"intent": "new_order"})
    ledger.append("t1", "r1", "det_pricing", "engine", {"total_jod": 35.5})
    ok, count, err = ledger.verify_chain()
    assert ok is True and count == 2 and err is None

    # Simulate direct DB tampering -> verify_chain MUST catch it!
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute(
            "UPDATE decision_audit_log SET payload_json = '{\"total_jod\":0.0}' WHERE seq_id = 2"
        )
        conn.commit()
    ok2, _, err2 = ledger.verify_chain()
    assert ok2 is False and err2 is not None


def test_no_deposit_by_default() -> None:
    """Deposits are switched off: even a big custom cake order needs no advance payment."""
    matcher = MenuMatcher.from_files(
        PROJECT_ROOT / "data" / "menu_catalog.json",
        PROJECT_ROOT / "data" / "delivery_zones.json",
    )
    cake = matcher.match_item(ExtractedItem(raw_name="كيكة شوكو", quantity=3, servings=20))
    assert cake is not None
    pricing = PricingEngine.calculate([cake], delivery_mode="pickup", zone=None)
    assert pricing.total_jod >= 25
    assert pricing.deposit_required_jod == 0.0
    assert pricing.remaining_on_delivery_jod == pricing.total_jod
