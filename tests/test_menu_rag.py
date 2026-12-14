"""Menu RAG: retrieval quality, knowledge coverage and grounded fast-inquiry replies."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from contracts.schemas import DeliveryZone, MenuCatalogItem
from src.rag import MenuRAG

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def rag() -> MenuRAG:
    items = [MenuCatalogItem.model_validate(i) for i in json.loads((DATA / "menu_catalog.json").read_text("utf-8"))]
    zones = [DeliveryZone.model_validate(z) for z in json.loads((DATA / "delivery_zones.json").read_text("utf-8"))]
    return MenuRAG.from_catalog(items, zones, DATA / "menu_knowledge.json")


def _ids(rag: MenuRAG, q: str) -> list[str]:
    return [h.doc.doc_id for h in rag.retrieve(q).items]


def test_knowledge_file_covers_every_catalog_item() -> None:
    catalog = json.loads((DATA / "menu_catalog.json").read_text("utf-8"))
    know = json.loads((DATA / "menu_knowledge.json").read_text("utf-8"))
    assert {i["item_id"] for i in catalog} == set(know["items"])


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("بدي صينية كنافة خشنة لبكرا العصر", "KUNAFA-NABULSI-TRAY"),
        ("بقلاوة فستق", "BAKLAVA-PIST-KG"),
        ("وربات بالقشطة", "WARBAT-CREAM-TRAY"),
        ("تشيزكيك", "CHEESE-SAN-SEB"),
        ("كيكة لوتس", "CAKE-LOTUS-15"),
        ("صينية تيراميسو بالقهوة", "TIRA-TRAY"),
        ("بوكس براونيز شوكولاتة", "BROWNIE-BOX-12"),
        ("سينابون رولز", "CINNAMON-BOX-9"),
        ("كوكيز نوتيلا", "COOKIES-CHOC-12"),
    ],
)
def test_item_retrieval(rag: MenuRAG, query: str, expected: str) -> None:
    assert _ids(rag, query)[0] == expected


def test_kilo_kunafa_explains_tray_unit(rag: MenuRAG) -> None:
    assert _ids(rag, "كيلو كنافة")[0] == "KUNAFA-NABULSI-TRAY"
    assert "مش بالكيلو" in rag.context_for("كيلو كنافة")


def test_policy_zone_overview_and_not_on_menu(rag: MenuRAG) -> None:
    assert [h.doc.doc_id for h in rag.retrieve("كم العربون؟").faqs] == ["faq:deposit"]
    assert [h.doc.doc_id for h in rag.retrieve("التوصيل للجبيهة كم؟").zones] == ["zone:JUBEIHA"]
    assert rag.retrieve("شو عندكم").overview
    pizza = rag.retrieve("في عندكم بيتزا؟")
    assert not pizza.items
    assert rag.knowledge_for(pizza, []).get("not_on_menu") is True
    assert rag.context_for("هلا") == ""


def test_knowledge_payload_is_catalog_derived(rag: MenuRAG) -> None:
    res = rag.retrieve("كم سعر كيكة لوتس")
    know = rag.knowledge_for(res, [h.doc.doc_id for h in res.items])
    assert know["item_notes"][0]["item_id"] == "CAKE-LOTUS-15"
    assert "يمكن الكتابة عليها" in know["item_notes"][0]["details"]
