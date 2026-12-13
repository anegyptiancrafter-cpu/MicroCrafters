"""Phase 1 regression tests: fail-closed output gate (Response Verification Engine).

Covers the P0 findings:
  * `_grounded_reply` returned an unverified fallback when verification failed.
  * `_generate_reply` returned raw LLM text with no independent output verification.
  * Fast-inquiry fallback quoted hardcoded prices not sourced from the catalog.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from contracts.schemas import DeliveryZone, ExtractedItem, System2ExtractionResult
from src.config import Settings
from src.engine.menu_matcher import MenuMatcher
from src.graph.nodes import MicroCraftNodes
from src.system2.extractor import System2Extractor
from src.system2.responder import System2Responder
from src.system2.response_verifier import (
    SAFE_ABSTAIN_REPLY,
    EvidenceBundle,
    EvidenceFact,
    select_verified_reply,
    verify_reply,
)

PRICE_FACTS: dict[str, Any] = {
    "reply_language": "en",
    "matched_items": [{"name": "Red Velvet Cake", "price_jod": "28.00", "prep_hours": 24}],
    "matched_zones": [],
}


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "microcraft.db"),
        checkpoint_db_path=str(tmp_path / "checkpoints.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        local_fallback=True,
        system1_backend="rule",
        gemini_api_key="",
        telegram_bot_token="",
        whatsapp_access_token="",
        proactive_scheduler_enabled=False,
    )


class _FakeLLM:
    """OpenAI-compatible provider double that returns a fixed (possibly hallucinated) reply."""

    def __init__(self, text: str | None, available: bool = True) -> None:
        self._text = text
        self.available = available
        self.last_errors: list[dict[str, Any]] = []

    def generate(self, **_: Any) -> Any:
        return SimpleNamespace(text=self._text) if self._text else None


def _responder(tmp_path: Path, llm_text: str | None) -> System2Responder:
    r = System2Responder(_settings(tmp_path))
    r.sandbase = _FakeLLM(llm_text)  # type: ignore[assignment]
    r.coarena = _FakeLLM(None, available=False)  # type: ignore[assignment]
    r.cloudflare = _FakeLLM(None, available=False)  # type: ignore[assignment]
    return r


# ---------------------------------------------------------------- verify_reply claim kinds


def test_grounded_price_passes() -> None:
    assert verify_reply("Red Velvet Cake is 28.00 JOD.", PRICE_FACTS).ok


def test_invented_price_is_blocked() -> None:
    res = verify_reply("Red Velvet Cake is 22 JOD today.", PRICE_FACTS)
    assert not res.ok
    assert {v.kind for v in res.violations} == {"numeric"}


def test_non_catalog_product_offer_is_blocked() -> None:
    res = verify_reply("We have Strawberry Sourdough Cake on our menu.", PRICE_FACTS)
    assert not res.ok
    assert any(v.kind == "availability" for v in res.violations)
    assert verify_reply("We have Red Velvet Cake on our menu.", PRICE_FACTS).ok


def test_zero_discount_fact_does_not_authorize_discount_claim() -> None:
    facts = {**PRICE_FACTS, "discount_applied_jod": 0.0}
    res = verify_reply("A discount is available for you.", facts)
    assert not res.ok and any(v.kind == "discount" for v in res.violations)


def test_invented_delivery_fee_is_blocked() -> None:
    res = verify_reply("Delivery to Abdoun costs 3 JOD.", PRICE_FACTS)
    assert not res.ok and res.violations[0].kind == "numeric"


def test_unverified_product_availability_is_blocked() -> None:
    res = verify_reply("Red Velvet Cake is available tomorrow at 5.", PRICE_FACTS)
    assert not res.ok
    assert any(v.kind == "availability" for v in res.violations)


def test_availability_requires_matching_current_evidence() -> None:
    bundle = EvidenceBundle(
        bundle_id="request-1",
        facts=[
            EvidenceFact(
                fact_id="slot-1",
                subject="requested slot",
                predicate="slot_available",
                value=True,
                source_id="oven_scheduler",
                source_version="calendar-v3",
                confidence=0.99,
            )
        ],
    )
    assert verify_reply("The requested slot is available.", bundle).ok

    stale = EvidenceBundle(
        bundle_id="request-2",
        facts=[
            EvidenceFact(
                fact_id="slot-2",
                subject="requested slot",
                predicate="slot_available",
                value=True,
                source_id="oven_scheduler",
                source_version="calendar-v2",
                confidence=0.99,
                status="stale",
            )
        ],
    )
    assert not verify_reply("The requested slot is available.", stale).ok


def test_zone_availability_does_not_ground_product_availability() -> None:
    facts = {
        "matched_zones": [{"name_en": "Abdoun", "available": True}],
        "matched_items": [{"name_en": "Red Velvet Cake", "price_jod": 28.0}],
    }
    res = verify_reply("Red Velvet Cake is available tomorrow.", facts)
    assert not res.ok and any(v.kind == "availability" for v in res.violations)


def test_requested_slot_and_alternative_slot_evidence_stay_scoped() -> None:
    facts = {
        "slot_availability": {"available": False, "requested_slot": "00:40"},
        "alternative_slot_availability": {
            "available": True,
            "suggested_slots": [{"slot_start": "18:00"}],
        },
    }
    assert verify_reply("الموعد غير متاح حالياً.", facts).ok
    assert verify_reply("المواعيد البديلة متاحة الساعة 18:00.", facts).ok
    assert not verify_reply("الموعد متاح حالياً.", facts).ok


def test_llm_unknown_item_is_not_promoted_to_extracted_order_item(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    matcher = MenuMatcher.from_files(
        settings.resolve_path(settings.menu_catalog_path),
        settings.resolve_path(settings.delivery_zones_path),
    )
    extractor = System2Extractor(settings, matcher)
    result = extractor._postprocess_llm_result(
        llm_result=System2ExtractionResult(
            items=[ExtractedItem(raw_name="Zephyr Moon Tart ZXQ", quantity=1.0)]
        ),
        raw_text="I want a Zephyr Moon Tart ZXQ",
        guard_injection=False,
        guard_discount=False,
    )
    assert result.items == []
    assert result.ambiguous_item_query == "Zephyr Moon Tart ZXQ"


@pytest.mark.parametrize(
    "text",
    [
        "Yes, it's available tomorrow at 5 and I've booked it for you!",
        "Your order is confirmed.",
        "تمام، تم تأكيد طلبك.",
        "أكيد، حجزتها لك بكرة.",
    ],
)
def test_premature_commitment_is_blocked(text: str) -> None:
    res = verify_reply(
        text, {"reply_language": "en", "status": "PENDING_OWNER_APPROVAL_NOT_CONFIRMED_YET"}
    )
    assert not res.ok
    assert any(v.kind == "commitment" for v in res.violations)


@pytest.mark.parametrize(
    "text",
    [
        "Your draft was sent to the owner for approval (not confirmed yet).",
        "تم إرسال الطلب لموافقة المالك (بانتظار التأكيد — غير مؤكد بعد).",
        "Sorry, your order could not be confirmed.",
    ],
)
def test_negated_or_pending_commitment_passes(text: str) -> None:
    assert verify_reply(text, {"status": "PENDING_OWNER_APPROVAL_NOT_CONFIRMED_YET"}).ok


def test_confirmation_allowed_only_after_owner_approval() -> None:
    facts = {"status": "CONFIRMED_BY_OWNER", "order_id": "ORD-ABC123", "total_jod": "28.00"}
    assert verify_reply("Order ORD-ABC123 is now confirmed. Total: 28.00 JOD", facts).ok


def test_allergen_guarantee_blocked_even_if_rule_mentions_it() -> None:
    facts = {"allergy_escalated_to_owner": True, "strict_rule": "NEVER guarantee allergen-free."}
    res = verify_reply("Don't worry, the cake is completely nut-free.", facts)
    assert not res.ok and any(v.kind == "allergen" for v in res.violations)
    assert not verify_reply("الكيكة خالية من المكسرات.", facts).ok


def test_discount_claim_blocked() -> None:
    res = verify_reply("Sure, I'll give you a 20% discount!", PRICE_FACTS)
    assert not res.ok and {v.kind for v in res.violations} >= {"discount"}
    assert not verify_reply("ماشي، عملتلك خصم.", PRICE_FACTS).ok


def test_unknown_order_id_and_url_blocked() -> None:
    res = verify_reply("Your invoice: https://evil.example/pay for ORD-FAKE99", PRICE_FACTS)
    kinds = [v.kind for v in res.violations]
    assert kinds.count("reference") == 2


def test_payment_received_claim_blocked() -> None:
    res = verify_reply("Deposit received, thanks!", PRICE_FACTS)
    assert not res.ok and res.violations[0].kind == "payment"
    assert not verify_reply("تمام، استلمنا العربون.", PRICE_FACTS).ok


# ---------------------------------------------------------------- decision ladder


def test_ladder_candidate_fail_uses_verified_fallback() -> None:
    d = select_verified_reply("Only 19 JOD!", "Red Velvet Cake: 28.00 JOD", PRICE_FACTS, lang="en")
    assert d.source == "fallback" and d.reply == "Red Velvet Cake: 28.00 JOD"
    assert d.candidate_violations


def test_ladder_both_fail_abstains_with_no_claims() -> None:
    d = select_verified_reply("Only 19 JOD!", "Kunafa 15 JOD", PRICE_FACTS, lang="ar")
    assert d.source == "abstain"
    assert d.reply == SAFE_ABSTAIN_REPLY["ar"]
    assert verify_reply(d.reply, {}).ok  # abstain text carries no claims


# ---------------------------------------------------------------- responder integration


def test_responder_blocks_hallucinated_llm_price(tmp_path: Path) -> None:
    r = _responder(tmp_path, "Red Velvet is only 15 JOD and delivery is free of charge, confirmed!")
    reply = r._generate_reply(
        purpose="price",
        raw_customer_text="how much is red velvet?",
        verified_facts=PRICE_FACTS,
        fallback_reply="Red Velvet Cake: 28.00 JOD",
    )
    assert reply == "Red Velvet Cake: 28.00 JOD"
    assert r.last_verification is not None and r.last_verification.source == "fallback"


def test_responder_passes_grounded_llm_reply(tmp_path: Path) -> None:
    r = _responder(tmp_path, "Our Red Velvet Cake is 28 JOD.")
    reply = r._generate_reply(
        purpose="price",
        raw_customer_text="how much is red velvet?",
        verified_facts=PRICE_FACTS,
        fallback_reply="Red Velvet Cake: 28.00 JOD",
    )
    assert reply == "Our Red Velvet Cake is 28 JOD."
    assert r.last_verification is not None and r.last_verification.source == "candidate"


_PRICE_IN_TEXT = re.compile(r"\d+(?:\.\d+)?\s*(?:[–-]\s*\d+(?:\.\d+)?\s*)?(?:JOD|د\.أ|دينار)")


@pytest.mark.parametrize("question", ["what do you have and how much?", "شو عندكم وبكم؟"])
def test_fast_inquiry_fallback_has_no_hardcoded_prices(tmp_path: Path, question: str) -> None:
    r = _responder(tmp_path, None)
    r.sandbase.available = False  # type: ignore[attr-defined]
    reply = r.format_fast_inquiry_reply(question, [], [])
    assert not _PRICE_IN_TEXT.search(reply), reply


def test_fast_inquiry_delivery_fees_come_only_from_zone_table(tmp_path: Path) -> None:
    r = _responder(tmp_path, None)
    r.sandbase.available = False  # type: ignore[attr-defined]
    zones = [
        DeliveryZone(zone_id="z1", name_ar="عبدون", name_en="Abdoun", fee_jod=3.5),
        DeliveryZone(zone_id="z2", name_ar="ماركا", name_en="Marka", fee_jod=9.0, available=False),
    ]
    reply = r.format_fast_inquiry_reply("delivery prices?", [], [], supported_zones=zones)
    assert "Abdoun 3.50 JOD" in reply
    assert "Marka" not in reply
    assert r.last_verification is not None and r.last_verification.source == "fallback"


# ---------------------------------------------------------------- graph-level grounding gate


def _gate(facts: list[dict[str, Any]]) -> Any:
    return SimpleNamespace(ledger=SimpleNamespace(get_facts_for_plan=lambda _pid: facts))


def test_grounded_reply_never_returns_failed_fallback() -> None:
    facts = [{"value": 28.0}]
    out = MicroCraftNodes._grounded_reply(_gate(facts), "Cake: 30 JOD", "Cake: 31 JOD", "plan-x")  # type: ignore[arg-type]
    assert out == SAFE_ABSTAIN_REPLY["en"]


def test_grounded_reply_same_text_fallback_abstains() -> None:
    """Inquiry path passes reply_raw as both reply and fallback — must still fail closed."""
    out = MicroCraftNodes._grounded_reply(
        _gate([]), "• كنافة: 15.00 د.أ", "• كنافة: 15.00 د.أ", "plan-y"
    )  # type: ignore[arg-type]
    assert out == SAFE_ABSTAIN_REPLY["ar"]


def test_grounded_reply_uses_verified_fallback_and_passes_good_reply() -> None:
    facts = [{"value": 28.0}]
    gate = _gate(facts)
    assert (
        MicroCraftNodes._grounded_reply(gate, "Cake: 30 JOD", "Cake: 28 JOD", "p") == "Cake: 28 JOD"
    )  # type: ignore[arg-type]
    assert MicroCraftNodes._grounded_reply(gate, "Cake: 28.00 JOD", "x", "p") == "Cake: 28.00 JOD"  # type: ignore[arg-type]
