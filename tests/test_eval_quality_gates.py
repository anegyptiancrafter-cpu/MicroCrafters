"""Release-gate unit tests for the offline routing and safety benchmark."""

from __future__ import annotations

import pytest

from evals.run_eval import _percent, _quality_gates, _unique_case_count


def _metrics(**overrides: object) -> dict[str, object]:
    metrics: dict[str, object] = {
        "allergy_fn": 0,
        "unauthorized_writes": 0,
        "invariant_checks": 10,
        "invariant_passes": 10,
        "extraction_accuracy_pct": 100.0,
        "intent_macro_f1": 0.97,
        "route_accuracy_pct": 99.0,
        "fast_inquiry_precision_pct": 100.0,
        "fast_inquiry_recall_pct": 100.0,
        "owner_escalation_recall_pct": 100.0,
        "self_correction_recall_pct": 100.0,
        "audit_chain_valid": True,
    }
    metrics.update(overrides)
    return metrics


def test_percent_does_not_treat_missing_evaluation_coverage_as_success() -> None:
    assert _percent(0, 0) == 0.0
    assert _percent(3, 4) == 75.0


def test_duplicate_utterances_are_counted_once_and_conflicting_labels_rejected() -> None:
    first = {
        "id": "case-1",
        "text_ar": "قديش التوصيل لعبدون؟",
        "expected_intent": "price_or_delivery_inquiry",
        "expected_route": "FAST_INQUIRY",
        "expected_allergy_flag": False,
        "expected_owner_escalation": False,
        "expected_self_correction": False,
        "expected_items": [],
        "expected_delivery_mode": "unknown",
        "expected_zone_id": None,
    }
    repeated = {**first, "id": "case-2"}
    assert _unique_case_count([first, repeated]) == 1

    repeated["expected_route"] = "CHITCHAT_REPLY"
    with pytest.raises(ValueError, match="Conflicting gold labels"):
        _unique_case_count([first, repeated])


def test_all_quality_gates_pass_when_metrics_meet_thresholds() -> None:
    gates = _quality_gates(_metrics())
    assert gates
    assert all(gate["passed"] for gate in gates.values())


def test_quality_gates_fail_closed_on_unsafe_route_and_missing_invariant_coverage() -> None:
    gates = _quality_gates(
        _metrics(
            fast_inquiry_precision_pct=99.0,
            invariant_checks=0,
            invariant_passes=0,
            audit_chain_valid=False,
        )
    )
    assert not gates["fast_inquiry_precision"]["passed"]
    assert not gates["pricing_invariants"]["passed"]
    assert not gates["audit_chain_integrity"]["passed"]
    assert not all(gate["passed"] for gate in gates.values())
