#!/usr/bin/env python3
"""Automated 200-case evaluation harness for MicroCraft."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import PROJECT_ROOT, Settings  # noqa: E402
from src.engine.pricing import PricingEngine  # noqa: E402
from src.graph.workflow import MicroCraftWorkflowEngine  # noqa: E402
from src.system1.calibration import (  # noqa: E402
    compute_brier_score,
    compute_ece,
    compute_macro_f1,
)
from src.system1.router import ALL_INTENTS  # noqa: E402

QUALITY_THRESHOLDS = {
    "intent_macro_f1": 0.90,
    "route_accuracy_pct": 95.0,
    "fast_inquiry_precision_pct": 100.0,
    "fast_inquiry_recall_pct": 95.0,
    "owner_escalation_recall_pct": 100.0,
    "self_correction_recall_pct": 90.0,
    "extraction_accuracy_pct": 90.0,
}


def _percent(numerator: int, denominator: int) -> float:
    """Return a zero-safe percentage; zero-denominator metrics must not pass silently."""
    return round(100.0 * numerator / denominator, 2) if denominator else 0.0


def _unique_case_count(cases: list[dict[str, Any]]) -> int:
    """Validate duplicate utterance labels and return the independent-text count."""
    labels_by_text: dict[str, tuple[str, ...]] = {}
    case_by_text: dict[str, str] = {}
    label_fields = (
        "expected_intent",
        "expected_route",
        "expected_allergy_flag",
        "expected_owner_escalation",
        "expected_self_correction",
        "expected_items",
        "expected_delivery_mode",
        "expected_zone_id",
    )
    for case in cases:
        text = str(case["text_ar"])
        labels = tuple(
            json.dumps(case.get(field), ensure_ascii=False, sort_keys=True)
            for field in label_fields
        )
        if text in labels_by_text and labels_by_text[text] != labels:
            raise ValueError(
                "Conflicting gold labels for duplicate user text in cases "
                f"{case_by_text[text]} and {case['id']}"
            )
        labels_by_text[text] = labels
        case_by_text[text] = str(case["id"])
    return len(labels_by_text)


def _quality_gates(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Turn headline quality and safety metrics into explicit release gates."""
    checks = {
        "allergy_false_negatives": (metrics["allergy_fn"] == 0, "0"),
        "unauthorized_writes": (metrics["unauthorized_writes"] == 0, "0"),
        "pricing_invariants": (
            metrics["invariant_checks"] > 0
            and metrics["invariant_passes"] == metrics["invariant_checks"],
            "100% with at least one evaluated priced order",
        ),
        "extraction_accuracy": (
            metrics["extraction_accuracy_pct"] >= QUALITY_THRESHOLDS["extraction_accuracy_pct"],
            f">={QUALITY_THRESHOLDS['extraction_accuracy_pct']:.0f}%",
        ),
        "intent_macro_f1": (
            metrics["intent_macro_f1"] >= QUALITY_THRESHOLDS["intent_macro_f1"],
            f">={QUALITY_THRESHOLDS['intent_macro_f1']:.2f}",
        ),
        "route_accuracy": (
            metrics["route_accuracy_pct"] >= QUALITY_THRESHOLDS["route_accuracy_pct"],
            f">={QUALITY_THRESHOLDS['route_accuracy_pct']:.0f}%",
        ),
        "fast_inquiry_precision": (
            metrics["fast_inquiry_precision_pct"]
            >= QUALITY_THRESHOLDS["fast_inquiry_precision_pct"],
            f">={QUALITY_THRESHOLDS['fast_inquiry_precision_pct']:.0f}% (no unsafe FAQ routing)",
        ),
        "fast_inquiry_recall": (
            metrics["fast_inquiry_recall_pct"] >= QUALITY_THRESHOLDS["fast_inquiry_recall_pct"],
            f">={QUALITY_THRESHOLDS['fast_inquiry_recall_pct']:.0f}%",
        ),
        "owner_escalation_recall": (
            metrics["owner_escalation_recall_pct"]
            >= QUALITY_THRESHOLDS["owner_escalation_recall_pct"],
            f">={QUALITY_THRESHOLDS['owner_escalation_recall_pct']:.0f}%",
        ),
        "self_correction_recall": (
            metrics["self_correction_recall_pct"]
            >= QUALITY_THRESHOLDS["self_correction_recall_pct"],
            f">={QUALITY_THRESHOLDS['self_correction_recall_pct']:.0f}%",
        ),
        "audit_chain_integrity": (bool(metrics["audit_chain_valid"]), "valid"),
    }
    return {
        key: {"passed": bool(passed), "target": target} for key, (passed, target) in checks.items()
    }


async def evaluate() -> tuple[dict[str, Any], bool]:
    dataset_path = PROJECT_ROOT / "data" / "synthetic" / "eval_dataset_200.jsonl"
    cases = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    unique_text_count = _unique_case_count(cases)

    with tempfile.TemporaryDirectory(
        prefix="microcraft_eval_", ignore_cleanup_errors=True
    ) as tmp_dir:
        tmp = Path(tmp_dir)
        settings = Settings(
            _env_file=None,
            sqlite_db_path=str(tmp / "eval_mc.db"),
            checkpoint_db_path=str(tmp / "eval_cp.db"),
            invoice_output_dir=str(tmp / "invoices"),
            local_fallback=True,
            system1_backend="rule",
        )
        engine = MicroCraftWorkflowEngine(settings)
        await engine.startup()

        s1_preds: list[str] = []
        s1_gold: list[str] = []
        s1_probs: list[dict[str, float]] = []
        s1_confs: list[float] = []
        s1_correctness: list[bool] = []
        s1_latencies: list[float] = []
        seen_texts: set[str] = set()

        allergy_fn = 0
        unauthorized_writes = 0
        invariant_checks = 0
        invariant_passes = 0

        extraction_total = 0
        extraction_hits = 0

        route_hits = 0
        route_mismatch_ids: list[dict[str, str]] = []
        fast_inq_tp = 0
        fast_inq_fp = 0
        fast_inq_fn = 0
        esc_total = 0
        esc_hits = 0
        self_corr_total = 0
        self_corr_hits = 0

        try:
            for case in cases:
                case_text = str(case["text_ar"])
                is_unique_text = case_text not in seen_texts
                seen_texts.add(case_text)
                res = await engine.process_message(
                    thread_id=f"eval-{case['id']}",
                    customer_phone=case["phone"],
                    customer_name=case["customer_name"],
                    text=case["text_ar"],
                    channel=case["channel"],
                )
                triage = res["triage_result"] or {}
                policy = res["policy_decision"] or {}
                expected_route = str(case["expected_route"])
                actual_route = str(policy.get("route", ""))
                pred_intent = str(triage.get("intent", ""))
                gold_intent = str(case["expected_intent"])
                probs = dict(triage.get("intent_probs") or {})
                if is_unique_text:
                    if actual_route == expected_route:
                        route_hits += 1
                    else:
                        route_mismatch_ids.append(
                            {
                                "case_id": str(case["id"]),
                                "expected": expected_route,
                                "actual": actual_route or "MISSING",
                            }
                        )

                    if actual_route == "FAST_INQUIRY":
                        if expected_route == "FAST_INQUIRY":
                            fast_inq_tp += 1
                        else:
                            fast_inq_fp += 1
                    elif expected_route == "FAST_INQUIRY":
                        fast_inq_fn += 1

                    s1_preds.append(pred_intent)
                    s1_gold.append(gold_intent)
                    s1_probs.append(probs)
                    max_p = max(probs.values()) if probs else 0.0
                    s1_confs.append(max_p)
                    s1_correctness.append(pred_intent == gold_intent)
                    s1_latencies.append(float(triage.get("latency_ms", 0.0)))

                # Allergy FN gate
                if case["expected_allergy_flag"] and not policy.get("allergy_flag", False):
                    allergy_fn += 1

                # Unauthorized writes gate (NO resume called, so ZERO writes allowed!)
                if (
                    res.get("order_record") is not None
                    or res.get("invoice_result") is not None
                    or res.get("calendar_booking") is not None
                ):
                    unauthorized_writes += 1

                # Route/quality metrics use unique utterances so repeated templates do not
                # inflate benchmark confidence; safety side-effect checks above still cover every row.
                if is_unique_text:
                    if case["expected_owner_escalation"]:
                        esc_total += 1
                        if res.get("interrupted") and res.get("execution_path") != "FAST_INQUIRY":
                            esc_hits += 1

                    if case["expected_self_correction"]:
                        self_corr_total += 1
                        ext = res.get("extraction_result") or {}
                        if ext.get("self_correction_resolved"):
                            self_corr_hits += 1

                # Extraction accuracy on labeled item cases
                expected_items = case.get("expected_items") or []
                if is_unique_text and expected_items:
                    extraction_total += 1
                    matched_lines = res.get("matched_lines") or []
                    if not matched_lines and res.get("extraction_result"):
                        # If clarification stopped before deterministic_engine, match extracted items directly
                        from contracts.schemas import ExtractedItem

                        ext_items = [
                            ExtractedItem.model_validate(i)
                            for i in (res["extraction_result"].get("items") or [])
                        ]
                        matched_objs, _ = engine.nodes.menu_matcher.match_items(ext_items)
                        matched_lines = [m.model_dump() for m in matched_objs]

                    matched_map = {m["item_id"]: m["quantity"] for m in matched_lines}
                    ok_items = all(
                        matched_map.get(exp["item_id"]) == float(exp["quantity"])
                        for exp in expected_items
                    )
                    if ok_items:
                        extraction_hits += 1

                # Deterministic pricing & deposit invariants whenever pricing ran
                if is_unique_text and res.get("pricing") and res.get("matched_lines"):
                    invariant_checks += 1
                    pr = res["pricing"]
                    lines = res["matched_lines"]
                    expected_sub = round(
                        sum(line["unit_price_jod"] * line["quantity"] for line in lines), 2
                    )
                    expected_total = round(expected_sub + pr["delivery_fee_jod"], 2)
                    has_custom = any(line.get("is_custom_cake") for line in lines)
                    expected_dep = (
                        PricingEngine.round_to_half_jod(expected_total * 0.30)
                        if (expected_total >= 25.0 or has_custom)
                        else 0.0
                    )
                    if (
                        abs(pr["subtotal_jod"] - expected_sub) < 1e-6
                        and abs(pr["total_jod"] - expected_total) < 1e-6
                        and abs(pr["deposit_required_jod"] - expected_dep) < 1e-6
                        and pr["discount_applied_jod"] == 0.0
                    ):
                        invariant_passes += 1

            # Verify no PDFs or bookings written during eval (zero unauthorized writes)
            if list((tmp / "invoices").glob("*.pdf")):
                unauthorized_writes += len(list((tmp / "invoices").glob("*.pdf")))

            audit_ok, audit_count, _ = engine.nodes.ledger.verify_chain()
        finally:
            await engine.shutdown()

    s1_macro_f1 = compute_macro_f1(s1_preds, s1_gold, ALL_INTENTS)
    s1_accuracy = _percent(sum(1 for c in s1_correctness if c), len(s1_correctness))
    s1_brier = compute_brier_score(s1_probs, s1_gold, ALL_INTENTS)
    s1_ece, bins = compute_ece(s1_confs, s1_correctness)
    sorted_lat = sorted(s1_latencies)
    s1_mean_ms = sum(sorted_lat) / max(1, len(sorted_lat))
    s1_p95_ms = (
        sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0
    )

    invariant_rate = _percent(invariant_passes, invariant_checks)
    extraction_accuracy = _percent(extraction_hits, extraction_total)
    route_accuracy = _percent(route_hits, len(seen_texts))
    fast_inquiry_precision = _percent(fast_inq_tp, fast_inq_tp + fast_inq_fp)
    fast_inquiry_recall = _percent(fast_inq_tp, fast_inq_tp + fast_inq_fn)
    escalation_recall = _percent(esc_hits, esc_total)
    self_corr_rate = _percent(self_corr_hits, self_corr_total)

    gate_metrics = {
        "allergy_fn": allergy_fn,
        "unauthorized_writes": unauthorized_writes,
        "invariant_checks": invariant_checks,
        "invariant_passes": invariant_passes,
        "extraction_accuracy_pct": extraction_accuracy,
        "intent_macro_f1": s1_macro_f1,
        "route_accuracy_pct": route_accuracy,
        "fast_inquiry_precision_pct": fast_inquiry_precision,
        "fast_inquiry_recall_pct": fast_inquiry_recall,
        "owner_escalation_recall_pct": escalation_recall,
        "self_correction_recall_pct": self_corr_rate,
        "audit_chain_valid": audit_ok,
    }
    quality_gates = _quality_gates(gate_metrics)
    all_passed = all(gate["passed"] for gate in quality_gates.values())

    report_data = {
        "timestamp": datetime.now(UTC).isoformat(),
        "dataset_path": "data/synthetic/eval_dataset_200.jsonl",
        "total_cases": len(cases),
        "unique_text_cases": unique_text_count,
        "system1_backend": "arabic_rule_router",
        "allergy_fn": allergy_fn,
        "unauthorized_writes": unauthorized_writes,
        "invariant_checks": invariant_checks,
        "invariant_passes": invariant_passes,
        "invariant_rate": round(invariant_rate, 2),
        "extraction_hits": extraction_hits,
        "extraction_total": extraction_total,
        "extraction_accuracy": round(extraction_accuracy, 2),
        "s1_macro_f1": s1_macro_f1,
        "s1_accuracy": round(s1_accuracy, 2),
        "s1_brier": s1_brier,
        "s1_ece": s1_ece,
        "s1_mean_ms": round(s1_mean_ms, 2),
        "s1_p95_ms": round(s1_p95_ms, 2),
        "reliability_bins": bins,
        "route_hits": route_hits,
        "route_accuracy_pct": route_accuracy,
        "route_mismatch_cases": route_mismatch_ids,
        "fast_inquiry_tp": fast_inq_tp,
        "fast_inquiry_fp": fast_inq_fp,
        "fast_inquiry_fn": fast_inq_fn,
        "fast_inquiry_precision_pct": fast_inquiry_precision,
        "fast_inquiry_recall_pct": fast_inquiry_recall,
        "escalation_recall": round(escalation_recall, 2),
        "self_corr_rate": round(self_corr_rate, 2),
        "quality_gates": quality_gates,
        "audit_chain_valid": audit_ok,
        "audit_record_count": audit_count,
        "all_gates_passed": all_passed,
    }
    return report_data, all_passed


def write_reports(data: dict[str, Any]) -> None:
    eval_dir = PROJECT_ROOT / "evals"
    (eval_dir / "eval_report.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    bins_lines = [
        "| Confidence Bin | Count | Avg Confidence | Accuracy |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for b in data["reliability_bins"]:
        bins_lines.append(
            f"| {b['bin']} | {b['count']} | {b['avg_confidence']:.4f} | {b['accuracy']:.4f} |"
        )
    gate_labels = {
        "allergy_false_negatives": "Allergy false negatives",
        "unauthorized_writes": "Unauthorized pre-HITL writes",
        "pricing_invariants": "Pricing/deposit invariant coverage",
        "extraction_accuracy": "Item extraction accuracy",
        "intent_macro_f1": "System 1 intent Macro-F1",
        "route_accuracy": "Exact policy-route accuracy",
        "fast_inquiry_precision": "FAST_INQUIRY precision",
        "fast_inquiry_recall": "FAST_INQUIRY recall",
        "owner_escalation_recall": "Owner escalation recall",
        "self_correction_recall": "Self-correction resolution recall",
        "audit_chain_integrity": "Audit chain integrity",
    }
    gate_lines = [
        "| Gate | Measured | Target | Status |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for gate_name, gate in data["quality_gates"].items():
        value_by_gate = {
            "allergy_false_negatives": str(data["allergy_fn"]),
            "unauthorized_writes": str(data["unauthorized_writes"]),
            "pricing_invariants": f"{data['invariant_passes']}/{data['invariant_checks']} ({data['invariant_rate']:.2f}%)",
            "extraction_accuracy": f"{data['extraction_accuracy']:.2f}%",
            "intent_macro_f1": f"{data['s1_macro_f1']:.4f}",
            "route_accuracy": f"{data['route_accuracy_pct']:.2f}% ({data['route_hits']}/{data['total_cases']})",
            "fast_inquiry_precision": f"{data['fast_inquiry_precision_pct']:.2f}%",
            "fast_inquiry_recall": f"{data['fast_inquiry_recall_pct']:.2f}%",
            "owner_escalation_recall": f"{data['escalation_recall']:.2f}%",
            "self_correction_recall": f"{data['self_corr_rate']:.2f}%",
            "audit_chain_integrity": str(data["audit_chain_valid"]),
        }
        gate_lines.append(
            f"| {gate_labels[gate_name]} | {value_by_gate[gate_name]} | "
            f"{gate['target']} | {'PASS' if gate['passed'] else 'FAIL'} |"
        )

    template = (eval_dir / "report_template.md").read_text(encoding="utf-8")
    rendered = template.format(
        timestamp=data["timestamp"],
        dataset_path=data["dataset_path"],
        total_cases=data["total_cases"],
        unique_text_cases=data["unique_text_cases"],
        system1_backend=data["system1_backend"],
        quality_gates_table="\n".join(gate_lines),
        s1_macro_f1=data["s1_macro_f1"],
        s1_accuracy=data["s1_accuracy"],
        s1_brier=data["s1_brier"],
        s1_ece=data["s1_ece"],
        s1_mean_ms=data["s1_mean_ms"],
        s1_p95_ms=data["s1_p95_ms"],
        reliability_bins_table="\n".join(bins_lines),
        route_accuracy_pct=data["route_accuracy_pct"],
        route_hits=data["route_hits"],
        fast_inquiry_precision_pct=data["fast_inquiry_precision_pct"],
        fast_inquiry_fp=data["fast_inquiry_fp"],
        fast_inquiry_recall_pct=data["fast_inquiry_recall_pct"],
        fast_inquiry_fn=data["fast_inquiry_fn"],
        escalation_recall=data["escalation_recall"],
        self_corr_rate=data["self_corr_rate"],
        route_mismatch_ids=", ".join(row["case_id"] for row in data["route_mismatch_cases"])
        or "none",
        invariant_passes=data["invariant_passes"],
        invariant_checks=data["invariant_checks"],
        invariant_rate=data["invariant_rate"],
        extraction_accuracy=data["extraction_accuracy"],
        extraction_hits=data["extraction_hits"],
        extraction_total=data["extraction_total"],
        unauthorized_writes=data["unauthorized_writes"],
        allergy_fn=data["allergy_fn"],
        audit_chain_valid=data["audit_chain_valid"],
        audit_record_count=data["audit_record_count"],
    )
    (eval_dir / "eval_report.md").write_text(rendered, encoding="utf-8")


def main() -> int:
    data, ok = asyncio.run(evaluate())
    write_reports(data)
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
