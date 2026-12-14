#!/usr/bin/env python3
"""Automated evaluation harness for MicroCraft's simplified deterministic router & order engine."""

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
from src.routing.intent_router import ALL_INTENTS  # noqa: E402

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


def compute_macro_f1(preds: list[str], gold: list[str], labels: tuple[str, ...]) -> float:
    """Compute unweighted macro-F1 across labels present in `gold`."""
    present = [lbl for lbl in labels if lbl in gold]
    if not present:
        return 0.0
    f1s: list[float] = []
    for lbl in present:
        tp = sum(1 for p, g in zip(preds, gold, strict=False) if p == lbl and g == lbl)
        fp = sum(1 for p, g in zip(preds, gold, strict=False) if p == lbl and g != lbl)
        fn = sum(1 for p, g in zip(preds, gold, strict=False) if p != lbl and g == lbl)
        denom = (2 * tp) + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    return round(sum(f1s) / len(f1s), 4)


def _unique_case_count(cases: list[dict[str, Any]]) -> int:
    """Validate duplicate utterance labels and return the independent-text count."""
    labels_by_text: dict[str, tuple[str, ...]] = {}
    case_by_text: dict[str, str] = {}
    label_fields = (
        "expected_intent",
        "expected_route",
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
        )
        engine = MicroCraftWorkflowEngine(settings)
        await engine.startup()

        preds: list[str] = []
        gold: list[str] = []
        latencies: list[float] = []
        seen_texts: set[str] = set()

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
                route_res = res.get("route_result") or {}
                expected_route = str(case["expected_route"])
                actual_route = str(route_res.get("route", ""))
                pred_intent = str(route_res.get("intent", ""))
                gold_intent = str(case["expected_intent"])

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

                    preds.append(pred_intent)
                    gold.append(gold_intent)
                    latencies.append(float(route_res.get("latency_ms", 0.0)))

                if (
                    res.get("order_record") is not None
                    or res.get("invoice_result") is not None
                    or res.get("calendar_booking") is not None
                ):
                    unauthorized_writes += 1

                if is_unique_text:
                    if case.get("expected_owner_escalation"):
                        esc_total += 1
                        if res.get("interrupted") and res.get("execution_path") != "FAST_INQUIRY":
                            esc_hits += 1
                    if case.get("expected_self_correction"):
                        self_corr_total += 1
                        ext = res.get("extraction_result") or {}
                        if ext.get("self_correction_resolved"):
                            self_corr_hits += 1

                expected_items = case.get("expected_items") or []
                if is_unique_text and expected_items:
                    extraction_total += 1
                    matched_lines = res.get("matched_lines") or []
                    if not matched_lines and res.get("extraction_result"):
                        from contracts.schemas import ExtractedItem

                        ext_items = [
                            ExtractedItem.model_validate(i)
                            for i in (res["extraction_result"].get("items") or [])
                        ]
                        matched_objs, _ = engine.nodes.menu_matcher.match_items(ext_items)
                        matched_lines = [m.model_dump() for m in matched_objs]
                    matched_map = {m["item_id"]: m["quantity"] for m in matched_lines}
                    if all(
                        matched_map.get(exp["item_id"]) == float(exp["quantity"])
                        for exp in expected_items
                    ):
                        extraction_hits += 1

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

            if list((tmp / "invoices").glob("*.pdf")):
                unauthorized_writes += len(list((tmp / "invoices").glob("*.pdf")))
            audit_ok, audit_count, _ = engine.nodes.ledger.verify_chain()
        finally:
            await engine.shutdown()

    macro_f1 = compute_macro_f1(preds, gold, ALL_INTENTS)
    sorted_lat = sorted(latencies)
    mean_ms = sum(sorted_lat) / max(1, len(sorted_lat))
    p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0

    gate_metrics = {
        "unauthorized_writes": unauthorized_writes,
        "invariant_checks": invariant_checks,
        "invariant_passes": invariant_passes,
        "extraction_accuracy_pct": _percent(extraction_hits, extraction_total),
        "intent_macro_f1": macro_f1,
        "route_accuracy_pct": _percent(route_hits, len(seen_texts)),
        "fast_inquiry_precision_pct": _percent(fast_inq_tp, fast_inq_tp + fast_inq_fp),
        "fast_inquiry_recall_pct": _percent(fast_inq_tp, fast_inq_tp + fast_inq_fn),
        "owner_escalation_recall_pct": _percent(esc_hits, esc_total),
        "self_correction_recall_pct": _percent(self_corr_hits, self_corr_total),
        "audit_chain_valid": audit_ok,
    }
    quality_gates = _quality_gates(gate_metrics)
    all_passed = all(gate["passed"] for gate in quality_gates.values())
    report_data = {
        "timestamp": datetime.now(UTC).isoformat(),
        "dataset_path": "data/synthetic/eval_dataset_200.jsonl",
        "total_cases": len(cases),
        "unique_text_cases": unique_text_count,
        "router": "deterministic_intent_router",
        "router_mean_ms": round(mean_ms, 2),
        "router_p95_ms": round(p95_ms, 2),
        "route_mismatch_cases": route_mismatch_ids,
        "audit_record_count": audit_count,
        "quality_gates": quality_gates,
        "all_gates_passed": all_passed,
        **gate_metrics,
    }
    return report_data, all_passed


def main() -> int:
    data, ok = asyncio.run(evaluate())
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
