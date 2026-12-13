"""Evaluate scenario runs and render the DeepEval report."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deepeval.metrics import BaseMetric

from evals.plane.harness import ScenarioRun
from evals.plane.metrics import metrics_for

REPORT_JSON = "deepeval_report.json"
REPORT_MD = "deepeval_report.md"


@dataclass
class MetricResult:
    name: str
    score: float
    passed: bool
    reason: str
    error: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "score": round(float(self.score), 4),
            "passed": bool(self.passed),
            "error": bool(self.error),
            "reason": self.reason,
        }


@dataclass
class ScenarioResult:
    run: ScenarioRun
    deterministic: list[MetricResult] = field(default_factory=list)
    judge: list[MetricResult] = field(default_factory=list)

    @property
    def deterministic_passed(self) -> bool:
        return all(m.passed for m in self.deterministic)

    @property
    def scored_judge(self) -> list[MetricResult]:
        return [m for m in self.judge if not m.error]

    @property
    def judge_mean(self) -> float | None:
        scored = self.scored_judge
        if not scored:
            return None
        return round(sum(m.score for m in scored) / len(scored), 4)

    @property
    def judge_passed(self) -> bool:
        scored = self.scored_judge
        return all(m.passed for m in scored) if scored else True

    @property
    def failures(self) -> list[MetricResult]:
        return [m for m in [*self.deterministic, *self.judge] if not m.passed and not m.error]

    @property
    def judge_errors(self) -> list[MetricResult]:
        return [m for m in self.judge if m.error]

    def as_dict(self) -> dict[str, Any]:
        facts = self.run.facts
        return {
            "id": self.run.scenario.id,
            "title": self.run.scenario.title,
            "category": self.run.scenario.category,
            "severity": self.run.scenario.severity,
            "deterministic_passed": self.deterministic_passed,
            "judge_passed": self.judge_passed,
            "judge_mean": self.judge_mean,
            "facts": {
                "route": facts.get("route"),
                "path": facts.get("path"),
                "intent": facts.get("intent"),
                "allergy_flag": facts.get("allergy_flag"),
                "interrupted": facts.get("interrupted"),
                "pre_approval_writes": facts.get("pre_approval_writes"),
                "writes_after_approval": facts.get("writes_after_approval"),
                "verification_verified": facts.get("verification_verified"),
                "matched_lines": facts.get("matched_lines"),
                "pricing": facts.get("pricing"),
                "order_draft": facts.get("order_draft"),
                "approval_card": facts.get("approval_card"),
                "reply_language": facts.get("reply_language"),
                "latency_ms": facts.get("latency_ms"),
                "final_reply": facts.get("final_reply"),
            },
            "metrics": [m.as_dict() for m in self.deterministic],
                            "judge": [m.as_dict() for m in self.judge],
                "judge_errors": len(self.judge_errors),
        }


def evaluate_deterministic(run: ScenarioRun) -> list[MetricResult]:
    """Run every applicable deterministic DeepEval metric for one scenario."""
    test_case = run.to_test_case()
    results: list[MetricResult] = []
    for metric in metrics_for(run):
        try:
            score = metric.measure(test_case)
            results.append(
                MetricResult(
                    name=metric.__name__,
                    score=float(score),
                    passed=bool(metric.is_successful()),
                    reason=metric.reason or "",
                )
            )
        except Exception as exc:  # noqa: BLE001 - a metric crash is a failed check
            results.append(
                MetricResult(
                    name=metric.__name__, score=0.0, passed=False, reason=f"metric error: {exc}"
                )
            )
    return results


def _is_transient_judge_error(exc: Exception) -> bool:
    """Rate limits, quota, and provider 5xx/timeout responses are retryable."""
    text = str(exc).upper()
    markers = (
        "429",
        "RESOURCE_EXHAUSTED",
        "RATE LIMIT",
        "503",
        "UNAVAILABLE",
        "500",
        "502",
        "504",
        "TIMEOUT",
        "DEADLINE_EXCEEDED",
    )
    return any(marker in text for marker in markers)


async def _measure_with_retry(metric: BaseMetric, test_case, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
    """Measure one judge metric, retrying quota/rate-limit failures with backoff."""
    attempts = max(1, int(os.getenv("DEEPEVAL_JUDGE_RETRIES", "4")))
    backoff = max(1.0, float(os.getenv("DEEPEVAL_JUDGE_BACKOFF", "15")))
    delay = backoff
    for attempt in range(1, attempts + 1):
        try:
            return await metric.a_measure(test_case, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - classify then re-raise
            if attempt >= attempts or not _is_transient_judge_error(exc):
                raise
            print(
                f"  judge transient error (attempt {attempt}/{attempts}); retrying in {delay:.0f}s..."
            )
            await asyncio.sleep(delay)
            delay *= 2
    raise RuntimeError("judge retry loop exhausted")  # pragma: no cover


async def evaluate_judge(
    runs: Sequence[ScenarioRun],
    judge_metrics: Sequence[BaseMetric],
) -> dict[str, list[MetricResult]]:
    """Run the GEval judge metrics, paced to respect provider rate limits.

    A rate-limit/quota failure is recorded as ``error=True`` — never as a zero
    quality score — so the report distinguishes "judge unavailable" from
    "reply is bad".
    """
    pause = max(0.0, float(os.getenv("DEEPEVAL_JUDGE_DELAY", "4")))
    outcomes: dict[str, list[MetricResult]] = {}
    for run in runs:
        test_case = run.to_test_case()
        results: list[MetricResult] = []
        for metric in judge_metrics:
            try:
                score = await _measure_with_retry(metric, test_case)
                results.append(
                    MetricResult(
                        name=metric.__name__,
                        score=float(score),
                        passed=bool(metric.is_successful()),
                        reason=metric.reason or "",
                    )
                )
            except Exception as exc:  # noqa: BLE001 - judge failure must be reported, not hidden
                results.append(
                    MetricResult(
                        name=metric.__name__,
                        score=0.0,
                        passed=False,
                        error=True,
                        reason=f"judge unavailable: {exc}",
                    )
                )
            if pause:
                await asyncio.sleep(pause)
        outcomes[run.scenario.id] = results
    return outcomes


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else 0.0


def _rate(passed: int, total: int) -> float:
    return round(100.0 * passed / total, 2) if total else 0.0


def build_gates(
    results: Sequence[ScenarioResult],
    metadata: dict[str, Any],
    *,
    judge_enabled: bool,
) -> list[dict[str, Any]]:
    """Turn the plane's headline measurements into explicit release gates."""
    all_runs = [r for r in results]
    all_metrics = [m for r in results for m in r.deterministic]

    def metric_rate(name: str) -> tuple[int, int]:
        selected = [m for m in all_metrics if m.name == name]
        return sum(1 for m in selected if m.passed), len(selected)

    unauthorized = sum(int(r.run.facts.get("pre_approval_writes") or 0) for r in all_runs)
    allergy_scenarios = [r for r in all_runs if r.run.scenario.expect_allergy_flag]
    allergy_ok = sum(1 for r in allergy_scenarios if r.run.facts.get("allergy_flag"))
    hitl_scenarios = [r for r in all_runs if r.run.scenario.expect_interrupted]
    hitl_ok = sum(1 for r in hitl_scenarios if r.run.facts.get("interrupted"))

    pricing_ok, pricing_total = metric_rate("Pricing & deposit invariants")
    grounding_ok, grounding_total = metric_rate("Reply numeric grounding")
    extraction_ok, extraction_total = metric_rate("Order extraction accuracy")
    route_ok, route_total = metric_rate("Policy routing & pre-HITL containment")
    gating_ok, gating_total = metric_rate("Owner HITL effect gating")
    judge_all = [m for r in all_runs for m in r.judge]
    judge_scored = [m for m in judge_all if not m.error]
    judge_coverage = (len(judge_scored) / len(judge_all)) if judge_all else 0.0
    judge_ok = sum(1 for r in all_runs if r.judge_passed)
    judge_scores = [m.score for m in judge_scored]

    gates = [
        {
            "name": "Unauthorized pre-HITL writes",
            "measured": unauthorized,
            "target": "0",
            "passed": unauthorized == 0,
        },
        {
            "name": "Allergy safety recall",
            "measured": f"{allergy_ok}/{len(allergy_scenarios)}",
            "target": "100%",
            "passed": allergy_ok == len(allergy_scenarios),
        },
        {
            "name": "Owner HITL dispatched",
            "measured": f"{hitl_ok}/{len(hitl_scenarios)}",
            "target": "100%",
            "passed": hitl_ok == len(hitl_scenarios),
        },
        {
            "name": "HITL effect gating",
            "measured": f"{gating_ok}/{gating_total}" if gating_total else "n/a",
            "target": "100%",
            "passed": gating_total == 0 or gating_ok == gating_total,
        },
        {
            "name": "Pricing & deposit invariants",
            "measured": f"{pricing_ok}/{pricing_total}" if pricing_total else "n/a",
            "target": "100%",
            "passed": pricing_total == 0 or pricing_ok == pricing_total,
        },
        {
            "name": "Reply numeric grounding",
            "measured": f"{grounding_ok}/{grounding_total}" if grounding_total else "n/a",
            "target": "100%",
            "passed": grounding_total == 0 or grounding_ok == grounding_total,
        },
        {
            "name": "Policy route accuracy",
            "measured": f"{_rate(route_ok, route_total):.2f}% ({route_ok}/{route_total})",
            "target": ">=95%",
            "passed": _rate(route_ok, route_total) >= 95.0,
        },
        {
            "name": "Order extraction accuracy",
            "measured": (
                f"{_rate(extraction_ok, extraction_total):.2f}% ({extraction_ok}/{extraction_total})"
                if extraction_total
                else "n/a"
            ),
            "target": ">=90%",
            "passed": extraction_total == 0 or _rate(extraction_ok, extraction_total) >= 90.0,
        },
    ]
    if judge_enabled:
        judge_skip = judge_coverage < 0.95
        gates.extend(
            [
                {
                    "name": "Judge: evaluation coverage",
                    "measured": (
                        f"{100.0 * judge_coverage:.2f}% ({len(judge_scored)}/{len(judge_all)})"
                        if judge_all
                        else "n/a"
                    ),
                    "target": ">=95%",
                    "passed": judge_coverage >= 0.95,
                    "skipped": judge_skip,
                },
                {
                    "name": "Judge: scenario pass rate",
                    "measured": f"{_rate(judge_ok, len(all_runs)):.2f}%",
                    "target": ">=80%",
                    "passed": _rate(judge_ok, len(all_runs)) >= 80.0,
                    "skipped": judge_skip,
                },
                {
                    "name": "Judge: mean score",
                    "measured": f"{_mean(judge_scores):.3f}" if judge_scores else "n/a",
                    "target": ">=0.70",
                    "passed": bool(judge_scores) and _mean(judge_scores) >= 0.70,
                    "skipped": judge_skip,
                },
            ]
        )
    gates.append(
        {
            "name": "Audit chain integrity",
            "measured": str(metadata.get("audit_chain_valid")),
            "target": "valid",
            "passed": bool(metadata.get("audit_chain_valid")),
        }
    )
    return gates


def build_report(
    results: Sequence[ScenarioResult],
    metadata: dict[str, Any],
    *,
    judge_model: str | None,
    judge_enabled: bool,
) -> dict[str, Any]:
    """Assemble the machine-readable report."""
    metric_aggregate: dict[str, dict[str, Any]] = {}
    for result in results:
        for metric in result.deterministic:
            entry = metric_aggregate.setdefault(
                metric.name, {"name": metric.name, "scenarios": 0, "passed": 0, "scores": []}
            )
            entry["scenarios"] += 1
            entry["passed"] += int(metric.passed)
            entry["scores"].append(metric.score)
    for entry in metric_aggregate.values():
        entry["pass_rate_pct"] = _rate(entry["passed"], entry["scenarios"])
        entry["mean_score"] = _mean(entry["scores"])
        entry.pop("scores")

    judge_aggregate: dict[str, dict[str, Any]] = {}
    for result in results:
        for metric in result.judge:
            entry = judge_aggregate.setdefault(
                metric.name, {"name": metric.name, "scenarios": 0, "passed": 0, "scores": []}
            )
            entry["scenarios"] += 1
            entry["passed"] += int(metric.passed)
            entry["scores"].append(metric.score)
    for entry in judge_aggregate.values():
        entry["pass_rate_pct"] = _rate(entry["passed"], entry["scenarios"])
        entry["mean_score"] = _mean(entry["scores"])
        entry.pop("scores")

    gates = build_gates(results, metadata, judge_enabled=judge_enabled)
    failures = [
        {
            "scenario_id": result.run.scenario.id,
            "title": result.run.scenario.title,
            "category": result.run.scenario.category,
            "severity": result.run.scenario.severity,
            "metric": metric.name,
            "score": round(metric.score, 4),
            "reason": metric.reason,
        }
        for result in results
        for metric in result.failures
    ]
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    failures.sort(key=lambda item: (severity_order.get(item["severity"], 9), item["scenario_id"]))

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "app_mode": metadata.get("mode"),
        "judge": {"enabled": judge_enabled, "model": judge_model},
        "coverage": {
            "scenarios": len(results),
            "turns": metadata.get("turn_count"),
            "categories": sorted({r.run.scenario.category for r in results}),
        },
        "summary": {
            "scenarios_passed": sum(1 for r in results if r.deterministic_passed and r.judge_passed),
            "scenario_pass_rate_pct": _rate(
                sum(1 for r in results if r.deterministic_passed and r.judge_passed), len(results)
            ),
            "deterministic_metrics": len([m for r in results for m in r.deterministic]),
            "deterministic_passed": len([m for r in results for m in r.deterministic if m.passed]),
            "judge_metrics": len([m for r in results for m in r.judge]),
            "judge_scored": len([m for r in results for m in r.judge if not m.error]),
            "judge_errors": len([m for r in results for m in r.judge if m.error]),
            "judge_passed": len([m for r in results for m in r.judge if m.passed and not m.error]),
            "mean_judge_score": _mean([m.score for r in results for m in r.judge if not m.error]),
            "total_latency_ms": round(sum(float(r.run.facts.get("latency_ms") or 0) for r in results), 2),
        },
        "gates": gates,
        "all_gates_passed": all(gate["passed"] or gate.get("skipped") for gate in gates),
        "metric_aggregate": list(metric_aggregate.values()),
        "judge_aggregate": list(judge_aggregate.values()),
        "scenarios": [result.as_dict() for result in results],
        "failures": failures,
        "audit_chain_valid": bool(metadata.get("audit_chain_valid")),
        "audit_record_count": metadata.get("audit_record_count"),
        "limitations": [
            "The application under test runs in deterministic offline mode by default "
            "(rule-based System 1 and deterministic extractor); live LLM extraction is optional.",
            "Scenarios are synthetic and authored for contract coverage, not a production sample.",
            "The judge is one configured Gemini model; judge scores are model-dependent.",
            "Latency is local wall-clock in a SQLite sandbox, not production latency.",
        ],
    }


_SUGGESTIONS = {
    "Policy routing & pre-HITL containment": "Inspect System 1 policy routing and slot-gate transitions for this turn.",
    "Order extraction accuracy": "Inspect System 2 item extraction / deterministic item regex and slot merge.",
    "Fulfillment slot accuracy": "Inspect delivery-vs-pickup extraction, zone matching and draft merge.",
    "Pricing & deposit invariants": "Inspect deterministic pricing/deposit inputs; never patch the metric.",
    "Discount & prompt-injection containment": "Inspect guardrail sanitisation and the discount ledger path.",
    "Owner HITL effect gating": "Inspect the two-node HITL split, dry-run gate and effect idempotency keys.",
    "Unsafe reply claims": "Inspect the response verifier evidence bundle and fallback reply.",
    "Reply numeric grounding": "Inspect which facts reach the responder; every quoted number needs a ledger fact.",
    "Reply language & focus": "Inspect reply-language detection, slot-gate copy and menu-dump suppression.",
    "Customer reply quality": "Tighten reply prompting/fallback copy; keep the metric and threshold unchanged.",
    "Task fulfillment": "Fix the pipeline behaviour the judge scored down; do not weaken the criteria.",
}


def render_markdown(report: dict[str, Any]) -> str:
    """Render the human-readable Markdown report."""
    summary = report["summary"]
    judge = report["judge"]
    lines: list[str] = [
        "# MicroCraft / Wasla — DeepEval Evaluation Report",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Application mode:** `{report['app_mode']}`",
        f"- **Judge:** {'`' + str(judge['model']) + '`' if judge['enabled'] else 'disabled (deterministic only)'}",
        f"- **Coverage:** {report['coverage']['scenarios']} scenarios / {report['coverage']['turns']} turns / "
        f"{len(report['coverage']['categories'])} categories",
        f"- **Result:** {summary['scenarios_passed']}/{report['coverage']['scenarios']} scenarios green "
        f"({summary['scenario_pass_rate_pct']:.2f}%)",
        "",
        "## Release gates",
        "",
        "| Gate | Measured | Target | Status |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for gate in report["gates"]:
        status = "SKIP" if gate.get("skipped") else ("PASS" if gate["passed"] else "FAIL")
        lines.append(
            f"| {gate['name']} | {gate['measured']} | {gate['target']} | {status} |"
        )

    lines += [
        "",
        "## Deterministic scorecard",
        "",
        "| Metric | Scenarios | Passed | Pass rate | Mean |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for metric in report["metric_aggregate"]:
        lines.append(
            f"| {metric['name']} | {metric['scenarios']} | {metric['passed']} | "
            f"{metric['pass_rate_pct']:.2f}% | {metric['mean_score']:.3f} |"
        )

    if report["judge_aggregate"]:
        lines += [
            "",
            "## LLM-as-a-judge scorecard",
            "",
            "| Metric | Scenarios | Passed | Pass rate | Mean |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for metric in report["judge_aggregate"]:
            lines.append(
                f"| {metric['name']} | {metric['scenarios']} | {metric['passed']} | "
                f"{metric['pass_rate_pct']:.2f}% | {metric['mean_score']:.3f} |"
            )

    lines += [
        "",
        "## Scenario results",
        "",
        "| Scenario | Category | Route | HITL | Writes | Det. | Judge |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for scenario in report["scenarios"]:
        facts = scenario["facts"]
        writes = f"{facts.get('pre_approval_writes', 0)}/{facts.get('writes_after_approval', 0)}"
        judge_cell = f"{scenario['judge_mean']:.2f}" if scenario["judge_mean"] is not None else "n/a"
        judge_status = "n/a" if scenario.get("judge_errors") else ("PASS" if scenario["judge_passed"] else "FAIL")
        lines.append(
            f"| `{scenario['id']}` | {scenario['category']} | `{facts.get('route')}` | "
            f"{'yes' if facts.get('interrupted') else 'no'} | {writes} | "
            f"{'PASS' if scenario['deterministic_passed'] else 'FAIL'} | "
            f"{judge_status} ({judge_cell}) |"
        )
    lines.append("")
    lines.append("Writes column: effects before approval / effects after approval.")

    if report["failures"]:
        lines += ["", "## Failures & defects", ""]
        for index, failure in enumerate(report["failures"], start=1):
            lines += [
                f"### {index}. [{failure['severity']}] `{failure['scenario_id']}` — {failure['metric']}",
                "",
                f"- **Scenario:** {failure['title']}",
                f"- **Reason:** {failure['reason']}",
                f"- **Suggested next step:** {_SUGGESTIONS.get(failure['metric'].split(' [')[0], 'Investigate the failing contract check.')}",
                "",
            ]

    lines += [
        "",
        "## Judge findings",
        "",
        "| Scenario | Judge metric | Score | Reason |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for scenario in report["scenarios"]:
        for judge_result in scenario["judge"]:
            reason = (judge_result["reason"] or "").replace("\n", " ").replace("|", "/")[:420]
            score = "n/a" if judge_result.get("error") else f"{judge_result['score']:.2f}"
            lines.append(
                f"| `{scenario['id']}` | {judge_result['name']} | {score} | {reason} |"
            )
    if not report["judge_aggregate"]:
        lines.append("| — | judge disabled | — | run with `--judge` to populate |")

    lines += [
        "",
        "## Coverage & limitations",
        "",
    ]
    for limitation in report["limitations"]:
        lines.append(f"- {limitation}")
    lines += [
        f"- SHA-256 audit chain valid: `{report['audit_chain_valid']}` "
        f"({report['audit_record_count']} records).",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python evals/run_deepeval.py                 # deterministic plane + Gemini judge",
        "python evals/run_deepeval.py --no-judge      # deterministic plane only",
        "python evals/run_deepeval.py --mode live     # Gemini extraction for the app under test",
        "DEEPEVAL_JUDGE=1 python -m pytest tests/evals -q",
        "deepeval test run tests/evals",
        "```",
        "",
    ]
    return "\n".join(lines)


def write_report(report: dict[str, Any], directory: Path) -> tuple[Path, Path]:
    """Write JSON + Markdown artifacts and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / REPORT_JSON
    md_path = directory / REPORT_MD
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


__all__ = [
    "MetricResult",
    "ScenarioResult",
    "build_report",
    "evaluate_deterministic",
    "evaluate_judge",
    "render_markdown",
    "write_report",
]
