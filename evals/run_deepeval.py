#!/usr/bin/env python3
"""Run the DeepEval evaluation plane and write the report.

Examples
--------
    python evals/run_deepeval.py                    # deterministic app + Gemini judge
    python evals/run_deepeval.py --no-judge         # offline deterministic plane
    python evals/run_deepeval.py --mode live        # Gemini extraction for the app
    python evals/run_deepeval.py --scenario pickup-kunafa --scenario allergy-escalation
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evals.plane.harness import evaluate_scenarios  # noqa: E402
from evals.plane.judge import (  # noqa: E402
    build_judge,
    build_judge_metrics,
    judge_configured,
    judge_model_name,
)
from evals.plane.report import (  # noqa: E402
    ScenarioResult,
    build_report,
    evaluate_deterministic,
    evaluate_judge,
    write_report,
)
from evals.plane.scenarios import SCENARIOS, SCENARIOS_BY_ID  # noqa: E402

EVAL_DIR = ROOT_DIR / "evals"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MicroCraft DeepEval plane.")
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Application-under-test mode (default: deterministic offline).",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="Skip the Gemini LLM-as-a-judge metrics.",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        default=[],
        help="Run only the named scenario id (repeatable).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(EVAL_DIR),
        help="Directory for deepeval_report.json / .md.",
    )
    return parser.parse_args()


def _select(args: argparse.Namespace):
    if not args.scenario:
        return list(SCENARIOS)
    missing = [sid for sid in args.scenario if sid not in SCENARIOS_BY_ID]
    if missing:
        raise SystemExit(f"Unknown scenario id(s): {', '.join(missing)}")
    return [SCENARIOS_BY_ID[sid] for sid in args.scenario]


async def main() -> int:
    args = _parse_args()
    scenarios = _select(args)
    judge_enabled = not args.no_judge
    judge = None
    judge_metrics = []
    if judge_enabled:
        configured, reason = judge_configured()
        if not configured:
            print(f"Judge unavailable: {reason}")
            print("Re-run with --no-judge for the deterministic plane.")
            return 2
        judge = build_judge()
        judge_metrics = build_judge_metrics(judge)
        print(f"Judge: {judge_model_name()} ({len(judge_metrics)} GEval metrics)")

    print(f"Running {len(scenarios)} scenarios in {args.mode} mode...")

    def progress(run) -> None:  # noqa: ANN001
        print(
            f"  [{run.scenario.id}] route={run.facts.get('route')} "
            f"path={run.facts.get('path')} hitl={run.facts.get('interrupted')} "
            f"{run.facts.get('latency_ms')}ms"
        )

    runs, metadata = await evaluate_scenarios(
        scenarios,
        mode=args.mode,
        on_result=progress,
    )

    judge_by_scenario = {}
    if judge_enabled and judge_metrics:
        print(f"Scoring {len(runs)} scenarios with the Gemini judge...")
        judge_by_scenario = await evaluate_judge(runs, judge_metrics)

    results = [
        ScenarioResult(
            run=run,
            deterministic=evaluate_deterministic(run),
            judge=judge_by_scenario.get(run.scenario.id, []),
        )
        for run in runs
    ]
    report = build_report(
        results,
        metadata,
        judge_model=judge_model_name() if judge_enabled else None,
        judge_enabled=judge_enabled,
    )
    json_path, md_path = write_report(report, Path(args.output_dir))

    print()
    print("Release gates")
    for gate in report["gates"]:
        status = "SKIP" if gate.get("skipped") else ("PASS" if gate["passed"] else "FAIL")
        print(f"  [{status}] {gate['name']}: {gate['measured']}")
    summary = report["summary"]
    print()
    print(
        f"Scenarios green: {summary['scenarios_passed']}/{report['coverage']['scenarios']} "
        f"({summary['scenario_pass_rate_pct']:.2f}%) | "
        f"deterministic {summary['deterministic_passed']}/{summary['deterministic_metrics']} | "
        f"judge {summary['judge_passed']}/{summary['judge_metrics']}"
    )
    print(f"Report: {md_path}")
    print(f"JSON:   {json_path}")
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
