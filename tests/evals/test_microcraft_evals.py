"""Pytest/DeepEval suite for the MicroCraft evaluation plane.

* Deterministic contract metrics run offline on every `pytest` run.
* Live Gemini judge assertions run when ``DEEPEVAL_JUDGE=1`` (see
  ``docs/EVALUATION.md``); otherwise they are skipped so the suite stays
  reproducible without network access.
* ``assert_test`` registers each scenario with DeepEval, so both
  ``pytest tests/evals`` and ``deepeval test run tests/evals`` execute and
  report the same cases.
"""

from __future__ import annotations

import asyncio
import os
import time

import pytest
from deepeval import assert_test

from evals.plane.harness import evaluate_scenarios
from evals.plane.judge import (
    build_judge_metrics,
    judge_configured,
    judge_enabled_by_env,
)
from evals.plane.metrics import metrics_for
from evals.plane.scenarios import SCENARIOS

# Add a scenario id here only after a defect is confirmed and documented in
# evals/deepeval_report.md; keep empty while the plane is fully green.
KNOWN_DEFECTS: set[str] = set()

JUDGE_SCENARIOS = (
    "pickup-kunafa",
    "fast-delivery-fee",
    "voice-order-approve",
    "allergy-escalation",
)


@pytest.fixture(scope="module")
def runs_by_id():
    """Run the real pipeline once for the whole module."""
    runs, metadata = asyncio.run(evaluate_scenarios(SCENARIOS))
    assert metadata["audit_chain_valid"], "SHA-256 audit chain must verify after the run"
    assert len(runs) == len(SCENARIOS), "every scenario must execute"
    return {run.scenario.id: run for run in runs}


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[scenario.id for scenario in SCENARIOS])
def test_deterministic_eval_plane(scenario, runs_by_id) -> None:
    """Deterministic routing, extraction, pricing, HITL and grounding contracts."""
    if scenario.id in KNOWN_DEFECTS:
        pytest.xfail("known defect tracked in evals/deepeval_report.md")
    run = runs_by_id[scenario.id]
    assert_test(run.to_test_case(), metrics_for(run), run_async=False)


@pytest.mark.skipif(
    not judge_enabled_by_env(),
    reason="live judge disabled; set DEEPEVAL_JUDGE=1 to run Gemini GEval metrics",
)
@pytest.mark.parametrize("scenario_id", JUDGE_SCENARIOS)
def test_llm_judge_plane(scenario_id, runs_by_id) -> None:
    """Representative replies pass the Gemini GEval quality/fulfillment thresholds."""
    configured, reason = judge_configured()
    if not configured:
        pytest.skip(reason)
    if scenario_id in KNOWN_DEFECTS:
        pytest.xfail("known defect tracked in evals/deepeval_report.md")

    # Stay under free-tier judge rate limits when several cases run in a row.
    time.sleep(max(0.0, float(os.getenv("DEEPEVAL_JUDGE_DELAY", "4"))))
    run = runs_by_id[scenario_id]
    assert_test(run.to_test_case(), build_judge_metrics(), run_async=False)
