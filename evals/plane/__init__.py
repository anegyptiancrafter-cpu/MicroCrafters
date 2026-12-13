"""DeepEval evaluation plane for MicroCraft / Wasla.

The plane has three layers:

1. ``scenarios`` — curated single- and multi-turn Levantine/English cases with
   explicit safety and outcome expectations.
2. ``harness`` — drives the real LangGraph pipeline (same ``process_message`` /
   ``resume_hitl`` entrypoints as Telegram, WhatsApp, the API and the CLI) in an
   isolated SQLite sandbox and captures authoritative evidence.
3. ``metrics`` — deterministic contract metrics (routing, extraction, pricing,
   HITL gating, numeric grounding) plus DeepEval GEval LLM-as-a-judge metrics
   for customer-reply quality and task fulfillment.

``run_deepeval.py`` at the repository root runs the whole plane and writes a
JSON + Markdown report.
"""

from evals.plane.harness import ScenarioRun, evaluate_scenarios, make_settings
from evals.plane.scenarios import SCENARIOS, Scenario

__all__ = [
    "SCENARIOS",
    "Scenario",
    "ScenarioRun",
    "evaluate_scenarios",
    "make_settings",
]
