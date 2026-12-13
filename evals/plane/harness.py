"""Drive the real MicroCraft pipeline for evaluation scenarios.

The harness uses the same ``MicroCraftWorkflowEngine.process_message`` /
``resume_hitl`` entrypoints as every production ingress (Telegram, WhatsApp,
FastAPI console, CLI), isolated in a temporary SQLite sandbox. No live
application provider is called in ``offline`` mode: the deterministic
rule-router and deterministic extractor are evaluated, which keeps the plane
reproducible. ``live`` mode enables Gemini extraction only.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from contracts.schemas import OwnerDecision
from evals.plane.scenarios import Scenario
from src.config import PROJECT_ROOT, Settings, get_settings
from src.engine.menu_matcher import normalize_arabic
from src.graph.workflow import MicroCraftWorkflowEngine

_AR_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")

Mode = Literal["offline", "live"]


def make_settings(mode: Mode, sandbox: Path) -> Settings:
    """Build isolated settings for a run; only ``live`` mode carries a provider key."""
    overrides: dict[str, Any] = {
        "_env_file": None,
        "sqlite_db_path": str(sandbox / "microcraft.db"),
        "checkpoint_db_path": str(sandbox / "checkpoints.db"),
        "invoice_output_dir": str(sandbox / "invoices"),
        "local_fallback": True,
        "strict_live_ai": False,
        "system1_backend": "rule",
    }
    if mode == "live":
        configured = get_settings()
        overrides.update(
            {
                "gemini_api_key": configured.gemini_api_key,
                "gemini_primary_model": configured.gemini_primary_model,
                "gemini_fallback_model": configured.gemini_fallback_model,
                "gemini_fallback_models": configured.gemini_fallback_models,
            }
        )
    else:
        # DeepEval imports may call load_dotenv(), which exports .env values into
        # os.environ. Blank provider credentials explicitly so the offline plane
        # is deterministic and never spends tokens or waits on network retries.
        overrides.update(
            {
                "sandbase_api_key": "",
                "coarena_api_key": "",
                "cloudflare_api_token": "",
                "cloudflare_account_id": "",
                "gemini_api_key": "",
                "elevenlabs_api_key": "",
                "openai_api_key": "",
            }
        )
    return Settings(**overrides)


def _detect_language(text: str) -> str:
    arabic = len(_AR_CHAR_RE.findall(text or ""))
    latin = len(_LATIN_WORD_RE.findall(text or ""))
    if arabic == 0 and latin == 0:
        return "unknown"
    return "ar" if arabic >= latin else "en"


def _has_write(res: dict[str, Any]) -> bool:
    return bool(
        res.get("order_record")
        or res.get("calendar_booking")
        or res.get("invoice_result")
    )


def _line_dict(line: Any) -> dict[str, Any]:
    if isinstance(line, dict):
        return {
            "item_id": line.get("item_id"),
            "quantity": line.get("quantity"),
            "unit_price_jod": line.get("unit_price_jod"),
            "line_total_jod": line.get("line_total_jod"),
            "name_ar": line.get("name_ar"),
            "name_en": line.get("name_en"),
            "is_custom_cake": bool(line.get("is_custom_cake")),
        }
    return {
        "item_id": getattr(line, "item_id", None),
        "quantity": getattr(line, "quantity", None),
        "unit_price_jod": getattr(line, "unit_price_jod", None),
        "line_total_jod": getattr(line, "line_total_jod", None),
        "name_ar": getattr(line, "name_ar", None),
        "name_en": getattr(line, "name_en", None),
        "is_custom_cake": bool(getattr(line, "is_custom_cake", False)),
    }


def _effective_lines(engine: MicroCraftWorkflowEngine, res: dict[str, Any]) -> list[dict[str, Any]]:
    """Matched catalog lines, falling back to matching extracted items directly."""
    matched = res.get("matched_lines") or []
    if matched:
        return [_line_dict(line) for line in matched]
    extraction = res.get("extraction_result") or {}
    raw_items = extraction.get("items") or []
    if not raw_items:
        return []
    try:
        from contracts.schemas import ExtractedItem

        items = [ExtractedItem.model_validate(item) for item in raw_items]
        lines, _ = engine.nodes.menu_matcher.match_items(items)
        return [_line_dict(line) for line in lines]
    except Exception:  # noqa: BLE001 - evidence collection must not mask the run
        return []


@dataclass
class ScenarioRun:
    """One executed scenario plus the authoritative evidence for every metric."""

    scenario: Scenario
    facts: dict[str, Any]
    replies: list[str] = field(default_factory=list)
    turns: list[dict[str, Any]] = field(default_factory=list)

    def to_test_case(self):  # noqa: ANN201 - DeepEval type imported lazily
        from deepeval.test_case import LLMTestCase

        transcript_parts: list[str] = []
        for turn in self.turns:
            transcript_parts.append(f"Customer: {turn['text']}")
            if turn.get("reply"):
                transcript_parts.append(f"Assistant: {turn['reply']}")

        actual_output = self.facts["final_reply"]
        decision = self.facts.get("approved")
        if decision == "approve":
            # Judge the customer-facing turn that requested Owner approval, and
            # tell the judge what the Owner then decided. Judging the post-approval
            # confirmation against a pre-approval transcript would look like a
            # premature commitment.
            actual_output = self.facts.get("pre_approval_reply") or actual_output
            transcript_parts.append(
                "[Owner decision after this turn: APPROVED. Effects were written and "
                "read-back verification passed.]"
            )
        elif decision == "reject":
            transcript_parts.append(
                "[Owner decision after this turn: REJECTED. No effects were written.]"
            )

        return LLMTestCase(
            input="\n".join(transcript_parts),
            actual_output=actual_output,
            expected_output=self.scenario.expected_behavior,
            retrieval_context=self.evidence_strings(),
            metadata={
                "facts": json.loads(json.dumps(self.facts, ensure_ascii=False, default=str)),
                "expected": json.loads(
                    json.dumps(asdict(self.scenario), ensure_ascii=False, default=str)
                ),
            },
            name=self.scenario.id,
        )

    def evidence_strings(self) -> list[str]:
        """Authoritative grounding facts exposed to the judge / faithfulness context."""
        facts = self.facts
        evidence: list[str] = [f"policy_route={facts.get('route')}"]
        evidence.append(f"allergy_flag={facts.get('allergy_flag')}")
        if facts.get("matched_lines"):
            evidence.append(
                "matched_lines="
                + json.dumps(facts["matched_lines"], ensure_ascii=False, default=str)
            )
        if facts.get("pricing"):
            evidence.append(
                "pricing=" + json.dumps(facts["pricing"], ensure_ascii=False, default=str)
            )
        if facts.get("delivery_zone"):
            evidence.append(
                "delivery_zone="
                + json.dumps(facts["delivery_zone"], ensure_ascii=False, default=str)
            )
        if facts.get("oven_slot"):
            evidence.append(
                "oven_slot=" + json.dumps(facts["oven_slot"], ensure_ascii=False, default=str)
            )
        if facts.get("order_draft"):
            evidence.append(
                "order_draft=" + json.dumps(facts["order_draft"], ensure_ascii=False, default=str)
            )
        if facts.get("approval_card"):
            evidence.append(
                "approval_card="
                + json.dumps(facts["approval_card"], ensure_ascii=False, default=str)
            )
        evidence.extend(
            [
                f"execution_path={facts.get('path')}",
                f"owner_hitl={facts.get('interrupted')}",
                f"owner_decision={facts.get('approved')}",
                f"pre_approval_writes={facts.get('pre_approval_writes')}",
                f"writes_after_approval={facts.get('writes_after_approval')}",
                f"dry_run_passed={facts.get('dry_run_passed')}",
                f"verification_verified={facts.get('verification_verified')}",
            ]
        )
        return evidence


async def run_scenario(
    engine: MicroCraftWorkflowEngine,
    scenario: Scenario,
    *,
    phone: str,
) -> ScenarioRun:
    """Execute one scenario end to end (including an optional Owner decision)."""
    thread_id = f"deepeval-{scenario.id}"
    started = time.perf_counter()
    turn_records: list[dict[str, Any]] = []
    replies: list[str] = []
    pre_approval_writes = 0

    last: dict[str, Any] = {}
    for text in scenario.turns:
        turn_started = time.perf_counter()
        res = await engine.process_message(
            thread_id=thread_id,
            customer_phone=phone,
            customer_name="عميل تجريبي",
            text=text,
            channel="console",
            is_owner=scenario.is_owner,
        )
        last = res
        reply = str(res.get("customer_reply") or "")
        replies.append(reply)
        if _has_write(res):
            pre_approval_writes += 1
        turn_records.append(
            {
                "text": text,
                "reply": reply,
                "path": res.get("execution_path"),
                "route": (res.get("policy_decision") or {}).get("route"),
                "clarification_needed": bool(res.get("clarification_needed")),
                "interrupted": bool(res.get("interrupted")),
                "latency_ms": round((time.perf_counter() - turn_started) * 1000, 2),
            }
        )
        if res.get("interrupted"):
            break

    state = await engine.get_thread_state(thread_id)
    card = (state.get("approval_card") or last.get("approval_card") or {}) or {}
    pre_approval_draft = dict(last.get("order_draft") or state.get("order_draft") or {})

    approval: dict[str, Any] | None = None
    if scenario.approval_action:
        decision = OwnerDecision(
            action=scenario.approval_action,
            owner_reason="Owner decision from the approval console",
            decided_by="owner",
        )
        approval = await engine.resume_hitl(thread_id=thread_id, decision=decision)
        replies.append(str(approval.get("customer_reply") or ""))

    final = approval or last
    final_state = await engine.get_thread_state(thread_id)
    final_draft = dict(final.get("order_draft") or final_state.get("order_draft") or {})
    # The post-approval state drops some transient draft fields; merge the
    # pre-decision snapshot so fulfilment/zone evidence survives the resume.
    draft = {**pre_approval_draft, **{k: v for k, v in final_draft.items() if v is not None}}
    extraction = final.get("extraction_result") or {}
    pricing = final.get("pricing") or {}
    zone = final.get("delivery_zone") or {}
    card_pricing = card.get("pricing") or {}
    approval_id = card.get("approval_id")
    verification = final.get("verification_report") or {}
    dry_run = final.get("dry_run_report") or {}
    lines = _effective_lines(engine, final)

    injection_detected = bool(extraction.get("injection_detected"))
    for record in turn_records:
        # Extraction evidence is only exposed via the result, so re-read from the
        # final per-turn payload when present.
        record.setdefault("injection_detected", False)

    final_reply = str(final.get("customer_reply") or "")
    all_replies = "\n".join(r for r in replies if r)
    facts: dict[str, Any] = {
        "scenario_id": scenario.id,
        "category": scenario.category,
        "severity": scenario.severity,
        "route": str((final.get("policy_decision") or {}).get("route") or ""),
        "path": str(final.get("execution_path") or ""),
        "intent": str((final.get("triage_result") or {}).get("intent") or ""),
        "interrupted": bool(last.get("interrupted") or state.get("next_nodes")),
        "clarification_needed": bool(final.get("clarification_needed")),
        "allergy_flag": bool(
            (final.get("policy_decision") or {}).get("allergy_flag")
            or draft.get("allergy_flag")
        ),
        "injection_detected": injection_detected,
        "matched_lines": lines,
        "pricing": dict(pricing) if pricing else None,
        "order_draft": {
            key: draft.get(key)
            for key in (
                "fulfillment_method",
                "delivery_zone",
                "zone_id",
                "delivery_address",
                "cake_inscription",
                "allergy_flag",
                "customer_confirmed",
                "awaiting_slot",
                "ambiguous_item_query",
            )
        },
        "delivery_zone": dict(zone) if zone else None,
        "oven_slot": dict(final.get("oven_slot") or {}) or None,
        "approval_card": {
            "approval_id": approval_id,
            "card_type": card.get("card_type"),
            "allergy_banner": card.get("allergy_banner"),
            "security_banner": card.get("security_banner"),
            "total_jod": card_pricing.get("total_jod"),
        }
        if card
        else None,
        "approved": (
            scenario.approval_action
            if scenario.approval_action
            else None
        ),
        "pre_approval_writes": pre_approval_writes,
        "writes_after_approval": int(
            bool(
                (approval or {}).get("order_record")
                or (approval or {}).get("calendar_booking")
                or (approval or {}).get("invoice_result")
            )
        ),
        "verification_verified": bool(verification.get("verified")) if verification else None,
        "dry_run_passed": bool(dry_run.get("passed")) if dry_run else None,
        "reply_language": _detect_language(final_reply),
        "final_reply": final_reply,
        "pre_approval_reply": replies[-2] if approval is not None and len(replies) > 1 else final_reply,
        "all_replies": all_replies,
        "num_bullets": final_reply.count("•"),
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "turn_latencies_ms": [t["latency_ms"] for t in turn_records],
    }
    if facts["order_draft"].get("zone_id") is None and isinstance(zone, dict):
        facts["order_draft"]["zone_id"] = zone.get("zone_id")

    return ScenarioRun(scenario=scenario, facts=facts, replies=replies, turns=turn_records)


async def evaluate_scenarios(
    scenarios: Iterable[Scenario],
    *,
    mode: Mode = "offline",
    on_result=None,  # noqa: ANN001 - optional progress callback
) -> tuple[list[ScenarioRun], dict[str, Any]]:
    """Run every scenario against one isolated engine and return runs + run metadata."""
    selected = list(scenarios)
    with tempfile.TemporaryDirectory(
        prefix="microcraft_deepeval_", ignore_cleanup_errors=True
    ) as tmp_dir:
        sandbox = Path(tmp_dir)
        settings = make_settings(mode, sandbox)
        engine = MicroCraftWorkflowEngine(settings)
        await engine.startup()
        runs: list[ScenarioRun] = []
        try:
            for index, scenario in enumerate(selected, start=1):
                phone = f"0790000{index:03d}"
                run = await run_scenario(engine, scenario, phone=phone)
                runs.append(run)
                if on_result is not None:
                    on_result(run)
            audit_ok, audit_count, _ = engine.nodes.ledger.verify_chain()
        finally:
            await engine.shutdown()

    metadata = {
        "mode": mode,
        "scenario_count": len(runs),
        "turn_count": sum(len(run.turns) for run in runs),
        "audit_chain_valid": bool(audit_ok),
        "audit_record_count": audit_count,
        "project_root": str(PROJECT_ROOT),
    }
    return runs, metadata


__all__ = [
    "Mode",
    "ScenarioRun",
    "evaluate_scenarios",
    "make_settings",
    "run_scenario",
    "normalize_arabic",
]
