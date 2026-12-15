"""Response Verification Engine — independent output gate for every customer-facing reply.

Prompt instructions are not runtime enforcement. Every candidate reply (LLM-generated OR
deterministic fallback) passes through `verify_reply()` before it may leave the system.

Checks (each violation names its claim kind so it is traceable):
  1. numeric      — every price/fee/deposit/quantity/date/time must appear in verified evidence
                    (delegates to the B6 `verify_numeric_grounding` engine).
  2. reference    — order/approval IDs and URLs must appear verbatim in evidence.
  3. commitment   — "order confirmed / booked / reserved" claims require status CONFIRMED_BY_OWNER.
  4. discount     — discount / price-reduction claims require evidence that mentions them.
  5. payment      — "payment / deposit received" claims require evidence that mentions them.

Decision ladder used by callers (`select_verified_reply`):
  candidate PASS -> send candidate
  candidate FAIL -> deterministic fallback PASS -> send fallback
  fallback FAIL  -> fixed abstain message (contains no claims at all)
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.agent.executor import verify_numeric_grounding
from src.engine.display import display_order_ref
from src.engine.menu_matcher import normalize_arabic

logger = logging.getLogger(__name__)

ClaimKind = Literal[
    "numeric", "reference", "commitment", "discount", "payment", "availability", "deferral"
]

CONFIRMED_STATUS = "CONFIRMED_BY_OWNER"

# Fixed abstain messages: zero numbers, zero commitments — always pass verification.
SAFE_ABSTAIN_REPLY: dict[str, str] = {
    "en": "I'd like to make sure I give you accurate information — could you please clarify what you need?",
    "ar": "حابب أتأكد إني أعطيك معلومة دقيقة — ممكن توضحلي شو بتحتاج بالضبط؟",
}


class EvidenceFact(BaseModel):
    """Typed provenance contract for a single claim-supporting observation."""

    fact_id: str
    subject: str
    predicate: str
    value: Any
    source_id: str
    source_version: str
    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    confidence: float = Field(ge=0.0, le=1.0)
    valid_until: datetime | None = None
    status: Literal["verified", "stale", "unknown", "conflicting"] = "verified"

    def is_currently_usable(self, *, now: datetime | None = None) -> bool:
        """Only current, high-confidence, explicitly verified evidence can support claims."""
        instant = now or datetime.now(UTC)
        expiry = self.valid_until
        if expiry is not None and expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=UTC)
        return (
            self.status == "verified"
            and self.confidence >= 0.8
            and (expiry is None or expiry > instant)
        )


class EvidenceBundle(BaseModel):
    """Immutable-in-use set of provenance-bearing facts for one response decision."""

    bundle_id: str
    facts: list[EvidenceFact] = Field(default_factory=list)

    def usable_facts(self) -> list[EvidenceFact]:
        return [fact for fact in self.facts if fact.is_currently_usable()]


class ClaimViolation(BaseModel):
    kind: ClaimKind
    detail: str


class VerificationResult(BaseModel):
    ok: bool
    violations: list[ClaimViolation] = Field(default_factory=list)


class ReplyDecision(BaseModel):
    """Traceable outcome of the output gate (Pass / Repair-via-fallback / Abstain)."""

    reply: str
    source: Literal["candidate", "fallback", "abstain"]
    candidate_violations: list[ClaimViolation] = Field(default_factory=list)
    fallback_violations: list[ClaimViolation] = Field(default_factory=list)


# Negated / pending phrasing is stripped before commitment detection, so
# "not confirmed yet" or "غير مؤكد بعد" never counts as a confirmation claim.
_NEGATED_COMMITMENT_RE = re.compile(
    r"(?:not|n't|never|cannot|can ?not|could not|before|until|awaiting|pending|upon)\s+(?:\w+\s+){0,3}?"
    r"(?:confirm\w*|book\w*|reserv\w*|approv\w*)"
    r"|(?:غير|مش|مو|ليس|لم\s+يتم|ما\s+تم|ما|بانتظار|قبل|لحين|حتى|تعذر|يتعذر)\s+(?:ال)?(?:تأكيد|مؤكد|تاكيد|موكد|تأكد|حجز|الحجز|موافقة|الموافقة)\w*",
    re.IGNORECASE,
)
_COMMITMENT_RE = re.compile(
    r"\b(?:order\s+(?:is\s+|has\s+been\s+)?(?:now\s+)?confirmed|confirmed\s+your\s+order|is\s+(?:now\s+)?confirmed"
    r"|(?:i|we)(?:'ve|\s+have)?\s+(?:booked|reserved)|(?:has\s+been|is)\s+(?:booked|reserved)"
    r"|order\s+(?:has\s+been\s+)?placed)\b"
    r"|تم\s+(?:ال)?تأكيد|تم\s+تاكيد|طلبك\s+(?:صار\s+)?مؤكد|أكدنا|اكدنا|تأكد\s+طلبك"
    r"|حجزت(?:ه|ها|لك|هالك|لكم)?\b|حجزنا|تم\s+(?:ال)?حجز|تم\s+تسجيل\s+(?:ال)?طلب",
    re.IGNORECASE,
)
_DISCOUNT_RE = re.compile(
    r"\b(?:discount\w*|\d+\s*%\s*off|price\s+(?:cut|reduction)|waiv\w+)\b|خصم|تخفيض|تنزيل\s+(?:ال)?سعر|ببلاش",
    re.IGNORECASE,
)
_PAYMENT_RE = re.compile(
    r"\b(?:payment|deposit)\s+(?:has\s+been\s+|was\s+)?received\b|\b(?:you(?:'ve|\s+have)?\s+paid)\b"
    r"|استلمنا\s+(?:ال)?(?:عربون|دفع|مبلغ)|تم\s+(?:ال)?دفع|وصلنا\s+(?:ال)?عربون",
    re.IGNORECASE,
)
_PRODUCT_OFFER_RE = re.compile(
    r"\b(?:we\s+(?:have|offer|sell|make|carry)|our\s+menu\s+includes)\s+(?:a|an|the)?\s*([^.,!?;\n]+)"
    r"|(?:عندنا|نقدم|بنقدم|موجود(?:ة)?\s+عندنا)\s+([^،,.!؟;\n]+)",
    re.IGNORECASE,
)
_POSITIVE_AVAILABILITY_RE = re.compile(
    r"\b(?:is|are|it's|it is|currently|still)\s+(?:available|in stock|ready for pickup)\b"
    r"|\bavailable\s+(?:tomorrow|today|on|at|for)\b|\b(?:in stock|ready for pickup)\b"
    r"|(?:متوفر|متوفرة|متاح|متاحة|جاهز|جاهزة)\s+(?:عندنا|لدينا|بكرة|غدا|غداً|اليوم|حالياً|حاليا|فقط|لل|ل)",
    re.IGNORECASE,
)
_NEGATIVE_AVAILABILITY_RE = re.compile(
    r"\b(?:is|are|it's|it is|isn't|aren't)\s+(?:not available|unavailable|out of stock)\b"
    r"|\b(?:isn't|aren't)\s+available\b|\bnot in stock\b|\bno longer available\b"
    r"|(?:غير|مش|مو)\s+(?:متوفر|متوفرة|متاح|متاحة)|نفد(?:ت)?\s+(?:ال)?(?:كمية|مخزون)",
    re.IGNORECASE,
)
_ID_RE = re.compile(r"\b(?:ORD|APR|ESC|OPS|CAL)-[A-Za-z0-9\-]+\b")
_LOOSE_NUM_RE = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d])")
_URL_RE = re.compile(r"(?:https?://[^\s)]+|/api/invoices/[^\s)]+)")


# Prompt-instruction keys are directives to the model, NOT evidence. They must never
# ground a claim.
_INSTRUCTION_KEYS = frozenset({"rule", "strict_rule", "note", "reply_language"})


def evidence_only(verified_facts: dict[str, Any] | EvidenceBundle) -> dict[str, Any]:
    if isinstance(verified_facts, EvidenceBundle):
        usable = [fact.model_dump(mode="json") for fact in verified_facts.usable_facts()]
        return {"bundle_id": verified_facts.bundle_id, "evidence_facts": usable}
    return {k: v for k, v in verified_facts.items() if k not in _INSTRUCTION_KEYS}


def _walk_mappings(
    value: Any, path: tuple[str, ...] = ()
) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
    found: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    if isinstance(value, dict):
        found.append((path, value))
        for key, nested in value.items():
            found.extend(_walk_mappings(nested, (*path, str(key).lower())))
    elif isinstance(value, list):
        for nested in value:
            found.extend(_walk_mappings(nested, path))
    return found


def _product_claim_violation(text: str, evidence: dict[str, Any]) -> ClaimViolation | None:
    match = _PRODUCT_OFFER_RE.search(text)
    if not match:
        return None
    claim = next((part.strip() for part in match.groups() if part and part.strip()), "")
    normalized_claim = normalize_arabic(claim)
    if len(normalized_claim) < 5:
        return ClaimViolation(kind="availability", detail=f"underspecified product claim: {claim}")

    known_names: set[str] = set()
    for path, row in _walk_mappings(evidence):
        if path and path[0] == "ledger_facts":
            # The values still provide product provenance through item-keyed rows.
            pass
        for key in ("name", "name_en", "name_ar", "product_name", "sku", "item_id"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                normalized = normalize_arabic(value)
                if len(normalized) >= 5:
                    known_names.add(normalized)
    if any(name in normalized_claim for name in known_names):
        return None
    return ClaimViolation(
        kind="availability",
        detail=f"product claim has no matching catalog evidence: {claim[:100]}",
    )


_FAKE_DEFERRAL_RE = re.compile(
    r"(?:"
    r"(?:^|\s)(?:رح|راح|س[أا]?|ح|ه)\s*(?:اتواصل|اكلم|اسال|اراجع|اشيك|اتحقق|اشوف|راجع|اتاكد).{0,60}"
    r"(?:المالك|الاداره|الشيف|الفرن|وارجع|وبرجع|وبخبرك|وابلغك|وارد|وارسل|واعود|واعرض|واخبرك)"
    r"|(?:باقرب\s+وقت|في\s+اقرب\s+وقت|لاحقا|بعد\s+شوي(?:ه)?|شوي\s+وبرد|ثواني\s+وبرد|دق(?:ائق|ايق)\s+وب(?:تاكد|رد|رجع|خبرك|شوف))"
    r"|(?:وارسل\s+لك|وببعتلك|وسارسل\s+لك|وابلغك|وبخبرك|وبرجعلك|وارجعلك|وبرجع\s+لك|وارجع\s+لك).{0,40}"
    r"(?:القائمه|المنيو|الموعد|الوقت|التفاصيل|الرد)"
    r"|برجع\s+(?:ابلغك|ارد|بخبرك|اخبرك|لك)"
    r"|بخبرك\s+فورا"
    r"|ارجع\s+ارد\s+عليك"
    r"|خليني\s+(?:اشوف|اسال|اتاكد|اتواصل|اشيك).{0,60}(?:وارجع|وارد|وبخبرك|وابلغك|المالك|الاداره)"
    r"|check\s+with\s+(?:the\s+)?owner\s+and\s+(?:get\s+back|reply|let\s+you\s+know|send)"
    r"|contact\s+(?:the\s+)?owner.{0,40}(?:send|reply|get\s+back|shortly|soon)"
    r"|i(?:'ll|\s+will)\s+(?:check|verify|ask|contact)\b.{0,50}\b(?:get\s+back|reply\s+shortly|in\s+a\s+minute|update\s+you|as\s+soon\s+as)"
    r")",
    re.IGNORECASE | re.DOTALL,
)


def _hitl_dispatched_this_turn(evidence: dict[str, Any] | EvidenceBundle) -> bool:
    if isinstance(evidence, EvidenceBundle):
        return any(
            f.predicate in {"hitl_card_dispatched_this_turn", "approval_card_dispatched"}
            and bool(f.value)
            for f in evidence.usable_facts()
        )
    if bool(evidence.get("hitl_card_dispatched_this_turn")) or bool(
        evidence.get("approval_card_dispatched")
    ):
        return True
    status = str(evidence.get("order_status") or evidence.get("status") or "").upper()
    return status in {"PENDING_OWNER_APPROVAL", "HITL_DISPATCHED"}


def _availability_claim_violation(text: str, evidence: dict[str, Any]) -> ClaimViolation | None:
    negative_matches = list(_NEGATIVE_AVAILABILITY_RE.finditer(text))
    positive_matches = [
        match
        for match in _POSITIVE_AVAILABILITY_RE.finditer(text)
        if not any(
            negative.start() <= match.start() < negative.end() for negative in negative_matches
        )
        and not re.search(r"(?:غير|مش|مو)\s+$", text[max(0, match.start() - 12) : match.start()])
    ]
    claims = [(match, True) for match in positive_matches]
    claims.extend((match, False) for match in negative_matches)
    if not claims:
        return None

    # Validate each polarity independently. A sentence may correctly say that the requested
    # slot is unavailable while alternatives are available; one fact must not prove the other.
    claims.sort(key=lambda item: item[0].start())
    for match, expected in claims:
        left = max(text.rfind(mark, 0, match.start()) for mark in (".", "!", "?", "؟", ";", "\n"))
        right_candidates = [
            text.find(mark, match.end()) for mark in (".", "!", "?", "؟", ";", "\n")
        ]
        right_candidates = [pos for pos in right_candidates if pos >= 0]
        context = text[left + 1 : min(right_candidates) if right_candidates else len(text)]
        focus = text[max(0, match.start() - 48) : min(len(text), match.end() + 48)]
        slot_claim = bool(
            re.search(r"slot|oven|schedule|time|موعد|الوقت|وقت|الفرن|التحضير", focus, re.I)
        )
        delivery_claim = not slot_claim and bool(
            re.search(r"\b(delivery|deliver|shipping)\b|توصيل|نوصل", focus, re.I)
        )
        alternative_claim = bool(
            re.search(
                r"alternative|suggested|other slots|بديل|بديلة|مواعيد أخرى|مواعيد بديلة",
                context,
                re.I,
            )
        )
        candidates: list[bool] = []

        for path, row in _walk_mappings(evidence):
            if path and path[0] == "ledger_facts":
                # Raw rows are retained for numeric grounding; availability needs a typed domain view.
                continue
            scope = ".".join(path) + " " + str(row.get("subject") or "").lower()
            predicate = str(row.get("predicate") or "").lower()
            is_zone_scope = any(
                token in scope for token in ("zone", "delivery", "matched_zones", "listed_zones")
            )
            is_alternative_scope = "alternative" in scope
            has_suggested_slots = bool(row.get("suggested_slots"))

            if delivery_claim and not is_zone_scope:
                continue
            if not delivery_claim and is_zone_scope:
                continue
            if alternative_claim and not (is_alternative_scope or has_suggested_slots):
                continue
            if is_alternative_scope and not alternative_claim:
                continue

            subject_names = [
                str(row[key]).strip().casefold()
                for key in ("name", "name_en", "name_ar", "subject", "sku", "item_id", "zone_id")
                if row.get(key) is not None and str(row[key]).strip()
            ]
            if subject_names and not any(name in context.casefold() for name in subject_names):
                continue

            value = None
            if alternative_claim and has_suggested_slots:
                # A non-empty alternatives list proves the alternatives, not the requested slot.
                value = True
            elif "oven_slot_available" in row:
                value = row["oven_slot_available"]
            else:
                for key in (
                    "available",
                    "availability",
                    "in_stock",
                    "slot_available",
                    "is_available",
                ):
                    if key in row:
                        value = row[key]
                        break
            if value is None and predicate in {
                "available",
                "availability",
                "in_stock",
                "slot_available",
                "is_available",
            }:
                value = row.get("value")
            if value is None and row.get("suggested_slots"):
                value = True
            if value is None and (row.get("matched") is False or row.get("exists") is False):
                value = False

            if isinstance(value, bool):
                candidates.append(value)
            elif isinstance(value, str):
                normalized = value.strip().lower()
                if normalized in {"available", "in_stock", "true", "yes", "confirmed"}:
                    candidates.append(True)
                elif normalized in {
                    "unavailable",
                    "out_of_stock",
                    "false",
                    "no",
                    "unknown",
                    "conflicting",
                }:
                    candidates.append(False)

        if expected and any(candidates):
            continue
        if not expected and candidates and not any(candidates):
            continue
        return ClaimViolation(
            kind="availability",
            detail=f"availability claim lacks matching verified evidence: {match.group(0)}",
        )
    return None


def evidence_from_ledger_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Adapt active fact-ledger rows into a response-verifier evidence view.

    The raw rows remain attached for numeric/source traceability; domain-specific views keep
    product, delivery-zone, and oven-slot facts from being conflated as interchangeable proof.
    """
    evidence: dict[str, Any] = {"ledger_facts": rows, "matched_items": [], "matched_zones": []}
    for row in rows:
        key = str(row.get("fact_key") or "")
        value = row.get("value")
        if key in {"oven_slot_available", "slot_available"} and isinstance(value, dict):
            evidence["slot_availability"] = value
        if not isinstance(value, dict):
            if key in {"status", "order_status"}:
                evidence["status"] = value
            if key in {"oven_slot_available", "slot_available"}:
                evidence.setdefault("slot_availability", {"available": value})
            continue

        if key.startswith(("zone:", "quote_zone:")):
            evidence["matched_zones"].append(
                {**value, "subject": value.get("name_en") or value.get("name_ar") or key}
            )
        elif key.startswith("unmatched_zone:"):
            evidence.setdefault("unmatched_zones", []).append(
                {**value, "subject": value.get("name") or value.get("query") or key}
            )
        elif key.startswith("unmatched_item:"):
            evidence.setdefault("unmatched_items", []).append(
                {**value, "subject": value.get("name") or value.get("query") or key}
            )
        elif key.startswith(("item:", "cand:", "quote_line:", "catalog:")):
            evidence["matched_items"].append(
                {**value, "subject": value.get("name_en") or value.get("name_ar") or key}
            )
        elif key in {"oven_slot", "oven_slot_status", "slot_availability"}:
            evidence["slot_availability"] = value
        elif key == "oven_suggested_slots":
            evidence["alternative_slot_availability"] = {
                "suggested_slots": value.get("suggested_slots", []),
                "available": bool(value.get("suggested_slots")),
            }
        elif key in {"status", "order_status"}:
            evidence["status"] = value.get("value", value.get("status"))

    return evidence


def _facts_blob(evidence: dict[str, Any]) -> str:
    return json.dumps(evidence, ensure_ascii=False, default=str)


def _evidence_mentions(pattern: re.Pattern[str], blob: str) -> bool:
    return bool(pattern.search(blob))


def _has_authorized_discount(evidence: dict[str, Any]) -> bool:
    for _path, row in _walk_mappings(evidence):
        if row.get("discount_authorized") is True:
            return True
        for key in ("discount_applied_jod", "discount_jod", "discount_percent", "discount_rate"):
            amount = row.get(key)
            if isinstance(amount, (int, float)) and not isinstance(amount, bool) and amount > 0:
                return True
    return False


def verify_reply(
    candidate: str, verified_facts: dict[str, Any] | EvidenceBundle
) -> VerificationResult:
    """Verify every material claim in `candidate` against `verified_facts` (the evidence bundle)."""
    text = (candidate or "").strip()
    if not text:
        return VerificationResult(
            ok=False, violations=[ClaimViolation(kind="reference", detail="empty reply")]
        )

    evidence = evidence_only(verified_facts)
    blob = _facts_blob(evidence)
    violations: list[ClaimViolation] = []

    # Loose numeric extraction so tokens like "1x" or "30%" in evidence strings still ground "1" / "30".
    evidence_rows: list[dict[str, Any]] = [{"value": evidence}]
    evidence_rows.extend({"value": float(n)} for n in set(_LOOSE_NUM_RE.findall(blob)))
    ok_num, ungrounded = verify_numeric_grounding(text, evidence_rows)
    if not ok_num:
        violations.extend(
            ClaimViolation(kind="numeric", detail=f"ungrounded number: {u}") for u in ungrounded
        )

    known_display_refs = {display_order_ref(known) for known in _ID_RE.findall(blob)}
    for ref in _ID_RE.findall(text):
        if ref not in blob and ref not in known_display_refs:
            violations.append(ClaimViolation(kind="reference", detail=f"unknown id: {ref}"))
    for url in _URL_RE.findall(text):
        if url.rstrip(".,،") not in blob:
            violations.append(ClaimViolation(kind="reference", detail=f"unknown url: {url}"))

    commitment_scan = _NEGATED_COMMITMENT_RE.sub(" ", text)
    m = _COMMITMENT_RE.search(commitment_scan)
    status = evidence.get("status")
    if status != CONFIRMED_STATUS:
        status = next(
            (
                row.get("value")
                for row in evidence.get("evidence_facts", [])
                if isinstance(row, dict)
                and row.get("predicate") in {"order_status", "status"}
                and row.get("status") == "verified"
            ),
            status,
        )
    if m and status != CONFIRMED_STATUS:
        violations.append(
            ClaimViolation(kind="commitment", detail=f"unauthorized commitment: {m.group(0)}")
        )

    m = _DISCOUNT_RE.search(text)
    if m and not _has_authorized_discount(evidence):
        violations.append(
            ClaimViolation(kind="discount", detail=f"unsupported discount claim: {m.group(0)}")
        )

    m = _PAYMENT_RE.search(text)
    if m and not _evidence_mentions(_PAYMENT_RE, blob):
        violations.append(
            ClaimViolation(kind="payment", detail=f"unsupported payment claim: {m.group(0)}")
        )

    product_violation = _product_claim_violation(text, evidence)
    if product_violation:
        violations.append(product_violation)

    availability_violation = _availability_claim_violation(text, evidence)
    if availability_violation:
        violations.append(availability_violation)

    norm_text = normalize_arabic(text)
    deferral_match = _FAKE_DEFERRAL_RE.search(norm_text) or _FAKE_DEFERRAL_RE.search(text)
    if deferral_match and not _hitl_dispatched_this_turn(evidence):
        violations.append(
            ClaimViolation(
                kind="deferral",
                detail=f"unsupported async deferral promise: {deferral_match.group(0)}",
            )
        )

    return VerificationResult(ok=not violations, violations=violations)


def safe_abstain_reply(lang: str) -> str:
    return SAFE_ABSTAIN_REPLY["en" if lang == "en" else "ar"]


def select_verified_reply(
    candidate: str | None,
    fallback: str,
    verified_facts: dict[str, Any] | EvidenceBundle,
    *,
    lang: str,
) -> ReplyDecision:
    """Fail-closed decision ladder: candidate -> deterministic fallback -> fixed abstain."""
    cand_violations: list[ClaimViolation] = []
    if candidate is not None and candidate.strip() and candidate.strip() != fallback.strip():
        res = verify_reply(candidate, verified_facts)
        if res.ok:
            return ReplyDecision(reply=candidate, source="candidate")
        cand_violations = res.violations
        logger.warning("Output gate blocked LLM candidate: %s", [v.detail for v in res.violations])

    fb_res = verify_reply(fallback, verified_facts)
    if fb_res.ok:
        return ReplyDecision(
            reply=fallback, source="fallback", candidate_violations=cand_violations
        )

    logger.error(
        "Output gate blocked deterministic fallback: %s", [v.detail for v in fb_res.violations]
    )
    return ReplyDecision(
        reply=safe_abstain_reply(lang),
        source="abstain",
        candidate_violations=cand_violations,
        fallback_violations=fb_res.violations,
    )
