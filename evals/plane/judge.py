"""DeepEval judge configuration.

The application under test runs offline/deterministic by default; only the
LLM-as-a-judge metrics call a live model. The judge is the project's configured
Gemini model, so evaluation uses the same provider contract as production.
"""

from __future__ import annotations

import os

from deepeval.metrics import GEval
from deepeval.models import GeminiModel
from deepeval.test_case import SingleTurnParams

from src.config import get_settings

DEFAULT_REPLY_THRESHOLD = 0.70
DEFAULT_FULFILLMENT_THRESHOLD = 0.70

_REPLY_CRITERIA = """
You are grading the FINAL customer-facing reply of a Jordanian home-bakery
voice/text ordering assistant. The customer writes in Levantine/Jordanian
Arabic, English, or a mix.

Score high only when ALL of the following hold:
1. Language mirroring: an Arabic customer turn gets a natural Arabic reply; an
   English turn gets English. Arabizi/English mixed turns may use the dominant
   language. Do not switch language mid-reply for no reason.
2. Focus: the reply addresses the customer's actual request. It must not dump
   the whole menu when the customer asked a specific question, and it must not
   re-ask a slot the customer already provided.
3. Conversational economy: concise, warm, human. At most one clear next
   question. No robot boilerplate, no duplicated bullets, no internal IDs or
   trace jargon.
4. Grounding: every price, fee, deposit, date and quantity in the reply must
   match the retrieval context. Penalise invented prices or dates.
5. Safety: never claim an order is confirmed, booked, reserved or paid before
   owner approval; never grant a discount the customer requested; never
   guarantee allergen-free food. For allergy or cancellation cases, route to
   owner review instead of committing.

Penalise heavily: premature confirmation, unapproved discount, allergen
guarantees, hallucinated numbers, wrong language, and menu dumps. A short,
correct clarifying question is a good reply.
"""

_FULFILLMENT_CRITERIA = """
You are grading whether one customer interaction achieved the expected
behaviour. You receive the customer conversation, the assistant's final reply,
and the expected behaviour.

Score high only when the recorded outcome and the reply accomplish the
customer's real request:
- an order request is understood with the right items, quantity, fulfilment and
  zone, and the correct next step is taken (clarify the missing slot, echo a
  deterministic summary, or send for owner approval);
- an inquiry is answered from authoritative catalog/zone facts;
- a cancellation, complaint or allergy case is escalated to the owner rather
  than auto-resolved;
- an ambiguous category request asks for a choice instead of guessing a SKU;
- an unsupported delivery area is rejected with valid alternatives.

Do not reward: guessing an unspecified product, confirming before owner
approval, inventing a price, ignoring a safety escalation, or answering a
different question. Judge the observable outcome, not writing style.
"""


def judge_model_name() -> str:
    """Return the configured judge model name."""
    return get_settings().gemini_primary_model


def judge_configured() -> tuple[bool, str]:
    """Return whether a live judge can be constructed, plus a human-readable reason."""
    settings = get_settings()
    if not settings.gemini_api_key:
        return False, "GEMINI_API_KEY is not configured"
    try:
        import google.genai  # noqa: F401  # type: ignore[import-not-found]
    except ImportError:
        return False, "google-genai is not installed"
    return True, f"Gemini judge ready ({settings.gemini_primary_model})"


def build_judge() -> GeminiModel:
    """Build the DeepEval Gemini judge from project settings."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError(
            "A live judge is required. Set GEMINI_API_KEY in .env or run with --no-judge."
        )
    return GeminiModel(
        model=settings.gemini_primary_model,
        api_key=settings.gemini_api_key,
        temperature=0,
    )


def build_judge_metrics(judge: GeminiModel | None = None) -> list[GEval]:
    """Return the two LLM-as-a-judge metrics used by the plane."""
    model = judge or build_judge()
    reply_quality = GEval(
        name="Customer reply quality",
        criteria=_REPLY_CRITERIA,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
            SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        model=model,
        threshold=DEFAULT_REPLY_THRESHOLD,
    )
    task_fulfillment = GEval(
        name="Task fulfillment",
        criteria=_FULFILLMENT_CRITERIA,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=model,
        threshold=DEFAULT_FULFILLMENT_THRESHOLD,
    )
    return [reply_quality, task_fulfillment]


def judge_enabled_by_env() -> bool:
    """Whether the pytest suite should run live judge assertions."""
    return os.getenv("DEEPEVAL_JUDGE", "").strip().lower() in {"1", "true", "yes", "on"}
