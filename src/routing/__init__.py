"""Fast, lightweight deterministic intent router for WASLA."""

from src.routing.intent_router import IntentRouter, is_compound_multi_intent

__all__ = ["IntentRouter", "is_compound_multi_intent"]
