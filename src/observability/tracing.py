"""Structured JSON logging, token redaction, and OpenTelemetry tracing setup."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager, nullcontext
from datetime import UTC, datetime
from types import TracebackType
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Status, StatusCode

from src.config import Settings

_TOKEN_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"bot\d{8,12}:[A-Za-z0-9_-]{30,50}"),
    re.compile(r"\b\d{8,12}:[A-Za-z0-9_-]{30,50}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"),
    re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9\-_]{24,}\b"),
    re.compile(r"\bsk_[0-9a-fA-F]{32,}\b"),
    re.compile(r"\bEAA[A-Za-z0-9]{30,}\b"),
)

_ACTIVE_REDACTION_SECRETS: set[str] = set()
_ALLOWED_TRACE_ATTRIBUTES = {
    "action",
    "channel",
    "claimed",
    "execution_path",
    "interrupted",
    "langfuse.observation.level",
    "langfuse.observation.model.name",
    "langfuse.observation.status_message",
    "langfuse.observation.type",
    "langfuse.observation.usage_details",
    "langfuse.trace.name",
    "message_kind",
    "outcome",
}


def register_redacted_secrets(settings: Settings) -> None:
    """Register non-empty configured tokens for log and error redaction."""
    candidates = [
        settings.telegram_bot_token,
        settings.telegram_webhook_secret,
        settings.sandbase_api_key,
        settings.coarena_api_key,
        settings.cloudflare_api_token,
        settings.gemini_api_key,
        settings.groq_api_key,
        settings.codiv_api_key,
        settings.elevenlabs_api_key,
        settings.openai_api_key,
        settings.whatsapp_access_token,
        settings.whatsapp_app_secret,
        settings.console_auth_token,
        settings.cron_secret,
        settings.dashboard_jwt_secret,
        settings.langfuse_secret_key,
        settings.google_calendar_credentials_json,
    ]
    for item in candidates:
        cleaned = (item or "").strip()
        if len(cleaned) >= 8:
            _ACTIVE_REDACTION_SECRETS.add(cleaned)


def redact_secrets(text: str) -> str:
    """Redact any configured secret literal or token-shaped pattern from text."""
    if not text:
        return text
    out = text
    for secret in sorted(_ACTIVE_REDACTION_SECRETS, key=len, reverse=True):
        if secret in out:
            out = out.replace(secret, "[REDACTED]")
    for pat in _TOKEN_REGEXES:
        out = pat.sub("[REDACTED_TOKEN]", out)
    return out


class TokenRedactionFilter(logging.Filter):
    """Logging filter that strips Telegram bot tokens and API keys from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


class JsonFormatter(logging.Formatter):
    """Formats log records as clean single-line JSON for container observability."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


_TRACER_CONFIGURED = False
_TRACER_PROVIDER: TracerProvider | None = None
_LANGFUSE_CLIENT: Any | None = None


def configure_observability(settings: Settings) -> None:
    """Configure root JSON logging, token redaction, noisy logger silencing, and OTel."""
    global _LANGFUSE_CLIENT, _TRACER_CONFIGURED, _TRACER_PROVIDER
    register_redacted_secrets(settings)

    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    redaction_filter = TokenRedactionFilter()

    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)

    for handler in root.handlers:
        if not any(isinstance(f, TokenRedactionFilter) for f in handler.filters):
            handler.addFilter(redaction_filter)

    if not any(isinstance(f, TokenRedactionFilter) for f in root.filters):
        root.addFilter(redaction_filter)

    # Telegram bot file URLs include the bot token; keep httpx/httpcore at WARNING.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    if not _TRACER_CONFIGURED:
        resource = Resource.create(
            {
                "service.name": settings.otel_service_name,
                # Langfuse reads the environment from the tracer resource; the
                # client kwarg is ignored when a custom provider is supplied.
                "langfuse.environment": settings.app_env,
            }
        )
        _TRACER_PROVIDER = TracerProvider(resource=resource)
        trace.set_tracer_provider(_TRACER_PROVIDER)
        _TRACER_CONFIGURED = True

    if settings.langfuse_enabled and _LANGFUSE_CLIENT is None:
        if not settings.langfuse_public_key.strip() or not settings.langfuse_secret_key.strip():
            raise ValueError(
                "LANGFUSE_ENABLED requires LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY."
            )

        from langfuse import Langfuse

        _LANGFUSE_CLIENT = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url=settings.langfuse_host,
            environment=settings.app_env,
            tracer_provider=_TRACER_PROVIDER,
            should_export_span=_should_export_microcraft_span,
            mask_otel_spans=_mask_otel_spans,
        )


def get_tracer(name: str = "microcraft") -> trace.Tracer:
    """Return configured OpenTelemetry tracer."""
    return trace.get_tracer(name)


def _should_export_microcraft_span(span: Any) -> bool:
    scope = span.instrumentation_scope
    return bool(
        scope
        and (scope.name.startswith("microcraft") or scope.name == "langfuse-sdk")
    )


def _sanitize_trace_attributes(
    attributes: Mapping[str, Any],
) -> tuple[dict[str, Any], set[str]]:
    sanitized: dict[str, Any] = {}
    deleted: set[str] = set()
    for key, value in attributes.items():
        if key not in _ALLOWED_TRACE_ATTRIBUTES:
            deleted.add(key)
        elif key == "langfuse.observation.level":
            if isinstance(value, str) and value in {"DEBUG", "DEFAULT", "WARNING", "ERROR"}:
                sanitized[key] = value
            else:
                deleted.add(key)
        elif key == "langfuse.observation.status_message":
            if value == "Model generation failed":
                sanitized[key] = value
            else:
                deleted.add(key)
        elif isinstance(value, str):
            sanitized[key] = redact_secrets(value)
        else:
            sanitized[key] = value
    return sanitized, deleted


def _mask_otel_spans(*, params: Any) -> Any:
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches: dict[Any, Any] = {}
    for identifier, span in params.spans.items():
        attributes = span.attributes
        sanitized, deleted = _sanitize_trace_attributes(attributes)
        replacements = {
            key: value
            for key, value in sanitized.items()
            if key not in deleted and value != attributes[key]
        }
        if deleted or replacements:
            patches[identifier] = OtelSpanPatch(
                delete_attributes=tuple(sorted(deleted)),
                set_attributes=replacements,
            )
    return MaskOtelSpansResult(span_patches=patches) if patches else None


def _is_active_root_span() -> bool:
    """Return True when no span is active, i.e. the next span starts a trace."""
    return not trace.get_current_span().get_span_context().is_valid


def _trace_name_scope(name: str) -> AbstractContextManager[Any]:
    """Propagate the trace name to every observation created under the root span."""
    if _LANGFUSE_CLIENT is None:
        return nullcontext()
    from langfuse import propagate_attributes

    return propagate_attributes(trace_name=redact_secrets(name))


@asynccontextmanager
async def traced_span(
    name: str,
    *,
    tracer_name: str,
    attributes: Mapping[str, Any],
) -> AsyncIterator[trace.Span]:
    is_root = _is_active_root_span()
    scope = _trace_name_scope(name) if is_root else nullcontext()
    with scope, get_tracer(tracer_name).start_as_current_span(
        name,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        safe_attributes, _ = _sanitize_trace_attributes(attributes)
        for key, value in safe_attributes.items():
            span.set_attribute(key, value)
        if is_root and getattr(span, "parent", None) is None:
            # Name the trace explicitly so it never depends on span ingestion
            # order, and so child observations inherit a stable trace name.
            span.set_attribute("langfuse.trace.name", redact_secrets(name))
        try:
            yield span
        except Exception:
            span.set_status(Status(StatusCode.ERROR))
            raise


@contextmanager
def traced_generation(name: str, *, model: str) -> Iterator[Any | None]:
    """Create a Langfuse generation without capturing model input or output."""
    client = _LANGFUSE_CLIENT
    if client is None:
        yield None
        return

    failure: tuple[Exception, TracebackType | None] | None = None
    with client.start_as_current_observation(
        as_type="generation",
        name=name,
        model=redact_secrets(model),
    ) as generation:
        try:
            yield generation
        except Exception as exc:
            generation.update(level="ERROR", status_message="Model generation failed")
            failure = (exc, exc.__traceback__)

    if failure is not None:
        raise failure[0].with_traceback(failure[1])


def record_generation_usage(
    generation: Any | None,
    *,
    input_tokens: Any,
    output_tokens: Any,
) -> None:
    if generation is None:
        return

    usage_details: dict[str, int] = {}
    for field, value in (("input", input_tokens), ("output", output_tokens)):
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            usage_details[field] = value
    if usage_details:
        generation.update(usage_details=usage_details)


async def trace_inbound(
    *,
    channel: str,
    message_kind: str,
    operation: Callable[[], Awaitable[dict[str, Any]]],
) -> dict[str, Any]:
    """Trace the shared inbound flow without recording customer content or identifiers."""
    async with traced_span(
        "handle_inbound",
        tracer_name="microcraft.inbound",
        attributes={"channel": channel, "message_kind": message_kind},
    ) as span:
        result = await operation()
        execution_path = result.get("execution_path")
        if isinstance(execution_path, str):
            span.set_attribute("execution_path", redact_secrets(execution_path))
        span.set_attribute("interrupted", bool(result.get("interrupted", False)))
        return result


def flush_observability() -> None:
    """Flush queued Langfuse spans during application shutdown."""
    if _LANGFUSE_CLIENT is not None:
        _LANGFUSE_CLIENT.flush()
