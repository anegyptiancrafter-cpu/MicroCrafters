"""End-to-end Langfuse export integration tests.

The default test drives the real Langfuse SDK pipeline (enabled client, export
filter, attribute masking, generation usage) and captures spans with an
in-memory exporter, so it runs fully offline. The cloud round-trip test writes a
real trace and is skipped unless ``LANGFUSE_INTEGRATION_TEST=1``.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src.config import Settings
from src.observability import tracing

_LIVE_INTEGRATION_ENABLED = os.getenv("LANGFUSE_INTEGRATION_TEST", "").strip() == "1"


def _inbound_attributes() -> dict[str, Any]:
    return {
        "channel": "console",
        "message_kind": "voice",
        "execution_path": "FAST_INQUIRY",
        "thread_id": "customer-0790000001",
        "input.value": "private customer text",
    }


def _capture_exporter(monkeypatch: Any) -> InMemorySpanExporter:
    """Point production Langfuse wiring at an in-memory span exporter."""
    import langfuse

    exporter = InMemorySpanExporter()
    real_client = langfuse.Langfuse

    class CapturingLangfuse(real_client):  # type: ignore[misc, valid-type]
        def __init__(self, **kwargs: Any) -> None:
            kwargs.setdefault("span_exporter", exporter)
            super().__init__(**kwargs)

    monkeypatch.setattr(langfuse, "Langfuse", CapturingLangfuse)
    return exporter


def test_enabled_langfuse_exports_masked_span_and_generation(monkeypatch: Any) -> None:
    exporter = _capture_exporter(monkeypatch)
    provider = TracerProvider()

    monkeypatch.setattr(tracing, "_LANGFUSE_CLIENT", None)
    monkeypatch.setattr(tracing, "_TRACER_CONFIGURED", True)
    monkeypatch.setattr(tracing, "_TRACER_PROVIDER", provider)
    monkeypatch.setattr(tracing, "get_tracer", provider.get_tracer)

    settings = Settings(
        _env_file=None,
        langfuse_enabled=True,
        langfuse_public_key="pk-lf-integration-test",
        langfuse_secret_key="sk-lf-integration-test",
        langfuse_host="https://langfuse.invalid",
    )

    tracing.configure_observability(settings)

    client = tracing._LANGFUSE_CLIENT
    assert client is not None

    async def emit() -> Any:
        async with tracing.traced_span(
            "langfuse-e2e-inbound",
            tracer_name="microcraft.integration",
            attributes=_inbound_attributes(),
        ) as span:
            with tracing.traced_generation(
                "langfuse-e2e-generation", model="gemini-integration-test"
            ) as generation:
                tracing.record_generation_usage(generation, input_tokens=11, output_tokens=7)
            context = span.get_span_context()

        # Spans outside the microcraft/langfuse scopes must never be exported.
        with tracing.get_tracer("httpx").start_as_current_span("GET /bot"):
            pass
        return context

    try:
        inbound_context = asyncio.run(emit())
        client.flush()
    finally:
        client.shutdown()

    spans = exporter.get_finished_spans()
    names = [span.name for span in spans]
    assert names.count("langfuse-e2e-inbound") == 1
    assert names.count("langfuse-e2e-generation") == 1
    assert "GET /bot" not in names

    inbound = next(span for span in spans if span.name == "langfuse-e2e-inbound")
    generation = next(span for span in spans if span.name == "langfuse-e2e-generation")

    inbound_attrs = dict(inbound.attributes)
    assert inbound_attrs["channel"] == "console"
    assert inbound_attrs["message_kind"] == "voice"
    assert inbound_attrs["execution_path"] == "FAST_INQUIRY"
    assert inbound_attrs["langfuse.trace.name"] == "langfuse-e2e-inbound"
    assert "thread_id" not in inbound_attrs
    assert "input.value" not in inbound_attrs

    generation_attrs = dict(generation.attributes)
    assert generation_attrs["langfuse.observation.type"] == "generation"
    assert generation_attrs["langfuse.observation.model.name"] == "gemini-integration-test"
    # Trace-level attributes propagate to nested observations, not just the root.
    assert generation_attrs["langfuse.trace.name"] == "langfuse-e2e-inbound"
    assert json.loads(generation_attrs["langfuse.observation.usage_details"]) == {
        "input": 11,
        "output": 7,
    }

    assert inbound.context.trace_id == inbound_context.trace_id
    assert generation.context.trace_id == inbound.context.trace_id
    assert generation.parent is not None
    assert generation.parent.span_id == inbound.context.span_id


@pytest.mark.skipif(
    not _LIVE_INTEGRATION_ENABLED,
    reason="set LANGFUSE_INTEGRATION_TEST=1 to write a real trace to the configured Langfuse project",
)
def test_enabled_langfuse_round_trips_span_and_generation_through_cloud(
    monkeypatch: Any,
) -> None:
    settings = Settings()
    if (
        not settings.langfuse_enabled
        or not settings.langfuse_public_key.strip()
        or not settings.langfuse_secret_key.strip()
    ):
        pytest.skip("LANGFUSE_ENABLED plus LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY required")

    monkeypatch.setattr(tracing, "_LANGFUSE_CLIENT", None)
    monkeypatch.setattr(tracing, "_TRACER_CONFIGURED", False)
    monkeypatch.setattr(tracing, "_TRACER_PROVIDER", None)

    tracing.configure_observability(settings)
    client = tracing._LANGFUSE_CLIENT
    assert client is not None
    # Spans must flow through the provider Langfuse is attached to.
    provider = tracing._TRACER_PROVIDER
    assert provider is not None
    monkeypatch.setattr(tracing, "get_tracer", provider.get_tracer)

    async def emit() -> str:
        async with tracing.traced_span(
            "langfuse-cloud-e2e-inbound",
            tracer_name="microcraft.integration",
            attributes={
                "channel": "console",
                "message_kind": "probe",
                "execution_path": "FAST_INQUIRY",
            },
        ) as span:
            with tracing.traced_generation(
                "langfuse-cloud-e2e-generation", model="gemini-integration-test"
            ) as generation:
                tracing.record_generation_usage(generation, input_tokens=2, output_tokens=1)
            return format(span.get_span_context().trace_id, "032x")

    observations: list[Any] = []
    try:
        trace_id = asyncio.run(emit())
        client.flush()

        expected = {"langfuse-cloud-e2e-inbound", "langfuse-cloud-e2e-generation"}
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            response = client.api.observations.get_many(
                trace_id=trace_id, limit=10, fields="basic,metadata"
            )
            observations = list(response.data)
            if expected <= {observation.name for observation in observations}:
                break
            time.sleep(2)

        by_name = {observation.name: observation for observation in observations}
        assert expected <= set(by_name), f"missing observations for trace {trace_id}"

        inbound = by_name["langfuse-cloud-e2e-inbound"]
        assert inbound.metadata["attributes.channel"] == "console"
        assert inbound.metadata["attributes.execution_path"] == "FAST_INQUIRY"
        assert by_name["langfuse-cloud-e2e-generation"].type == "GENERATION"
    finally:
        client.shutdown()
