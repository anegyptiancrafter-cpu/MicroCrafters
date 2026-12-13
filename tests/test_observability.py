from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import pytest
from langfuse.types import OtelSpanIdentifier
from opentelemetry.trace import StatusCode

from src.config import Settings
from src.observability import tracing


def test_langfuse_requires_explicit_opt_in_even_when_credentials_are_present(
    monkeypatch: Any,
) -> None:
    created: list[dict[str, Any]] = []

    class FakeLangfuse:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)

    monkeypatch.setattr(tracing, "_LANGFUSE_CLIENT", None)
    monkeypatch.setitem(sys.modules, "langfuse", ModuleType("langfuse"))
    sys.modules["langfuse"].Langfuse = FakeLangfuse  # type: ignore[attr-defined]
    settings = Settings(
        _env_file=None,
        langfuse_public_key="public-key",
        langfuse_secret_key="secret-key",
    )

    tracing.configure_observability(settings)

    assert created == []


def test_enabled_langfuse_requires_both_credentials(monkeypatch: Any) -> None:
    monkeypatch.setattr(tracing, "_LANGFUSE_CLIENT", None)
    settings = Settings(_env_file=None, langfuse_enabled=True)

    with pytest.raises(ValueError, match="LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"):
        tracing.configure_observability(settings)


def test_enabled_langfuse_uses_microcraft_export_filter_and_masking(
    monkeypatch: Any,
) -> None:
    created: list[dict[str, Any]] = []

    class FakeLangfuse:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)

        def flush(self) -> None:
            return None

    fake_module = ModuleType("langfuse")
    fake_module.Langfuse = FakeLangfuse  # type: ignore[attr-defined]
    monkeypatch.setattr(tracing, "_LANGFUSE_CLIENT", None)
    monkeypatch.setitem(sys.modules, "langfuse", fake_module)
    settings = Settings(
        _env_file=None,
        app_env="production",
        langfuse_enabled=True,
        langfuse_public_key="public-key",
        langfuse_secret_key="secret-key",
        langfuse_host="https://langfuse.example",
    )

    tracing.configure_observability(settings)

    assert len(created) == 1
    config = created[0]
    assert config["public_key"] == "public-key"
    assert config["secret_key"] == "secret-key"
    assert config["base_url"] == "https://langfuse.example"
    assert config["environment"] == "production"
    assert config["tracer_provider"] is tracing._TRACER_PROVIDER
    assert config["should_export_span"](
        SimpleNamespace(instrumentation_scope=SimpleNamespace(name="microcraft.api"))
    )
    assert not config["should_export_span"](
        SimpleNamespace(instrumentation_scope=SimpleNamespace(name="httpx"))
    )
    assert callable(config["mask_otel_spans"])


def test_app_environment_is_applied_to_the_tracer_resource(monkeypatch: Any) -> None:
    monkeypatch.setattr(tracing, "_LANGFUSE_CLIENT", None)
    monkeypatch.setattr(tracing, "_TRACER_CONFIGURED", False)
    monkeypatch.setattr(tracing, "_TRACER_PROVIDER", None)
    settings = Settings(_env_file=None, app_env="staging")

    tracing.configure_observability(settings)

    assert tracing._TRACER_PROVIDER is not None
    resource = tracing._TRACER_PROVIDER.resource.attributes
    assert resource["langfuse.environment"] == "staging"
    assert resource["service.name"] == settings.otel_service_name


def test_langfuse_trace_attributes_drop_content_and_redact_secrets() -> None:
    sanitized, deleted = tracing._sanitize_trace_attributes(
        {
            "thread_id": "customer:phone-number",
            "customer_phone": "0790000001",
            "input.value": "customer transcript",
            "action": "approve",
            "authorization": "Bearer token",
            "outcome": "sk-" + ("A" * 30),
        }
    )

    assert deleted == {
        "thread_id",
        "customer_phone",
        "input.value",
        "authorization",
    }
    assert sanitized == {
        "action": "approve",
        "outcome": "[REDACTED_TOKEN]",
    }


def test_langfuse_base_url_environment_name_is_supported(monkeypatch: Any) -> None:
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://regional.langfuse.example")
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)

    settings = Settings(_env_file=None)

    assert settings.langfuse_host == "https://regional.langfuse.example"


def test_langfuse_mask_callback_returns_sdk_patch_for_sensitive_attributes() -> None:
    identifier = OtelSpanIdentifier(trace_id="1" * 32, span_id="2" * 16)
    params = SimpleNamespace(
        spans={
            identifier: SimpleNamespace(
                attributes={
                    "thread_id": "customer:0790000001",
                    "input.value": "voice transcript",
                    "action": "approve",
                    "outcome": "sk-" + ("A" * 30),
                }
            )
        }
    )

    result = tracing._mask_otel_spans(params=params)

    assert result is not None
    patch = result.span_patches[identifier]
    assert patch is not None
    assert set(patch.delete_attributes) == {"thread_id", "input.value"}
    assert patch.set_attributes == {"outcome": "[REDACTED_TOKEN]"}


async def test_shared_inbound_span_records_only_non_customer_metadata(
    monkeypatch: Any,
) -> None:
    attributes: dict[str, Any] = {}
    span_names: list[str] = []

    class FakeSpan:
        def __enter__(self) -> FakeSpan:
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def set_attribute(self, key: str, value: Any) -> None:
            attributes[key] = value

        def set_status(self, status: Any) -> None:
            attributes["status"] = status

    class FakeTracer:
        def start_as_current_span(self, name: str, **kwargs: Any) -> FakeSpan:
            span_names.append(name)
            attributes.update(kwargs)
            return FakeSpan()

    monkeypatch.setattr(tracing, "get_tracer", lambda _: FakeTracer())

    async def operation() -> dict[str, Any]:
        return {"execution_path": "COMMAND_HELP", "interrupted": False}

    result = await tracing.trace_inbound(
        channel="console",
        message_kind="command",
        operation=operation,
    )

    assert span_names == ["handle_inbound"]
    assert attributes == {
        "record_exception": False,
        "set_status_on_exception": False,
        "channel": "console",
        "message_kind": "command",
        "execution_path": "COMMAND_HELP",
        "interrupted": False,
        "langfuse.trace.name": "handle_inbound",
    }
    assert result["execution_path"] == "COMMAND_HELP"


def test_child_span_does_not_rename_the_trace(monkeypatch: Any) -> None:
    attributes: list[dict[str, Any]] = []
    parent = object()

    class FakeSpan:
        def __init__(self) -> None:
            self.parent = parent
            self.recorded: dict[str, Any] = {}
            attributes.append(self.recorded)

        def __enter__(self) -> FakeSpan:
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def set_attribute(self, key: str, value: Any) -> None:
            self.recorded[key] = value

        def set_status(self, status: Any) -> None:
            self.recorded["status"] = status

    class FakeTracer:
        def start_as_current_span(self, _name: str, **_: Any) -> FakeSpan:
            return FakeSpan()

    monkeypatch.setattr(tracing, "get_tracer", lambda _: FakeTracer())

    async def run() -> None:
        async with tracing.traced_span(
            "child-operation",
            tracer_name="microcraft.child",
            attributes={"action": "approve"},
        ):
            pass

    asyncio.run(run())

    assert attributes == [{"action": "approve"}]


async def test_failed_inbound_trace_records_generic_error_without_exception_text(
    monkeypatch: Any,
) -> None:
    attributes: dict[str, Any] = {}

    class FakeSpan:
        def __enter__(self) -> FakeSpan:
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def set_attribute(self, key: str, value: Any) -> None:
            attributes[key] = value

        def set_status(self, status: Any) -> None:
            attributes["status"] = status

    class FakeTracer:
        def start_as_current_span(self, _name: str, **kwargs: Any) -> FakeSpan:
            attributes.update(kwargs)
            return FakeSpan()

    monkeypatch.setattr(tracing, "get_tracer", lambda _: FakeTracer())

    async def failing_operation() -> dict[str, Any]:
        raise RuntimeError("private customer text")

    with pytest.raises(RuntimeError, match="private customer text"):
        await tracing.trace_inbound(
            channel="telegram",
            message_kind="text",
            operation=failing_operation,
        )

    status = attributes["status"]
    assert status.status_code is StatusCode.ERROR
    assert status.description is None
    assert "private customer text" not in repr(attributes)


def test_langfuse_sdk_observations_pass_the_export_filter() -> None:
    span = SimpleNamespace(instrumentation_scope=SimpleNamespace(name="langfuse-sdk"))

    assert tracing._should_export_microcraft_span(span)


def test_langfuse_generation_mask_keeps_model_usage_and_drops_io() -> None:
    sanitized, deleted = tracing._sanitize_trace_attributes(
        {
            "langfuse.observation.type": "generation",
            "langfuse.observation.model.name": "gemini-3.5-flash-lite",
            "langfuse.observation.usage_details": '{"input":17,"output":5}',
            "langfuse.observation.level": "ERROR",
            "langfuse.observation.status_message": "Model generation failed",
            "langfuse.observation.input": "private customer message",
            "langfuse.observation.output": "private customer reply",
            "langfuse.observation.metadata": '{"thread_id":"private"}',
        }
    )

    assert sanitized == {
        "langfuse.observation.type": "generation",
        "langfuse.observation.model.name": "gemini-3.5-flash-lite",
        "langfuse.observation.usage_details": '{"input":17,"output":5}',
        "langfuse.observation.level": "ERROR",
        "langfuse.observation.status_message": "Model generation failed",
    }
    assert deleted == {
        "langfuse.observation.input",
        "langfuse.observation.output",
        "langfuse.observation.metadata",
    }


def test_langfuse_generation_mask_rejects_freeform_status_text() -> None:
    sanitized, deleted = tracing._sanitize_trace_attributes(
        {
            "langfuse.observation.level": "ERROR: private details",
            "langfuse.observation.status_message": "private customer text",
        }
    )

    assert sanitized == {}
    assert deleted == {
        "langfuse.observation.level",
        "langfuse.observation.status_message",
    }


def test_traced_generation_records_only_generic_error_status(
    monkeypatch: Any,
) -> None:
    observation_options: list[dict[str, Any]] = []
    observation_updates: list[dict[str, Any]] = []
    observation_exited_with_exception: list[bool] = []

    class FakeObservation:
        def __enter__(self) -> FakeObservation:
            return self

        def __exit__(self, exc_type: Any, *_: Any) -> bool:
            observation_exited_with_exception.append(exc_type is not None)
            return False

        def update(self, **kwargs: Any) -> None:
            observation_updates.append(kwargs)

    class FakeClient:
        def start_as_current_observation(self, **kwargs: Any) -> FakeObservation:
            observation_options.append(kwargs)
            return FakeObservation()

    monkeypatch.setattr(tracing, "_LANGFUSE_CLIENT", FakeClient())

    with pytest.raises(RuntimeError, match="private customer text"), tracing.traced_generation(
        "generate-reply", model="gemini-test"
    ):
        raise RuntimeError("private customer text")

    assert observation_options == [
        {"as_type": "generation", "name": "generate-reply", "model": "gemini-test"}
    ]
    assert observation_updates == [
        {"level": "ERROR", "status_message": "Model generation failed"}
    ]
    assert observation_exited_with_exception == [False]


def test_generation_usage_accepts_only_nonnegative_integer_counts() -> None:
    updates: list[dict[str, Any]] = []

    class FakeObservation:
        def update(self, **kwargs: Any) -> None:
            updates.append(kwargs)

    observation = FakeObservation()

    tracing.record_generation_usage(
        observation,
        input_tokens=12,
        output_tokens=-1,
    )
    tracing.record_generation_usage(
        observation,
        input_tokens=True,
        output_tokens="private",
    )

    assert updates == [{"usage_details": {"input": 12}}]


def test_llm_provider_generation_records_model_and_usage_without_payload(
    monkeypatch: Any,
) -> None:
    from src.llm.providers import CloudflareWorkersAI

    observations: list[dict[str, Any]] = []

    class FakeObservation:
        def __init__(self, record: dict[str, Any]) -> None:
            self.record = record

        def __enter__(self) -> FakeObservation:
            return self

        def __exit__(self, *_: Any) -> bool:
            return False

        def update(self, **kwargs: Any) -> None:
            self.record["updates"].append(kwargs)

    class FakeLangfuseClient:
        def start_as_current_observation(self, **kwargs: Any) -> FakeObservation:
            record = {"options": kwargs, "updates": []}
            observations.append(record)
            return FakeObservation(record)

    monkeypatch.setattr(tracing, "_LANGFUSE_CLIENT", FakeLangfuseClient())
    settings = Settings(
        _env_file=None,
        llm_primary_provider="cloudflare",
        cloudflare_account_id="test-account",
        cloudflare_api_token="test-token",
        cloudflare_model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    )
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(
            200,
            json={
                "model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                "choices": [{"message": {"content": "private generated reply"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            },
        )
    )
    provider = CloudflareWorkersAI(settings, transport=transport)

    result = provider.generate(prompt="private customer prompt")

    assert result is not None
    assert observations == [
        {
            "options": {
                "as_type": "generation",
                "name": "cloudflare_workers_ai-completion",
                "model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
            },
            "updates": [{"usage_details": {"input": 11, "output": 7}}],
        }
    ]


def test_gemini_extractor_generation_records_usage_without_prompt_or_result(
    monkeypatch: Any,
) -> None:
    from src.engine.menu_matcher import MenuMatcher
    from src.system2.extractor import System2Extractor

    observations: list[dict[str, Any]] = []

    class FakeObservation:
        def __init__(self, record: dict[str, Any]) -> None:
            self.record = record

        def __enter__(self) -> FakeObservation:
            return self

        def __exit__(self, *_: Any) -> bool:
            return False

        def update(self, **kwargs: Any) -> None:
            self.record["updates"].append(kwargs)

    class FakeLangfuseClient:
        def start_as_current_observation(self, **kwargs: Any) -> FakeObservation:
            record = {"options": kwargs, "updates": []}
            observations.append(record)
            return FakeObservation(record)

    class FakeModels:
        def generate_content(self, **_: Any) -> Any:
            return SimpleNamespace(
                text='{"items": [], "delivery_mode": "unknown"}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=8,
                    candidates_token_count=3,
                ),
            )

    class FakeGenAIClient:
        def __init__(self, **_: Any) -> None:
            self.models = FakeModels()

    google_module = ModuleType("google")
    google_module.__path__ = []  # type: ignore[attr-defined]
    genai_module = ModuleType("google.genai")
    genai_module.Client = FakeGenAIClient  # type: ignore[attr-defined]
    types_module = ModuleType("google.genai.types")
    types_module.GenerateContentConfig = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    genai_module.types = types_module  # type: ignore[attr-defined]
    google_module.genai = genai_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.genai", genai_module)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_module)
    monkeypatch.setattr(tracing, "_LANGFUSE_CLIENT", FakeLangfuseClient())

    settings = Settings(_env_file=None, gemini_api_key="test-key", system1_backend="rule")
    matcher = MenuMatcher.from_files(
        settings.resolve_path(settings.menu_catalog_path),
        settings.resolve_path(settings.delivery_zones_path),
    )
    result = System2Extractor(settings, matcher).extract("private customer message")

    assert result.items == []
    assert observations == [
        {
            "options": {
                "as_type": "generation",
                "name": "extract-order",
                "model": settings.gemini_primary_model,
            },
            "updates": [{"usage_details": {"input": 8, "output": 3}}],
        }
    ]
