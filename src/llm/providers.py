"""Unified LLM provider chain: Sandbase / Coarena / Cloudflare / Groq / Gemini / Codiv (order configurable) -> native Gemini."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from src.config import Settings
from src.observability.tracing import (
    record_generation_usage,
    redact_secrets,
    traced_generation,
)

logger = logging.getLogger(__name__)

_CUSTOM_TRANSPORT: httpx.BaseTransport | None = None
_COARENA_TRANSPORT: httpx.BaseTransport | None = None
_SANDBASE_TRANSPORT: httpx.BaseTransport | None = None
TModel = TypeVar("TModel", bound=BaseModel)

MIN_MAX_TOKENS = 1024
STRUCTURED_TEMPERATURE = 0.15
CONVERSATIONAL_TEMPERATURE = 0.35
_AUTH_COOLDOWN_SEC = 120.0
_BILLING_COOLDOWN_SEC = 60.0

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_MODE_ERR_MARKERS = (
    "json mode couldn't be met",
    "json mode could not be met",
    "couldn't be met",
    "response_format",
)
# Per-credential auth failure cache so an invalid key fails fast instead of repeating 401s every turn.
_AUTH_DISABLED_UNTIL: dict[str, float] = {}


def clear_llm_auth_cache() -> None:
    """Clear per-credential LLM auth cooldown cache (e.g. after key rotation or settings switch)."""
    _AUTH_DISABLED_UNTIL.clear()


def set_cloudflare_transport(transport: httpx.BaseTransport | None) -> None:
    """Override the httpx transport for Workers AI calls (offline tests)."""
    global _CUSTOM_TRANSPORT
    _CUSTOM_TRANSPORT = transport
    _AUTH_DISABLED_UNTIL.clear()


def get_cloudflare_transport() -> httpx.BaseTransport | None:
    return _CUSTOM_TRANSPORT


def set_coarena_transport(transport: httpx.BaseTransport | None) -> None:
    """Override the httpx transport for Coarena calls (offline tests)."""
    global _COARENA_TRANSPORT
    _COARENA_TRANSPORT = transport
    _AUTH_DISABLED_UNTIL.clear()


def get_coarena_transport() -> httpx.BaseTransport | None:
    return _COARENA_TRANSPORT


def set_sandbase_transport(transport: httpx.BaseTransport | None) -> None:
    """Override the httpx transport for Sandbase calls (offline tests)."""
    global _SANDBASE_TRANSPORT
    _SANDBASE_TRANSPORT = transport
    _AUTH_DISABLED_UNTIL.clear()


def get_sandbase_transport() -> httpx.BaseTransport | None:
    return _SANDBASE_TRANSPORT


def strip_think_tags(raw_text: str) -> str:
    """Strip DeepSeek/reasoning `<think>...</think>` blocks from model output."""
    text = (raw_text or "").strip()
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if cleaned.lower().startswith("<think>"):
        brace_idx = cleaned.find("{")
        if brace_idx != -1:
            cleaned = cleaned[brace_idx:].strip()
    return cleaned


def strip_markdown_fences(raw_text: str) -> str:
    """Strip reasoning tags and markdown code fences (```json ... ```) from LLM output."""
    text = strip_think_tags(raw_text)
    if not text:
        return ""
    fence_match = _FENCE_RE.search(text)
    if fence_match:
        return fence_match.group(1).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_first_balanced_json(raw_text: str) -> str:
    """Extract the first balanced JSON object `{...}` from text, stripping fences."""
    cleaned = strip_markdown_fences(raw_text)
    start = cleaned.find("{")
    if start == -1:
        return cleaned

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start : idx + 1].strip()
    return cleaned[start:].strip()


def extract_workers_ai_text(data: Any) -> str:
    """Normalize OpenAI `choices[0].message` and legacy Workers AI `response` payloads."""
    if not isinstance(data, dict):
        return ""

    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        first = choices[0]
        msg = first.get("message")
        content: Any = None
        if isinstance(msg, dict):
            content = msg.get("content") or msg.get("text")
        if not content:
            content = first.get("text")
        if isinstance(content, dict):
            return json.dumps(content, ensure_ascii=False)
        if isinstance(content, list):
            joined = "".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in content
            ).strip()
            if joined:
                return strip_think_tags(joined)
        if content is not None and str(content).strip():
            return strip_think_tags(str(content))

    result = data.get("result")
    raw_val = result.get("response") if isinstance(result, dict) and "response" in result else data.get("response")
    if isinstance(raw_val, (dict, list)):
        return json.dumps(raw_val, ensure_ascii=False)
    if raw_val is not None and str(raw_val).strip():
        return strip_think_tags(str(raw_val))
    return ""


def _is_json_mode_error_text(body_text: str) -> bool:
    low = (body_text or "").lower()
    return any(marker in low for marker in _JSON_MODE_ERR_MARKERS)


def _extract_cf_error_codes(resp: httpx.Response) -> list[int]:
    codes: list[int] = []
    try:
        payload = resp.json()
    except Exception:  # noqa: BLE001
        return codes
    if isinstance(payload, dict):
        for err in payload.get("errors") or []:
            if isinstance(err, dict) and "code" in err:
                with contextlib.suppress(TypeError, ValueError):
                    codes.append(int(err["code"]))
    return codes


@dataclass(frozen=True)
class LLMResponse:
    """Normalized text generation result across providers."""

    text: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    failover_errors: tuple[dict[str, Any], ...] = field(default_factory=tuple)


class _OpenAICompatClient:
    """Shared OpenAI-compatible chat-completions client with ordered failover and 401 fast-circuit."""

    provider_name: str = "openai_compat"

    def __init__(
        self,
        *,
        settings: Settings,
        api_key: str,
        model: str,
        model_chain: list[str],
        base_url: str,
        timeout_sec: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.model_chain = model_chain
        self.base_url = base_url.rstrip("/")
        self._timeout_sec = timeout_sec
        self._transport = transport
        self._client: httpx.Client | None = None
        self._lock = threading.Lock()
        self.last_errors: list[dict[str, Any]] = []

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    @property
    def available(self) -> bool:
        return False

    @property
    def _auth_cache_key(self) -> str:
        key_hash = hashlib.sha256((self.api_key or "").encode("utf-8")).hexdigest()[:16]
        return f"{self.provider_name}:{self.endpoint}:{key_hash}"

    def _is_auth_cooled_down(self) -> bool:
        until = _AUTH_DISABLED_UNTIL.get(self._auth_cache_key, 0.0)
        return time.monotonic() < until

    def _trip_auth_cooldown(self, duration_sec: float = _AUTH_COOLDOWN_SEC) -> None:
        _AUTH_DISABLED_UNTIL[self._auth_cache_key] = time.monotonic() + duration_sec

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            with self._lock:
                if self._client is None:
                    kwargs: dict[str, Any] = {"timeout": httpx.Timeout(self._timeout_sec)}
                    if self._transport is not None:
                        kwargs["transport"] = self._transport
                    self._client = httpx.Client(**kwargs)
        return self._client

    def _extra_payload_fields(self, model_id: str) -> dict[str, Any]:
        _ = model_id
        return {}

    def _post_generation(
        self,
        client: httpx.Client,
        *,
        model_id: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> httpx.Response:
        with traced_generation(
            name=f"{self.provider_name}-completion",
            model=model_id,
        ) as generation:
            response = client.post(self.endpoint, headers=headers, json=payload)
            if generation is not None:
                self._record_generation_response(generation, response)
            return response

    @staticmethod
    def _record_generation_response(generation: Any, response: httpx.Response) -> None:
        if response.status_code >= 400:
            generation.update(level="ERROR" if response.status_code >= 500 else "WARNING")
            return

        try:
            data = response.json()
        except ValueError:
            generation.update(level="ERROR")
            return

        if not isinstance(data, dict):
            generation.update(level="ERROR")
            return
        if data.get("success") is False and data.get("errors"):
            generation.update(level="ERROR")
            return

        usage = data.get("usage")
        if not isinstance(usage, dict):
            return

        record_generation_usage(
            generation,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )

    @staticmethod
    def _build_messages(
        *,
        prompt: str,
        system_prompt: str | None = None,
        schema_hint: str | None = None,
    ) -> list[dict[str, str]]:
        user_content = (
            f"{prompt}\n\nReturn ONLY valid JSON matching this JSON schema:\n{schema_hint}"
            if schema_hint
            else prompt
        )
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_content})
        return msgs

    def generate(
        self,
        *,
        prompt: str,
        system_prompt: str | None = None,
        json_mode: bool = False,
        schema_hint: str | None = None,
        max_tokens: int = MIN_MAX_TOKENS,
        temperature: float | None = None,
        require_valid_json: bool = False,
        response_model: type[BaseModel] | None = None,
    ) -> LLMResponse | None:
        """Generate text across `self.model_chain`; return None if unavailable or all fail."""
        self.last_errors = []
        if not self.available or self._is_auth_cooled_down():
            return None

        effective_max_tokens = max(MIN_MAX_TOKENS, int(max_tokens))
        effective_temp = (
            float(temperature)
            if temperature is not None
            else (
                STRUCTURED_TEMPERATURE
                if (json_mode or require_valid_json or response_model)
                else CONVERSATIONAL_TEMPERATURE
            )
        )
        messages = self._build_messages(
            prompt=prompt,
            system_prompt=system_prompt,
            schema_hint=schema_hint,
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        client = self._get_client()

        for model_id in self.model_chain:
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": effective_temp,
                "max_tokens": effective_max_tokens,
                **self._extra_payload_fields(model_id),
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}

            try:
                resp = self._post_generation(
                    client,
                    model_id=model_id,
                    headers=headers,
                    payload=payload,
                )

                if resp.status_code == 400 and json_mode:
                    body_txt = redact_secrets(resp.text)[:220]
                    self.last_errors.append(
                        {
                            "model": model_id,
                            "status_code": 400,
                            "error_type": (
                                "json_mode_rejected"
                                if _is_json_mode_error_text(body_txt)
                                else "bad_request"
                            ),
                            "detail": body_txt,
                        }
                    )
                    retry_payload = dict(payload)
                    retry_payload.pop("response_format", None)
                    resp = self._post_generation(
                        client,
                        model_id=model_id,
                        headers=headers,
                        payload=retry_payload,
                    )

                if resp.status_code in {401, 402, 403}:
                    body_txt = redact_secrets(resp.text)[:220]
                    self.last_errors.append(
                        {
                            "model": model_id,
                            "status_code": resp.status_code,
                            "error_type": "insufficient_credit" if resp.status_code == 402 else f"http_{resp.status_code}",
                            "detail": body_txt,
                        }
                    )
                    cooldown = _BILLING_COOLDOWN_SEC if resp.status_code == 402 else _AUTH_COOLDOWN_SEC
                    self._trip_auth_cooldown(cooldown)
                    logger.warning(
                        "%s %s error (HTTP %s); cooling down provider for %.0fs.",
                        self.provider_name,
                        "billing/credit" if resp.status_code == 402 else "auth",
                        resp.status_code,
                        cooldown,
                    )
                    return None

                if resp.status_code == 429:
                    codes = _extract_cf_error_codes(resp)
                    self.last_errors.append(
                        {
                            "model": model_id,
                            "status_code": 429,
                            "error_codes": codes,
                            "error_type": "reject_if_busy_3040" if 3040 in codes else "rate_limited",
                            "detail": redact_secrets(resp.text)[:220],
                        }
                    )
                    logger.warning("%s model %s returned 429; failing over.", self.provider_name, model_id)
                    continue

                if resp.status_code >= 400:
                    body_txt = redact_secrets(resp.text)[:220]
                    err_kind = (
                        "json_mode_could_not_be_met"
                        if _is_json_mode_error_text(body_txt)
                        else f"http_{resp.status_code}"
                    )
                    self.last_errors.append(
                        {
                            "model": model_id,
                            "status_code": resp.status_code,
                            "error_type": err_kind,
                            "detail": body_txt,
                        }
                    )
                    logger.warning(
                        "%s model %s failed (%s HTTP %s); failing over.",
                        self.provider_name,
                        model_id,
                        err_kind,
                        resp.status_code,
                    )
                    continue

                data = resp.json()
                if isinstance(data, dict) and data.get("success") is False and data.get("errors"):
                    err_str = redact_secrets(json.dumps(data.get("errors"), ensure_ascii=False))[:220]
                    self.last_errors.append(
                        {
                            "model": model_id,
                            "status_code": resp.status_code,
                            "error_type": (
                                "json_mode_could_not_be_met"
                                if _is_json_mode_error_text(err_str)
                                else "workers_ai_error"
                            ),
                            "detail": err_str,
                        }
                    )
                    continue

                raw_text = extract_workers_ai_text(data)
                if not raw_text:
                    self.last_errors.append(
                        {
                            "model": model_id,
                            "status_code": resp.status_code,
                            "error_type": "empty_response",
                            "detail": "Empty text payload from model",
                        }
                    )
                    continue

                final_text = strip_think_tags(raw_text)
                if json_mode or require_valid_json or response_model is not None:
                    candidate_json = extract_first_balanced_json(final_text)
                    if candidate_json.startswith("{"):
                        try:
                            json.loads(candidate_json)
                            if response_model is not None:
                                response_model.model_validate_json(candidate_json)
                            final_text = candidate_json
                        except (json.JSONDecodeError, ValidationError) as parse_exc:
                            self.last_errors.append(
                                {
                                    "model": model_id,
                                    "status_code": resp.status_code,
                                    "error_type": type(parse_exc).__name__,
                                    "detail": redact_secrets(str(parse_exc))[:220],
                                }
                            )
                            continue
                    elif require_valid_json or response_model is not None:
                        self.last_errors.append(
                            {
                                "model": model_id,
                                "status_code": resp.status_code,
                                "error_type": "missing_json_object",
                                "detail": redact_secrets(final_text)[:220],
                            }
                        )
                        continue
                    else:
                        final_text = strip_markdown_fences(final_text)

                usage = (data.get("usage") or {}) if isinstance(data, dict) else {}
                return LLMResponse(
                    text=final_text,
                    model=str((data.get("model") if isinstance(data, dict) else None) or model_id),
                    provider=self.provider_name,
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    failover_errors=tuple(self.last_errors),
                )

            except httpx.TimeoutException as exc:
                self.last_errors.append(
                    {"model": model_id, "error_type": "timeout", "detail": redact_secrets(str(exc))[:220]}
                )
                logger.warning("%s model %s timed out; failing over.", self.provider_name, model_id)
            except Exception as exc:  # noqa: BLE001
                self.last_errors.append(
                    {
                        "model": model_id,
                        "error_type": type(exc).__name__,
                        "detail": redact_secrets(str(exc))[:220],
                    }
                )
                logger.warning(
                    "%s model %s failed (%s); failing over.",
                    self.provider_name,
                    model_id,
                    redact_secrets(str(exc)),
                )

        return None

    def generate_structured(
        self,
        *,
        prompt: str,
        response_model: type[TModel],
        system_prompt: str | None = None,
        schema_hint: str | None = None,
        max_tokens: int = MIN_MAX_TOKENS,
        temperature: float = STRUCTURED_TEMPERATURE,
    ) -> tuple[TModel, LLMResponse] | None:
        """Generate and validate a Pydantic DTO across `self.model_chain`."""
        hint = schema_hint or json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        resp = self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            json_mode=True,
            schema_hint=hint,
            max_tokens=max_tokens,
            temperature=temperature,
            require_valid_json=True,
            response_model=response_model,
        )
        if resp is None:
            return None
        try:
            return response_model.model_validate_json(resp.text), resp
        except (ValidationError, json.JSONDecodeError) as exc:
            self.last_errors.append(
                {"model": resp.model, "error_type": type(exc).__name__, "detail": redact_secrets(str(exc))[:220]}
            )
            return None


def _legacy_allowed(settings: Settings, name: str, legacy: set[str]) -> bool:
    """Honour `LLM_PROVIDER_ORDER` when set, else the older `LLM_PRIMARY_PROVIDER` gating."""
    if (settings.llm_provider_order or "").strip():
        return name in settings.llm_provider_names
    return settings.llm_primary_provider.lower() in legacy


class SandbaseLLM(_OpenAICompatClient):
    """Primary OpenAI-compatible Sandbase client (default `deepseek/deepseek-v4.1-flash`)."""

    provider_name = "sandbase"

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        super().__init__(
            settings=settings,
            api_key=(settings.sandbase_api_key or "").strip().strip("<>"),
            model=settings.sandbase_model or "",
            model_chain=settings.sandbase_model_chain,
            base_url=settings.sandbase_base_url or "https://api.sandbase.ai/v1",
            timeout_sec=float(settings.sandbase_timeout_sec),
            transport=transport if transport is not None else get_sandbase_transport(),
        )

    @property
    def available(self) -> bool:
        return (
            _legacy_allowed(self.settings, "sandbase", {"sandbase", "auto"})
            and bool(self.api_key and self.model_chain)
            and not self._is_auth_cooled_down()
        )


class CoarenaLLM(_OpenAICompatClient):
    """Failover OpenAI-compatible Coarena client (default `deepseek-v4-1-flash-1017`)."""

    provider_name = "coarena"

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        super().__init__(
            settings=settings,
            api_key=(settings.coarena_api_key or "").strip().strip("<>"),
            model=settings.coarena_model or "",
            model_chain=settings.coarena_model_chain,
            base_url=settings.coarena_base_url or "https://coarena.ai/api/v1",
            timeout_sec=float(settings.coarena_timeout_sec),
            transport=transport if transport is not None else get_coarena_transport(),
        )

    @property
    def available(self) -> bool:
        return (
            _legacy_allowed(self.settings, "coarena", {"sandbase", "coarena", "auto"})
            and bool(self.api_key and self.model_chain)
            and not self._is_auth_cooled_down()
        )


class CloudflareWorkersAI(_OpenAICompatClient):
    """Failover OpenAI-compatible Cloudflare Workers AI client with `rejectIfBusy`."""

    provider_name = "cloudflare_workers_ai"

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        self.account_id = (settings.cloudflare_account_id or "").strip()
        self.api_token = (settings.cloudflare_api_token or "").strip()
        super().__init__(
            settings=settings,
            api_key=self.api_token,
            model=settings.cloudflare_model or "",
            model_chain=settings.cloudflare_model_chain,
            base_url=settings.cloudflare_base_url or "https://api.cloudflare.com/client/v4",
            timeout_sec=min(float(settings.llm_timeout_sec), 10.0),
            transport=transport if transport is not None else get_cloudflare_transport(),
        )

    @property
    def available(self) -> bool:
        return (
            _legacy_allowed(self.settings, "cloudflare", {"sandbase", "coarena", "cloudflare", "auto"})
            and bool(self.account_id and self.api_token and self.model_chain)
            and not self._is_auth_cooled_down()
        )

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/accounts/{self.account_id}/ai/v1/chat/completions"

    def _extra_payload_fields(self, model_id: str) -> dict[str, Any]:
        extra: dict[str, Any] = {"options": {"rejectIfBusy": True}}
        if any(tag in model_id.lower() for tag in ("gpt-oss", "qwen3", "glm-4.7", "gemma-4")):
            extra["reasoning_effort"] = "low"
        return extra


def _in_order(settings: Settings, name: str) -> bool:
    return name in settings.llm_provider_names


class GroqLLM(_OpenAICompatClient):
    """Groq OpenAI-compatible client (default `openai/gpt-oss-120b`)."""

    provider_name = "groq"

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        super().__init__(
            settings=settings,
            api_key=(settings.groq_api_key or "").strip().strip("<>"),
            model=settings.groq_model or "",
            model_chain=settings.groq_model_chain,
            base_url=settings.groq_base_url or "https://api.groq.com/openai/v1",
            timeout_sec=float(settings.groq_timeout_sec),
            transport=transport,
        )

    @property
    def available(self) -> bool:
        return (
            _in_order(self.settings, "groq")
            and bool(self.api_key and self.model_chain)
            and not self._is_auth_cooled_down()
        )

    def _extra_payload_fields(self, model_id: str) -> dict[str, Any]:
        if "gpt-oss" in model_id.lower():
            return {"reasoning_effort": "low"}
        return {}


class GeminiCompatLLM(_OpenAICompatClient):
    """Gemini through Google's OpenAI-compatible endpoint (no google-genai dependency)."""

    provider_name = "gemini"

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        chain = settings.gemini_compat_model_chain
        super().__init__(
            settings=settings,
            api_key=(settings.gemini_api_key or "").strip().strip("<>"),
            model=chain[0] if chain else "",
            model_chain=chain,
            base_url=settings.gemini_compat_base_url,
            timeout_sec=float(settings.gemini_timeout_sec),
            transport=transport,
        )

    @property
    def available(self) -> bool:
        return (
            _in_order(self.settings, "gemini")
            and bool(self.api_key and self.model_chain)
            and not self._is_auth_cooled_down()
        )

    def _extra_payload_fields(self, model_id: str) -> dict[str, Any]:
        effort = (self.settings.gemini_reasoning_effort or "").strip().lower()
        return {"reasoning_effort": effort} if effort in {"none", "minimal", "low", "medium", "high"} else {}


class CodivLLM(_OpenAICompatClient):
    """Codiv OpenAI-compatible safety-net client (endpoint configurable via CODIV_BASE_URL)."""

    provider_name = "codiv"

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        super().__init__(
            settings=settings,
            api_key=(settings.codiv_api_key or "").strip().strip("<>"),
            model=settings.codiv_model or "",
            model_chain=settings.codiv_model_chain,
            base_url=settings.codiv_base_url or "https://api.codiv.ai/v1",
            timeout_sec=float(settings.codiv_timeout_sec),
            transport=transport,
        )

    @property
    def available(self) -> bool:
        return (
            _in_order(self.settings, "codiv")
            and bool(self.api_key and self.model_chain)
            and not self._is_auth_cooled_down()
        )


def ordered_clients(settings: Settings, clients: dict[str, _OpenAICompatClient]) -> list[tuple[str, _OpenAICompatClient]]:
    """Clients in `LLM_PROVIDER_ORDER` order (unknown tags ignored, unlisted tags skipped)."""
    return [(name, clients[name]) for name in settings.llm_provider_names if name in clients]
