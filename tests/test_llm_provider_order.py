"""Provider ordering + Gemini/Groq/Codiv OpenAI-compatible clients."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from src.config import Settings
from src.llm.providers import CodivLLM, GeminiCompatLLM, GroqLLM, ordered_clients
from src.system2.responder import System2Responder


def _settings(tmp_path: Path, **kw: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "sqlite_db_path": str(tmp_path / "m.db"),
        "checkpoint_db_path": str(tmp_path / "c.db"),
        "invoice_output_dir": str(tmp_path / "inv"),
        "sandbase_api_key": "",
        "coarena_api_key": "",
        "cloudflare_account_id": "",
        "cloudflare_api_token": "",
        "gemini_api_key": "",
        "groq_api_key": "",
        "codiv_api_key": "",
        "telegram_bot_token": "",
        "database_url": "",
    }
    values.update(kw)
    return Settings(**values)


def _ok(model_seen: list[str], urls: list[str]):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model_seen.append(body["model"])
        urls.append(str(request.url))
        return httpx.Response(
            200, json={"model": body["model"], "choices": [{"message": {"content": "اهلا"}}]}
        )

    return handler


def test_default_order_is_legacy_then_new_without_gemini_compat(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    assert s.llm_provider_names == ["sandbase", "coarena", "cloudflare", "groq", "codiv"]


def test_explicit_order_and_responder_chain(tmp_path: Path) -> None:
    s = _settings(
        tmp_path,
        llm_provider_order="gemini, groq ,codiv",
        gemini_api_key="g-key",
        groq_api_key="q-key",
        sandbase_api_key="sb-key",  # present but not in the order -> must be skipped
    )
    r = System2Responder(s)
    assert [t for t, _ in r.compat_clients] == ["gemini", "groq", "codiv"]
    avail = {t: c.available for t, c in r.compat_clients}
    assert avail == {"gemini": True, "groq": True, "codiv": False}
    assert r.sandbase.available is False


def test_gemini_compat_endpoint_models_and_groq_payload(tmp_path: Path) -> None:
    s = _settings(
        tmp_path,
        llm_provider_order="gemini,groq",
        gemini_api_key="g-key",
        gemini_primary_model="gemini-3.5-flash-lite",
        gemini_fallback_model="gemini-3-flash-preview",
        gemini_fallback_models="",
        groq_api_key="q-key",
        groq_model="qwen/qwen3.8-27b",
        groq_fallback_models="openai/gpt-oss-120b,openai/gpt-oss-20b",
    )
    seen: list[str] = []
    urls: list[str] = []
    gem = GeminiCompatLLM(s, transport=httpx.MockTransport(_ok(seen, urls)))
    assert gem.model_chain == ["gemini-3.5-flash-lite", "gemini-3-flash-preview"]
    res = gem.generate(prompt="hi", max_tokens=64)
    assert res is not None and res.provider == "gemini" and res.model == "gemini-3.5-flash-lite"
    assert urls[-1] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

    groq = GroqLLM(s, transport=httpx.MockTransport(_ok(seen, urls)))
    assert groq.model_chain == ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    assert groq._extra_payload_fields("openai/gpt-oss-20b") == {"reasoning_effort": "low"}
    assert groq._extra_payload_fields("qwen/qwen3.8-27b") == {}
    assert groq.generate(prompt="hi", max_tokens=64) is not None
    assert urls[-1] == "https://api.groq.com/openai/v1/chat/completions"


def test_failover_across_providers_in_order(tmp_path: Path) -> None:
    s = _settings(tmp_path, llm_provider_order="gemini,groq", gemini_api_key="g", groq_api_key="q")
    calls: list[str] = []

    def gem_429(request: httpx.Request) -> httpx.Response:
        calls.append("gemini")
        return httpx.Response(429, json={"error": {"message": "quota"}})

    seen: list[str] = []
    urls: list[str] = []
    r = System2Responder(s)
    r.gemini_compat = GeminiCompatLLM(s, transport=httpx.MockTransport(gem_429))
    r.groq = GroqLLM(s, transport=httpx.MockTransport(_ok(seen, urls)))
    got = None
    for _tag, client in r.compat_clients:
        got = client.generate(prompt="x", max_tokens=32)
        if got is not None:
            break
    assert calls and got is not None and got.provider == "groq"


def test_codiv_requires_key_and_uses_configured_base(tmp_path: Path) -> None:
    s = _settings(tmp_path, codiv_api_key="c", codiv_base_url="https://example.test/v1/")
    c = CodivLLM(s)
    assert c.available and c.endpoint == "https://example.test/v1/chat/completions"
    assert [t for t, _ in ordered_clients(s, {"codiv": c})] == ["codiv"]


def test_primary_provider_gemini_and_list_style_env_names(tmp_path: Path) -> None:
    """The user's .env style: LLM_PRIMARY_PROVIDER=gemini + GROQ_MODELS / GEMINI_MODELS lists."""
    s = _settings(
        tmp_path,
        llm_primary_provider="gemini",
        gemini_api_key="g",
        gemini_models="gemini-3.5-flash-lite,gemini-3-flash-preview",
        gemini_reasoning_effort="low",
        groq_api_key="q",
        groq_models="qwen/qwen3.8-27b,openai/gpt-oss-120b,openai/gpt-oss-20b",
        sandbase_api_key="old",
    )
    assert s.llm_provider_names == ["gemini", "groq", "codiv"]
    r = System2Responder(s)
    assert [t for t, _ in r.compat_clients] == ["gemini", "groq", "codiv"]
    assert r.sandbase.available is False and r.coarena.available is False
    assert r.gemini_compat.model_chain == ["gemini-3.5-flash-lite", "gemini-3-flash-preview"]
    assert r.groq.model_chain[0] == "qwen/qwen3.8-27b" and len(r.groq.model_chain) == 3
    assert r.gemini_compat._extra_payload_fields("x") == {"reasoning_effort": "low"}


def test_serverless_keeps_local_paths_under_tmp(tmp_path: Path) -> None:
    s = _settings(tmp_path, serverless=True, database_url="postgresql://x", sqlite_db_path="data/runtime/m.db")
    assert s.sqlite_db_path.startswith("/tmp/wasla/")
    assert s.checkpoint_db_path.startswith("/tmp/wasla/")
    assert "/tmp/wasla/" in s.sqlite_db_file.as_posix()
    assert "/tmp/wasla/" in s.checkpoint_db_file.as_posix()
