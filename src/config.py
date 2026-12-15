"""Application settings and environment configuration for MicroCraft."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed runtime configuration loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_env: str = Field(default="development")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    # Shared secret required on every /api/* request (Judge Console + operator APIs).
    # Empty is allowed only outside production; production fails closed without it.
    console_auth_token: str = Field(default="")
    log_level: str = Field(default="INFO")
    local_fallback: bool = Field(default=True)
    strict_live_ai: bool = Field(default=False)

    # Postgres (Supabase transaction-pooler URI). Blank = local SQLite files below.
    database_url: str = Field(default="")
    # Vercel injects VERCEL=1; serverless mode skips background loops and uses /tmp.
    serverless: bool = Field(default=False, validation_alias=AliasChoices("SERVERLESS", "VERCEL"))
    # Bearer secret Vercel Cron sends to /api/cron/* (set CRON_SECRET in project env).
    cron_secret: str = Field(default="")
    dashboard_jwt_secret: str = Field(default="")

    sqlite_db_path: str = Field(default="data/runtime/microcraft.db")
    checkpoint_db_path: str = Field(default="data/runtime/langgraph_checkpoints.db")
    invoice_output_dir: str = Field(default="data/runtime/invoices")

    menu_catalog_path: str = Field(default="data/menu_catalog.json")
    menu_knowledge_path: str = Field(default="data/menu_knowledge.json")
    recipes_bom_path: str = Field(default="data/recipes_bom.json")
    delivery_zones_path: str = Field(default="data/delivery_zones.json")

    # Speech-to-Text (STT)
    stt_primary_provider: str = Field(default="elevenlabs")
    elevenlabs_api_key: str = Field(default="")
    elevenlabs_scribe_model: str = Field(default="scribe_v2")
    openai_api_key: str = Field(default="")
    openai_stt_model: str = Field(default="gpt-4o-transcribe")
    whisper_model_size: str = Field(default="base")
    stt_min_confidence: float = Field(default=0.55)

    # LLM Extraction & Conversational Replies
    gemini_api_key: str = Field(default="")
    gemini_primary_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_fallback_model: str = Field(default="gemini-3.8-flash")
    gemini_fallback_models: str = Field(default="gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash")

    # Primary LLM provider chain:
    # Sandbase (DeepSeek V4.1 Flash) -> Coarena (DeepSeek V4.1 Flash 1017)
    # -> Cloudflare Workers AI -> Gemini -> deterministic fallback.
    llm_primary_provider: str = Field(default="sandbase")
    sandbase_api_key: str = Field(default="")
    sandbase_model: str = Field(default="deepseek/deepseek-v4.1-flash")
    sandbase_fallback_models: str = Field(
        default="deepseek/deepseek-v4.1-flash:free,deepseek/deepseek-v4.1-flash-economy"
    )
    sandbase_base_url: str = Field(default="https://api.sandbase.ai/v1")
    sandbase_timeout_sec: float = Field(default=20.0, ge=1.0)

    coarena_api_key: str = Field(default="")
    coarena_model: str = Field(default="deepseek-v4-1-flash-1017")
    coarena_fallback_models: str = Field(default="")
    coarena_base_url: str = Field(default="https://coarena.ai/api/v1")
    coarena_timeout_sec: float = Field(default=20.0, ge=1.0)

    cloudflare_account_id: str = Field(default="")
    cloudflare_api_token: str = Field(default="")
    cloudflare_model: str = Field(default="@cf/openai/gpt-oss-120b")
    cloudflare_fallback_models: str = Field(
        default="@cf/meta/llama-3.3-70b-instruct-fp8-fast,@cf/mistralai/mistral-small-3.1-24b-instruct"
    )
    cloudflare_base_url: str = Field(default="https://api.cloudflare.com/client/v4")
    llm_timeout_sec: float = Field(default=10.0, ge=1.0)

    # Optional explicit provider order, e.g. "gemini,groq,codiv". Empty = legacy order
    # (sandbase -> coarena -> cloudflare) with groq/codiv appended when keyed; Gemini is then the
    # native last-resort fallback. Put "gemini" in the list to use it through the OpenAI-compatible API.
    llm_provider_order: str = Field(default="")

    # Gemini through Google's OpenAI-compatible endpoint (httpx only: works on Vercel).
    gemini_compat_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai"
    )
    gemini_compat_models: str = Field(default="")
    gemini_models: str = Field(default="")  # alias-style comma list (GEMINI_MODELS)
    gemini_reasoning_effort: str = Field(default="")  # low | medium | high | none (blank = model default)
    gemini_timeout_sec: float = Field(default=20.0, ge=1.0)

    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="openai/gpt-oss-120b")
    groq_fallback_models: str = Field(default="")
    groq_models: str = Field(default="")  # full comma list (GROQ_MODELS); overrides model + fallbacks
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1")
    groq_timeout_sec: float = Field(default=20.0, ge=1.0)

    codiv_api_key: str = Field(default="")
    codiv_model: str = Field(default="diffusiongemma-26b")
    codiv_fallback_models: str = Field(default="")
    codiv_base_url: str = Field(default="https://api.codiv.ai/v1")
    codiv_timeout_sec: float = Field(default=20.0, ge=1.0)

    # Telegram Bot API (Primary Channel)
    telegram_bot_token: str = Field(default="")
    telegram_mode: str = Field(default="polling")
    telegram_webhook_secret: str = Field(default="")
    telegram_webhook_url: str = Field(default="")
    telegram_api_base_url: str = Field(default="https://api.telegram.org")
    owner_telegram_chat_id: str = Field(default="")
    approval_reminder_min: int = Field(default=10, ge=1)
    telegram_max_text_chars: int = Field(default=2000, ge=100)
    telegram_rate_limit_per_min: int = Field(default=20, ge=1)
    telegram_max_audio_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)
    telegram_max_audio_duration_sec: int = Field(default=180, ge=5)

    # Agent Budgets & Watchdog
    agent_max_steps: int = Field(default=10, ge=1)
    agent_max_replans: int = Field(default=2, ge=0)
    agent_max_wall_sec: float = Field(default=45.0, ge=1.0)
    agent_max_tokens: int = Field(default=24000, ge=500)
    agent_max_cost_usd: float = Field(default=0.05, ge=0.001)
    agent_plan_rate_limit_per_min: int = Field(default=15, ge=1)

    # Proactive Scheduler (C1)
    proactive_scheduler_enabled: bool = Field(default=True)
    proactive_digest_hour: int = Field(default=7, ge=0, le=23)
    proactive_digest_minute: int = Field(default=30, ge=0, le=59)
    proactive_followup_hours: float = Field(default=2.0, ge=0.05)
    proactive_tick_interval_sec: float = Field(default=60.0, ge=0.1)

    # Demo & Privacy
    demo_mode: bool = Field(default=False)
    demo_owner_code: str = Field(default="")
    pseudonym_salt: str = Field(default="")

    # WhatsApp Cloud API (Secondary Channel)
    whatsapp_api_version: str = Field(default="v21.0")
    whatsapp_phone_number_id: str = Field(default="")
    whatsapp_access_token: str = Field(default="")
    whatsapp_verify_token: str = Field(default="")
    whatsapp_app_secret: str = Field(default="")
    owner_whatsapp_number: str = Field(default="0790000999")
    bakery_name_ar: str = Field(default="مخبز وحلويات الجادور البيتي")
    bakery_name_en: str = Field(default="MicroCraft Artisan Bakery")

    # Google Workspace
    google_service_account_json: str = Field(default="")
    google_calendar_credentials_json: str = Field(default="")
    google_sheets_spreadsheet_id: str = Field(default="")
    google_calendar_id: str = Field(default="primary")
    timezone: str = Field(default="Asia/Amman")
    max_oven_units_per_slot: int = Field(default=6)

    # Observability
    otel_service_name: str = Field(default="microcraft-agent")
    otel_exporter_otlp_endpoint: str = Field(default="")
    langfuse_enabled: bool = Field(default=False)
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        validation_alias=AliasChoices("LANGFUSE_BASE_URL", "LANGFUSE_HOST"),
    )

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve a relative configuration path against PROJECT_ROOT."""
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path

    @property
    def sqlite_db_file(self) -> Path:
        return self.resolve_path(self.sqlite_db_path)

    @property
    def checkpoint_db_file(self) -> Path:
        return self.resolve_path(self.checkpoint_db_path)

    @property
    def invoice_dir_path(self) -> Path:
        if self.serverless and not Path(self.invoice_output_dir).is_absolute():
            return Path("/tmp/wasla-invoices")  # noqa: S108 - Vercel's only writable path
        return self.resolve_path(self.invoice_output_dir)

    @model_validator(mode="after")
    def _serverless_writable_paths(self) -> Settings:
        """Vercel's project directory is read-only: keep every local file path under /tmp."""
        if self.serverless:
            self.sqlite_db_path = "/tmp/wasla/microcraft.db"  # noqa: S108
            self.checkpoint_db_path = "/tmp/wasla/langgraph_checkpoints.db"  # noqa: S108
        return self

    @property
    def llm_provider_names(self) -> list[str]:
        """Ordered provider tags for the OpenAI-compatible chain."""
        explicit = [p.strip().lower() for p in self.llm_provider_order.split(",") if p.strip()]
        if explicit:
            return list(dict.fromkeys(explicit))
        newer = ["gemini", "groq", "codiv"]
        primary = (self.llm_primary_provider or "").strip().lower()
        if primary in newer:
            # LLM_PRIMARY_PROVIDER=gemini -> gemini, groq, codiv (legacy providers are switched off).
            return [primary, *[p for p in newer if p != primary]]
        # Gemini stays the native last-resort fallback unless "gemini" is chosen explicitly.
        return ["sandbase", "coarena", "cloudflare", "groq", "codiv"]

    @staticmethod
    def _chain(primary: str, extras: str) -> list[str]:
        head = (primary or "").strip()
        tail = [m.strip() for m in extras.split(",") if m.strip()]
        return list(dict.fromkeys([*([head] if head else []), *tail]))

    @property
    def groq_model_chain(self) -> list[str]:
        if self.groq_models.strip():
            return self._chain("", self.groq_models)
        return self._chain(self.groq_model, self.groq_fallback_models)

    @property
    def codiv_model_chain(self) -> list[str]:
        return self._chain(self.codiv_model, self.codiv_fallback_models)

    @property
    def gemini_compat_model_chain(self) -> list[str]:
        """Gemini models for the OpenAI-compatible endpoint (explicit list or the native chain)."""
        raw = self.gemini_compat_models or self.gemini_models
        explicit = [m.strip() for m in raw.split(",") if m.strip()]
        return list(dict.fromkeys(explicit or self.gemini_model_chain))

    @property
    def sandbase_model_chain(self) -> list[str]:
        """Ordered deduplicated list of configured Sandbase models."""
        primary = (self.sandbase_model or "").strip()
        extras = [m.strip() for m in self.sandbase_fallback_models.split(",") if m.strip()]
        return list(dict.fromkeys([*([primary] if primary else []), *extras]))

    @property
    def coarena_model_chain(self) -> list[str]:
        """Ordered deduplicated list of configured Coarena models."""
        primary = (self.coarena_model or "").strip()
        extras = [m.strip() for m in self.coarena_fallback_models.split(",") if m.strip()]
        return list(dict.fromkeys([*([primary] if primary else []), *extras]))

    @property
    def cloudflare_model_chain(self) -> list[str]:
        """Ordered deduplicated list of configured Cloudflare Workers AI models."""
        primary = (self.cloudflare_model or "").strip()
        extras = [m.strip() for m in self.cloudflare_fallback_models.split(",") if m.strip()]
        return list(dict.fromkeys([*([primary] if primary else []), *extras]))

    @property
    def gemini_model_chain(self) -> list[str]:
        """Ordered deduplicated list of configured Gemini models + fallbacks."""
        extras = [m.strip() for m in self.gemini_fallback_models.split(",") if m.strip()]
        return list(
            dict.fromkeys([self.gemini_primary_model, self.gemini_fallback_model, *extras])
        )

    def ensure_runtime_dirs(self) -> None:
        """Create runtime directories and select the database backend."""
        from src.sqlite_utils import configure_database

        configure_database(self.database_url)
        if self.serverless and not self.database_url.strip():
            raise RuntimeError(
                "DATABASE_URL is required on Vercel: the filesystem is read-only/ephemeral, so set "
                "the Supabase transaction-pooler URI in the project's environment variables."
            )
        if not self.database_url.strip():
            self.sqlite_db_file.parent.mkdir(parents=True, exist_ok=True)
            self.checkpoint_db_file.parent.mkdir(parents=True, exist_ok=True)
        self.invoice_dir_path.mkdir(parents=True, exist_ok=True)


_ACTIVE_SETTINGS: Settings | None = None
_RUNTIME_DIRS_READY: set[tuple[str, str, str]] = set()


def set_active_settings(settings: Settings | None) -> None:
    """Override active runtime settings and clear stale backend caches."""
    global _ACTIVE_SETTINGS
    _ACTIVE_SETTINGS = settings
    _RUNTIME_DIRS_READY.clear()
    if settings is not None:
        settings.ensure_runtime_dirs()
        _RUNTIME_DIRS_READY.add(
            (
                str(settings.sqlite_db_path),
                str(settings.checkpoint_db_path),
                str(settings.invoice_output_dir),
            )
        )
    clear_runtime_caches()


def clear_runtime_caches() -> None:
    """Invalidate process-wide MCP backend, tenancy, and invoice caches."""
    import contextlib

    with contextlib.suppress(Exception):
        from src.mcp_servers import (
            calendar_server,
            invoice_server,
            sheets_server,
            telegram_server,
            whatsapp_server,
        )

        for mod in (
            sheets_server,
            calendar_server,
            invoice_server,
            telegram_server,
            whatsapp_server,
        ):
            cache = getattr(mod, "_BACKEND_CACHE", None)
            if isinstance(cache, dict):
                cache.clear()
        ready_inv = getattr(invoice_server, "_INVOICE_TABLE_READY", None)
        if isinstance(ready_inv, set):
            ready_inv.clear()
    with contextlib.suppress(Exception):
        from src.tenancy import clear_tenant_cache

        clear_tenant_cache()
    with contextlib.suppress(Exception):
        from src.llm.providers import clear_llm_auth_cache

        clear_llm_auth_cache()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    settings = Settings()
    settings.ensure_runtime_dirs()
    return settings


def get_active_settings() -> Settings:
    """Return active overridden settings if set, else default cached Settings."""
    if _ACTIVE_SETTINGS is not None:
        key = (
            str(_ACTIVE_SETTINGS.sqlite_db_path),
            str(_ACTIVE_SETTINGS.checkpoint_db_path),
            str(_ACTIVE_SETTINGS.invoice_output_dir),
        )
        if key not in _RUNTIME_DIRS_READY:
            _ACTIVE_SETTINGS.ensure_runtime_dirs()
            _RUNTIME_DIRS_READY.add(key)
        return _ACTIVE_SETTINGS
    return get_settings()
