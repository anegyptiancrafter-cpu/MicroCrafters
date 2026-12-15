"""Per-bakery data isolation.

Every bakery (dashboard account) owns a private data space: a Postgres schema (``t_<id>``) or, on
local SQLite, a per-tenant database file. The active tenant travels in a ``ContextVar`` and is
applied at the single connection choke point (:func:`src.sqlite_utils.connect_sqlite`), so every
store (orders, inventory, oven, approvals, audit ledger, outboxes) is isolated without touching
their queries. ``None`` selects the shared/legacy space (also where accounts and routing live).
"""

from __future__ import annotations

import contextlib
import hashlib
import re
import threading
from collections.abc import Iterator
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

_TENANT: ContextVar[str | None] = ContextVar("microcraft_tenant", default=None)
_TENANT_RE = re.compile(r"^t_[a-z0-9]{6,40}$")
_READY: set[str] = set()
_LOCK = threading.Lock()


def current_tenant() -> str | None:
    return _TENANT.get()


def set_tenant(tenant: str | None) -> None:
    if tenant is not None and not _TENANT_RE.match(tenant):
        raise ValueError("invalid_tenant")
    _TENANT.set(tenant)


@contextlib.contextmanager
def tenant_scope(tenant: str | None) -> Iterator[None]:
    if tenant is not None and not _TENANT_RE.match(tenant):
        raise ValueError("invalid_tenant")
    token = _TENANT.set(tenant)
    try:
        yield
    finally:
        _TENANT.reset(token)


def tenant_for_user(user_id: str) -> str:
    """Stable tenant id for a dashboard account ("usr-abc123" -> "t_abc123")."""
    core = re.sub(r"[^a-z0-9]", "", user_id.lower().removeprefix("usr-"))
    return f"t_{core}"


def valid_tenant(tenant: str | None) -> bool:
    return bool(tenant and _TENANT_RE.match(tenant))


def clear_tenant_cache() -> None:
    """Clear cached tenant initialization state (e.g. on DB switch or test reset)."""
    with _LOCK:
        _READY.clear()
    with _ROUTE_LOCK:
        _ROUTE_TABLE_READY.clear()


def ensure_tenant(engine: Any, tenant: str) -> None:
    """Create the tenant's schema/tables and seed its inventory once per process."""
    if tenant in _READY:
        return
    with _LOCK:
        if tenant in _READY:
            return
        from src.sqlite_utils import get_pg_store

        store = get_pg_store()
        if store is not None:
            with tenant_scope(None):
                conn = store.connect()
                try:
                    conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{tenant}"')
                    conn.commit()
                finally:
                    conn.close()
        with tenant_scope(tenant):
            from src.mcp_servers import (
                calendar_server,
                sheets_server,
                telegram_server,
                whatsapp_server,
            )

            engine.nodes.ledger._init_schema()
            engine.nodes.memory_store._init_schema()
            engine.nodes.gateway.ensure_sheets_schema()
            for backend in (
                sheets_server._backend(),
                calendar_server._backend(),
                telegram_server._backend(),
                whatsapp_server._backend(),
            ):
                backend._init_schema()
                if hasattr(backend, "seed_defaults_if_empty"):
                    backend.seed_defaults_if_empty()
        _READY.add(tenant)


# --- chat -> bakery routing (lives in the shared space) -------------------------------------

_ROUTE_TABLE_READY: set[str] = set()
_ROUTE_LOCK = threading.Lock()


def _ensure_route_table(conn: Any, db_key: str) -> None:
    if db_key in _ROUTE_TABLE_READY:
        return
    with _ROUTE_LOCK:
        if db_key in _ROUTE_TABLE_READY:
            return
        conn.execute(
            "CREATE TABLE IF NOT EXISTS tenant_routes ("
            "chat_key TEXT PRIMARY KEY, tenant TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        conn.commit()
        _ROUTE_TABLE_READY.add(db_key)


def _chat_key(channel: str, chat_id: str) -> str:
    return hashlib.sha256(f"{channel}:{chat_id}".encode()).hexdigest()


def bind_route(
    db_path: Any, channel: str, chat_id: str, tenant: str, *, allow_overwrite: bool = False
) -> bool:
    """Bind a chat to a tenant. Refuses to overwrite an existing binding unless allow_overwrite=True."""
    from src.sqlite_utils import connect_sqlite

    key = _chat_key(channel, chat_id)
    db_key = str(db_path)
    now_iso = datetime.now(UTC).isoformat()
    with tenant_scope(None):
        conn = connect_sqlite(db_path)
        try:
            _ensure_route_table(conn, db_key)
            if allow_overwrite:
                conn.execute(
                    "INSERT OR REPLACE INTO tenant_routes (chat_key, tenant, updated_at) "
                    "VALUES (?, ?, ?)",
                    (key, tenant, now_iso),
                )
                conn.commit()
                return True
            conn.execute(
                "INSERT INTO tenant_routes (chat_key, tenant, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT (chat_key) DO NOTHING",
                (key, tenant, now_iso),
            )
            conn.commit()
            row = conn.execute(
                "SELECT tenant FROM tenant_routes WHERE chat_key = ?", (key,)
            ).fetchone()
            return bool(row and str(row["tenant"]) == tenant)
        finally:
            conn.close()


def lookup_route(db_path: Any, channel: str, chat_id: str) -> str | None:
    from src.sqlite_utils import connect_sqlite

    db_key = str(db_path)
    with tenant_scope(None):
        conn = connect_sqlite(db_path)
        try:
            _ensure_route_table(conn, db_key)
            row = conn.execute(
                "SELECT tenant FROM tenant_routes WHERE chat_key = ?",
                (_chat_key(channel, chat_id),),
            ).fetchone()
        finally:
            conn.close()
    return str(row["tenant"]) if row else None


def bakery_name_for_tenant(db_path: Any, tenant: str) -> str | None:
    """Display name of the bakery that owns ``tenant`` (None if unknown)."""
    from src.sqlite_utils import connect_sqlite

    if not valid_tenant(tenant):
        return None
    with tenant_scope(None):
        conn = connect_sqlite(db_path)
        try:
            row = conn.execute(
                "SELECT bakery_name FROM dashboard_users WHERE user_id = ?",
                ("usr-" + tenant[2:],),
            ).fetchone()
        except Exception:  # noqa: BLE001
            return None
        finally:
            conn.close()
    return str(row["bakery_name"]) if row else None


def list_active_tenants(db_path: Any) -> list[str]:
    """Return all registered bakery tenant identifiers in deterministic order."""
    import logging

    from src.sqlite_utils import connect_sqlite

    with tenant_scope(None):
        conn = connect_sqlite(db_path)
        try:
            rows = conn.execute("SELECT user_id FROM dashboard_users").fetchall()
        except Exception:  # noqa: BLE001
            logging.getLogger(__name__).exception(
                "Failed to list active tenants from %s", db_path
            )
            return []
        finally:
            conn.close()
    tenants = {tenant_for_user(str(r["user_id"])) for r in rows if r["user_id"]}
    return sorted(t for t in tenants if valid_tenant(t))


def create_owner_link_token(db_path: Any, tenant: str, *, ttl_seconds: int = 900) -> str:
    """Create a signed, short-lived, one-time token for linking a tenant's owner Telegram chat."""
    import json
    import secrets
    from datetime import timedelta

    from src.sqlite_utils import connect_sqlite

    if not valid_tenant(tenant):
        raise ValueError("invalid_tenant")
    raw_token = secrets.token_urlsafe(16)
    tok_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    expires_at = (datetime.now(UTC) + timedelta(seconds=ttl_seconds)).isoformat()
    key = f"tg_owner_link:{tok_hash}"
    payload = json.dumps({"tenant": tenant, "expires_at": expires_at})
    with tenant_scope(None):
        conn = connect_sqlite(db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS runtime_kv (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT OR REPLACE INTO runtime_kv (key, value) VALUES (?, ?)",
                (key, payload),
            )
            conn.commit()
        finally:
            conn.close()
    return raw_token


def consume_owner_link_token(db_path: Any, raw_token: str) -> str | None:
    """Atomically verify and consume a one-time owner Telegram link token. Returns tenant or None."""
    import json

    from src.sqlite_utils import connect_sqlite

    tok = raw_token.strip()
    if not tok:
        return None
    tok_hash = hashlib.sha256(tok.encode("utf-8")).hexdigest()
    key = f"tg_owner_link:{tok_hash}"
    with tenant_scope(None):
        conn = connect_sqlite(db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS runtime_kv (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute("SELECT value FROM runtime_kv WHERE key = ?", (key,)).fetchone()
            if row is None:
                conn.commit()
                return None
            conn.execute("DELETE FROM runtime_kv WHERE key = ?", (key,))
            conn.commit()
        finally:
            conn.close()
    try:
        data = json.loads(str(row["value"]))
        tenant = str(data.get("tenant") or "")
        expires_at = datetime.fromisoformat(str(data.get("expires_at") or ""))
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
    except Exception:  # noqa: BLE001
        return None
    if datetime.now(UTC) > expires_at or not valid_tenant(tenant):
        return None
    return tenant
