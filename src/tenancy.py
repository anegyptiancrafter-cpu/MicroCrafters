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
            gw = engine.nodes.gateway._sheets_backend
            gw._init_schema()
            gw.seed_defaults_if_empty()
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


def _chat_key(channel: str, chat_id: str) -> str:
    return hashlib.sha256(f"{channel}:{chat_id}".encode()).hexdigest()


def bind_route(db_path: Any, channel: str, chat_id: str, tenant: str) -> None:
    from src.sqlite_utils import connect_sqlite

    with tenant_scope(None):
        conn = connect_sqlite(db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS tenant_routes ("
                "chat_key TEXT PRIMARY KEY, tenant TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT OR REPLACE INTO tenant_routes (chat_key, tenant, updated_at) "
                "VALUES (?, ?, ?)",
                (_chat_key(channel, chat_id), tenant, datetime.now(UTC).isoformat()),
            )
            conn.commit()
        finally:
            conn.close()


def lookup_route(db_path: Any, channel: str, chat_id: str) -> str | None:
    from src.sqlite_utils import connect_sqlite

    with tenant_scope(None):
        conn = connect_sqlite(db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS tenant_routes ("
                "chat_key TEXT PRIMARY KEY, tenant TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            conn.commit()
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
