"""Shared SQLite connection pragmas for WASLA's WAL-backed local stores.

`journal_mode=WAL` is persistent in the database file and is set once during schema
initialization. Hot-path connections only apply cheap per-connection pragmas; running
`PRAGMA journal_mode=WAL` on every tool call was a measured lock/IO hot spot.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Any

_STORE_LOCK = threading.Lock()
_STORE: Any = None
_STORE_DSN = ""


def configure_database(url: str | None) -> None:
    """Select Postgres (Supabase) when a URL is given; blank falls back to $DATABASE_URL, then SQLite."""
    global _STORE, _STORE_DSN
    dsn = (url or "").strip() or os.environ.get("DATABASE_URL", "").strip()
    with _STORE_LOCK:
        if dsn == _STORE_DSN:
            return
        if _STORE is not None:
            _STORE.close()
        _STORE_DSN = dsn
        if dsn:
            from src.pgcompat import PgStore

            _STORE = PgStore(dsn)
        else:
            _STORE = None
    try:
        from src.tenancy import clear_tenant_cache

        clear_tenant_cache()
    except Exception:  # noqa: BLE001
        pass


def get_pg_store() -> Any:
    """Active Postgres store, or None when running on local SQLite."""
    if _STORE is None and not _STORE_DSN:
        configure_database(None)
    return _STORE


def using_postgres() -> bool:
    return get_pg_store() is not None


def connect_sqlite(
    db_path: str | Path,
    *,
    timeout: float = 30.0,
    row_factory: type[sqlite3.Row] | None = sqlite3.Row,
) -> sqlite3.Connection:
    """Open a WAL-friendly SQLite connection, or a Postgres facade when DATABASE_URL is set."""
    store = get_pg_store()
    if store is not None:
        return store.connect()  # type: ignore[no-any-return]
    from src.tenancy import current_tenant

    tenant = current_tenant()
    if tenant:
        base = Path(db_path)
        db_path = base.with_name(f"{base.stem}.{tenant}{base.suffix}")
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=timeout)
    if row_factory is not None:
        conn.row_factory = row_factory
    # Per-connection pragma only: journal_mode is persistent and set once in ensure_wal_mode().
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def ensure_wal_mode(conn: sqlite3.Connection) -> None:
    """Set persistent WAL mode once during schema initialization (no-op on Postgres)."""
    if not isinstance(conn, sqlite3.Connection):
        return
    conn.execute("PRAGMA journal_mode=WAL;")
