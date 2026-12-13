"""Shared fixtures: run the whole suite on SQLite (default) or Postgres (TEST_DATABASE_URL)."""

from __future__ import annotations

import os

import pytest

from src import sqlite_utils

_PG_URL = os.environ.get("TEST_DATABASE_URL", "").strip()


@pytest.fixture(autouse=True)
def _database_backend(monkeypatch: pytest.MonkeyPatch):
    """Pin DATABASE_URL so a developer's .env can never point tests at a real database."""
    monkeypatch.setenv("DATABASE_URL", _PG_URL)
    sqlite_utils.configure_database(_PG_URL)
    store = sqlite_utils.get_pg_store()
    if store is not None:
        store.reset_caches()
        conn = store.connect()
        try:
            conn._conn.execute("DROP SCHEMA public CASCADE")  # noqa: SLF001
            conn._conn.execute("CREATE SCHEMA public")  # noqa: SLF001
            conn.commit()
        finally:
            conn.close()
    yield
    sqlite_utils.configure_database("")


# Tests that open the SQLite file directly (PRAGMAs, query plans, hand-tampering rows) cannot
# apply to the Postgres backend; they still run in the default SQLite mode.
_SQLITE_INTERNAL = {
    "test_wal_and_per_connection_pragmas_without_hot_journal_mode",
    "test_pending_and_order_status_queries_use_indexes",
    "test_record_facts_batch_single_transaction",
    "test_audit_ledger_sha256_chain_and_tamper_detection",
    "test_low_stock_trigger_on_bom_deduction_drafts_hitl_card",
}


def pytest_collection_modifyitems(config, items):  # noqa: ARG001
    if not _PG_URL:
        return
    skip = pytest.mark.skip(reason="inspects the SQLite file directly; not applicable to Postgres")
    for item in items:
        if item.name in _SQLITE_INTERNAL:
            item.add_marker(skip)
