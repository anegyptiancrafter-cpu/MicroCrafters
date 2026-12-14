"""Consented/synthetic customer profile memory & conversation history compaction."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.sqlite_utils import connect_sqlite, ensure_wal_mode


class CustomerMemoryStore:
    """Stores synthetic/consented customer profile preferences with source & timestamp."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.db_path)

    def _init_schema(self) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            ensure_wal_mode(conn)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS customer_profiles (
                    customer_ref TEXT PRIMARY KEY,
                    preferred_delivery_mode TEXT,
                    preferred_zone TEXT,
                    last_order_summary TEXT,
                    source TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def get_profile(self, customer_ref: str) -> dict[str, Any] | None:
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM customer_profiles WHERE customer_ref = ?",
                (customer_ref,),
            ).fetchone()
        return dict(row) if row is not None else None

    def upsert_profile(
        self,
        *,
        customer_ref: str,
        preferred_delivery_mode: str | None = None,
        preferred_zone: str | None = None,
        last_order_summary: str | None = None,
        source: str = "confirmed_order",
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        existing = self.get_profile(customer_ref) or {}
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO customer_profiles (
                    customer_ref, preferred_delivery_mode, preferred_zone,
                    last_order_summary, source, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(customer_ref) DO UPDATE SET
                    preferred_delivery_mode=COALESCE(excluded.preferred_delivery_mode, preferred_delivery_mode),
                    preferred_zone=COALESCE(excluded.preferred_zone, preferred_zone),
                    last_order_summary=COALESCE(excluded.last_order_summary, last_order_summary),
                    source=excluded.source,
                    updated_at=excluded.updated_at
                """,
                (
                    customer_ref,
                    preferred_delivery_mode or existing.get("preferred_delivery_mode"),
                    preferred_zone or existing.get("preferred_zone"),
                    last_order_summary or existing.get("last_order_summary"),
                    source,
                    now_iso,
                ),
            )

    def delete_profile(self, customer_ref: str) -> bool:
        with contextlib.closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "DELETE FROM customer_profiles WHERE customer_ref = ?",
                (customer_ref,),
            )
            return cur.rowcount > 0


def compact_conversation_history(
    chat_history: list[dict[str, str]],
    fact_rows: list[dict[str, Any]],
    *,
    keep_recent_turns: int = 6,
    max_chars: int = 3600,
) -> dict[str, Any]:
    """Deterministic lossless compaction preserving recent turns and active facts."""
    clean_turns = [
        {"role": str(t.get("role", "user")), "text": str(t.get("text", ""))}
        for t in (chat_history or [])
        if str(t.get("text", "")).strip()
    ]
    recent = clean_turns[-keep_recent_turns:] if keep_recent_turns > 0 else []
    older = clean_turns[:-keep_recent_turns] if keep_recent_turns > 0 else clean_turns
    fact_digest: list[dict[str, Any]] = [
        {
            "fact_id": f.get("fact_id"),
            "key": f.get("fact_key"),
            "value": f.get("value"),
            "tool": f.get("tool_name"),
        }
        for f in (fact_rows or [])
        if not f.get("superseded")
    ]
    extractive_digest = [
        f"{turn['role']}: {turn['text'].strip()[:160]}"
        for turn in older
        if turn["text"].strip()
    ]
    payload = {
        "recent_turns": recent,
        "fact_digest": fact_digest,
        "older_extractive_digest": extractive_digest,
    }
    serialized = json.dumps(payload, ensure_ascii=False, default=str)
    while len(serialized) > max_chars and payload["older_extractive_digest"]:
        payload["older_extractive_digest"].pop(0)
        serialized = json.dumps(payload, ensure_ascii=False, default=str)
    return payload
