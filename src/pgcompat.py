"""Postgres (Supabase) backend that speaks WASLA's SQLite dialect.

All of WASLA's relational state goes through :func:`src.sqlite_utils.connect_sqlite`. When a
``DATABASE_URL`` is configured that function returns a :class:`PgConnection`, a small facade that
looks like ``sqlite3.Connection`` and rewrites the handful of SQLite-only constructs the code
base uses (``?`` placeholders, ``AUTOINCREMENT``, ``INSERT OR REPLACE``, ``BEGIN IMMEDIATE``,
``PRAGMA`` and ``lastrowid``). Business code therefore stays identical for local SQLite and for
Vercel + Supabase.

Writers are serialised with one transaction-scoped advisory lock, which is the Postgres equivalent
of SQLite's ``BEGIN IMMEDIATE`` write lock (the hash-chained audit ledger relies on it).
"""

from __future__ import annotations

import atexit
import re
import threading
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

try:  # psycopg is only required when DATABASE_URL is set
    import psycopg
    from psycopg_pool import ConnectionPool

    PG_AVAILABLE = True
except ImportError:  # pragma: no cover - SQLite-only installs
    psycopg = None  # type: ignore[assignment]
    ConnectionPool = None  # type: ignore[assignment,misc]
    PG_AVAILABLE = False

WRITE_LOCK_KEY = 727_001_331  # arbitrary, process-independent advisory lock id


class Row(dict):
    """dict row that also supports positional access like ``sqlite3.Row``."""

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return list(self.values())[key]
        return super().__getitem__(key)


def normalize_dsn(url: str) -> str:
    """Supabase shows both ``postgres://`` and ``postgresql://`` spellings."""
    url = url.strip()
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://") :]
    return url


# --------------------------------------------------------------------------- SQL translation

_PRAGMA_TABLE_INFO = re.compile(r"^\s*PRAGMA\s+table_info\(\s*([A-Za-z_][\w]*)\s*\)\s*;?\s*$", re.I)
_PRAGMA = re.compile(r"^\s*PRAGMA\b", re.I)
_BEGIN = re.compile(r"^\s*BEGIN(\s+(IMMEDIATE|EXCLUSIVE|DEFERRED))?(\s+TRANSACTION)?\s*;?\s*$", re.I)
_INSERT_OR = re.compile(
    r"^(\s*)INSERT\s+OR\s+(REPLACE|IGNORE)\s+INTO\s+([A-Za-z_]\w*)\s*\(([^)]*)\)(.*)$",
    re.I | re.S,
)
_INSERT_INTO = re.compile(r"^\s*INSERT\s+INTO\s+([A-Za-z_]\w*)", re.I)
_ON_CONFLICT_UPDATE = re.compile(
    r"^(?P<head>.*?INSERT\s+INTO\s+(?P<table>[A-Za-z_]\w*)\b.*?ON\s+CONFLICT\s*\([^)]*\)\s*DO\s+UPDATE\s+SET)(?P<set>.*?)(?P<tail>\s+WHERE\b.*|\s+RETURNING\b.*|;?\s*)$",
    re.I | re.S,
)
_CREATE_TABLE = re.compile(r"^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_]\w*)", re.I)
_AUTOINC = re.compile(r"INTEGER\s+PRIMARY\s+KEY\s+AUTOINCREMENT", re.I)


def _split_top_level(body: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _qualify_outside_quotes(expr: str, table: str, cols: set[str]) -> str:
    """Qualify bare target column references in SQL expressions without touching string literals."""
    parts: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "'":
            j = i + 1
            while j < n:
                if expr[j] == "'":
                    if j + 1 < n and expr[j + 1] == "'":
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            parts.append(expr[i:j])
            i = j
        elif ch == '"':
            j = i + 1
            while j < n:
                if expr[j] == '"':
                    if j + 1 < n and expr[j + 1] == '"':
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            parts.append(expr[i:j])
            i = j
        else:
            j = i
            while j < n and expr[j] not in ("'", '"'):
                j += 1
            segment = expr[i:j]
            for name in cols:
                segment = re.sub(
                    rf"(?<![\w.]){re.escape(name)}(?![\w(])",
                    f"{table}.{name}",
                    segment,
                )
            parts.append(segment)
            i = j
    return "".join(parts)


def _qualify_upsert(sql: str) -> str:
    """SQLite resolves bare columns in ``DO UPDATE SET`` to the target row; Postgres calls that
    ambiguous when ``excluded.`` is also in scope, so qualify the bare right-hand side names."""
    m = _ON_CONFLICT_UPDATE.match(sql)
    if not m:
        return sql
    table = m.group("table")
    assignments = _split_top_level(m.group("set"))
    parsed = [re.match(r"^(\s*)([A-Za-z_]\w*)(\s*=)(.*)$", a, re.S) for a in assignments]
    if not all(parsed):
        return sql
    cols = {p.group(2) for p in parsed if p}
    out: list[str] = []
    for p in parsed:
        assert p is not None
        lead, col, eq, expr = p.groups()
        expr = _qualify_outside_quotes(expr, table, cols)
        out.append(f"{lead}{col}{eq}{expr}")
    return f"{m.group('head')}{','.join(out)}{m.group('tail')}"


def _base_translate(sql: str) -> str:
    sql = _AUTOINC.sub("BIGSERIAL PRIMARY KEY", sql)
    sql = re.sub(r"\bREAL\b", "DOUBLE PRECISION", sql, flags=re.I)
    sql = re.sub(r"\bBLOB\b", "BYTEA", sql, flags=re.I)
    return sql.replace("%", "%%").replace("?", "%s")


def split_script(script: str) -> list[str]:
    """Split a SQL script on top-level semicolons, respecting quotes and comments."""
    statements: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(script)
    in_single = False
    in_double = False
    while i < n:
        ch = script[i]
        nxt = script[i + 1] if i + 1 < n else ""
        if not in_single and not in_double:
            if ch == "-" and nxt == "-":
                j = script.find("\n", i + 2)
                if j == -1:
                    break
                i = j + 1
                continue
            if ch == "/" and nxt == "*":
                j = script.find("*/", i + 2)
                if j == -1:
                    break
                i = j + 2
                continue
            if ch == ";":
                stmt = "".join(buf).strip()
                if stmt:
                    statements.append(stmt)
                buf = []
                i += 1
                continue
        if ch == "'" and not in_double:
            buf.append(ch)
            if in_single and nxt == "'":
                buf.append(nxt)
                i += 2
                continue
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            buf.append(ch)
            if in_double and nxt == '"':
                buf.append(nxt)
                i += 2
                continue
            in_double = not in_double
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)
    return statements


def _coerce(value: Any) -> Any:
    # SQLite stores booleans as 0/1 in INTEGER columns; Postgres refuses bool -> integer.
    if isinstance(value, bool):
        return int(value)
    return value


class PgCursor:
    """Cursor wrapper exposing ``lastrowid``/``rowcount`` and sqlite-style iteration."""

    def __init__(self, cur: Any, *, rows: list[Row] | None = None, lastrowid: int | None = None):
        self._cur = cur
        self._rows = rows
        self._pos = 0
        self.lastrowid = lastrowid
        self.rowcount = getattr(cur, "rowcount", -1) if cur is not None else len(rows or [])
        self.description = getattr(cur, "description", None) if cur is not None else None

    def _all(self) -> list[Row]:
        if self._rows is None:
            if self._cur is None or self._cur.description is None:
                self._rows = []
            else:
                self._rows = [Row(r) for r in self._cur.fetchall()]
        return self._rows

    def fetchone(self) -> Row | None:
        rows = self._all()
        if self._pos >= len(rows):
            return None
        row = rows[self._pos]
        self._pos += 1
        return row

    def fetchall(self) -> list[Row]:
        rows = self._all()[self._pos :]
        self._pos = len(self._all())
        return rows

    def fetchmany(self, size: int = 1) -> list[Row]:
        rows = self._all()[self._pos : self._pos + size]
        self._pos += len(rows)
        return rows

    def __iter__(self) -> Iterator[Row]:
        return iter(self.fetchall())

    def close(self) -> None:
        if self._cur is not None:
            self._cur.close()


class PgConnection:
    """sqlite3-like facade over one pooled psycopg connection."""

    def __init__(self, store: PgStore, schema: str | None = None) -> None:
        self._store = store
        self._schema = schema
        self._path_set = False
        self._conn = store.pool().getconn()

    def _prep(self) -> None:
        """Pin this transaction to the tenant's schema (works through pgbouncer)."""
        if self._schema and not self._path_set:
            self._conn.execute(f'SET LOCAL search_path TO "{self._schema}"')
            self._path_set = True

    def _ck(self, key: str) -> str:
        return f"{self._schema or ''}:{key}"

    # -- metadata helpers (cached per store)
    def _pk_columns(self, table: str) -> list[str]:
        self._prep()
        ck = self._ck(table)
        with self._store._lock:
            cached = self._store.pk_cache.get(ck)
        if cached is None:
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT a.attname
                    FROM pg_index i
                    JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)
                    WHERE i.indrelid = %s::regclass AND i.indisprimary
                    ORDER BY array_position(i.indkey::int2[], a.attnum)
                    """,
                    (table,),
                )
                cached = [r[0] for r in cur.fetchall()]
            with self._store._lock:
                self._store.pk_cache[ck] = cached
        return cached

    def _identity_column(self, table: str) -> str | None:
        self._prep()
        key = self._ck(f"identity:{table}")
        with self._store._lock:
            found_cached = key in self._store.pk_cache
            cached = self._store.pk_cache.get(key)
        if not found_cached:
            col: str | None = None
            with self._conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT column_name FROM information_schema.columns
                    WHERE table_schema = current_schema() AND table_name = %s
                      AND (column_default LIKE 'nextval(%%' OR is_identity = 'YES')
                    LIMIT 1
                    """,
                    (table,),
                )
                found = cur.fetchone()
                col = found[0] if found else None
            cached = [col] if col else []
            with self._store._lock:
                self._store.pk_cache[key] = cached
        return cached[0] if cached else None

    def _table_columns(self, table: str) -> list[str]:
        self._prep()
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = %s "
                "ORDER BY ordinal_position",
                (table,),
            )
            return [r[0] for r in cur.fetchall()]

    # -- sqlite3.Connection API
    def execute(self, sql: str, params: Sequence[Any] | None = None) -> PgCursor:
        params = tuple(_coerce(p) for p in (params or ()))

        info = _PRAGMA_TABLE_INFO.match(sql)
        if info:
            cols = self._table_columns(info.group(1))
            rows = [Row(cid=i, name=name) for i, name in enumerate(cols)]
            return PgCursor(None, rows=rows)
        if _PRAGMA.match(sql):
            return PgCursor(None, rows=[])
        if _BEGIN.match(sql):
            # psycopg already opened a transaction; take the global writer lock like
            # SQLite's BEGIN IMMEDIATE does.
            return self._run("SELECT pg_advisory_xact_lock(%s)", (WRITE_LOCK_KEY,))

        created = _CREATE_TABLE.match(sql)
        if created:
            out = self._run(_base_translate(sql), params)
            # Every table we create is closed to Supabase's public REST API from birth.
            self._run(f'ALTER TABLE "{created.group(1)}" ENABLE ROW LEVEL SECURITY', ())
            return out

        returning: str | None = None
        text = sql
        match = _INSERT_OR.match(text)
        if match:
            lead, mode, table, cols_raw, tail = match.groups()
            cols = [c.strip() for c in cols_raw.split(",") if c.strip()]
            text = f"{lead}INSERT INTO {table} ({', '.join(cols)}){tail.rstrip().rstrip(';')}"
            if mode.upper() == "IGNORE":
                text += " ON CONFLICT DO NOTHING"
            else:
                pks = self._pk_columns(table)
                updates = [f"{c} = EXCLUDED.{c}" for c in cols if c not in pks]
                if pks and updates:
                    text += f" ON CONFLICT ({', '.join(pks)}) DO UPDATE SET {', '.join(updates)}"
                elif pks:
                    text += " ON CONFLICT DO NOTHING"
        into = _INSERT_INTO.match(text)
        if into and "RETURNING" not in text.upper():
            ident = self._identity_column(into.group(1))
            if ident:
                returning = ident
                text = text.rstrip().rstrip(";") + f" RETURNING {ident}"
        return self._run(_base_translate(_qualify_upsert(text)), params, returning=returning)

    def _run(self, sql: str, params: tuple[Any, ...], *, returning: str | None = None) -> PgCursor:
        self._prep()
        cur = self._conn.cursor()
        cur.execute(sql, params)
        if returning:
            row = cur.fetchone()
            out = PgCursor(cur, rows=[], lastrowid=int(row[0]) if row else None)
            out.rowcount = cur.rowcount
            return out
        if cur.description is None:
            return PgCursor(cur, rows=[])
        names = [c.name for c in cur.description]
        rows = [Row(zip(names, r, strict=False)) for r in cur.fetchall()]
        out = PgCursor(cur, rows=rows)
        out.rowcount = len(rows)
        return out

    def executemany(self, sql: str, seq: Iterable[Sequence[Any]]) -> PgCursor:
        last: PgCursor | None = None
        total = 0
        for params in seq:
            last = self.execute(sql, params)
            total += max(last.rowcount, 0)
        out = last or PgCursor(None, rows=[])
        out.rowcount = total
        return out

    def executescript(self, script: str) -> None:
        for statement in split_script(script):
            self.execute(statement)

    def commit(self) -> None:
        self._conn.commit()
        self._path_set = False

    def rollback(self) -> None:
        self._conn.rollback()
        self._path_set = False

    def __enter__(self) -> PgConnection:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            self._conn.commit()
        else:
            self._conn.rollback()
        self._path_set = False

    def close(self) -> None:
        if self._conn is not None:
            conn, self._conn = self._conn, None
            if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
                conn.rollback()  # sqlite3 semantics: uncommitted work is discarded on close
            self._store.pool().putconn(conn)


class PgStore:
    """Process-wide pool holder for one DSN."""

    def __init__(self, dsn: str) -> None:
        if not PG_AVAILABLE:
            raise RuntimeError("DATABASE_URL is set but psycopg is not installed")
        self.dsn = normalize_dsn(dsn)
        self.pk_cache: dict[str, list[str]] = {}
        self._pool: Any = None
        self._lock = threading.Lock()

    def pool(self) -> Any:
        if self._pool is None:
            with self._lock:
                if self._pool is None:
                    pool = ConnectionPool(
                        self.dsn,
                        min_size=0,
                        max_size=8,
                        # Serverless instances freeze between requests and Supabase's pooler drops
                        # idle sessions: verify a connection before use and recycle often.
                        check=ConnectionPool.check_connection,
                        max_idle=60,
                        max_lifetime=300,
                        # No prepared statements: Supabase's transaction pooler (pgbouncer) has none.
                        kwargs={"prepare_threshold": None, "connect_timeout": 15},
                        open=False,
                    )
                    pool.open()
                    self._pool = pool
                    atexit.register(self.close)
        return self._pool

    def connect(self) -> PgConnection:
        from src.tenancy import current_tenant

        return PgConnection(self, current_tenant())

    def close(self) -> None:
        if self._pool is not None:
            try:
                self._pool.close()
            finally:
                self._pool = None

    def enable_rls(self) -> int:
        """Turn on Row Level Security for every table in the schema.

        Supabase exposes tables through its public REST API using the anon key; with RLS on and no
        policies that API sees nothing, while the server (which connects as the table owner and
        therefore bypasses RLS) keeps working. Returns the number of tables touched.
        """
        conn = self.connect()
        try:
            cur = conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = current_schema() "
                "AND NOT rowsecurity"
            )
            names = [r["tablename"] for r in cur.fetchall()]
            for name in names:
                conn.execute(f'ALTER TABLE "{name}" ENABLE ROW LEVEL SECURITY')
            conn.commit()
            return len(names)
        finally:
            conn.close()

    def reset_caches(self) -> None:
        self.pk_cache.clear()
