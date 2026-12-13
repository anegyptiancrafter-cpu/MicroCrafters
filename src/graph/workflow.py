"""Compiled LangGraph StateGraph with durable checkpoints (SQLite WAL locally, Postgres on Vercel)."""

from __future__ import annotations

import asyncio
import functools
import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from contracts.schemas import OwnerDecision
from src.config import Settings
from src.graph.nodes import MicroCraftNodes
from src.graph.state import MicroCraftState
from src.pgcompat import normalize_dsn
from src.sqlite_utils import using_postgres


def _env_dsn() -> str:
    import os

    return os.environ.get("DATABASE_URL", "")


def _serialized_per_thread(fn: Any) -> Any:
    """Serialize graph turns for the same thread_id inside one process.

    Telegram already has a per-chat lock, but Console/WhatsApp/CLI do not; concurrent
    turns on one LangGraph thread silently lost checkpoint updates in profiling.
    """

    @functools.wraps(fn)
    async def wrapper(self: MicroCraftWorkflowEngine, *args: Any, **kwargs: Any) -> Any:
        thread_id = str(kwargs.get("thread_id") or (args[0] if args else "") or "")
        if not thread_id:
            return await fn(self, *args, **kwargs)
        lock = self._get_thread_lock(thread_id)
        async with lock:
            try:
                return await fn(self, *args, **kwargs)
            finally:
                if not lock.locked() and not getattr(lock, "_waiters", None):
                    self._thread_locks.pop(thread_id, None)

    return wrapper


def _route_after_stt(state: MicroCraftState) -> str:
    if state.get("clarification_needed"):
        return "end_low_conf"
    return "system1_triage"


def _route_after_s1(state: MicroCraftState) -> str:
    route = (state.get("policy_decision") or {}).get("route", "S2_EXTRACT_TO_ENGINE")
    if route == "FAST_INQUIRY":
        return "fast_inquiry"
    if route == "CHITCHAT_REPLY":
        return "chitchat"
    if route == "OWNER_OPS":
        return "owner_ops_aggregate"
    if route == "OWNER_ESCALATE":
        return "prepare_escalation"
    return "agent_plan_execute"


def _route_after_agent(state: MicroCraftState) -> str:
    if state.get("clarification_needed") or not state.get("approval_card"):
        return "end_agent_reply"
    return "dispatch_approval_card"


def _route_after_hitl(state: MicroCraftState) -> str:
    decision = state.get("owner_decision") or {}
    action = decision.get("action", "reject")
    if action == "edit" and decision.get("recompute_only"):
        return "recompute_hitl_patch"
    if action in {"approve", "edit"}:
        return "execute_approved_writes"
    return "handle_rejected"


def build_state_graph(nodes: MicroCraftNodes) -> StateGraph:
    """Construct MicroCraft's 3-path StateGraph with strictly split HITL nodes."""
    builder = StateGraph(MicroCraftState)
    builder.add_node("ingest_stt", nodes.ingest_stt_node)
    builder.add_node("system1_triage", nodes.system1_triage_node)
    builder.add_node("fast_inquiry", nodes.fast_inquiry_node)
    builder.add_node("chitchat", nodes.chitchat_node)
    builder.add_node("owner_ops_aggregate", nodes.owner_ops_aggregate_node)
    builder.add_node("prepare_escalation", nodes.prepare_escalation_node)
    builder.add_node("agent_plan_execute", nodes.agent_plan_execute_node)
    builder.add_node("dispatch_approval_card", nodes.dispatch_approval_card_node)
    builder.add_node("await_owner_decision", nodes.await_owner_decision_node)
    builder.add_node("recompute_hitl_patch", nodes.recompute_hitl_patch_node)
    builder.add_node("execute_approved_writes", nodes.execute_approved_writes_node)
    builder.add_node("handle_rejected", nodes.handle_rejected_node)

    builder.add_edge(START, "ingest_stt")
    builder.add_conditional_edges(
        "ingest_stt",
        _route_after_stt,
        {"end_low_conf": END, "system1_triage": "system1_triage"},
    )
    builder.add_conditional_edges(
        "system1_triage",
        _route_after_s1,
        {
            "fast_inquiry": "fast_inquiry",
            "chitchat": "chitchat",
            "owner_ops_aggregate": "owner_ops_aggregate",
            "prepare_escalation": "prepare_escalation",
            "agent_plan_execute": "agent_plan_execute",
        },
    )
    builder.add_edge("fast_inquiry", END)
    builder.add_edge("chitchat", END)
    builder.add_edge("owner_ops_aggregate", "dispatch_approval_card")
    builder.add_edge("prepare_escalation", "dispatch_approval_card")

    builder.add_conditional_edges(
        "agent_plan_execute",
        _route_after_agent,
        {"end_agent_reply": END, "dispatch_approval_card": "dispatch_approval_card"},
    )
    builder.add_edge("dispatch_approval_card", "await_owner_decision")
    builder.add_conditional_edges(
        "await_owner_decision",
        _route_after_hitl,
        {
            "recompute_hitl_patch": "recompute_hitl_patch",
            "execute_approved_writes": "execute_approved_writes",
            "handle_rejected": "handle_rejected",
        },
    )
    builder.add_edge("recompute_hitl_patch", "dispatch_approval_card")
    builder.add_edge("execute_approved_writes", END)
    builder.add_edge("handle_rejected", END)
    return builder


class MicroCraftWorkflowEngine:
    """Lifecycle-managed LangGraph runner backed by AsyncSqliteSaver (WAL mode)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_runtime_dirs()
        self.nodes = MicroCraftNodes(settings)
        self._conn: Any = None  # aiosqlite connection (SQLite mode)
        self._pg_pool: Any = None  # psycopg async pool (Postgres mode)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._checkpointer: Any = None
        self._graph: Any = None
        self._thread_locks: dict[str, asyncio.Lock] = {}

    def _get_thread_lock(self, thread_id: str) -> asyncio.Lock:
        lock = self._thread_locks.get(thread_id)
        if lock is None:
            if len(self._thread_locks) > 256:
                for key in [
                    k
                    for k, candidate in self._thread_locks.items()
                    if not candidate.locked() and not getattr(candidate, "_waiters", None)
                ][:128]:
                    self._thread_locks.pop(key, None)
            lock = asyncio.Lock()
            self._thread_locks[thread_id] = lock
        return lock

    async def startup(self) -> None:
        """Open the checkpoint store (SQLite WAL or Postgres) and compile the StateGraph."""
        if self._graph is not None:
            return
        self._loop = asyncio.get_running_loop()
        if using_postgres():
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
            from psycopg.rows import dict_row
            from psycopg_pool import AsyncConnectionPool

            pool = AsyncConnectionPool(
                normalize_dsn(self.settings.database_url or _env_dsn()),
                min_size=0,
                max_size=4,
                check=AsyncConnectionPool.check_connection,
                max_idle=60,
                max_lifetime=300,
                kwargs={
                    "autocommit": True,
                    "prepare_threshold": None,  # Supabase transaction pooler has no prepared stmts
                    "row_factory": dict_row,
                    "connect_timeout": 15,
                },
                open=False,
            )
            await pool.open()
            self._pg_pool = pool
            self._checkpointer = AsyncPostgresSaver(pool)
            await self._checkpointer.setup()
        else:
            import aiosqlite
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

            self._conn = await aiosqlite.connect(str(self.settings.checkpoint_db_file))
            await self._conn.execute("PRAGMA journal_mode=WAL;")
            await self._conn.execute("PRAGMA synchronous=NORMAL;")
            await self._conn.execute("PRAGMA busy_timeout=30000;")
            await self._conn.execute("PRAGMA temp_store=MEMORY;")
            await self._conn.execute("PRAGMA cache_size=-20000;")
            await self._conn.commit()
            self._checkpointer = AsyncSqliteSaver(self._conn)
            await self._checkpointer.setup()
        self._graph = build_state_graph(self.nodes).compile(checkpointer=self._checkpointer)

    async def shutdown(self) -> None:
        """Close the checkpoint connection cleanly."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
        if self._pg_pool is not None:
            try:
                await self._pg_pool.close()
            finally:
                self._pg_pool = None
        self._checkpointer = None
        self._graph = None
        self._loop = None

    async def _ensure_started(self) -> Any:
        # Serverless runtimes may hand us a different event loop than the one the async pool
        # was opened on; a pool is bound to its loop, so rebuild it rather than fail mid-request.
        if (
            self._graph is not None
            and self._pg_pool is not None
            and self._loop is not asyncio.get_running_loop()
        ):
            self._pg_pool = None  # abandoned with its loop; closing across loops would raise
            self._checkpointer = None
            self._graph = None
        if self._graph is None:
            await self.startup()
        return self._graph

    @_serialized_per_thread
    async def process_message(
        self,
        *,
        thread_id: str,
        customer_phone: str,
        customer_name: str = "عميل",
        text: str = "",
        channel: str = "console",
        message_kind: str = "text",
        audio_filename: str | None = None,
        audio_bytes_b64: str | None = None,
        transcript_hint: str | None = None,
        stt_provider_override: str | None = None,
        run_id: str | None = None,
        chat_id: str | None = None,
        is_owner: bool = False,
        simulate_crash_after_effect: str | None = None,
    ) -> dict[str, Any]:
        """Run a customer or owner turn through LangGraph until END or HITL interrupt()."""
        graph = await self._ensure_started()
        run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
        config = {"configurable": {"thread_id": thread_id}}

        # Never start a new turn on top of a pending HITL interrupt: the new input
        # resets approval_card/owner_decision and corrupts the durable checkpoint.
        pre_snapshot = await graph.aget_state(config)
        if pre_snapshot.next:
            if "await_owner_decision" in pre_snapshot.next:
                values = dict(pre_snapshot.values or {})
                pending = self.nodes.ledger.get_pending_approval_for_thread(thread_id)
                if not values.get("approval_card") and pending:
                    values["approval_card"] = pending["card"]
                out = self._format_response(thread_id, values, interrupted=True)
                out["blocked_pending_hitl"] = True
                out["customer_reply"] = (
                    "عندك طلب لسا بانتظار موافقة المالك. "
                    "إذا بدك تعدله أو تلغيه، استخدم أزرار بطاقة الطلب أو اكتب /reset لتبدأ من جديد."
                )
                return out
            # Auto-heal orphaned non-HITL checkpoints (e.g. from a crashed mid-turn node)
            # so a transient failure can never permanently lock the thread.
            await self.purge_thread_checkpoints(thread_id)

        input_state: MicroCraftState = {
            "thread_id": thread_id,
            "run_id": run_id,
            "channel": channel,
            "chat_id": chat_id,
            "is_owner": is_owner,
            "message_kind": message_kind,
            "customer_phone": customer_phone,
            "customer_name": customer_name,
            "raw_input_text": text,
            "audio_filename": audio_filename,
            "audio_bytes_b64": audio_bytes_b64,
            "transcript_hint": transcript_hint,
            "stt_provider_override": stt_provider_override,
            # Reset transient per-turn HITL/write fields cleanly while preserving pending_clarification_state
            "clarification_needed": False,
            "approval_card": None,
            "hitl_dispatched": False,
            "owner_decision": None,
            "order_record": None,
            "calendar_booking": None,
            "invoice_result": None,
            "whatsapp_dispatches": [],
            "dry_run_report": None,
            "verification_report": None,
            "multi_intent_summary": None,
            "simulate_crash_after_effect": simulate_crash_after_effect,
        }

        result = await graph.ainvoke(input_state, config=config)
        snapshot = await graph.aget_state(config)
        interrupted = bool(snapshot.next)
        return self._format_response(thread_id, result, interrupted=interrupted)

    @_serialized_per_thread
    async def resume_hitl(
        self,
        *,
        thread_id: str,
        decision: OwnerDecision,
        clear_crash_simulation: bool = False,
    ) -> dict[str, Any]:
        """Resume an interrupted or crashed LangGraph thread safely."""
        graph = await self._ensure_started()
        config = {"configurable": {"thread_id": thread_id}}
        if clear_crash_simulation:
            await graph.aupdate_state(config, {"simulate_crash_after_effect": None})
        pre_snapshot = await graph.aget_state(config)
        if not pre_snapshot.next:
            return self._format_response(thread_id, dict(pre_snapshot.values or {}), interrupted=False)
        if pre_snapshot.next[0] != "await_owner_decision":
            # Crash/partial-run recovery: continue from the next durable node instead of
            # injecting a resume value that no interrupt() is waiting for.
            result = await graph.ainvoke(None, config=config)
        else:
            result = await graph.ainvoke(Command(resume=decision.model_dump()), config=config)
        snapshot = await graph.aget_state(config)
        interrupted = bool(snapshot.next)
        return self._format_response(thread_id, result, interrupted=interrupted)

    async def get_thread_state(self, thread_id: str) -> dict[str, Any]:
        """Inspect persisted checkpointed state for a thread_id."""
        graph = await self._ensure_started()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await graph.aget_state(config)
        values = dict(snapshot.values) if snapshot and snapshot.values else {}
        interrupted = bool(snapshot.next)
        formatted = self._format_response(thread_id, values, interrupted=interrupted)
        formatted["next_nodes"] = list(snapshot.next) if snapshot else []
        return formatted

    async def clear_thread_draft(self, thread_id: str) -> None:
        """Clear pending clarification/draft/interrupted checkpoints for `/reset` while keeping audit intact."""
        graph = await self._ensure_started()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await graph.aget_state(config)
        if snapshot and snapshot.next:
            # Purge interrupted or crashed checkpoints so `/reset` truly unblocks the thread
            await self.purge_thread_checkpoints(thread_id)
        elif snapshot and snapshot.values:
            await graph.aupdate_state(
                config,
                {
                    "pending_clarification_state": None,
                    "order_draft": {"reset_draft": True},
                    "clarification_needed": False,
                    "approval_card": None,
                    "hitl_dispatched": False,
                    "owner_decision": None,
                },
            )
        self.nodes.ledger.expire_thread_pending_cards(thread_id, reason="reset")

    async def purge_thread_checkpoints(self, thread_id: str) -> None:
        """Delete LangGraph checkpoint/write rows for `/forget`."""
        await self._ensure_started()
        tables = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")
        if self._pg_pool is not None:
            async with self._pg_pool.connection() as conn:
                for table in tables:
                    await conn.execute(f"DELETE FROM {table} WHERE thread_id = %s", (thread_id,))  # noqa: S608
            return
        if self._conn is None:
            return
        for table in tables:
            cur = await self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (table,),
            )
            if await cur.fetchone():
                await self._conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))  # noqa: S608
        await self._conn.commit()

    @staticmethod
    def _format_response(
        thread_id: str,
        state: dict[str, Any],
        interrupted: bool,
    ) -> dict[str, Any]:
        return {
            "thread_id": thread_id,
            "run_id": state.get("run_id"),
            "status": "awaiting_owner_approval" if interrupted else "completed",
            "interrupted": interrupted,
            "execution_path": state.get("execution_path"),
            "clarification_needed": bool(state.get("clarification_needed", False)),
            "customer_reply": state.get("customer_reply", ""),
            "stt_result": state.get("stt_result"),
            "triage_result": state.get("triage_result"),
            "policy_decision": state.get("policy_decision"),
            "extraction_result": state.get("extraction_result"),
            "order_draft": state.get("order_draft"),
            "matched_lines": state.get("matched_lines", []),
            "delivery_zone": state.get("delivery_zone"),
            "pricing": state.get("pricing"),
            "inventory_check": state.get("inventory_check"),
            "oven_slot": state.get("oven_slot"),
            "approval_card": state.get("approval_card"),
            "owner_decision": state.get("owner_decision"),
            "order_record": state.get("order_record"),
            "calendar_booking": state.get("calendar_booking"),
            "invoice_result": state.get("invoice_result"),
            "whatsapp_dispatches": state.get("whatsapp_dispatches", []),
            "audit_hashes": state.get("audit_hashes", []),
            "trace_events": state.get("trace_events", []),
            "active_plan_id": state.get("active_plan_id"),
            "agent_plan": state.get("agent_plan"),
            "evidence_bundle": state.get("evidence_bundle"),
            "dry_run_report": state.get("dry_run_report"),
            "verification_report": state.get("verification_report"),
            "planner_mode": state.get("planner_mode"),
            "active_phases": state.get("active_phases", []),
        }
