"""Lean LangGraph node container with live-reloading catalog/BOM caches and modular flows."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from rapidfuzz import fuzz

from contracts.mcp_contracts import SendWhatsAppTextRequest
from contracts.schemas import (
    CAKE_INSCRIPTION_NONE,
    DeliveryZone,
    IntentRouteResult,
    MatchedOrderLine,
    MenuCatalogItem,
    OrderDraft,
    OwnerApprovalCard,
    STTResult,
    is_valid_customer_name,
)
from src.agent.executor import OrderExecutor, stable_args_hash
from src.agent.memory import CustomerMemoryStore
from src.agent.trace import TraceBroadcaster
from src.audit.ledger import AuditLedger
from src.config import Settings
from src.engine.display import display_order_ref
from src.engine.inventory import InventoryEngine
from src.engine.menu_matcher import MenuMatcher, normalize_arabic
from src.engine.money import quantize_jod, to_decimal
from src.engine.scheduler import OvenScheduler
from src.engine.slot_gate import (
    SlotGateDecision,
    render_slot_question,
    render_unsupported_zone_message,
)
from src.graph.hitl_flow import (
    run_await_owner_decision,
    run_dispatch_approval_card,
    run_execute_approved_writes,
    run_handle_rejected,
    run_recompute_hitl_patch,
)
from src.graph.mcp_gateway import MCPToolGateway
from src.graph.order_flow import run_order_flow
from src.graph.state import MicroCraftState, compute_reply_hash, merge_order_draft
from src.rag import MenuRAG
from src.routing.intent_router import IntentRouter
from src.senses.audio_utils import detect_audio_mime_type
from src.senses.stt import DialectSTTService
from src.system2.extractor import System2Extractor
from src.system2.responder import System2Responder, detect_reply_language
from src.system2.response_verifier import evidence_from_ledger_rows, select_verified_reply

logger = logging.getLogger(__name__)


def _file_sig(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


# Words that carry no item/zone meaning; if a question has nothing else it is a menu request.
_GENERIC_MENU_WORDS = frozenset(
    ["ممكن", "تفيدني", "وريني", "اوريني", "ورني", "اعرض", "اعرضلي", "عرض", "اللي", "الي", "عندكم", "عندكو", "لو", "سمحت", "سمحتي", "شو", "ايش", "ايه", "وش", "هل", "بتعملوا", "بتبيعوا", "الاصناف", "اصناف", "حلويات", "الحلويات", "اشياء", "حاجات", "حاجه", "حلوه", "حلو", "يا", "جماعه", "اشوف", "بدي", "عايز", "عاوز", "ابغى", "ابي", "طيب", "فيه", "في", "كل", "عن", "لنا", "لي", "مرحبا", "اهلا", "السلام", "عليكم", "موجود", "الموجود", "متوفر"]
)
_MENU_NOUN_WORDS = frozenset(["المنيو", "منيو", "مينيو", "المينيو", "القايمه", "قايمه", "كاتالوج"])


class MicroCraftNodes:
    """Container binding deterministic engines, fast router, LLM services, ledger, and FastMCP gateway."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ledger = AuditLedger(settings.sqlite_db_file)
        self.gateway = MCPToolGateway(settings)
        self.stt = DialectSTTService(settings)
        self.intent_router = IntentRouter()
        self.scheduler = OvenScheduler(
            timezone_name=settings.timezone,
            max_oven_units_per_slot=settings.max_oven_units_per_slot,
        )
        self.s2_responder = System2Responder(settings)
        self.broadcaster = TraceBroadcaster()
        self.memory_store = CustomerMemoryStore(settings.sqlite_db_file)
        self.executor = OrderExecutor(
            settings=settings,
            ledger=self.ledger,
            broadcaster=self.broadcaster,
        )
        # Version-tracked lazy caches so disk edits to menu/zones/BOM/knowledge reload automatically
        self._matcher_cache: tuple[tuple[tuple[int, int], tuple[int, int]], MenuMatcher] | None = None
        self._extractor_cache: tuple[tuple[tuple[int, int], tuple[int, int]], System2Extractor] | None = None
        self._inventory_cache: tuple[tuple[int, int], InventoryEngine] | None = None
        self._rag_cache: tuple[Any, MenuRAG] | None = None

    @property
    def menu_matcher(self) -> MenuMatcher:
        """Return live MenuMatcher, reloading cleanly if catalog or delivery zones changed on disk."""
        cat_path = self.settings.resolve_path(self.settings.menu_catalog_path)
        zones_path = self.settings.resolve_path(self.settings.delivery_zones_path)
        sig = (_file_sig(cat_path), _file_sig(zones_path))
        if self._matcher_cache is not None and self._matcher_cache[0] == sig:
            return self._matcher_cache[1]
        matcher = MenuMatcher.from_files(cat_path, zones_path)
        self._matcher_cache = (sig, matcher)
        self._extractor_cache = None
        self._rag_cache = None
        return matcher

    @property
    def s2_extractor(self) -> System2Extractor:
        """Return System2Extractor bound to the latest MenuMatcher."""
        cat_path = self.settings.resolve_path(self.settings.menu_catalog_path)
        zones_path = self.settings.resolve_path(self.settings.delivery_zones_path)
        sig = (_file_sig(cat_path), _file_sig(zones_path))
        if self._extractor_cache is not None and self._extractor_cache[0] == sig:
            return self._extractor_cache[1]
        ext = System2Extractor(self.settings, self.menu_matcher)
        self._extractor_cache = (sig, ext)
        return ext

    @property
    def inventory_engine(self) -> InventoryEngine:
        """Return live InventoryEngine, reloading automatically if recipes_bom.json changed."""
        bom_path = self.settings.resolve_path(self.settings.recipes_bom_path)
        sig = _file_sig(bom_path)
        if self._inventory_cache is not None and self._inventory_cache[0] == sig:
            return self._inventory_cache[1]
        eng = InventoryEngine.from_file(bom_path)
        self._inventory_cache = (sig, eng)
        return eng

    def invalidate_caches(self) -> None:
        """Explicitly clear all in-memory catalog, BOM, RAG, and gateway caches."""
        self._matcher_cache = None
        self._extractor_cache = None
        self._inventory_cache = None
        self._rag_cache = None
        self.gateway.invalidate_caches()

    def _menu_rag(self, matcher: MenuMatcher) -> MenuRAG:
        """Build (and cache per catalog + knowledge file version) the menu RAG index."""
        knowledge_path = self.settings.resolve_path(self.settings.menu_knowledge_path)
        signature = (
            tuple((i.item_id, i.price_jod, i.name_ar) for i in matcher.catalog),
            tuple((z.zone_id, z.fee_jod) for z in matcher.zones),
            _file_sig(knowledge_path),
        )
        if self._rag_cache is not None and self._rag_cache[0] == signature:
            return self._rag_cache[1]
        rag = MenuRAG.from_catalog(matcher.catalog, matcher.zones, knowledge_path)
        self._rag_cache = (signature, rag)
        return rag

    @staticmethod
    def _turn_audio(state: MicroCraftState) -> tuple[bytes | None, str]:
        if state.get("message_kind") == "audio" and state.get("audio_bytes_b64"):
            raw = base64.b64decode(state["audio_bytes_b64"] or "")
            mime = detect_audio_mime_type(raw, state.get("audio_filename") or "voice.wav")
            return raw, mime
        return None, "audio/wav"

    def _amman_now_str(self) -> str:
        return self.scheduler.current_time().strftime("%Y-%m-%d %H:%M (%Z)")

    @staticmethod
    def _is_bare_menu_mention(raw_text: str, extraction: Any) -> bool:
        if extraction is None or not getattr(extraction, "items", None):
            return False
        if (
            getattr(extraction, "is_repeat_order", False)
            or getattr(extraction, "is_edit_order", False)
            or getattr(extraction, "target_order_id", None)
        ):
            return False
        norm = normalize_arabic(raw_text)
        for greeting in (
            "السلام عليكم",
            "صباح الخير",
            "مساء الخير",
            "يسعد صباحك",
            "يسعد مساك",
            "مرحبا",
            "اهلا",
            "hello",
            "hi",
        ):
            norm = norm.replace(normalize_arabic(greeting), " ")
        norm = re.sub(r"\s+", " ", norm).strip()
        if not norm or len(norm.split()) > 5 or re.search(r"\d", norm):
            return False
        commitment_markers = (
            "بدي",
            "بدنا",
            "عاوز",
            "عاوزه",
            "عاوزها",
            "اريد",
            "محتاج",
            "محتاجه",
            "اطلب",
            "احجز",
            "احجزيلي",
            "جهزولي",
            "جهزلي",
            "ابعتولي",
            "ابعثولي",
            "وصلولي",
            "بعتولي",
            "هات",
            "عطيني",
            "اعملولي",
            "ارسلي",
            "ارسل",
            "حط",
            "زيد",
            "كمان",
            "order",
            "want",
            "baddi",
            "bedi",
            "biddi",
            "توصيل",
            "توصل",
            "استلام",
            "بستلم",
            "صينيه",
            "صواني",
            "كيلو",
            "حبه",
            "حبات",
            "بوكس",
            "قالب",
            "سدر",
            "طنجره",
            "نفر",
            "شخص",
            "اشخاص",
            "واحد",
            "واحده",
            "اثنين",
            "ثنتين",
            "تلات",
            "ثلاث",
            "اربعه",
            "خمسه",
        )
        return not any(marker in norm for marker in commitment_markers)

    @staticmethod
    def _load_order_draft(state: MicroCraftState) -> OrderDraft:
        raw = state.get("order_draft")
        if isinstance(raw, dict) and raw:
            try:
                return OrderDraft.model_validate(raw)
            except ValidationError:
                return OrderDraft()
        return OrderDraft()

    @staticmethod
    def _emit_draft_update(
        state: MicroCraftState,
        prior_draft: OrderDraft,
        update: dict[str, Any],
    ) -> dict[str, Any]:
        merged = merge_order_draft(prior_draft.model_dump(), update) or {}
        if state.get("order_draft"):
            if not merged.get("items"):
                merged["clear_items"] = True
            elif update.get("replace_items"):
                merged["replace_items"] = True
            if merged.get("awaiting_slot") is None:
                merged["clear_awaiting_slot"] = True
            if merged.get("rejected_zone_query") is None and prior_draft.rejected_zone_query:
                merged["clear_rejected_zone_query"] = True
            if merged.get("requested_datetime") is None and prior_draft.requested_datetime:
                merged["clear_requested_datetime"] = True
            if merged.get("requested_date_raw") is None and prior_draft.requested_date_raw:
                merged["clear_requested_date_raw"] = True
            if merged.get("requested_time_raw") is None and prior_draft.requested_time_raw:
                merged["clear_requested_time_raw"] = True
            if merged.get("datetime_issue") is None and prior_draft.datetime_issue:
                merged["clear_datetime_issue"] = True
            if not merged.get("suggested_slots") and prior_draft.suggested_slots:
                merged["clear_suggested_slots"] = True
            if (
                merged.get("customer_stated_total_jod") is None
                and prior_draft.customer_stated_total_jod is not None
            ):
                merged["clear_customer_stated_total_jod"] = True
            if not merged.get("customer_confirmed") and merged.get("summary_hash") is None:
                merged["clear_confirmation"] = True
        return merged

    def _draft_context(self, state: MicroCraftState) -> dict[str, Any]:
        draft = self._load_order_draft(state)
        return {
            "has_active_draft": draft.is_active(),
            "awaiting_slot": draft.awaiting_slot,
            "missing_slots": draft.missing_slots(),
        }

    def _materialize_matched_lines(self, draft: OrderDraft) -> list[MatchedOrderLine]:
        matcher = self.menu_matcher
        lines: list[MatchedOrderLine] = []
        for it in draft.items:
            cat = matcher.get_item(it.sku)
            if cat is None:
                continue
            unit_price = float(cat.price_jod)
            qty = float(it.quantity)
            line_total = max(0.001, float(quantize_jod(to_decimal(unit_price) * to_decimal(qty))))
            raw_insc = it.custom_inscription
            if raw_insc == CAKE_INSCRIPTION_NONE:
                raw_insc = None
            elif (
                not raw_insc
                and cat.is_custom_cake
                and draft.cake_inscription not in (None, "", CAKE_INSCRIPTION_NONE)
            ):
                raw_insc = draft.cake_inscription
            lines.append(
                MatchedOrderLine(
                    item_id=cat.item_id,
                    name_ar=cat.name_ar,
                    name_en=cat.name_en,
                    raw_query=it.name_ar or cat.name_ar,
                    match_score=100.0,
                    quantity=qty,
                    unit=cat.unit,
                    unit_price_jod=unit_price,
                    line_total_jod=line_total,
                    is_custom_cake=cat.is_custom_cake,
                    servings=it.servings,
                    custom_inscription=raw_insc,
                )
            )
        return lines

    def _apply_anti_repetition_guard(
        self,
        *,
        candidate_reply: str,
        prior_draft: OrderDraft,
        merged_draft: OrderDraft,
        raw_text: str,
        user_gave_new_info: bool,
        missing_slots: list[str],
        zone_fee_jod: float | None = None,
        item_prices: dict[str, float] | None = None,
        chat_history: list[dict[str, str]] | None = None,
        gate_decision: SlotGateDecision | None = None,
        supported_zones: list[DeliveryZone] | None = None,
        ambiguous_candidates: list[MenuCatalogItem] | None = None,
    ) -> tuple[str, bool]:
        prev_reply = (prior_draft.last_bot_reply or "").strip()
        prev_hash = prior_draft.last_bot_reply_hash or ""
        if not prev_reply:
            return candidate_reply, False

        cand_hash = compute_reply_hash(candidate_reply)
        sim = float(fuzz.ratio(normalize_arabic(candidate_reply), normalize_arabic(prev_reply)))
        threshold = 88.0 if user_gave_new_info else 95.0
        if cand_hash != prev_hash and sim < threshold:
            return candidate_reply, False

        lang = detect_reply_language(raw_text, chat_history)
        zones_arg = supported_zones or self.menu_matcher.zones
        target = (
            gate_decision.target_slot
            if gate_decision and gate_decision.target_slot
            else (missing_slots[0] if missing_slots else "item")
        )
        next_count = (
            gate_decision.ask_count
            if gate_decision
            else int(merged_draft.slot_ask_counts.get(target, 0))
        ) + 1
        if gate_decision is not None and gate_decision.action == "UNSUPPORTED_ZONE":
            repaired = render_unsupported_zone_message(
                gate_decision.rejected_zone_query or (merged_draft.rejected_zone_query or ""),
                zones_arg,
                lang=lang,
                ask_count=next_count,
            )
        else:
            q_part = render_slot_question(
                target,
                lang=lang,
                ask_count=next_count,
                draft=merged_draft,
                ambiguous_candidates=ambiguous_candidates,
                supported_zones=zones_arg,
            )
            ack = (
                self.s2_responder._acknowledge_captured_summary(
                    merged_draft, zone_fee_jod=zone_fee_jod, item_prices=item_prices, lang=lang
                )
                if user_gave_new_info
                else ""
            )
            repaired = f"{ack}\n{q_part}".strip() if ack else q_part
        return repaired, True

    @staticmethod
    def _extract_quantity_fragment(
        raw_text: str,
        *,
        address_notes: str | None = None,
        date_raw: str | None = None,
        time_raw: str | None = None,
    ) -> float | None:
        if not raw_text:
            return None
        cleaned = raw_text
        for fragment in (address_notes, date_raw, time_raw):
            if fragment:
                cleaned = cleaned.replace(fragment, " ")
        cleaned = re.sub(
            r"(?:instead\s+of|بدل|مش|مو)\s*\d+(?:\.\d+)?", " ", cleaned, flags=re.IGNORECASE
        )
        cleaned = re.sub(r"\b07[789]\d{7}\b", " ", cleaned)
        cleaned = re.sub(r"\d+(?:\.\d+)?\s*%", " ", cleaned)
        cleaned = re.sub(
            r"\d+(?:\.\d+)?\s*(?:دينار|دنانير|د\.?\s*أ|jod|jd|nis|sar)",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"(?:الساعة|الساعه|ساعة|ساعه|بناء|عمارة|عماره|شارع|طابق|شقة|شقه|رقم)\s*\d+",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\d+(?:\.\d+)?\s*(?:am|pm|ص|م|صباحا|صباحاً|مساء|مساءً|العصر|المسا|الظهر|الصبح|بليل)",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        norm = normalize_arabic(cleaned)
        if not norm:
            return None
        m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])", norm)
        if m:
            try:
                val = float(m.group(1))
                if 0.0 < val <= 100.0:
                    return val
            except ValueError:
                pass
        word_map = (
            ("عشره", 10.0),
            ("خمسه", 5.0),
            ("اربعه", 4.0),
            ("ثلاثه", 3.0),
            ("تلات", 3.0),
            ("ثلاث", 3.0),
            ("ثنتين", 2.0),
            ("اثنتين", 2.0),
            ("اثنين", 2.0),
            ("حبتين", 2.0),
            ("صينيتين", 2.0),
            ("علبتين", 2.0),
            ("كيلوين", 2.0),
            ("واحده", 1.0),
            ("واحد", 1.0),
            ("three", 3.0),
            ("two", 2.0),
            ("one", 1.0),
        )
        for tok, val in word_map:
            if re.search(rf"(?<!\S){re.escape(tok)}(?!\S)", norm):
                return val
        return None

    async def _maybe_send_whatsapp_reply(
        self, state: MicroCraftState, body: str
    ) -> list[dict[str, Any]]:
        dispatches = list(state.get("whatsapp_dispatches") or [])
        if state.get("channel") == "whatsapp" and body:
            resp = await self.gateway.send_text_message(
                SendWhatsAppTextRequest(
                    to_phone=state["customer_phone"],
                    body=body,
                    thread_id=state["thread_id"],
                )
            )
            dispatches.append(resp)
        return dispatches

    def _grounded_reply(self, reply: str, fallback: str, plan_id: str) -> str:
        fact_rows = self.ledger.get_facts_for_plan(plan_id)
        evidence = evidence_from_ledger_rows(fact_rows)
        decision = select_verified_reply(
            reply, fallback, evidence, lang=detect_reply_language(reply)
        )
        if decision.source != "candidate":
            logger.warning(
                "Response verifier selected %s for %s; candidate=%s fallback=%s",
                decision.source,
                plan_id,
                [v.detail for v in decision.candidate_violations],
                [v.detail for v in decision.fallback_violations],
            )
        return decision.reply

    # ------------------------------------------------------------------
    # Graph Nodes
    # ------------------------------------------------------------------

    async def ingest_stt_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Ingest text or transcribe audio voice note with confidence gate."""
        thread_id = state["thread_id"]
        run_id = state.get("run_id") or f"run-{uuid.uuid4().hex[:12]}"
        turn_count = int(state.get("turn_count") or 0) + 1
        msg_kind = state.get("message_kind", "text")

        if msg_kind == "audio" and state.get("audio_bytes_b64"):
            audio_bytes = base64.b64decode(state["audio_bytes_b64"] or "")
            try:
                stt_res = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.stt.transcribe_bytes,
                        audio_bytes=audio_bytes,
                        filename=state.get("audio_filename") or "voice.wav",
                        transcript_hint=state.get("transcript_hint"),
                        provider_override=state.get("stt_provider_override"),
                    ),
                    timeout=max(0.05, self.settings.agent_max_wall_sec),
                )
            except (TimeoutError, Exception) as exc:  # noqa: BLE001
                stt_error: str | None = f"{type(exc).__name__}: {exc}"
                stt_res = STTResult(
                    transcript="",
                    confidence=0.0,
                    language="ar",
                    duration_sec=0.0,
                    provider="timeout" if isinstance(exc, TimeoutError) else "error_fallback",
                    low_confidence_gate_triggered=True,
                )
            else:
                stt_error = None
            raw_text = stt_res.transcript
        else:
            stt_error = None
            raw_text = (state.get("raw_input_text") or "").strip()
            stt_res = STTResult(
                transcript=raw_text,
                confidence=1.0,
                language="ar",
                duration_sec=0.0,
                provider="text_direct",
                low_confidence_gate_triggered=len(raw_text) < 1,
            )

        audit_hashes = list(state.get("audit_hashes") or [])
        rec = self.ledger.append(
            thread_id=thread_id,
            run_id=run_id,
            event_type="ingest_stt",
            actor="senses_stt",
            payload={
                "provider": stt_res.provider,
                "confidence": stt_res.confidence,
                "low_confidence_gate": stt_res.low_confidence_gate_triggered,
                "transcript_preview": raw_text[:120],
                "error": stt_error,
            },
        )
        audit_hashes.append(rec.entry_hash)

        trace = {
            "step": "ingest_stt",
            "provider": stt_res.provider,
            "confidence": stt_res.confidence,
            "low_confidence_gate_triggered": stt_res.low_confidence_gate_triggered,
            "transcript": raw_text,
            "error": stt_error,
        }

        if stt_res.low_confidence_gate_triggered:
            from src.senses.stt import is_likely_stt_hallucination

            if not raw_text.strip() or is_likely_stt_hallucination(raw_text):
                reply = "عفواً ما قدرت أسمع الصوت بوضوح 🎙️، ممكن تعيده بشكل أوضح أو تكتبه؟"
            else:
                try:
                    reply = await asyncio.to_thread(
                        self.s2_responder.format_low_confidence_stt_reply,
                        raw_hint=raw_text or (state.get("transcript_hint") or ""),
                    )
                except Exception as exc:  # noqa: BLE001
                    trace["responder_error"] = f"{type(exc).__name__}: {exc}"
                    reply = "عفواً ما قدرت أسمع الصوت بوضوح 🎙️، ممكن تعيده بشكل أوضح أو تكتبه؟"
            dispatches = await self._maybe_send_whatsapp_reply(state, reply)
            return {
                "run_id": run_id,
                "turn_count": turn_count,
                "raw_input_text": "",
                "audio_bytes_b64": None,
                "stt_result": stt_res.model_dump(),
                "clarification_needed": True,
                "execution_path": "LOW_CONFIDENCE_STT",
                "customer_reply": reply,
                "whatsapp_dispatches": dispatches,
                "audit_hashes": audit_hashes,
                "chat_history": [{"role": "assistant", "text": reply}],
                "trace_events": [trace],
            }

        user_label = (
            f"[صوت عبر {stt_res.provider}]: {raw_text}" if msg_kind == "audio" else raw_text
        )
        return {
            "run_id": run_id,
            "turn_count": turn_count,
            "raw_input_text": raw_text,
            "audio_bytes_b64": None,
            "stt_result": stt_res.model_dump(),
            "clarification_needed": False,
            "audit_hashes": audit_hashes,
            "chat_history": [{"role": "user", "text": user_label}] if raw_text else [],
            "trace_events": [trace],
        }

    async def route_intent_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Fast single-pass deterministic intent routing."""
        text = state.get("raw_input_text", "")
        draft_ctx = self._draft_context(state)
        route_res = self.intent_router.route(text, draft_ctx)
        # Pending two-turn fuzzy item confirmation takes priority before generic fallback/LLM
        from src.engine.fuzzy_confirm import (
            classify_confirmation_reply,
            clear_pending_confirmation,
            load_pending_confirmation,
        )

        pending_confirm = load_pending_confirmation(self.ledger, state["thread_id"])
        if pending_confirm is not None:
            confirm_cls = classify_confirmation_reply(text, pending_confirm, self.menu_matcher)
            if confirm_cls.action == "escape":
                clear_pending_confirmation(self.ledger, state["thread_id"])
                if self.menu_matcher.is_menu_browse_request(text):
                    route_res = route_res.model_copy(
                        update={
                            "intent": "faq_inquiry",
                            "route": "FAST_INQUIRY",
                            "reasons": [*route_res.reasons, "pending_confirm_menu_escape"],
                        }
                    )
            elif route_res.route not in {"OWNER_OPS", "OWNER_ESCALATE"}:
                route_res = route_res.model_copy(
                    update={
                        "intent": "new_order",
                        "route": "ORDER_FLOW",
                        "reasons": [*route_res.reasons, "pending_item_confirmation"],
                    }
                )
        elif (
            route_res.route == "CHITCHAT_REPLY"
            and "greeting_or_thanks" not in route_res.reasons
            and "out_of_scope_topic" not in route_res.reasons
        ):
            fuzzy_probe = self.menu_matcher.match_menu_fuzzy(text)
            if fuzzy_probe.mode in {"single_suggestion", "disambiguation"}:
                route_res = route_res.model_copy(
                    update={
                        "intent": "new_order",
                        "route": "ORDER_FLOW",
                        "reasons": [*route_res.reasons, f"fuzzy_menu_{fuzzy_probe.mode}"],
                    }
                )
        is_owner = bool(state.get("is_owner")) or (
            state.get("customer_phone") == self.settings.owner_whatsapp_number
        )
        if (
            route_res.route == "OWNER_OPS"
            and state.get("channel") in {"telegram", "whatsapp"}
            and not is_owner
        ):
            route_res = route_res.model_copy(
                update={
                    "route": "CHITCHAT_REPLY",
                    "reasons": [*route_res.reasons, "owner_ops_blocked_non_owner"],
                }
            )

        audit_hashes = list(state.get("audit_hashes") or [])
        rec = self.ledger.append(
            thread_id=state["thread_id"],
            run_id=state["run_id"],
            event_type="intent_routed",
            actor="intent_router",
            payload={
                "intent": route_res.intent,
                "route": route_res.route,
                "confidence": route_res.confidence,
                "latency_ms": route_res.latency_ms,
                "has_active_draft": draft_ctx["has_active_draft"],
            },
        )
        audit_hashes.append(rec.entry_hash)

        return {
            "route_result": route_res.model_dump(),
            "execution_path": route_res.route,
            "audit_hashes": audit_hashes,
            "trace_events": [
                {
                    "step": "route_intent",
                    "intent": route_res.intent,
                    "route": route_res.route,
                    "confidence": route_res.confidence,
                    "latency_ms": route_res.latency_ms,
                    "draft_context": draft_ctx,
                }
            ],
        }

    async def fast_inquiry_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Read-only Menu, Delivery Zones, or Order-Status lookup (zero HITL)."""
        text = state.get("raw_input_text", "")
        active_draft = self._load_order_draft(state)
        plan_id = f"inq-{uuid.uuid4().hex[:10]}"
        norm_q = normalize_arabic(text)
        low_q = text.lower()
        is_status_query = any(
            m in norm_q or m in low_q
            for m in (
                "ايه اللي حصل",
                "حاله الطلب",
                "وين طلبي",
                "فين طلبي",
                "order status",
                "what happened to my order",
                "did my order",
            )
        )
        if is_status_query:
            lang = detect_reply_language(text, state.get("chat_history"))
            pending = self.ledger.get_pending_approval_for_thread(state["thread_id"])
            thread_recs = self.ledger.get_thread_records(state["thread_id"])
            last_decision_rec = next(
                (
                    r
                    for r in reversed(thread_recs)
                    if r.event_type in {"owner_approved_writes", "owner_rejected"}
                ),
                None,
            )
            last_order = await self.gateway.read_customer_last_order(state["customer_phone"])
            status_labels = {
                "confirmed": ("confirmed", "مؤكد"),
                "pending_owner": ("pending owner approval", "بانتظار موافقة المالك"),
                "rejected": ("rejected", "مرفوض"),
                "cancelled": ("cancelled", "ملغي"),
                "completed": ("completed", "منفذ"),
            }
            if pending:
                card = pending.get("card") or {}
                aid = card.get("approval_id") or pending.get("approval_id") or ""
                order_ref = display_order_ref(str(aid))
                reply = (
                    f"Order {order_ref} is still waiting for the bakery owner's approval."
                    if lang == "en"
                    else f"طلبك {order_ref} لسا بانتظار موافقة المالك."
                )
            elif last_decision_rec and last_decision_rec.event_type == "owner_rejected":
                aid = str(last_decision_rec.payload.get("approval_id") or "")
                order_ref = display_order_ref(aid)
                reason = str(last_decision_rec.payload.get("reason") or "")
                reply = (
                    f"Order {order_ref} was not approved by the owner."
                    + (f"\n\nReason: {reason}" if reason else "")
                    if lang == "en"
                    else f"طلبك {order_ref} ما تم اعتماده من المالك."
                    + (f"\n\nالسبب: {reason}" if reason else "")
                )
            elif last_order:
                order_ref = display_order_ref(str(last_order.get("order_id") or ""))
                st_val = str(last_order.get("status") or "confirmed")
                en_lbl, ar_lbl = status_labels.get(st_val, (st_val, st_val))
                total_val = float(last_order.get("total_jod") or 0.0)
                reply = (
                    f"Your latest order: {order_ref}\n\nStatus: {en_lbl}\nTotal: {total_val:.2f} JOD"
                    if lang == "en"
                    else f"آخر طلب لك: {order_ref}\n\nالحالة: {ar_lbl}\nالمجموع: {total_val:.2f} د.أ"
                )
            else:
                reply = (
                    "You don't have a confirmed or pending order on file yet. What would you like to order?"
                    if lang == "en"
                    else "ما في طلب مسجل أو قيد المراجعة حالياً. شو بتحب تطلب اليوم؟"
                )
            dispatches = await self._maybe_send_whatsapp_reply(state, reply)
            return {
                "active_plan_id": plan_id,
                "execution_path": "FAST_INQUIRY",
                "customer_reply": reply,
                "whatsapp_dispatches": dispatches,
                "chat_history": [{"role": "assistant", "text": reply}],
                "trace_events": [{"step": "fast_inquiry", "mode": "order_status", "hitl_bypassed": True}],
            }

        catalog_raw, zones_raw = await asyncio.gather(
            self.gateway.read_menu_catalog(),
            self.gateway.read_delivery_zones(),
        )
        matcher = MenuMatcher(
            catalog_items=[MenuCatalogItem.model_validate(i) for i in catalog_raw],
            delivery_zones=[DeliveryZone.model_validate(z) for z in zones_raw],
        )
        explicit_menu_browse = matcher.is_menu_browse_request(text)
        matched_items = (
            list(matcher.catalog)
            if explicit_menu_browse
            else matcher.search_menu_for_inquiry(text, top_k=12)
        )
        matched_zones = [] if explicit_menu_browse else matcher.search_zones_for_inquiry(text)

        if explicit_menu_browse:
            with contextlib.suppress(Exception):
                self.ledger.delete_runtime_kv(f"last_rejected_draft:{state['thread_id']}")
            knowledge: dict[str, Any] = {}
        else:
            rag = self._menu_rag(matcher)
            # Retrieve against the CURRENT turn only so old order items (e.g. warbat) never
            # bleed into an unrelated inquiry like "الـ menu كده لو سمحت".
            rag_result = rag.retrieve(text)
            by_id = {i.item_id: i for i in matcher.catalog}
            if not matched_items:
                matched_items = [
                    by_id[h.doc.doc_id] for h in rag_result.items if h.doc.doc_id in by_id
                ]
            knowledge = rag.knowledge_for(rag_result, [i.item_id for i in matched_items])
            if matched_zones:
                knowledge.pop("not_on_menu", None)
        # A vague question that names no item or zone (typical of voice transcripts: "show me what
        # you have") gets the real menu instead of a generic free-text reply.
        leftover = [
            tok
            for tok in (t.strip("؟?!.,،:;") for t in norm_q.split())
            if len(tok) >= 3 and tok not in _GENERIC_MENU_WORDS and tok not in _MENU_NOUN_WORDS
        ]
        show_menu_fallback = (
            not matched_items
            and not matched_zones
            and not leftover
            and "توصيل" not in norm_q
            and "delivery" not in low_q
            and len(matcher.catalog) > 0
        )
        if show_menu_fallback:
            matched_items = matcher.search_menu_for_inquiry("المنيو", top_k=12)

        a_hash = stable_args_hash({"query": text})
        fact_rows: list[dict[str, Any]] = [
            {
                "thread_id": state["thread_id"],
                "plan_id": plan_id,
                "fact_key": f"catalog:{it.item_id}",
                "value": {
                    "name_ar": it.name_ar,
                    "name_en": it.name_en,
                    "description_ar": it.description_ar,
                    "description_en": it.description_en,
                    "price_jod": it.price_jod,
                    "prep_hours": it.prep_hours,
                },
                "tool_name": "read_menu_catalog",
                "args_hash": a_hash,
            }
            for it in matched_items
        ]
        fact_rows.append(
            {
                "thread_id": state["thread_id"],
                "plan_id": plan_id,
                "fact_key": "catalog:meta",
                "value": {
                    "total_items": len(matcher.catalog),
                    "shown_items": len(matched_items),
                    "sections": len({it.category for it in matched_items}),
                },
                "tool_name": "read_menu_catalog",
                "args_hash": a_hash,
            }
        )
        fact_rows.extend(
            {
                "thread_id": state["thread_id"],
                "plan_id": plan_id,
                "fact_key": f"zone:{zn.zone_id}",
                "value": {"name_ar": zn.name_ar, "fee_jod": zn.fee_jod},
                "tool_name": "read_delivery_zones",
                "args_hash": a_hash,
            }
            for zn in matched_zones
        )
        self.ledger.record_facts_batch(fact_rows)

        audio_bytes, audio_mime = self._turn_audio(state)
        llm_errors: list[dict[str, Any]] = []
        draft_arg = active_draft if active_draft.is_active() else None
        lang = detect_reply_language(text, state.get("chat_history"))
        is_menu_browse = explicit_menu_browse or (
            show_menu_fallback and not matched_zones
        )

        if is_menu_browse and matched_items:
            reply = self.s2_responder.format_menu_catalog_reply(
                matched_items,
                lang=lang,
                is_full_menu=True,
                total_catalog_count=len(matcher.catalog),
                active_draft=draft_arg,
                supported_zones=matcher.zones,
            )
        else:
            try:
                reply = await asyncio.to_thread(
                    self.s2_responder.format_fast_inquiry_reply,
                    raw_question=text,
                    matched_items=matched_items,
                    matched_zones=matched_zones,
                    audio_bytes=audio_bytes,
                    audio_mime=audio_mime,
                    chat_history=state.get("chat_history"),
                    active_draft=draft_arg,
                    supported_zones=matcher.zones,
                    knowledge=knowledge,
                )
                llm_errors.extend(getattr(self.s2_responder, "last_llm_errors", []))
            except Exception as exc:  # noqa: BLE001
                llm_errors.append({"stage": "fast_inquiry_reply", "error": f"{type(exc).__name__}: {exc}"})
                parts = (
                    [f"{i.name_en} — {i.price_jod:.2f} JOD" for i in matched_items]
                    + [f"Delivery to {z.name_en} — {z.fee_jod:.2f} JOD" for z in matched_zones]
                    if lang == "en"
                    else [f"{i.name_ar} — {i.price_jod:.2f} د.أ" for i in matched_items]
                    + [f"التوصيل إلى {z.name_ar} — {z.fee_jod:.2f} د.أ" for z in matched_zones]
                )
                reply = "\n\n".join(parts) or (
                    "Tell me which item or delivery area you'd like me to check."
                    if lang == "en"
                    else "احكيلي أي صنف أو منطقة توصيل بتحب أتحقق منها."
                )

        facts = self.ledger.get_facts_for_plan(plan_id)
        evidence = evidence_from_ledger_rows(facts)
        evidence["matched_items"] = [
            {
                "name_en": it.name_en,
                "name_ar": it.name_ar,
                "price_jod": it.price_jod,
                "prep_hours": int(it.prep_hours),
                "available": True,
                "subject": it.name_en if lang == "en" else it.name_ar,
            }
            for it in matched_items
        ]
        evidence["matched_zones"] = [
            {
                "name_en": z.name_en,
                "name_ar": z.name_ar,
                "fee_jod": z.fee_jod,
                "available": z.available,
                "estimated_minutes": z.estimated_minutes,
                "subject": z.name_en if lang == "en" else z.name_ar,
            }
            for z in matched_zones
        ]

        fallback_parts = (
            [f"{i.name_en} — {i.price_jod:.2f} JOD" for i in matched_items]
            + [f"Delivery to {z.name_en} — {z.fee_jod:.2f} JOD" for z in matched_zones]
            if lang == "en"
            else [f"{i.name_ar} — {i.price_jod:.2f} د.أ" for i in matched_items]
            + [f"التوصيل إلى {z.name_ar} — {z.fee_jod:.2f} د.أ" for z in matched_zones]
        )
        det_fallback = (
            reply
            if (is_menu_browse and matched_items)
            else (
                "\n\n".join(fallback_parts)
                or (
                    "Which item or delivery area should I check?"
                    if lang == "en"
                    else "أي صنف أو منطقة توصيل بتحب أتحقق منها؟"
                )
            )
        )
        decision = select_verified_reply(reply, det_fallback, evidence, lang=lang)
        reply = decision.reply

        dispatches = await self._maybe_send_whatsapp_reply(state, reply)
        audit_hashes = list(state.get("audit_hashes") or [])
        rec = self.ledger.append(
            thread_id=state["thread_id"],
            run_id=state["run_id"],
            event_type="fast_inquiry_completed",
            actor="fast_inquiry_mcp",
            payload={
                "plan_id": plan_id,
                "matched_items": [i.item_id for i in matched_items],
                "matched_zones": [z.zone_id for z in matched_zones],
                "response_verification_source": decision.source,
                "preserved_active_draft": bool(draft_arg),
            },
        )
        audit_hashes.append(rec.entry_hash)

        out: dict[str, Any] = {
            "active_plan_id": plan_id,
            "execution_path": "FAST_INQUIRY",
            "customer_reply": reply,
            "whatsapp_dispatches": dispatches,
            "audit_hashes": audit_hashes,
            "chat_history": [{"role": "assistant", "text": reply}],
            "trace_events": [
                {
                    "step": "fast_inquiry",
                    "plan_id": plan_id,
                    "matched_items": [i.name_ar for i in matched_items],
                    "matched_zones": [z.name_ar for z in matched_zones],
                    "hitl_bypassed": True,
                    "preserved_active_draft": bool(draft_arg),
                    "llm_errors": llm_errors,
                }
            ],
        }
        if draft_arg is not None:
            out["order_draft"] = {
                "last_bot_reply": reply,
                "last_bot_reply_hash": compute_reply_hash(reply),
            }
        return out

    async def chitchat_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Concise bakery greeting or out-of-scope boundary reply."""
        raw_text = state.get("raw_input_text", "")
        is_first_turn = int(state.get("turn_count") or 1) <= 1
        audio_bytes, audio_mime = self._turn_audio(state)
        stt_provider = (state.get("stt_result") or {}).get("provider", "text_direct")
        menu_summary = self.s2_extractor.summarize_catalog_for_prompt(self.menu_matcher.catalog)
        llm_errors: list[dict[str, Any]] = []
        try:
            reply = await asyncio.to_thread(
                self.s2_responder.format_chitchat_reply,
                raw_customer_text=raw_text,
                is_first_turn=is_first_turn,
                audio_bytes=audio_bytes,
                audio_mime=audio_mime,
                chat_history=state.get("chat_history"),
                current_amman_time=self._amman_now_str(),
                stt_provider=str(stt_provider),
                menu_summary=menu_summary,
            )
            llm_errors.extend(getattr(self.s2_responder, "last_llm_errors", []))
        except Exception as exc:  # noqa: BLE001
            llm_errors.append({"stage": "chitchat_reply", "error": f"{type(exc).__name__}: {exc}"})
            lang = detect_reply_language(raw_text, state.get("chat_history"))
            reply = (
                f"Welcome to {self.settings.bakery_name_en}! Type /menu to browse or send your order."
                if lang == "en"
                else f"أهلاً بك في {self.settings.bakery_name_ar}! اكتب /menu لعرض القائمة أو ابعت طلبك مباشرة."
            )
        dispatches = await self._maybe_send_whatsapp_reply(state, reply)
        return {
            "execution_path": "CHITCHAT_REPLY",
            "customer_reply": reply,
            "whatsapp_dispatches": dispatches,
            "chat_history": [{"role": "assistant", "text": reply}],
            "trace_events": [{"step": "chitchat_reply", "llm_errors": llm_errors}],
        }

    async def owner_ops_aggregate_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Aggregate confirmed orders & BOM shortages into an Owner approval card."""
        confirmed_orders, stock = await asyncio.gather(
            self.gateway.list_orders(status="confirmed"),
            self.gateway.read_inventory(),
        )
        orders_lines: list[list[MatchedOrderLine]] = [
            [MatchedOrderLine.model_validate(line) for line in order.get("lines", [])]
            for order in confirmed_orders
        ]
        agg = self.inventory_engine.aggregate_procurement_for_orders(
            orders_lines=orders_lines,
            current_stock=stock,
            include_reorder_buffer=True,
        )
        approval_id = f"OPS-{uuid.uuid4().hex[:8].upper()}"
        shortage_names = [f"{s.name_ar}: {s.shortage_qty:g} {s.unit}" for s in agg.shortages]
        summary_ar = (
            f"تقرير تشغيل المطبخ ({len(confirmed_orders)} طلبيات مؤكدة):\n"
            + (
                "قائمة المشتريات المقترحة:\n• " + "\n• ".join(shortage_names)
                if shortage_names
                else "المخزون كافي لجميع الطلبيات المؤكدة حالياً."
            )
            + f"\nالتكلفة التقديرية للمشتريات: {agg.procurement_estimated_cost_jod:.2f} دينار."
        )
        summary_en = (
            f"Owner Ops Aggregation: {len(confirmed_orders)} confirmed orders, "
            f"{len(agg.shortages)} procurement item(s), est. {agg.procurement_estimated_cost_jod:.2f} JOD."
        )
        card = OwnerApprovalCard(
            approval_id=approval_id,
            run_id=state["run_id"],
            thread_id=state["thread_id"],
            card_type="owner_ops_procurement",
            customer_phone=state.get("customer_phone") or self.settings.owner_whatsapp_number,
            customer_name=state.get("customer_name") or "إدارة المطبخ",
            summary_ar=summary_ar,
            summary_en=summary_en,
            inventory=agg,
            procurement_items=agg.shortages,
            channel=state.get("channel", "whatsapp"),  # type: ignore[arg-type]
            plan_trace_summary="route_intent → owner_ops_aggregate",
            created_at=datetime.now(UTC).isoformat(),
        )
        audit_hashes = list(state.get("audit_hashes") or [])
        rec = self.ledger.append(
            thread_id=state["thread_id"],
            run_id=state["run_id"],
            event_type="owner_ops_aggregated",
            actor="deterministic_engine",
            payload={
                "confirmed_orders_count": len(confirmed_orders),
                "procurement_count": len(agg.shortages),
                "estimated_cost_jod": agg.procurement_estimated_cost_jod,
            },
        )
        audit_hashes.append(rec.entry_hash)
        return {
            "execution_path": "OWNER_OPS",
            "customer_reply": "",
            "inventory_check": agg.model_dump(),
            "procurement_items": [s.model_dump() for s in agg.shortages],
            "approval_card": card.model_dump(),
            "audit_hashes": audit_hashes,
            "trace_events": [
                {
                    "step": "owner_ops_aggregate",
                    "confirmed_orders": len(confirmed_orders),
                    "shortages": len(agg.shortages),
                    "estimated_cost_jod": agg.procurement_estimated_cost_jod,
                }
            ],
        }

    async def prepare_escalation_node(self, state: MicroCraftState) -> dict[str, Any]:
        """Prepare Owner HITL Escalation Card for cancellations/refunds or complaints."""
        route_res = IntentRouteResult.model_validate(state["route_result"])
        last_order = await self.gateway.read_customer_last_order(state["customer_phone"])
        existing_order_id = last_order["order_id"] if last_order else None
        existing_deposit = (
            float(last_order.get("pricing", {}).get("deposit_required_jod", 0.0))
            if last_order
            else 0.0
        )
        if route_res.intent == "cancel_or_refund":
            card_type: Any = "cancel_escalation"
            title_ar = "طلب إلغاء / استرداد عربون (بانتظار قرار المالك)"
        else:
            card_type = "complaint_escalation"
            title_ar = "تصعيد شكوى عميل (بانتظار قرار المالك)"

        prior_draft = self._load_order_draft(state)
        order_info = (
            f"الطلب المرتبط: {existing_order_id} | الحالة: {last_order['status']} | العربون: {existing_deposit:.2f} دينار"
            if last_order
            else "لا يوجد طلب مسجل مسبقاً لهذا الرقم."
        )
        summary_ar = f"{title_ar}\nرسالة العميل: {state['raw_input_text']}\n{order_info}"
        summary_en = (
            f"Owner escalation ({card_type}) for {state['customer_phone']} | Deposit: {existing_deposit:.2f} JOD"
        )
        resolved_name = prior_draft.customer_name or (
            state.get("customer_name")
            if is_valid_customer_name(state.get("customer_name"))
            else "عميل"
        )
        card = OwnerApprovalCard(
            approval_id=f"ESC-{uuid.uuid4().hex[:8].upper()}",
            run_id=state["run_id"],
            thread_id=state["thread_id"],
            card_type=card_type,
            customer_phone=state["customer_phone"],
            customer_name=resolved_name or "عميل",
            delivery_address=prior_draft.delivery_address,
            summary_ar=summary_ar,
            summary_en=summary_en,
            existing_order_id=existing_order_id,
            existing_deposit_jod=existing_deposit,
            channel=state.get("channel", "whatsapp"),  # type: ignore[arg-type]
            plan_trace_summary="route_intent → prepare_escalation",
            created_at=datetime.now(UTC).isoformat(),
        )
        return {
            "execution_path": "OWNER_ESCALATE",
            "customer_reply": "",
            "existing_order": last_order,
            "approval_card": card.model_dump(),
            "trace_events": [
                {
                    "step": "prepare_escalation",
                    "card_type": card_type,
                    "existing_order_id": existing_order_id,
                    "existing_deposit_jod": existing_deposit,
                }
            ],
        }

    async def process_order_node(self, state: MicroCraftState) -> dict[str, Any]:
        return await run_order_flow(self, state)

    async def dispatch_approval_card_node(self, state: MicroCraftState) -> dict[str, Any]:
        return await run_dispatch_approval_card(self, state)

    async def await_owner_decision_node(self, state: MicroCraftState) -> dict[str, Any]:
        return await run_await_owner_decision(state)

    async def recompute_hitl_patch_node(self, state: MicroCraftState) -> dict[str, Any]:
        return await run_recompute_hitl_patch(self, state)

    async def execute_approved_writes_node(self, state: MicroCraftState) -> dict[str, Any]:
        return await run_execute_approved_writes(self, state)

    async def handle_rejected_node(self, state: MicroCraftState) -> dict[str, Any]:
        return await run_handle_rejected(self, state)
