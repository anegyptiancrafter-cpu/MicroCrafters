"""Dedicated regression tests for curated 3x4 menu, /menu, Telegram /reset, and cache hygiene."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.channels.telegram import TelegramAdapter
from src.config import PROJECT_ROOT, Settings, set_active_settings
from src.graph.workflow import MicroCraftWorkflowEngine
from src.llm.providers import CoarenaLLM, clear_llm_auth_cache
from src.mcp_servers.telegram_server import set_telegram_transport


def _mock_tg_transport() -> tuple[httpx.MockTransport, list[tuple[str, dict[str, Any]]]]:
    sent: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        try:
            body = json.loads(request.content.decode("utf-8"))
        except Exception:  # noqa: BLE001
            body = {}
        sent.append((method, body))
        if method == "sendMessage":
            return httpx.Response(200, json={"ok": True, "result": {"message_id": len(sent)}})
        if method == "getMe":
            return httpx.Response(200, json={"ok": True, "result": {"username": "wasla_test_bot"}})
        return httpx.Response(200, json={"ok": True, "result": True})

    return httpx.MockTransport(handler), sent


def test_curated_menu_has_exact_3_sections_x_4_dishes_and_matching_bom() -> None:
    catalog = json.loads((PROJECT_ROOT / "data" / "menu_catalog.json").read_text(encoding="utf-8"))
    bom = json.loads((PROJECT_ROOT / "data" / "recipes_bom.json").read_text(encoding="utf-8"))
    knowledge = json.loads(
        (PROJECT_ROOT / "data" / "menu_knowledge.json").read_text(encoding="utf-8")
    )

    assert len(catalog) == 12
    by_section: dict[str, list[dict[str, Any]]] = {}
    for item in catalog:
        by_section.setdefault(item["category"], []).append(item)
        assert item.get("description_ar")
        assert item.get("description_en")
        assert "contains_allergens" not in item

    assert set(by_section) == {"celebration_cakes", "arabic_sweets", "western_pastries"}
    assert all(len(dishes) == 4 for dishes in by_section.values())

    catalog_ids = {item["item_id"] for item in catalog}
    assert set(bom["recipes"]) == catalog_ids
    assert set(knowledge["items"]) == catalog_ids


@pytest.mark.asyncio
async def test_telegram_menu_and_reset_all_edge_states(tmp_path: Path) -> None:
    transport, _ = _mock_tg_transport()
    settings = Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "mc.db"),
        checkpoint_db_path=str(tmp_path / "cp.db"),
        invoice_output_dir=str(tmp_path / "inv"),
        local_fallback=True,
        telegram_bot_token="123456789:" + "T" * 35,
        owner_telegram_chat_id="999001",
        pseudonym_salt="reset-test-salt",
        proactive_scheduler_enabled=False,
    )
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        adapter = TelegramAdapter(engine, settings, transport=transport)

        # 1. /reset on a brand-new chat never errors
        r_fresh = await adapter.process_update(
            {
                "update_id": 1,
                "message": {
                    "message_id": 1,
                    "chat": {"id": 2001, "type": "private"},
                    "from": {"id": 2001},
                    "text": "/reset",
                },
            }
        )
        assert r_fresh["execution_path"] == "COMMAND_RESET"

        # 2. /menu renders all 3 sections x 4 dishes in Arabic & English
        r_menu_ar = await adapter.process_update(
            {
                "update_id": 2,
                "message": {
                    "message_id": 2,
                    "chat": {"id": 2001, "type": "private"},
                    "from": {"id": 2001},
                    "text": "/menu",
                },
            }
        )
        assert r_menu_ar["execution_path"] == "COMMAND_MENU"
        assert "3 أقسام" in r_menu_ar["customer_reply"]
        assert "12 صنف" in r_menu_ar["customer_reply"]

        r_menu_en = await adapter.process_update(
            {
                "update_id": 3,
                "message": {
                    "message_id": 3,
                    "chat": {"id": 2001, "type": "private"},
                    "from": {"id": 2001},
                    "text": "/menu en",
                },
            }
        )
        assert "3 Sections" in r_menu_en["customer_reply"]
        assert "12 Dishes" in r_menu_en["customer_reply"]

        # 3. /reset after partial order draft purges BOTH checkpoints AND writes tables cleanly
        r_draft = await adapter.process_update(
            {
                "update_id": 4,
                "message": {
                    "message_id": 4,
                    "chat": {"id": 2001, "type": "private"},
                    "from": {"id": 2001},
                    "text": "بدي صينية كنافة نابلسية لبكرا العصر",
                },
            }
        )
        tid = r_draft["thread_id"]
        assert r_draft["order_draft"]["items"]

        r_reset = await adapter.process_update(
            {
                "update_id": 5,
                "message": {
                    "message_id": 5,
                    "chat": {"id": 2001, "type": "private"},
                    "from": {"id": 2001},
                    "text": "/reset@wasla_test_bot",
                },
            }
        )
        assert r_reset["execution_path"] == "COMMAND_RESET"
        st = await engine.get_thread_state(tid)
        assert st["next_nodes"] == []
        assert st["interrupted"] is False
        con = sqlite3.connect(str(tmp_path / "cp.db"))
        try:
            cp_rows = con.execute(
                "SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?", (tid,)
            ).fetchone()[0]
            wr_rows = con.execute(
                "SELECT COUNT(*) FROM writes WHERE thread_id = ?", (tid,)
            ).fetchone()[0]
        finally:
            con.close()
        assert cp_rows == 0 and wr_rows == 0

        # 4. /reset after LOW_CONFIDENCE_STT never corrupts graph next_nodes
        r_stt = await engine.process_message(
            thread_id=tid,
            customer_phone="0790000010",
            customer_name="عميل",
            text="",
            message_kind="audio",
            audio_bytes_b64="UklGRg==",
            audio_filename="short.wav",
        )
        assert r_stt["execution_path"] == "LOW_CONFIDENCE_STT"
        r_reset_stt = await adapter.process_update(
            {
                "update_id": 6,
                "message": {
                    "message_id": 6,
                    "chat": {"id": 2001, "type": "private"},
                    "from": {"id": 2001},
                    "text": "/reset",
                },
            }
        )
        assert r_reset_stt["execution_path"] == "COMMAND_RESET"
        st2 = await engine.get_thread_state(tid)
        assert st2["next_nodes"] == [] and st2["interrupted"] is False

        # 5. /reset during pending HITL expires card while preserving SHA-256 audit ledger
        await adapter.process_update(
            {
                "update_id": 7,
                "message": {
                    "message_id": 7,
                    "chat": {"id": 2001, "type": "private"},
                    "from": {"id": 2001},
                    "text": "اسمي ليلى، بدي 2 صينية كنافة بكرا 5 العصر استلام من المطبخ",
                },
            }
        )
        r_hitl = await adapter.process_update(
            {
                "update_id": 8,
                "message": {
                    "message_id": 8,
                    "chat": {"id": 2001, "type": "private"},
                    "from": {"id": 2001},
                    "text": "تأكيد",
                },
            }
        )
        assert r_hitl["interrupted"] is True
        r_reset_hitl = await adapter.process_update(
            {
                "update_id": 9,
                "message": {
                    "message_id": 9,
                    "chat": {"id": 2001, "type": "private"},
                    "from": {"id": 2001},
                    "text": "/reset",
                },
            }
        )
        assert r_reset_hitl["execution_path"] == "COMMAND_RESET"
        assert engine.nodes.ledger.get_pending_approval_for_thread(tid) is None
        chain_ok, chain_cnt, chain_err = engine.nodes.ledger.verify_chain()
        assert chain_ok is True and chain_cnt > 0 and chain_err is None

        # 6. Owner /reset clears ForceReply pending edit marker
        engine.nodes.ledger.set_runtime_kv("tg_pending_edit:999001", "APR-XYZ")
        r_own = await adapter.process_update(
            {
                "update_id": 10,
                "message": {
                    "message_id": 10,
                    "chat": {"id": 999001, "type": "private"},
                    "from": {"id": 999001},
                    "text": "/reset",
                },
            }
        )
        assert r_own["execution_path"] == "COMMAND_RESET"
        assert engine.nodes.ledger.get_runtime_kv("tg_pending_edit:999001") is None
    finally:
        await engine.shutdown()
        set_telegram_transport(None)
        set_active_settings(None)


@pytest.mark.asyncio
async def test_cache_invalidation_for_catalog_llm_keys_and_http_headers(tmp_path: Path) -> None:
    transport, _ = _mock_tg_transport()
    cat_copy = tmp_path / "menu_catalog.json"
    cat_copy.write_text(
        (PROJECT_ROOT / "data" / "menu_catalog.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "mc.db"),
        checkpoint_db_path=str(tmp_path / "cp.db"),
        invoice_output_dir=str(tmp_path / "inv"),
        menu_catalog_path=str(cat_copy),
        local_fallback=True,
        proactive_scheduler_enabled=False,
    )
    engine = MicroCraftWorkflowEngine(settings)
    await engine.startup()
    try:
        assert engine.nodes.menu_matcher.get_item("CAKE-CHOC-20").price_jod == 32.0  # type: ignore[union-attr]
        items = json.loads(cat_copy.read_text(encoding="utf-8"))
        items[0]["price_jod"] = 36.5
        cat_copy.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

        assert engine.nodes.menu_matcher.get_item("CAKE-CHOC-20").price_jod == 36.5  # type: ignore[union-attr]
        gw_items = await engine.nodes.gateway.read_menu_catalog()
        assert next(i["price_jod"] for i in gw_items if i["item_id"] == "CAKE-CHOC-20") == 36.5
    finally:
        await engine.shutdown()

    # LLM auth cache keys use full SHA-256 hash, never colliding on shared key prefixes
    clear_llm_auth_cache()
    c1 = CoarenaLLM(Settings(_env_file=None, coarena_api_key="sk-proj-FIRSTKEY1111111"))
    c2 = CoarenaLLM(Settings(_env_file=None, coarena_api_key="sk-proj-SECONDKEY222222"))
    assert c1._auth_cache_key != c2._auth_cache_key
    c1._trip_auth_cooldown(60.0)
    assert c1._is_auth_cooled_down() is True
    assert c2._is_auth_cooled_down() is False
    clear_llm_auth_cache()

    # Dynamic API endpoints set Cache-Control: no-store
    app = create_app(settings_override=settings, telegram_transport=transport)
    with TestClient(app) as client:
        for path in ("/health", "/api/dashboard/menu"):
            resp = client.get(path)
            assert resp.status_code == 200
            assert "no-store" in resp.headers.get("cache-control", "").lower()
    set_telegram_transport(None)
    set_active_settings(None)
