"""Menu requests must be recognised however they are spelled/transcribed (typed or voice)."""

from __future__ import annotations

import pytest

from src.engine.menu_matcher import MenuMatcher

PHRASES = [
    "المنيو",
    "منيو",
    "المنيو.",
    "ممكن المنيو؟",
    "المينيو لو سمحت",
    "القائمة",
    "القايمة",
    "قائمة الأصناف",
    "قايمة الحلويات",
    "عايز اشوف المينيو",
    "وش عندكم",
    "ايش عندكم",
    "show me the menu",
]


@pytest.mark.parametrize("text", PHRASES)
def test_menu_browse_is_recognised(text: str) -> None:
    assert MenuMatcher.is_menu_browse_request(text), text


@pytest.mark.parametrize("text", ["بدي كيكة شوكولاتة بكرا", "كم التوصيل لعبدون؟ بدي طلب"])
def test_orders_are_not_menu_browse(text: str) -> None:
    assert not MenuMatcher.is_menu_browse_request(text), text


@pytest.mark.parametrize("text", ["القائمة", "منيو", "عايز اشوف المينيو"])
def test_menu_spellings_get_the_full_menu_reply(tmp_path, text: str) -> None:  # type: ignore[no-untyped-def]
    import httpx
    from fastapi.testclient import TestClient

    from src.api.main import create_app
    from tests.test_telegram_channel import _tg_settings

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    app = create_app(_tg_settings(tmp_path), telegram_transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        reply = client.post(
            "/webhook/telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "tg-secret-unit"},
            json={
                "update_id": 9001,
                "message": {
                    "message_id": 9001,
                    "chat": {"id": 777001, "type": "private"},
                    "from": {"id": 777001, "first_name": "Cust"},
                    "text": text,
                },
            },
        ).json()["result"]["customer_reply"]
        assert "قائمة" in reply and "د.أ" in reply, reply
