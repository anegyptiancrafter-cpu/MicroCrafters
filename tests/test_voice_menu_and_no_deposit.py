"""Voice-style menu questions get the real menu; deposits are off; voice shows what was heard."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from contracts.schemas import STTResult
from src.api.main import create_app
from tests.test_telegram_channel import _tg_settings

HDR = {"X-Telegram-Bot-Api-Secret-Token": "tg-secret-unit"}


def _app(tmp_path: Path) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    return create_app(_tg_settings(tmp_path), telegram_transport=httpx.MockTransport(handler))


def _text(client: TestClient, uid: int, text: str, chat: int = 880001) -> dict[str, Any]:
    return client.post(
        "/webhook/telegram",
        headers=HDR,
        json={
            "update_id": uid,
            "message": {
                "message_id": uid,
                "chat": {"id": chat, "type": "private"},
                "from": {"id": chat, "first_name": "Cust"},
                "text": text,
            },
        },
    ).json()["result"]


@pytest.mark.parametrize(
    "text", ["ممكن تفيدني شو عندكم من أشياء حلوة؟", "وريني اللي عندكم لو سمحت؟"]
)
def test_general_question_gets_the_real_menu(tmp_path: Path, text: str) -> None:
    with TestClient(_app(tmp_path)) as client:
        reply = _text(client, 1, text)["customer_reply"]
        assert "قائمة" in reply and "د.أ" in reply, reply


def test_delivery_fee_question_is_not_answered_with_the_menu(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        reply = _text(client, 2, "كم رسوم التوصيل؟")["customer_reply"]
        assert "قائمة حلويات" not in reply, reply


def test_order_summary_has_no_deposit(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        _text(client, 10, "بدي صينية كنافة لبكرا العصر استلام من المطبخ اسمي سيف")
        res = _text(client, 11, "تأكيد")
        card = res["approval_card"]
        assert card["pricing"]["deposit_required_jod"] == 0.0
        assert "العربون" not in res["customer_reply"], res["customer_reply"]


def test_voice_reply_shows_what_was_heard(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        app.state.engine.nodes.stt.transcribe_bytes = lambda **_: STTResult(
            transcript="المينو لو سمحت", confidence=0.95, provider="fake"
        )
        sent: list[str] = []
        original = app.state.engine.nodes.gateway.send_telegram_text

        async def spy(req: Any) -> Any:
            sent.append(req.text)
            return await original(req)

        app.state.engine.nodes.gateway.send_telegram_text = spy
        res = client.post(
            "/webhook/telegram",
            headers=HDR,
            json={
                "update_id": 30,
                "message": {
                    "message_id": 30,
                    "chat": {"id": 880002, "type": "private"},
                    "from": {"id": 880002, "first_name": "Cust"},
                    "voice": {
                        "file_id": "v1",
                        "duration": 2,
                        "file_size": 10,
                        "bytes_b64": base64.b64encode(b"RIFF....WAVEfmt ").decode(),
                    },
                },
            },
        ).json()["result"]
        assert "قائمة" in res["customer_reply"] and "د.أ" in res["customer_reply"]
        assert any("سمعتك" in t and "المينو لو سمحت" in t for t in sent), sent
