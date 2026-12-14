"""Owner approves a tenant bakery's Telegram order from the web dashboard: customer gets invoice."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.tenancy import tenant_for_user
from tests.test_telegram_channel import _tg_settings

HDR = {"X-Telegram-Bot-Api-Secret-Token": "tg-secret-unit"}


def test_dashboard_approval_sends_invoice_to_telegram_customer(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    seq = 100

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seq
        method = request.url.path.rsplit("/", 1)[-1]
        payload: dict[str, Any] = {}
        if request.content and not request.headers.get("content-type", "").startswith("multipart"):
            payload = json.loads(request.content.decode("utf-8"))
        calls.append((method, payload))
        if method in {"sendMessage", "sendDocument"}:
            seq += 1
            return httpx.Response(200, json={"ok": True, "result": {"message_id": seq}})
        return httpx.Response(200, json={"ok": True, "result": True})

    app = create_app(_tg_settings(tmp_path), telegram_transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        r = client.post(
            "/api/auth/signup",
            json={"bakery_name": "مخبز", "owner_name": "owner", "email": "o@example.com", "password": "correct-horse-1"},
        )
        headers = {"Authorization": f"Bearer {r.json()['token']}"}
        tenant = tenant_for_user(r.json()["user"]["user_id"])

        def send(uid: int, text: str) -> dict[str, Any]:
            return client.post(
                "/webhook/telegram",
                headers=HDR,
                json={
                    "update_id": uid,
                    "message": {
                        "message_id": uid,
                        "chat": {"id": 5550001, "type": "private"},
                        "from": {"id": 5550001, "first_name": "Cust"},
                        "text": text,
                    },
                },
            ).json()["result"]

        send(2000, f"/start {tenant}")
        send(2001, "بدي صينية كنافة لبكرا العصر استلام من المطبخ اسمي سيف")
        res = send(2002, "تأكيد")
        card = res["approval_card"]
        before = len(calls)
        dec = client.post(
            f"/api/dashboard/approvals/{card['approval_id']}/decision",
            headers=headers,
            json={"action": "approve"},
        )
        assert dec.status_code == 200, dec.text
        after = [m for m, _ in calls[before:]]
        assert "sendDocument" in after, after
        assert after.count("sendMessage") >= 1, after
        docs_before = [m for m, _ in calls].count("sendDocument")
        order_id = client.get("/api/dashboard/orders", headers=headers).json()[0]["order_id"]
        again = client.post(f"/api/dashboard/orders/{order_id}/resend-invoice", headers=headers)
        assert again.status_code == 200, again.text
        assert [m for m, _ in calls].count("sendDocument") == docs_before + 1
        assert (
            client.post("/api/dashboard/orders/ORD-NOPE/resend-invoice", headers=headers).status_code
            == 404
        )


async def test_telegram_transport_errors_are_retried(tmp_path: Path) -> None:
    from src.mcp_servers.telegram_server import TelegramBackend

    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise httpx.ConnectTimeout("")
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 7}})

    backend = TelegramBackend(_tg_settings(tmp_path), transport=httpx.MockTransport(handler))
    res = await backend.api_call("sendMessage", json_payload={"chat_id": "1", "text": "x"})
    assert res["message_id"] == 7 and attempts["n"] == 3
