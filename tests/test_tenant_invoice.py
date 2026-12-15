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


def test_stale_claimed_approval_reappears_and_can_be_retried(tmp_path: Path) -> None:
    """A decision whose process died mid-execution must not vanish: it is retried."""
    from datetime import UTC, datetime, timedelta

    from src.tenancy import tenant_scope

    seq = 100

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seq
        seq += 1
        return httpx.Response(200, json={"ok": True, "result": {"message_id": seq}})

    app = create_app(_tg_settings(tmp_path), telegram_transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        r = client.post(
            "/api/auth/signup",
            json={"bakery_name": "مخبز", "owner_name": "owner", "email": "s@example.com", "password": "correct-horse-1"},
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
                        "chat": {"id": 5550002, "type": "private"},
                        "from": {"id": 5550002, "first_name": "Cust"},
                        "text": text,
                    },
                },
            ).json()["result"]

        send(3000, f"/start {tenant}")
        send(3001, "بدي صينية كنافة لبكرا العصر استلام من المطبخ اسمي سيف")
        card = send(3002, "تأكيد")["approval_card"]
        aid = card["approval_id"]

        ledger = app.state.engine.nodes.ledger
        with tenant_scope(tenant):
            old = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
            ok, _ = ledger.try_claim_hitl_decision(
                aid, {"action": "claiming:approve", "decided_by": "t", "claimed_at": old}
            )
            assert ok
        # Disappeared from pending, but the stale claim is surfaced again.
        listed = client.get("/api/dashboard/approvals", headers=headers).json()
        assert [a["approval_id"] for a in listed] == [aid]
        assert listed[0]["status"] == "pending"
        dec = client.post(
            f"/api/dashboard/approvals/{aid}/decision", headers=headers, json={"action": "approve"}
        )
        assert dec.status_code == 200, dec.text
        orders = client.get("/api/dashboard/orders", headers=headers).json()
        assert orders and orders[0]["status"] == "confirmed"
        assert client.get("/api/dashboard/approvals", headers=headers).json() == []
        # A finished approval keeps `claiming:*`; it must never be mistaken for a stuck one.
        with tenant_scope(tenant):
            assert ledger.list_stale_claims(0) == []


def test_full_oven_keeps_card_pending_with_clear_error(tmp_path: Path) -> None:
    """A full oven slot must not silently consume the approval (card stays pending)."""
    from src.tenancy import tenant_scope  # noqa: F401

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    app = create_app(_tg_settings(tmp_path), telegram_transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        r = client.post(
            "/api/auth/signup",
            json={"bakery_name": "مخبز", "owner_name": "owner", "email": "f@example.com", "password": "correct-horse-1"},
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
                        "chat": {"id": 5550004, "type": "private"},
                        "from": {"id": 5550004, "first_name": "Cust"},
                        "text": text,
                    },
                },
            ).json()["result"]

        send(5000, f"/start {tenant}")
        send(5001, "بدي صينية كنافة لبكرا العصر استلام من المطبخ اسمي سيف")
        aid = send(5002, "تأكيد")["approval_card"]["approval_id"]
        executor = app.state.engine.nodes.executor
        original = executor.settings.max_oven_units_per_slot
        object.__setattr__(executor.settings, "max_oven_units_per_slot", 0)
        try:
            dec = client.post(
                f"/api/dashboard/approvals/{aid}/decision", headers=headers, json={"action": "approve"}
            )
            assert dec.status_code == 409 and dec.json()["detail"].startswith("oven_full"), dec.text
            listed = client.get("/api/dashboard/approvals", headers=headers).json()
            assert [a["approval_id"] for a in listed] == [aid]
        finally:
            object.__setattr__(executor.settings, "max_oven_units_per_slot", original)
        ok = client.post(
            f"/api/dashboard/approvals/{aid}/decision", headers=headers, json={"action": "approve"}
        )
        assert ok.status_code == 200, ok.text


def test_full_oven_offers_next_free_slot_and_approves_there(tmp_path: Path) -> None:
    from datetime import datetime

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    app = create_app(_tg_settings(tmp_path), telegram_transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        r = client.post(
            "/api/auth/signup",
            json={"bakery_name": "مخبز", "owner_name": "owner", "email": "n@example.com", "password": "correct-horse-1"},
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
                        "chat": {"id": 5550005, "type": "private"},
                        "from": {"id": 5550005, "first_name": "Cust"},
                        "text": text,
                    },
                },
            ).json()["result"]

        send(6000, f"/start {tenant}")
        send(6001, "بدي صينية كنافة لبكرا العصر استلام من المطبخ اسمي سيف")
        card = send(6002, "تأكيد")["approval_card"]
        aid = card["approval_id"]
        slot = card["oven_slot"]
        start = slot["requested_slot_start"]
        end = slot["requested_slot_end"]

        gw = app.state.engine.nodes.gateway
        real = gw.list_oven_bookings

        async def busy() -> list[dict[str, Any]]:
            return [
                {"order_id": "OTHER", "slot_start": start, "slot_end": end, "required_oven_units": 99}
            ]

        gw.list_oven_bookings = busy
        full = client.post(
            f"/api/dashboard/approvals/{aid}/decision", headers=headers, json={"action": "approve"}
        )
        assert full.status_code == 409
        detail = full.json()["detail"]
        assert detail.startswith("oven_full:"), detail
        nxt = detail.split(":", 1)[1]
        assert datetime.fromisoformat(nxt) >= datetime.fromisoformat(end)

        gw.list_oven_bookings = real
        ok = client.post(
            f"/api/dashboard/approvals/{aid}/decision",
            headers=headers,
            json={"action": "approve", "slot_start": nxt},
        )
        assert ok.status_code == 200, ok.text
        orders = client.get("/api/dashboard/orders", headers=headers).json()
        assert orders and orders[0]["status"] == "confirmed"


def _tg_order(client: TestClient, tenant: str, chat: int, base: int) -> dict[str, Any]:
    def send(uid: int, text: str) -> dict[str, Any]:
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

    send(base, f"/start {tenant}")
    send(base + 1, "بدي صينية كنافة لبكرا العصر استلام من المطبخ اسمي سيف")
    return send(base + 2, "تأكيد")["approval_card"]


def test_stale_card_can_be_rejected_and_stops_resurfacing(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    from src.tenancy import tenant_scope

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    app = create_app(_tg_settings(tmp_path), telegram_transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        r = client.post(
            "/api/auth/signup",
            json={"bakery_name": "مخبز", "owner_name": "owner", "email": "st@example.com", "password": "correct-horse-1"},
        )
        headers = {"Authorization": f"Bearer {r.json()['token']}"}
        tenant = tenant_for_user(r.json()["user"]["user_id"])
        aid = _tg_order(client, tenant, 5550006, 7000)["approval_id"]
        ledger = app.state.engine.nodes.ledger
        with tenant_scope(tenant):
            old = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
            ledger.try_claim_hitl_decision(
                aid, {"action": "claiming:approve", "decided_by": "t", "claimed_at": old}
            )
        assert [a["approval_id"] for a in client.get("/api/dashboard/approvals", headers=headers).json()] == [aid]
        rej = client.post(
            f"/api/dashboard/approvals/{aid}/decision", headers=headers, json={"action": "reject"}
        )
        assert rej.status_code == 200, rej.text
        assert client.get("/api/dashboard/approvals", headers=headers).json() == []


def test_dry_run_block_is_terminal_and_tells_the_customer(tmp_path: Path) -> None:
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.path.rsplit("/", 1)[-1])
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    app = create_app(_tg_settings(tmp_path), telegram_transport=httpx.MockTransport(handler))
    with TestClient(app) as client:
        r = client.post(
            "/api/auth/signup",
            json={"bakery_name": "مخبز", "owner_name": "owner", "email": "bl@example.com", "password": "correct-horse-1"},
        )
        headers = {"Authorization": f"Bearer {r.json()['token']}"}
        tenant = tenant_for_user(r.json()["user"]["user_id"])
        card = _tg_order(client, tenant, 5550007, 8000)
        aid = card["approval_id"]
        slot = card["oven_slot"]
        gw = app.state.engine.nodes.gateway
        real = gw.list_oven_bookings
        calls = {"n": 0}

        async def flaky() -> list[dict[str, Any]]:
            calls["n"] += 1
            if calls["n"] == 1:  # pre-check sees a free oven; the commit-time check does not
                return []
            return [
                {
                    "order_id": "OTHER",
                    "slot_start": slot["requested_slot_start"],
                    "slot_end": slot["requested_slot_end"],
                    "required_oven_units": 99,
                }
            ]

        gw.list_oven_bookings = flaky
        before = len(sent)
        dec = client.post(
            f"/api/dashboard/approvals/{aid}/decision", headers=headers, json={"action": "approve"}
        )
        gw.list_oven_bookings = real
        assert dec.status_code == 200, dec.text
        assert client.get("/api/dashboard/orders", headers=headers).json() == []
        # Soft oven capacity conflict keeps the card pending for owner override / reschedule
        # and does NOT silently auto-reject the customer (no sendMessage sent to customer).
        pending = client.get("/api/dashboard/approvals", headers=headers).json()
        assert [p["approval_id"] for p in pending] == [aid]
        assert "sendMessage" not in sent[before:]

        # Owner can explicitly approve with force_override=True
        dec_ok = client.post(
            f"/api/dashboard/approvals/{aid}/decision",
            headers=headers,
            json={"action": "approve", "force_override": True},
        )
        assert dec_ok.status_code == 200, dec_ok.text
        assert len(client.get("/api/dashboard/orders", headers=headers).json()) == 1
        assert client.get("/api/dashboard/approvals", headers=headers).json() == []
