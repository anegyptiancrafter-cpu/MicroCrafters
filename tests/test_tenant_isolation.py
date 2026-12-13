"""Each bakery account owns a private data space: no orders/inventory/oven leak across accounts."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.channels.telegram import TelegramAdapter
from src.tenancy import tenant_for_user
from tests.test_dashboard_api import _settings


def _signup(client: TestClient, email: str, bakery: str) -> dict[str, str]:
    r = client.post(
        "/api/auth/signup",
        json={"bakery_name": bakery, "owner_name": "owner", "email": email, "password": "correct-horse-1"},
    )
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_two_bakeries_do_not_see_each_other(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path))) as client:
        a = _signup(client, "a@example.com", "مخبز أ")
        b = _signup(client, "b@example.com", "مخبز ب")

        client.post(
            "/api/dashboard/chat",
            headers=a,
            json={"text": "بدي ٢ كنافة ناعمة بكرا ٥ العصر استلام من المطبخ", "thread_id": "dash-a"},
        )
        card = client.post(
            "/api/dashboard/chat", headers=a, json={"text": "تأكيد", "thread_id": "dash-a"}
        ).json()["approval_card"]
        assert card
        assert client.get("/api/dashboard/summary", headers=b).json()["pending_approvals"] == 0
        assert client.get("/api/dashboard/approvals", headers=b).json() == []

        assert (
            client.post(
                f"/api/dashboard/approvals/{card['approval_id']}/decision",
                headers=a,
                json={"action": "approve"},
            ).status_code
            == 200
        )

        assert len(client.get("/api/dashboard/orders", headers=a).json()) >= 1
        assert client.get("/api/dashboard/orders", headers=b).json() == []
        assert client.get("/api/dashboard/oven", headers=b).json() == []
        assert client.post(
            f"/api/dashboard/orders/{card['approval_id']}/complete", headers=b
        ).status_code == 404

        inv_a = {r["ingredient_id"]: r["available_qty"] for r in client.get("/api/dashboard/inventory", headers=a).json()}
        inv_b = {r["ingredient_id"]: r["available_qty"] for r in client.get("/api/dashboard/inventory", headers=b).json()}
        assert inv_a != inv_b  # A's stock was deducted; B's is still the fresh default


def test_telegram_deep_link_and_routing(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path))) as client:
        headers = _signup(client, "c@example.com", "مخبز ج")
        uid = client.get("/api/auth/me", headers=headers).json()["user_id"]
        tenant = tenant_for_user(uid)
        assert client.get("/api/dashboard/telegram-link", headers=headers).json()["code"] == tenant

        db = client.app.state.settings.sqlite_db_file
        assert TelegramAdapter._resolve_tenant(db, "555", "") is None  # unbound chat -> shared
        assert TelegramAdapter._resolve_tenant(db, "555", "t_unknown123") is None  # bogus code
        assert TelegramAdapter._resolve_tenant(db, "555", tenant) == tenant  # valid code binds
        assert TelegramAdapter._resolve_tenant(db, "555", "") == tenant  # and sticks
