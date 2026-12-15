"""Dashboard API: auth, adapters over WASLA data, approvals through the real HITL path, cron."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import Settings

SIGNUP = {
    "bakery_name": "مخبز الأمل",
    "owner_name": "سارة",
    "email": "Sara@Example.com",
    "password": "correct-horse-1",
}


def _settings(tmp_path: Path, **extra: object) -> Settings:
    return Settings(
        _env_file=None,
        sqlite_db_path=str(tmp_path / "dash.db"),
        checkpoint_db_path=str(tmp_path / "dash_cp.db"),
        invoice_output_dir=str(tmp_path / "invoices"),
        local_fallback=True,
        system1_backend="rule",
        console_auth_token="console-secret",
        dashboard_jwt_secret="test-jwt-secret",
        cron_secret="cron-secret",
        **extra,  # type: ignore[arg-type]
    )


def _auth(client: TestClient, email: str | None = None) -> dict[str, str]:
    r = client.post("/api/auth/signup", json={**SIGNUP, **({"email": email} if email else {})})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_auth_flow_and_protection(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path))) as client:
        # dashboard data needs a user token; the console token alone is not enough
        assert client.get("/api/dashboard/summary").status_code == 401
        assert (
            client.get("/api/dashboard/summary", headers={"X-Console-Token": "console-secret"}).status_code
            == 401
        )
        # legacy operator API still needs its own token
        assert client.get("/api/orders").status_code == 401

        headers = _auth(client)
        assert client.post("/api/auth/signup", json=SIGNUP).status_code == 409
        me = client.get("/api/auth/me", headers=headers).json()
        assert me["email"] == "sara@example.com"

        bad = client.post("/api/auth/login", json={"email": SIGNUP["email"], "password": "wrong-pass-1"})
        assert bad.status_code == 401
        ok = client.post("/api/auth/login", json={"email": SIGNUP["email"], "password": SIGNUP["password"]})
        assert ok.status_code == 200 and ok.json()["token"]
        assert client.get("/api/auth/me", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_reads_menu_inventory_summary(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path))) as client:
        headers = _auth(client)
        menu = client.get("/api/dashboard/menu").json()
        assert len(menu) == 12 and {"item_id", "price_jod", "name_ar", "description_ar"} <= set(menu[0])
        inv = client.get("/api/dashboard/inventory", headers=headers).json()
        assert inv and {"ingredient_id", "status", "available_qty"} <= set(inv[0])
        s = client.get("/api/dashboard/summary", headers=headers).json()
        assert len(s["series_7d"]) == 7 and s["pending_approvals"] == 0
        assert client.get("/api/dashboard/orders", headers=headers).status_code == 200
        assert client.get("/api/dashboard/oven", headers=headers).status_code == 200


def test_order_through_dashboard_chat_then_approve(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path))) as client:
        headers = _auth(client)
        t1 = client.post(
            "/api/dashboard/chat",
            headers=headers,
            json={"text": "بدي ٢ كنافة ناعمة بكرا ٥ العصر استلام من المطبخ", "thread_id": "dash-t1"},
        ).json()
        assert t1["reply"]
        t2 = client.post(
            "/api/dashboard/chat", headers=headers, json={"text": "تأكيد", "thread_id": "dash-t1"}
        ).json()
        card = t2["approval_card"]
        assert card and card["card_type"] == "order"
        assert card["lines"][0]["item_id"] == "KUNAFA-NABULSI-TRAY"
        assert card["pricing"]["total_jod"] == 30.0 and card["pricing"]["deposit_required_jod"] == 0.0
        assert card["inventory"]["sufficient"] is True and card["oven_slot"]["available"] is True

        pending = client.get("/api/dashboard/approvals", headers=headers).json()
        assert [p["approval_id"] for p in pending] == [card["approval_id"]]
        assert client.get("/api/dashboard/summary", headers=headers).json()["pending_approvals"] == 1

        d = client.post(
            f"/api/dashboard/approvals/{card['approval_id']}/decision",
            headers=headers,
            json={"action": "approve"},
        )
        assert d.status_code == 200, d.text
        # a second decision is rejected by the atomic CAS
        again = client.post(
            f"/api/dashboard/approvals/{card['approval_id']}/decision",
            headers=headers,
            json={"action": "reject"},
        )
        assert again.status_code == 409

        orders = client.get("/api/dashboard/orders", headers=headers).json()
        mine = next(o for o in orders if o["order_id"] == card["approval_id"])
        assert mine["status"] == "confirmed" and mine["invoice_url"]
        # Dashboard invoice URL is JWT + tenant-scoped (console token alone is rejected).
        assert (
            client.get(mine["invoice_url"], headers={"X-Console-Token": "console-secret"}).status_code
            == 401
        )
        pdf = client.get(mine["invoice_url"], headers=headers)
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
        other_headers = _auth(client, email="other@example.com")
        assert client.get(mine["invoice_url"], headers=other_headers).status_code == 404
        assert client.get("/api/dashboard/oven", headers=headers).json()[0]["order_id"] == card["approval_id"]
        assert client.get("/api/dashboard/summary", headers=headers).json()["pending_approvals"] == 0

        # owner marks the finished order as completed; date is untouched, repeat is 409
        oid = card["approval_id"]
        done = client.post(f"/api/dashboard/orders/{oid}/complete", headers=headers)
        assert done.status_code == 200, done.text
        assert done.json()["status"] == "completed"
        assert done.json()["created_at"] == mine["created_at"]
        assert client.post(f"/api/dashboard/orders/{oid}/complete", headers=headers).status_code == 409
        assert client.post("/api/dashboard/orders/NOPE/complete", headers=headers).status_code == 404
        assert client.post(f"/api/dashboard/orders/{oid}/complete").status_code == 401


def test_cron_requires_secret(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path))) as client:
        assert client.get("/api/cron/tick").status_code == 401
        assert client.get("/api/cron/tick", headers={"Authorization": "Bearer wrong"}).status_code == 401
        ok = client.get("/api/cron/tick", headers={"Authorization": "Bearer cron-secret"})
        assert ok.status_code == 200, ok.text


def test_serverless_boots_lazily_without_lifespan(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))
    client = TestClient(app)  # no `with`: lifespan never runs, as on some serverless hosts
    assert client.get("/api/dashboard/menu").status_code == 200
    assert client.get("/health", headers={"X-Console-Token": "console-secret"}).json()["status"] == "ok"


def test_postgres_tables_have_row_level_security(tmp_path: Path) -> None:
    import pytest

    from src.sqlite_utils import get_pg_store

    if get_pg_store() is None:
        pytest.skip("Postgres-only check")
    with TestClient(create_app(_settings(tmp_path))) as client:
        headers = _auth(client)
        client.post("/api/dashboard/chat", headers=headers, json={"text": "مرحبا", "thread_id": "rls"})
    conn = get_pg_store().connect()
    try:
        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema() AND NOT rowsecurity"
        ).fetchall()
    finally:
        conn.close()
    assert [r["tablename"] for r in rows] == []


def test_owner_assistant_answers_from_shop_data(tmp_path: Path) -> None:
    import httpx

    from src.llm.providers import GroqLLM

    seen: dict[str, str] = {}

    def llm(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content)
        seen["system"] = body["messages"][0]["content"]
        seen["user"] = body["messages"][-1]["content"]
        return httpx.Response(
            200, json={"model": body["model"], "choices": [{"message": {"content": "عندك صفر موافقات معلقة."}}]}
        )

    settings = _settings(tmp_path, groq_api_key="k", llm_provider_order="groq")
    with TestClient(create_app(settings)) as client:
        headers = _auth(client)
        assert client.post("/api/dashboard/assistant", json={"text": "x"}).status_code == 401

        engine_resp = client.app.state.engine.nodes.s2_responder
        engine_resp.groq = GroqLLM(settings, transport=httpx.MockTransport(llm))

        r = client.post(
            "/api/dashboard/assistant",
            json={"text": "شو الموافقات المعلقة؟", "history": [{"role": "user", "text": "مرحبا"}]},
            headers=headers,
        )
        assert r.status_code == 200, r.text
        assert "موافقات" in r.json()["reply"]
        assert "<shop_data>" in seen["user"] and "شو الموافقات المعلقة" in seen["user"]
        assert "مساعد صاحب المخبز" in seen["system"]

    # no provider configured -> clear 502 for the UI
    sub = tmp_path / "x"
    sub.mkdir()
    with TestClient(create_app(_settings(sub))) as c2:
        h2 = _auth(c2, "second@example.com")
        bad = c2.post("/api/dashboard/assistant", json={"text": "hi"}, headers=h2)
        assert bad.status_code == 502 and bad.json()["detail"].startswith("llm_unavailable")

