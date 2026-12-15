"""Targeted regression tests for post-PR #3/#4 security, isolation, and hardening fixes."""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api import dashboard as dash_mod
from src.api.main import create_app
from src.audit.ledger import AuditLedger
from src.channels import whatsapp as wa_mod
from src.config import Settings
from src.mcp_servers.sheets_server import SheetsBackend
from src.senses.audio_utils import validate_audio_bytes
from src.tenancy import bind_route, clear_tenant_cache, lookup_route, tenant_for_user


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "app_env": "test",
        "database_url": "",
        "sqlite_db_path": str(tmp_path / "runtime" / "microcraft.db"),
        "invoice_dir": str(tmp_path / "runtime" / "invoices"),
        "console_auth_token": "test-console-token",
        "whatsapp_app_secret": "wa-test-secret",
        "telegram_webhook_secret": "tg-test-secret",
        "cron_secret": "cron-test-secret",
        "dashboard_jwt_secret": "jwt-test-secret-0123456789abcdef",
        "gemini_api_key": "",
        "groq_api_key": "",
        "openai_api_key": "",
        "elevenlabs_api_key": "",
        "sheets_mode": "local",
        "calendar_mode": "local",
        "whatsapp_mode": "mock",
        "telegram_mode": "mock",
    }
    data.update(overrides)
    return Settings(**data)


def _signup(client: TestClient, email: str, bakery: str = "مخبز تجربة") -> tuple[dict[str, str], str]:
    res = client.post(
        "/api/auth/signup",
        json={
            "bakery_name": bakery,
            "owner_name": "مالك",
            "email": email,
            "password": "StrongPassword123!",
        },
    )
    assert res.status_code == 201, res.text
    body = res.json()
    tenant = tenant_for_user(body["user"]["user_id"])
    return {"Authorization": f"Bearer {body['token']}"}, tenant


def test_dashboard_thread_id_scoping_and_isolation(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path))) as client:
        headers_a, tenant_a = _signup(client, "owner-a@example.com", "مخبز أ")
        _headers_b, tenant_b = _signup(client, "owner-b@example.com", "مخبز ب")

        # Bare IDs are deterministically scoped to caller tenant
        r_ok = client.post(
            "/api/dashboard/chat",
            headers=headers_a,
            json={"text": "مرحبا", "thread_id": "dash-t1"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["thread_id"] == f"dash-{tenant_a}:dash-t1"

        # Foreign tenant thread prefixes and channel prefixes are rejected
        for forbidden in (f"dash-{tenant_b}:secret", "wa-0790000099", "tg-123", "telegram:123", "console:x"):
            rc = client.post(
                "/api/dashboard/chat",
                headers=headers_a,
                json={"text": "مرحبا", "thread_id": forbidden},
            )
            assert rc.status_code == 403, f"chat allowed {forbidden}"

            rr = client.post(f"/api/dashboard/threads/{forbidden}/reset", headers=headers_a)
            assert rr.status_code == 403, f"reset allowed {forbidden}"

            rv = client.post(
                "/api/dashboard/voice",
                headers=headers_a,
                data={"thread_id": forbidden},
                files={"audio_file": ("v.ogg", b"OggS" + b"\x00" * 60, "audio/ogg")},
            )
            assert rv.status_code == 403, f"voice allowed {forbidden}"


def test_voice_uploads_enforce_8mib_limit(tmp_path: Path) -> None:
    oversized = b"OggS" + b"\x00" * (8 * 1024 * 1024 + 16)
    with TestClient(create_app(_settings(tmp_path))) as client:
        headers, _ = _signup(client, "voice@example.com")
        r1 = client.post(
            "/api/dashboard/voice",
            headers=headers,
            files={"audio_file": ("big.ogg", oversized, "audio/ogg")},
        )
        assert r1.status_code == 413

        r2 = client.post(
            "/api/dashboard/assistant/voice",
            headers=headers,
            files={"audio_file": ("big.ogg", oversized, "audio/ogg")},
        )
        assert r2.status_code == 413


def test_whatsapp_webhook_1mib_cap_and_security_headers(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with TestClient(create_app(settings)) as client:
        health = client.get("/health")
        assert health.headers.get("x-content-type-options") == "nosniff"
        assert health.headers.get("x-frame-options") == "DENY"
        assert health.headers.get("referrer-policy") == "strict-origin-when-cross-origin"

        big_body = b"{" + b" " * (1_048_576 + 10) + b"}"
        sig = "sha256=" + hmac.new(
            settings.whatsapp_app_secret.encode("utf-8"), big_body, hashlib.sha256
        ).hexdigest()
        res = client.post(
            "/webhook/whatsapp",
            content=big_body,
            headers={"X-Hub-Signature-256": sig, "Content-Type": "application/json"},
        )
        assert res.status_code == 413


async def test_whatsapp_media_ssrf_and_streaming_cap_and_secret_redaction(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert wa_mod._is_safe_meta_media_url("http://lookaside.fbsbx.com/file") is False
    assert wa_mod._is_safe_meta_media_url("https://127.0.0.1/file") is False
    assert wa_mod._is_safe_meta_media_url("https://evil.example.com/file") is False
    assert wa_mod._is_safe_meta_media_url("https://lookaside.fbsbx.com/whatsapp_business/attachments/?mid=1") is True

    # Unsafe redirect URL returned from Graph API must be rejected
    def unsafe_handler(request: httpx.Request) -> httpx.Response:
        if "graph.facebook.com" in str(request.url):
            return httpx.Response(200, json={"url": "http://169.254.169.254/latest/meta-data/"})
        raise AssertionError(f"Unexpected outbound call: {request.url}")

    res_unsafe = await wa_mod.download_whatsapp_media_b64(
        "mid-1", "v21.0", "secret-token", transport=httpx.MockTransport(unsafe_handler)
    )
    assert res_unsafe is None

    # Streaming body cap must abort download exceeding max_bytes
    def big_handler(request: httpx.Request) -> httpx.Response:
        if "graph.facebook.com" in str(request.url):
            return httpx.Response(200, json={"url": "https://lookaside.fbsbx.com/media/1"})
        return httpx.Response(200, content=b"x" * 2048)

    res_big = await wa_mod.download_whatsapp_media_b64(
        "mid-2",
        "v21.0",
        "secret-token",
        max_bytes=512,
        transport=httpx.MockTransport(big_handler),
    )
    assert res_big is None

    # Secret values in exception text must be redacted
    fake_key = "AIza" + "A" * 35

    def err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"boom key={fake_key}")

    with caplog.at_level("WARNING"):
        res_err = await wa_mod.download_whatsapp_media_b64(
            "mid-3", "v21.0", "secret-token", transport=httpx.MockTransport(err_handler)
        )
    assert res_err is None
    assert fake_key not in caplog.text
    assert "[REDACTED_TOKEN]" in caplog.text


async def test_whatsapp_missing_from_rejected_and_dedup_reclaimable(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    db_file = Path(settings.sqlite_db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    # Simulate a legacy table lacking status/completed_at before AuditLedger init
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """
            CREATE TABLE whatsapp_inbound_dedup (
                wa_message_id TEXT PRIMARY KEY,
                sender_phone TEXT NOT NULL,
                received_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO whatsapp_inbound_dedup (wa_message_id, sender_phone, received_at) VALUES (?, ?, ?)",
            ("legacy-1", "0790000001", "2026-01-01T00:00:00+00:00"),
        )
        conn.commit()

    ledger = AuditLedger(db_file)
    # Legacy row defaults to 'done' -> deduplicated
    assert ledger.claim_whatsapp_message("legacy-1", "0790000001") is False
    # Fresh message -> error -> reclaimed -> done -> rejected
    assert ledger.claim_whatsapp_message("wamid-2", "0790000002") is True
    assert ledger.claim_whatsapp_message("wamid-2", "0790000002") is False
    ledger.complete_whatsapp_message("wamid-2", "error")
    assert ledger.claim_whatsapp_message("wamid-2", "0790000002") is True
    ledger.complete_whatsapp_message("wamid-2", "done")
    assert ledger.claim_whatsapp_message("wamid-2", "0790000002") is False

    # Missing 'from' is dropped instead of defaulting to a hardcoded phone
    with TestClient(create_app(settings)) as client:
        payload = {
            "entry": [
                {
                    "changes": [
                        {
                            "value": {
                                "messages": [
                                    {"id": "no-from-1", "type": "text", "text": {"body": "مرحبا"}}
                                ]
                            }
                        }
                    ]
                }
            ]
        }
        raw = json.dumps(payload).encode("utf-8")
        sig = "sha256=" + hmac.new(
            settings.whatsapp_app_secret.encode("utf-8"), raw, hashlib.sha256
        ).hexdigest()
        res = client.post(
            "/webhook/whatsapp",
            content=raw,
            headers={"X-Hub-Signature-256": sig, "Content-Type": "application/json"},
        )
        assert res.status_code == 200
        assert res.json()["processed_count"] == 0


def test_invoice_no_unscoped_disk_fallback_and_resend_validation(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    inv_dir = settings.invoice_dir_path
    inv_dir.mkdir(parents=True, exist_ok=True)
    (inv_dir / "ORD-DISK-ONLY.pdf").write_bytes(b"%PDF-1.4\nsecret\n")

    with TestClient(create_app(settings)) as client:
        # Unscoped disk file MUST NOT be served by /api/invoices/{filename}
        r = client.get(
            "/api/invoices/ORD-DISK-ONLY.pdf",
            headers={"X-Console-Token": settings.console_auth_token},
        )
        assert r.status_code == 404

        headers, _ = _signup(client, "inv@example.com")
        bad = client.post(
            "/api/dashboard/orders/..%5Csecret/resend-invoice",
            headers=headers,
        )
        assert bad.status_code == 400


def test_login_throttle_scoped_by_ip_and_bounded(tmp_path: Path) -> None:
    dash_mod._FAILED.clear()
    settings = _settings(tmp_path)
    Path(settings.sqlite_db_path).parent.mkdir(parents=True, exist_ok=True)
    auth = dash_mod.AuthService(settings)
    for i in range(dash_mod._MAX_FAILS):
        with pytest.raises(Exception) as exc:
            auth.login(
                dash_mod.LoginRequest(email="victim@example.com", password="wrongpassword"),
                client_ip="10.0.0.1",
            )
        assert getattr(exc.value, "status_code", None) == 401
        _ = i

    # Same IP + email is locked out
    with pytest.raises(Exception) as exc_lock:
        auth.login(
            dash_mod.LoginRequest(email="victim@example.com", password="wrongpassword"),
            client_ip="10.0.0.1",
        )
    assert getattr(exc_lock.value, "status_code", None) == 429

    # Different IP is NOT locked out (gets 401, not 429)
    with pytest.raises(Exception) as exc_other:
        auth.login(
            dash_mod.LoginRequest(email="victim@example.com", password="wrongpassword"),
            client_ip="10.0.0.2",
        )
    assert getattr(exc_other.value, "status_code", None) == 401

    # Pruning bounds dictionary size
    dash_mod._FAILED.clear()
    import time

    now = time.time()
    for i in range(dash_mod._MAX_FAILED_KEYS + 50):
        dash_mod._FAILED[(f"ip-{i}", "u@example.com")] = [now]
    dash_mod._prune_failed(now)
    assert len(dash_mod._FAILED) == dash_mod._MAX_FAILED_KEYS
    dash_mod._FAILED.clear()


def test_tenancy_bind_route_atomic_first_writer_wins(tmp_path: Path) -> None:
    clear_tenant_cache()
    db_file = tmp_path / "routes.db"
    assert bind_route(db_file, "telegram", "chat-1", "t_aaaa1111") is True
    assert bind_route(db_file, "telegram", "chat-1", "t_bbbb2222") is False
    assert lookup_route(db_file, "telegram", "chat-1") == "t_aaaa1111"
    clear_tenant_cache()
    assert lookup_route(db_file, "telegram", "chat-1") == "t_aaaa1111"


def test_audio_magic_bytes_reject_spoofed_extensions() -> None:
    spoof = b"definitely not audio bytes " * 4
    for name in ("a.m4a", "a.webm", "a.amr", "a.ogg", "a.mp3", "a.wav"):
        res = validate_audio_bytes(spoof, name)
        assert res.valid is False, f"{name} should be rejected"

    assert validate_audio_bytes(b"\x00\x00\x00\x18ftypM4A " + b"\x00" * 64, "ok.m4a").valid is True
    assert validate_audio_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 64, "ok.webm").valid is True
    assert validate_audio_bytes(b"#!AMR\n" + b"\x00" * 64, "ok.amr").valid is True


def test_scheduler_tick_includes_reminders_and_demo_deposits_zero(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    backend = SheetsBackend(settings)
    orders = backend.list_orders()
    assert orders
    for o in orders:
        pricing = o.get("pricing") or {}
        assert pricing.get("deposit_required_jod") == 0.0
        assert pricing.get("remaining_on_delivery_jod") == pricing.get("total_jod")

    with TestClient(create_app(settings)) as client:
        res = client.post(
            "/api/scheduler/tick",
            headers={"X-Console-Token": settings.console_auth_token},
        )
        assert res.status_code == 200
        assert "approval_reminders" in res.json()


def test_assistant_native_gemini_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(tmp_path, gemini_api_key="fake-gemini-key")
    with TestClient(create_app(settings)) as client:
        headers, _ = _signup(client, "gem@example.com")
        responder = client.app.state.engine.nodes.s2_responder  # type: ignore[attr-defined]
        monkeypatch.setattr(type(responder), "compat_clients", property(lambda _self: []))
        monkeypatch.setattr(
            responder,
            "generate_native_gemini",
            lambda **_: "ملخص المحل من Gemini",
        )
        res = client.post(
            "/api/dashboard/assistant",
            headers=headers,
            json={"text": "شو الطلبات المعلقة؟", "history": []},
        )
        assert res.status_code == 200
        assert res.json()["reply"] == "ملخص المحل من Gemini"
