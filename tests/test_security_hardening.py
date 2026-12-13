from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.config import Settings


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    base: dict[str, object] = {
        "_env_file": None,
        "sqlite_db_path": str(tmp_path / "security_mc.db"),
        "checkpoint_db_path": str(tmp_path / "security_cp.db"),
        "invoice_output_dir": str(tmp_path / "invoices"),
        "local_fallback": True,
        "system1_backend": "rule",
    }
    base.update(overrides)
    return Settings(**base)


def test_console_api_fails_closed_without_token_in_production(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path, app_env="production"))
    with TestClient(app) as client:
        response = client.get("/api/presets")
    assert response.status_code == 503


def test_console_api_requires_matching_token(tmp_path: Path) -> None:
    token = "test-console-token"
    app = create_app(_settings(tmp_path, app_env="production", console_auth_token=token))
    with TestClient(app) as client:
        assert client.get("/api/presets").status_code == 401
        assert client.get("/api/presets", headers={"X-Console-Token": "wrong"}).status_code == 401
        assert client.get("/api/presets", headers={"X-Console-Token": token}).status_code == 200
        assert (
            client.get("/api/presets", headers={"Authorization": f"Bearer {token}"}).status_code
            == 200
        )


def test_console_api_stays_open_in_development(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        assert client.get("/api/presets").status_code == 200


def test_whatsapp_verification_rejects_unconfigured_token(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path, whatsapp_verify_token=""))
    with TestClient(app) as client:
        response = client.get(
            "/webhook/whatsapp",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": "anything",
                "hub.challenge": "12345",
            },
        )
    assert response.status_code == 403


def test_whatsapp_webhook_fails_closed_without_app_secret_in_production(
    tmp_path: Path,
) -> None:
    app = create_app(_settings(tmp_path, app_env="production"))
    with TestClient(app) as client:
        response = client.post("/webhook/whatsapp", json={"entry": []})
    assert response.status_code == 503
