from pathlib import Path

import pytest

from console.api import __main__ as console_main
from console.api.app import AUTH_TOKEN_ENV, create_app


def test_console_api_defaults_to_loopback(monkeypatch):
    calls = []
    monkeypatch.delenv("KRONOS_CONSOLE_DOCKER_NETWORK", raising=False)
    monkeypatch.delenv("KRONOS_CONSOLE_HOST", raising=False)
    monkeypatch.setattr(console_main.uvicorn, "run", lambda *args, **kwargs: calls.append(kwargs))

    console_main.main()

    assert calls[0]["host"] == "127.0.0.1"


def test_console_api_rejects_non_loopback_outside_docker(monkeypatch):
    monkeypatch.delenv("KRONOS_CONSOLE_DOCKER_NETWORK", raising=False)
    monkeypatch.setenv("KRONOS_CONSOLE_HOST", "0.0.0.0")

    with pytest.raises(RuntimeError, match="loopback"):
        console_main.main()


def test_private_compose_network_bind_is_explicitly_gated(monkeypatch):
    calls = []
    monkeypatch.setenv("KRONOS_CONSOLE_DOCKER_NETWORK", "1")
    monkeypatch.setattr(console_main.uvicorn, "run", lambda *args, **kwargs: calls.append(kwargs))

    console_main.main()

    assert calls[0]["host"] == "0.0.0.0"


def test_audit_journal_path_can_be_mounted_separately(tmp_path, monkeypatch):
    token = "local-console-auth-token-with-at-least-thirty-two-bytes"
    audit_path = tmp_path / "audit" / "audit.jsonl"
    monkeypatch.setenv(AUTH_TOKEN_ENV, token)
    monkeypatch.setenv("KRONOS_CONSOLE_AUDIT_PATH", str(audit_path))
    app = create_app(
        token=token,
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )
    try:
        assert app.state.control_plane.audit_path == Path(audit_path).resolve()
        assert app.state.control_plane.audit_path.exists()
    finally:
        app.state.job_manager.shutdown()
