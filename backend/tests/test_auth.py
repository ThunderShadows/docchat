"""API key and CORS tests (ADR 0016). Offline, test database, no real keys."""

import logging

import psycopg
import pytest
from conftest import TEST_API_KEY
from fastapi.testclient import TestClient

from app.auth import UNAUTHORIZED_MESSAGE
from app.config import get_settings
from app.main import app

ALLOWED_ORIGIN = "http://localhost:5173"
EVIL_ORIGIN = "http://evil.example"

PROTECTED_REQUESTS = [
    ("GET", "/api/documents", {}),
    ("POST", "/api/documents", {"files": {"file": ("a.txt", b"hello world")}}),
    ("POST", "/api/ask", {"json": {"question": "hi"}}),
]


def set_auth(monkeypatch: pytest.MonkeyPatch, api_key: str, disabled: bool) -> None:
    monkeypatch.setenv("API_KEY", api_key)
    monkeypatch.setenv("AUTH_DISABLED", "true" if disabled else "false")
    get_settings.cache_clear()


# --- the key check -----------------------------------------------------------


@pytest.mark.parametrize("method, path, kwargs", PROTECTED_REQUESTS)
def test_missing_key_is_401(
    anon_client: TestClient, method: str, path: str, kwargs: dict
) -> None:
    response = anon_client.request(method, path, **kwargs)

    assert response.status_code == 401
    assert response.json() == {"detail": UNAUTHORIZED_MESSAGE}
    assert response.headers["www-authenticate"] == "ApiKey"


@pytest.mark.parametrize("method, path, kwargs", PROTECTED_REQUESTS)
@pytest.mark.parametrize(
    "wrong_key",
    ["wrong", TEST_API_KEY[:-1], TEST_API_KEY + "x", TEST_API_KEY.upper(), "clé-ünï"],
)
def test_wrong_key_is_401_not_a_server_error(
    anon_client: TestClient, method: str, path: str, kwargs: dict, wrong_key: str
) -> None:
    response = anon_client.request(
        method, path, headers={"X-API-Key": wrong_key.encode()}, **kwargs
    )

    assert response.status_code == 401


def test_correct_key_gets_through(anon_client: TestClient) -> None:
    headers = {"X-API-Key": TEST_API_KEY}

    assert anon_client.get("/api/documents", headers=headers).status_code == 200
    ask = anon_client.post("/api/ask", json={"question": "hi"}, headers=headers)
    assert ask.status_code == 200
    assert ask.headers["content-type"].startswith("text/event-stream")


def test_the_shared_client_fixture_sends_a_valid_key(client: TestClient) -> None:
    assert client.get("/api/documents").status_code == 200


def test_health_stays_open_without_a_key(anon_client: TestClient) -> None:
    response = anon_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_key_is_checked_before_the_body_is_validated(
    anon_client: TestClient,
) -> None:
    # Without the key a caller cannot learn the request schema from 422 errors.
    assert anon_client.post("/api/ask", json={}).status_code == 401
    keyed = anon_client.post("/api/ask", json={}, headers={"X-API-Key": TEST_API_KEY})
    assert keyed.status_code == 422


def test_rejected_requests_change_nothing(
    anon_client: TestClient, db: psycopg.Connection
) -> None:
    anon_client.post("/api/documents", files={"file": ("a.txt", b"hello world")})
    anon_client.post("/api/ask", json={"question": "hi"})

    assert db.execute("SELECT count(*) FROM documents").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM queries").fetchone()[0] == 0


def test_every_api_operation_is_gated_and_only_health_is_open(
    anon_client: TestClient,
) -> None:
    # Black-box guard (reads the OpenAPI schema, not FastAPI internals): a route
    # added to `app` instead of the /api router shows up here as an open path.
    paths = app.openapi()["paths"]
    api_operations = [
        (method.upper(), path)
        for path, operations in paths.items()
        for method in operations
        if path.startswith("/api")
    ]
    assert len(api_operations) >= 3
    for method, path in api_operations:
        assert anon_client.request(method, path).status_code == 401, (method, path)
    assert [p for p in paths if not p.startswith("/api")] == ["/health"]


# --- fail closed and the dev switch -------------------------------------------


def test_empty_api_key_rejects_everything_even_an_empty_header(
    anon_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_auth(monkeypatch, api_key="", disabled=False)

    assert anon_client.get("/api/documents").status_code == 401
    empty = anon_client.get("/api/documents", headers={"X-API-Key": ""})
    assert empty.status_code == 401  # "" == "" must not count as a match


def test_auth_disabled_skips_the_check(
    anon_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    set_auth(monkeypatch, api_key="", disabled=True)

    assert anon_client.get("/api/documents").status_code == 200
    set_auth(monkeypatch, api_key=TEST_API_KEY, disabled=True)
    assert anon_client.get("/api/documents").status_code == 200  # still no key sent


def test_startup_warns_when_auth_is_disabled(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    set_auth(monkeypatch, api_key="", disabled=True)
    try:
        with caplog.at_level(logging.WARNING), TestClient(app):
            pass
    finally:
        get_settings.cache_clear()

    assert "AUTH_DISABLED is true" in caplog.text


# --- CORS ----------------------------------------------------------------------


def test_the_allowed_origin_is_echoed_without_credentials(
    anon_client: TestClient,
) -> None:
    response = anon_client.get("/health", headers={"Origin": ALLOWED_ORIGIN})

    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    assert "access-control-allow-credentials" not in response.headers


def test_another_origin_gets_no_cors_headers(anon_client: TestClient) -> None:
    response = anon_client.get("/health", headers={"Origin": EVIL_ORIGIN})

    assert "access-control-allow-origin" not in response.headers


def test_a_401_still_carries_cors_headers_so_the_browser_can_read_it(
    anon_client: TestClient,
) -> None:
    response = anon_client.get("/api/documents", headers={"Origin": ALLOWED_ORIGIN})

    assert response.status_code == 401
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN


def preflight(client: TestClient, origin: str, headers: str):
    return client.options(
        "/api/ask",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": headers,
        },
    )


def test_preflight_from_the_allowed_origin_needs_no_key(
    anon_client: TestClient,
) -> None:
    response = preflight(anon_client, ALLOWED_ORIGIN, "x-api-key, content-type")

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    allowed_headers = response.headers["access-control-allow-headers"].lower()
    assert "x-api-key" in allowed_headers
    assert "content-type" in allowed_headers
    allowed_methods = response.headers["access-control-allow-methods"]
    assert "POST" in allowed_methods
    assert "DELETE" not in allowed_methods


def test_preflight_from_another_origin_is_refused(anon_client: TestClient) -> None:
    response = preflight(anon_client, EVIL_ORIGIN, "x-api-key, content-type")

    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_preflight_asking_for_an_unlisted_header_is_refused(
    anon_client: TestClient,
) -> None:
    response = preflight(anon_client, ALLOWED_ORIGIN, "authorization")

    assert response.status_code == 400
