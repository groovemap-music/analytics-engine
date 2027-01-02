"""Readiness: the health listener reports PostgreSQL's real state, and reads it cannot serve are a JSON 503.

Before this, ``status`` was ``healthy`` whenever the pool object existed, so a killed PostgreSQL or
a database without the insights schema still read 200 on the probe while every read endpoint
answered a bare 500 (gm-analytics-engine-ze7z).
"""

from __future__ import annotations

import asyncio
import json
import re
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import structlog.testing
from common import ConnectionEstablishmentError, HealthServer
from fastapi.testclient import TestClient
from psycopg import OperationalError
from psycopg.errors import SyntaxError as PgSyntaxError
from psycopg.errors import UndefinedTable

import insights.insights as module


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator


class FakeCursor:
    """A cursor that answers the schema probe with ``tables`` and ``SELECT 1`` with one row."""

    def __init__(self, tables: list[str], execute_error: Exception | None = None) -> None:
        self.tables = tables
        self.execute_error = execute_error
        self.statements: list[str] = []

    async def __aenter__(self) -> FakeCursor:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def execute(self, sql: str, _params: object = None) -> None:
        self.statements.append(sql)
        if self.execute_error is not None:
            raise self.execute_error

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return [(table,) for table in self.tables]

    async def fetchone(self) -> tuple[Any, ...] | None:
        return (1,)


class FakePool:
    """A pool whose checkout fails with ``checkout_error``, hangs, or hands out a :class:`FakeCursor`."""

    def __init__(self, tables: list[str] | None = None, *, checkout_error: Exception | None = None, hang: bool = False) -> None:
        self.cursor_obj = FakeCursor(list(module.REQUIRED_TABLES) if tables is None else tables)
        self.checkout_error = checkout_error
        self.hang = hang
        self.checkouts = 0

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[Any]:
        self.checkouts += 1
        if self.hang:
            await asyncio.sleep(3600)
        if self.checkout_error is not None:
            raise self.checkout_error
        conn = MagicMock()
        conn.cursor = MagicMock(return_value=self.cursor_obj)
        yield conn


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> Callable[[Any], None]:
    """Install a pool and catalog client as the lifespan would, with fresh probe state."""
    monkeypatch.setattr(module, "_schema_verified", False)
    monkeypatch.setattr(module, "_database_error", module._NOT_CONNECTED)
    monkeypatch.setattr(module, "_database_detail", None)
    monkeypatch.setattr(module, "_probe_future", None)
    monkeypatch.setattr(module, "_probe_task", None)
    monkeypatch.setattr(module, "_loop", None)
    monkeypatch.setattr(module, "_http_client", AsyncMock(spec=httpx.AsyncClient))
    monkeypatch.setattr(module, "_cache", None)

    def install(pool: Any) -> None:
        monkeypatch.setattr(module, "_pool", pool)

    return install


@pytest.fixture
def health_listener() -> Iterator[str]:
    """The real shared health listener, serving ``get_health_data`` on an ephemeral port."""
    server = HealthServer(0, module.get_health_data)
    server.start_background()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/health"
    finally:
        server.stop()


def _get(url: str) -> tuple[int, dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:  # noqa: S310 -- fixed loopback URL
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


class TestReadinessListener:
    @pytest.mark.asyncio
    async def test_returns_503_when_postgresql_is_gone(self, runtime: Callable[[Any], None], health_listener: str) -> None:
        secret_detail = 'connection to server at "10.0.0.5", port 5432 failed: password authentication failed for user "groovemap"'
        runtime(FakePool(checkout_error=ConnectionEstablishmentError(secret_detail)))
        module._loop = asyncio.get_running_loop()

        with structlog.testing.capture_logs() as logs:
            code, body = await asyncio.to_thread(_get, health_listener)

        assert code == 503
        assert body["status"] == "unhealthy"
        assert body["database_error"] == "unavailable"
        # The server, port and account stay in the log; the payload carries only the code.
        assert "10.0.0.5" not in json.dumps(body)
        assert any(secret_detail in str(entry.get("detail")) for entry in logs)

    @pytest.mark.asyncio
    async def test_returns_503_against_a_database_without_the_insights_schema(self, runtime: Callable[[Any], None], health_listener: str) -> None:
        pool = FakePool(tables=[])
        runtime(pool)
        module._loop = asyncio.get_running_loop()

        code, body = await asyncio.to_thread(_get, health_listener)

        assert code == 503
        assert body["status"] == "unhealthy"
        assert body["database_error"] == "schema_missing"
        # A schema missing one table is still not ready; the log names exactly what is missing.
        pool.cursor_obj.tables = [t for t in module.REQUIRED_TABLES if t != "style_cotags"]
        with structlog.testing.capture_logs() as logs:
            code, body = await asyncio.to_thread(_get, health_listener)
        assert code == 503
        assert body["database_error"] == "schema_missing"
        assert [entry["detail"] for entry in logs if "detail" in entry] == ["missing insights.style_cotags"]

    @pytest.mark.asyncio
    async def test_returns_200_when_postgresql_answers_and_checks_the_schema_once(self, runtime: Callable[[Any], None], health_listener: str) -> None:
        pool = FakePool()
        runtime(pool)
        module._loop = asyncio.get_running_loop()

        for _ in range(3):
            code, body = await asyncio.to_thread(_get, health_listener)
            assert code == 200
            assert body["status"] == "healthy"
            assert body["database_error"] is None

        # Every probe queries PostgreSQL, but only the first looks the schema up.
        assert pool.checkouts == 3
        assert pool.cursor_obj.statements[0] == module._SCHEMA_PROBE_SQL
        assert pool.cursor_obj.statements[1:] == ["SELECT 1", "SELECT 1"]

    @pytest.mark.asyncio
    async def test_goes_unhealthy_when_postgresql_dies_and_recovers_when_it_returns(
        self, runtime: Callable[[Any], None], health_listener: str
    ) -> None:
        pool = FakePool()
        runtime(pool)
        module._loop = asyncio.get_running_loop()
        assert (await asyncio.to_thread(_get, health_listener))[0] == 200

        pool.cursor_obj.execute_error = OperationalError("server closed the connection unexpectedly")
        code, body = await asyncio.to_thread(_get, health_listener)
        assert code == 503
        assert body["database_error"] == "unavailable"

        pool.cursor_obj.execute_error = None
        assert (await asyncio.to_thread(_get, health_listener))[0] == 200

    @pytest.mark.asyncio
    async def test_a_hung_postgresql_fails_the_probe_within_its_timeout(
        self, runtime: Callable[[Any], None], health_listener: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "DATABASE_PROBE_TIMEOUT_S", 0.05)
        runtime(FakePool(hang=True))
        module._loop = asyncio.get_running_loop()

        code, body = await asyncio.to_thread(_get, health_listener)

        assert code == 503
        assert body["database_error"] == "timeout"

    def test_starting_before_the_pool_exists(self, runtime: Callable[[Any], None], health_listener: str) -> None:
        runtime(None)

        code, body = _get(health_listener)

        assert code == 503
        assert body["status"] == "starting"
        assert body["database_error"] == "not_connected"

    @pytest.mark.asyncio
    async def test_on_the_event_loop_itself_reports_the_latest_probe_without_blocking(self, runtime: Callable[[Any], None]) -> None:
        pool = FakePool()
        runtime(pool)
        module._loop = asyncio.get_running_loop()
        module._database_error = "unavailable"

        health = module.get_health_data()

        assert health["status"] == "unhealthy"
        assert health["database_error"] == "unavailable"
        assert pool.checkouts == 0


class TestFastApiHealthRoute:
    def test_reports_postgresql_state_but_always_answers_200(self, runtime: Callable[[Any], None]) -> None:
        runtime(FakePool(checkout_error=OperationalError("connection refused")))

        response = TestClient(module.app).get("/health")

        assert response.status_code == 200
        assert response.json()["status"] == "unhealthy"
        assert response.json()["database_error"] == "unavailable"
        assert "connection refused" not in response.text


READ_ROUTES = [
    "/api/insights/top-artists",
    "/api/insights/genre-trends?genre=Jazz",
    "/api/insights/label-longevity",
    "/api/insights/release-rarity",
    "/api/insights/this-month",
    "/api/insights/data-completeness",
    "/api/insights/activity-summary",
    "/api/insights/style-atlas",
    "/api/insights/style-atlas/cotags?style=Techno",
    "/api/insights/status",
]


class TestReadEndpointsWithoutDatabase:
    @pytest.mark.parametrize("route", READ_ROUTES)
    @pytest.mark.parametrize(
        "pool_factory",
        [
            pytest.param(lambda: FakePool(checkout_error=ConnectionEstablishmentError("Failed to get PostgreSQL connection")), id="down"),
            pytest.param(lambda: FakePool(checkout_error=OperationalError("connection refused")), id="refused"),
            pytest.param(lambda: _pool_with_execute_error(UndefinedTable('relation "insights.computation_log" does not exist')), id="schema-missing"),
        ],
    )
    def test_answer_a_json_503(self, runtime: Callable[[Any], None], route: str, pool_factory: Callable[[], FakePool]) -> None:
        runtime(pool_factory())

        response = TestClient(module.app, raise_server_exceptions=False).get(route)

        assert response.status_code == 503
        assert response.json() == {"error": "Database unavailable"}

    def test_a_query_bug_is_still_a_500(self, runtime: Callable[[Any], None]) -> None:
        runtime(_pool_with_execute_error(PgSyntaxError("syntax error at or near")))

        response = TestClient(module.app, raise_server_exceptions=False).get("/api/insights/top-artists")

        assert response.status_code == 500


def _pool_with_execute_error(error: Exception) -> FakePool:
    pool = FakePool()
    pool.cursor_obj.execute_error = error
    return pool


def test_required_tables_cover_every_table_the_read_path_queries() -> None:
    root = Path(module.__file__).parent
    sources = (root / "insights.py").read_text() + (root / "style_atlas_read.py").read_text()
    queried = set(re.findall(r"(?:FROM|JOIN)\s+insights\.(\w+)", sources))

    assert queried
    assert queried <= set(module.REQUIRED_TABLES)
