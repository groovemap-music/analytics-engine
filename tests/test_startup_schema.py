"""Startup refuses a PostgreSQL that answers without the insights schema, in one clear line.

Before this, the engine started against a blank database, reported only "Could not close runs left
over from a previous process", and every computation and read then failed: nothing said the
database needs database-schema's ``create_postgres_schema`` (gm-analytics-engine-srbo).
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import structlog.testing
from fastapi import FastAPI
from psycopg import OperationalError

import insights.insights as module
from tests.test_readiness import FakePool


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class LifespanPool(FakePool):
    """A :class:`FakePool` that the lifespan can initialize and close."""

    def __init__(self, tables: list[str] | None = None, **kwargs: Any) -> None:
        super().__init__(tables, **kwargs)
        self.initialize = AsyncMock()
        self.close = AsyncMock()


def _config() -> MagicMock:
    config = MagicMock(database_probe_timeout_s=3.0, read_deadline_s=5.0, running_stale_after_s=21600.0, retry_backoff_s=60.0)
    config.postgres_host = "localhost:5432"
    config.postgres_database = "groovemap"
    config.postgres_username = "user"
    config.postgres_password = "pass"
    config.api_base_url = "http://localhost:8004"
    config.valkey_url = "valkey://localhost"
    config.schedule_hours = 24
    config.milestone_years = [25, 50]
    config.internal_secret = "secret"
    return config


async def _never_runs(*_args: object, **_kwargs: object) -> None:
    await asyncio.sleep(3600)


async def _start(pool: LifespanPool) -> tuple[list[dict[str, Any]], MagicMock, MagicMock, AsyncMock]:
    """Run the lifespan's startup against ``pool``; return the log, the health server, the scheduler and the sweep."""
    health = MagicMock()
    scheduler = MagicMock(side_effect=_never_runs)
    sweep = AsyncMock(return_value=0)
    valkey = AsyncMock()
    with (
        structlog.testing.capture_logs() as logs,
        patch.object(module, "setup_logging"),
        patch.object(module.InsightsConfig, "from_env", return_value=_config()),
        patch.object(module, "HealthServer", return_value=health),
        patch.object(module, "AsyncPostgreSQLPool", return_value=pool),
        patch.object(module, "mark_interrupted_runs", sweep),
        patch("valkey.asyncio.from_url", new_callable=AsyncMock, return_value=valkey),
        patch.object(module, "_scheduler_loop", scheduler),
    ):
        async with module.lifespan(FastAPI()):
            pass
    return logs, health, scheduler, sweep


class TestStartupSchemaCheck:
    @pytest.mark.asyncio
    async def test_a_database_without_the_insights_schema_stops_startup_with_one_clear_line(self) -> None:
        pool = LifespanPool(tables=[])
        health = MagicMock()
        with (
            structlog.testing.capture_logs() as logs,
            patch.object(module, "setup_logging"),
            patch.object(module.InsightsConfig, "from_env", return_value=_config()),
            patch.object(module, "HealthServer", return_value=health),
            patch.object(module, "AsyncPostgreSQLPool", return_value=pool),
            patch.object(module, "mark_interrupted_runs", AsyncMock()) as sweep,
            patch.object(module, "_scheduler_loop", MagicMock(side_effect=_never_runs)) as scheduler,
            pytest.raises(module.StartupError) as raised,
        ):
            async with module.lifespan(FastAPI()):
                pytest.fail("the engine started without the insights schema")

        assert str(raised.value) == (
            "PostgreSQL database 'groovemap' has no insights schema: apply database-schema's create_postgres_schema "
            "to it (locally, `just dev-up` does), then start the engine again"
        )
        failures = [entry for entry in logs if entry["log_level"] in {"error", "critical"}]
        assert [entry["event"] for entry in failures] == [f"❌ Analytics engine cannot start: {raised.value}"]
        # Not the misleading sweep warning the evidence found, and nothing left running.
        sweep.assert_not_awaited()
        scheduler.assert_not_called()
        pool.close.assert_awaited_once_with()
        health.stop.assert_called_once_with()
        assert module._pool is None

    @pytest.mark.asyncio
    async def test_an_incomplete_schema_names_the_missing_tables(self) -> None:
        present = [table for table in module.REQUIRED_TABLES if table not in {"style_cotags", "release_rarity"}]
        with pytest.raises(module.StartupError, match=r"incomplete insights schema \(missing insights\.release_rarity, insights\.style_cotags\)"):
            await _start(LifespanPool(tables=present))

    @pytest.mark.asyncio
    async def test_the_full_schema_starts_normally(self) -> None:
        logs, health, scheduler, sweep = await _start(LifespanPool())

        sweep.assert_awaited_once()
        scheduler.assert_called_once()
        health.stop.assert_called_once_with()  # at shutdown
        assert not [entry for entry in logs if entry["log_level"] in {"error", "critical"}]

    @pytest.mark.asyncio
    async def test_a_database_that_does_not_answer_yet_is_not_refused(self) -> None:
        """Unreachable can be transient; readiness reports it, and reports a missing schema later."""
        logs, _health, scheduler, _sweep = await _start(LifespanPool(checkout_error=OperationalError("connection refused")))

        scheduler.assert_called_once()
        assert "⚠️ Could not check the insights schema at startup; readiness will report it" in [entry["event"] for entry in logs]


async def _drive_lifespan(app: Any) -> tuple[list[dict[str, Any]], BaseException | None]:
    """Run the ASGI lifespan startup the way a server does; return what the app sent and what it raised."""
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "lifespan.startup"}

    async def send(message: Any) -> None:
        sent.append(dict(message))

    try:
        await app({"type": "lifespan", "asgi": {"version": "3.0"}, "state": {}}, receive, send)
    except BaseException as error:  # the server sees whatever escapes
        return sent, error
    return sent, None


def _app_failing_with(error: BaseException) -> FastAPI:
    @asynccontextmanager
    async def failing(_app: FastAPI) -> AsyncIterator[None]:
        raise error
        yield  # pragma: no cover

    app = FastAPI(lifespan=failing)
    app.add_middleware(module.ExplainedStartupFailureMiddleware)
    return app


class TestExplainedStartupFailureMiddleware:
    def test_the_service_app_carries_it(self) -> None:
        assert any(middleware.cls is module.ExplainedStartupFailureMiddleware for middleware in module.app.user_middleware)

    @pytest.mark.asyncio
    async def test_a_startup_error_reaches_the_server_without_a_traceback(self) -> None:
        sent, raised = await _drive_lifespan(_app_failing_with(module.StartupError("no insights schema")))

        assert isinstance(raised, module.StartupError)
        assert sent == [{"type": "lifespan.startup.failed", "message": ""}]

    @pytest.mark.asyncio
    async def test_any_other_startup_failure_keeps_its_traceback(self) -> None:
        sent, raised = await _drive_lifespan(_app_failing_with(RuntimeError("a bug")))

        assert isinstance(raised, RuntimeError)
        assert [message["type"] for message in sent] == ["lifespan.startup.failed"]
        assert "Traceback" in sent[0]["message"]
        assert "RuntimeError: a bug" in sent[0]["message"]
