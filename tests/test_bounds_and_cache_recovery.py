"""Health and reads stay within their time limits against a PostgreSQL that hangs; Valkey recovers; bad settings stop the start.

Covers gm-analytics-engine-dqjl (re-judge F5, F6, F9).
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import structlog.testing

import insights.insights as module
from insights.config import DEFAULT_MILESTONE_YEARS, InsightsConfig, parse_milestone_years


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class StuckPool:
    """A pool whose checkout waits for a server that never answers, and whose cancellation cleanup never finishes.

    That is psycopg against a paused PostgreSQL: cancelling the waiting query makes the driver try to
    cancel it server-side ("cancellation timeout expired"), which takes minutes.
    """

    def __init__(self) -> None:
        self.checkouts = 0
        self.release = asyncio.Event()

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[Any]:
        self.checkouts += 1
        try:
            await asyncio.sleep(3600)
            yield MagicMock()
        except asyncio.CancelledError:
            await self.release.wait()  # slow cleanup
            raise


@pytest.fixture
def stuck(monkeypatch: pytest.MonkeyPatch) -> StuckPool:
    pool = StuckPool()
    monkeypatch.setattr(module, "_pool", pool)
    monkeypatch.setattr(module, "_probe_task", None)
    monkeypatch.setattr(module, "_schema_verified", False)
    monkeypatch.setattr(module, "_database_error", None)
    monkeypatch.setattr(module, "_database_detail", None)
    monkeypatch.setattr(module, "_cache", None)
    monkeypatch.setattr(module, "DATABASE_PROBE_TIMEOUT_S", 0.1)
    monkeypatch.setattr(module, "PROBE_GRACE_S", 0.05)
    return pool


class TestProbeIsBoundedWhateverTheDriverDoes:
    @pytest.mark.asyncio
    async def test_probe_answers_timeout_on_time_although_cleanup_never_finishes(self, stuck: StuckPool) -> None:
        started = time.monotonic()
        assert await module._probe_database() == "timeout"
        assert time.monotonic() - started < 0.5

    @pytest.mark.asyncio
    async def test_repeated_timed_out_probes_leave_no_connection_or_task_behind(self, stuck: StuckPool) -> None:
        baseline = len(asyncio.all_tasks())
        for _ in range(20):
            assert await module._probe_database() == "timeout"
        # One probe is still winding down; the other 19 calls reused it rather than starting more.
        assert stuck.checkouts == 1
        assert len(asyncio.all_tasks()) == baseline + 1

        stuck.release.set()
        await asyncio.sleep(0.05)
        assert len(asyncio.all_tasks()) == baseline

    @pytest.mark.asyncio
    async def test_probe_recovers_once_the_stuck_one_has_wound_down(self, stuck: StuckPool, monkeypatch: pytest.MonkeyPatch) -> None:
        assert await module._probe_database() == "timeout"
        stuck.release.set()
        await asyncio.sleep(0.05)

        @asynccontextmanager
        async def healthy() -> AsyncIterator[Any]:
            cursor = MagicMock()
            cursor.execute = AsyncMock()
            cursor.fetchone = AsyncMock(return_value=(1,))
            cursor.__aenter__ = AsyncMock(return_value=cursor)
            cursor.__aexit__ = AsyncMock(return_value=None)
            conn = MagicMock()
            conn.cursor = MagicMock(return_value=cursor)
            yield conn

        monkeypatch.setattr(module, "_schema_verified", True)
        stuck.connection = healthy  # type: ignore[method-assign]
        assert await module._probe_database() is None

    @pytest.mark.asyncio
    async def test_fastapi_health_route_is_bounded(self, stuck: StuckPool, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(module, "_http_client", AsyncMock())
        started = time.monotonic()
        response = await module.health_check()
        assert time.monotonic() - started < 0.5
        assert b'"database_error":"timeout"' in response.body


class TestReadsHaveAnOverallDeadline:
    @pytest.mark.asyncio
    async def test_an_uncached_read_answers_503_within_the_deadline(self, stuck: StuckPool, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(module, "READ_DEADLINE_S", 0.2)
        started = time.monotonic()
        with structlog.testing.capture_logs() as logs:
            response = await module.top_artists(limit=5)
        assert response.status_code == 503
        assert response.body == b'{"error":"Database unavailable"}'
        assert time.monotonic() - started < 1.0
        assert any(entry.get("handler") == "top_artists" for entry in logs)
        stuck.release.set()

    @pytest.mark.asyncio
    async def test_every_database_read_route_is_wrapped(self) -> None:
        routes = [route for route in module.app.routes if getattr(route, "path", "").startswith("/api/insights/")]
        assert routes
        assert all(route.endpoint.__wrapped__ for route in routes)  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_a_fast_read_is_untouched(self, monkeypatch: pytest.MonkeyPatch) -> None:
        @module.within_read_deadline
        async def fast(value: int) -> Any:
            return module.JSONResponse(content={"value": value})

        response = await fast(3)
        assert response.status_code == 200


class FlakyValkey:
    """Valkey that refuses until ``up`` is set (a start-order race)."""

    def __init__(self) -> None:
        self.up = False
        self.counter = 0

    async def incr(self, _key: str) -> int:
        if not self.up:
            raise ConnectionError("connection refused")
        self.counter += 1
        return self.counter

    async def get(self, _key: str) -> str | None:
        if not self.up:
            raise ConnectionError("connection refused")
        return str(self.counter)

    async def scan(self, **_kwargs: Any) -> tuple[int, list[str]]:
        return 0, []

    async def aclose(self) -> None:
        return None


class TestCacheComesBackWhenValkeyStartsLate:
    @pytest.mark.asyncio
    async def test_caching_resumes_by_itself_and_health_says_so_meanwhile(self, monkeypatch: pytest.MonkeyPatch) -> None:
        valkey = FlakyValkey()
        config = SimpleNamespace(valkey_url="valkey://x/0", schedule_hours=24, valkey_legacy_keys="read")
        with patch("valkey.asyncio.from_url", new_callable=AsyncMock, return_value=valkey), structlog.testing.capture_logs() as logs:
            client, cache = await module._initialize_cache(config)  # type: ignore[arg-type]
            assert client is valkey
            assert cache is not None
            monkeypatch.setattr(module, "_cache", cache)

            assert cache.state == "bypassed"
            assert any("caching is off" in entry["event"] for entry in logs)
            off = module._health_data(None)
            assert off["cache"] == "bypassed"
            assert off["status"] in {"starting", "healthy"}  # never unhealthy for the cache alone

            valkey.up = True
            for _ in range(60):
                if cache.state == "on":
                    break
                await asyncio.sleep(0.1)
            await cache.aclose()

        assert cache.state == "on"
        assert module._health_data(None)["cache"] == "on"
        assert any("cache back in use" in entry["event"] for entry in logs)

    @pytest.mark.asyncio
    async def test_a_bypassed_cache_does_not_make_health_unhealthy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cache = MagicMock()
        cache.state = "bypassed"
        monkeypatch.setattr(module, "_cache", cache)
        monkeypatch.setattr(module, "_pool", MagicMock())
        monkeypatch.setattr(module, "_http_client", MagicMock())
        data = module._health_data(None)
        assert data["status"] == "healthy"
        assert data["cache"] == "bypassed"


class TestMilestoneYears:
    def test_unset_or_blank_is_the_default(self) -> None:
        assert parse_milestone_years(None) == DEFAULT_MILESTONE_YEARS
        assert parse_milestone_years("  ") == DEFAULT_MILESTONE_YEARS

    def test_a_list_is_sorted_and_deduplicated(self) -> None:
        assert parse_milestone_years("50, 25,25 ,100") == (25, 50, 100)

    @pytest.mark.parametrize("bad", ["25,3O,50", "0", "-5,25", "25,,50", ",", "2.5", "abc", "٢٥"])
    def test_a_bad_list_is_refused_not_replaced(self, bad: str) -> None:
        with pytest.raises(ValueError, match="INSIGHTS_MILESTONE_YEARS"):
            parse_milestone_years(bad)

    def test_from_env_refuses_a_bad_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name, value in {
            "POSTGRES_HOST": "db:5432",
            "POSTGRES_USERNAME": "u",
            "POSTGRES_PASSWORD": "p",
            "POSTGRES_DATABASE": "d",
            "INSIGHTS_MILESTONE_YEARS": "25,3O,50",
        }.items():
            monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match="INSIGHTS_MILESTONE_YEARS"):
            InsightsConfig.from_env()


class TestBadConfigurationIsOneStartupLine:
    @pytest.mark.asyncio
    async def test_a_configuration_error_is_a_startup_error_with_one_log_line(self) -> None:
        from fastapi import FastAPI

        with (
            patch.object(module, "setup_logging"),
            patch.object(module, "setup_telemetry"),
            patch.object(module, "instrument_fastapi_app"),
            patch.object(module, "instrument_httpx"),
            patch.object(module, "start_event_loop_monitor"),
            patch.object(
                InsightsConfig, "from_env", side_effect=ValueError("INSIGHTS_SCHEDULE_HOURS must be a whole number of hours, 1 or more, got '2.5'")
            ),
            structlog.testing.capture_logs() as logs,
            pytest.raises(module.StartupError, match="INSIGHTS_SCHEDULE_HOURS"),
        ):
            async with module.lifespan(FastAPI()):
                pass  # pragma: no cover

        criticals = [entry for entry in logs if entry["log_level"] == "critical"]
        assert len(criticals) == 1
        assert "INSIGHTS_SCHEDULE_HOURS" in criticals[0]["event"]


class TestTimeSettings:
    """The four time settings are parsed with the rest of the configuration, so a bad one stops the start with one line."""

    NAMES = (
        "INSIGHTS_DATABASE_PROBE_TIMEOUT_S",
        "INSIGHTS_READ_DEADLINE_S",
        "INSIGHTS_RUNNING_STALE_AFTER_S",
        "INSIGHTS_RETRY_BACKOFF_S",
    )

    @pytest.fixture(autouse=True)
    def _base_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name, value in {"POSTGRES_HOST": "db:5432", "POSTGRES_USERNAME": "u", "POSTGRES_PASSWORD": "p", "POSTGRES_DATABASE": "d"}.items():
            monkeypatch.setenv(name, value)
        for name in self.NAMES:
            monkeypatch.delenv(name, raising=False)

    def test_defaults(self) -> None:
        config = InsightsConfig.from_env()
        assert (config.database_probe_timeout_s, config.read_deadline_s, config.running_stale_after_s, config.retry_backoff_s) == (
            3.0,
            5.0,
            21600.0,
            60.0,
        )

    def test_values_are_taken(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INSIGHTS_READ_DEADLINE_S", " 7.5 ")
        monkeypatch.setenv("INSIGHTS_RETRY_BACKOFF_S", "1")
        config = InsightsConfig.from_env()
        assert (config.read_deadline_s, config.retry_backoff_s) == (7.5, 1.0)

    @pytest.mark.parametrize("name", NAMES)
    @pytest.mark.parametrize("bad", ["abc", "0", "-1", "nan", "inf", "-inf", "0.0", "1e999"])
    def test_a_bad_value_is_refused(self, monkeypatch: pytest.MonkeyPatch, name: str, bad: str) -> None:
        monkeypatch.setenv(name, bad)
        with pytest.raises(ValueError, match=name):
            InsightsConfig.from_env()

    @pytest.mark.parametrize("name", NAMES)
    def test_blank_is_the_default(self, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        monkeypatch.setenv(name, "  ")
        InsightsConfig.from_env()

    @pytest.mark.asyncio
    async def test_the_lifespan_applies_them_and_a_bad_one_is_a_startup_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from fastapi import FastAPI

        monkeypatch.setenv("INSIGHTS_READ_DEADLINE_S", "abc")
        with (
            patch.object(module, "setup_logging"),
            patch.object(module, "setup_telemetry"),
            patch.object(module, "instrument_fastapi_app"),
            patch.object(module, "instrument_httpx"),
            patch.object(module, "start_event_loop_monitor"),
            pytest.raises(module.StartupError, match="INSIGHTS_READ_DEADLINE_S"),
        ):
            async with module.lifespan(FastAPI()):
                pass  # pragma: no cover

    def test_apply_timings_sets_the_module_values(self) -> None:
        module._apply_timings(SimpleNamespace(database_probe_timeout_s=1.5, read_deadline_s=2.5, running_stale_after_s=3.5, retry_backoff_s=4.5))  # type: ignore[arg-type]
        assert (module.DATABASE_PROBE_TIMEOUT_S, module.READ_DEADLINE_S, module.RUNNING_STALE_AFTER_S, module.RETRY_BACKOFF_BASE_S) == (
            1.5,
            2.5,
            3.5,
            4.5,
        )
