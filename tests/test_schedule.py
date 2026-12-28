"""When the scheduler runs which computations: a chosen start time, an enable list, and restarts.

Before these, every start ran every computation 30 s after startup, including the hour-long
release rarity transaction, so a deploy or crash restart re-ran everything and the only way to
keep rarity out of a catalog reload was to keep the engine stopped.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from insights import insights as module
from insights.computations import COMPUTATION_NAMES
from insights.config import InsightsConfig, parse_computations, parse_schedule_hours, parse_schedule_start


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


DAY = timedelta(hours=24)
# The previous process's last full cycle started here; each computation started a little later.
CYCLE = datetime(2026, 12, 14, 3, 0, tzinfo=UTC)


def _started_in(cycle: datetime) -> dict[str, datetime]:
    return {name: cycle + timedelta(minutes=index) for index, name in enumerate(COMPUTATION_NAMES)}


class _Cursor:
    def __init__(self, pool: _LogPool) -> None:
        self.pool = pool

    async def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self.pool.queries.append((sql, params))

    async def fetchall(self) -> list[tuple[str, datetime]]:
        return list(self.pool.last_success.items())


class _Connection:
    def __init__(self, pool: _LogPool) -> None:
        self.pool = pool

    @asynccontextmanager
    async def cursor(self) -> AsyncIterator[_Cursor]:
        yield _Cursor(self.pool)


class _LogPool:
    """A pool whose computation_log holds one successful run per computation in ``last_success``."""

    def __init__(self, last_success: dict[str, datetime]) -> None:
        self.last_success = last_success
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_Connection]:
        yield _Connection(self)


class _Clock:
    """Wall-clock time that moves only when the scheduler sleeps; stops the loop at ``stop_after`` sleeps."""

    def __init__(self, now: datetime, stop_after: int) -> None:
        self.now = now
        self.sleeps: list[float] = []
        self.stop_after = stop_after

    def __call__(self) -> datetime:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if len(self.sleeps) >= self.stop_after:
            raise asyncio.CancelledError
        self.now += timedelta(seconds=seconds)


async def _drive(clock: _Clock, pool: Any, **kwargs: Any) -> list[tuple[datetime, Any]]:
    """Run the scheduler until the clock stops it; return (when, only) for each run_all_computations call."""
    runs: list[tuple[datetime, Any]] = []

    async def fake_run_all(_client: object, _pool: object, **run_kwargs: Any) -> dict[str, int]:
        runs.append((clock.now, run_kwargs.get("only")))
        return {}

    module._last_computation = None
    with (
        patch.object(module, "run_all_computations", side_effect=fake_run_all),
        patch.object(module, "_now", clock),
        patch("asyncio.sleep", side_effect=clock.sleep),
        pytest.raises(asyncio.CancelledError),
    ):
        await module._scheduler_loop(AsyncMock(), pool, interval_hours=24, **kwargs)
    return runs


class TestRestartSkipsWhatIsFresh:
    @pytest.mark.asyncio
    async def test_a_restart_inside_the_interval_reruns_nothing_and_keeps_the_cycle_time(self) -> None:
        """A deploy 7 hours after the 03:00 cycle: nothing re-runs, and the next cycle is 03:00 tomorrow."""
        restart = CYCLE + timedelta(hours=7)
        clock = _Clock(restart, stop_after=3)
        pool = _LogPool(_started_in(CYCLE))

        runs = await _drive(clock, pool)

        # Before: every computation re-ran 30 s after the restart.
        assert runs[0] == (CYCLE + DAY, None)
        assert len(runs) == 1
        assert clock.sleeps[0] == module.SCHEDULER_STARTUP_DELAY_S
        assert restart + timedelta(seconds=sum(clock.sleeps[:2])) == CYCLE + DAY
        sql, params = pool.queries[0]
        assert "insights.computation_log" in sql
        assert params == (["completed", "kept_previous"], list(COMPUTATION_NAMES))

    @pytest.mark.asyncio
    async def test_a_restart_runs_only_what_has_not_succeeded_within_the_interval(self) -> None:
        """A crash killed rarity: the restart re-runs rarity alone, then the full cycle comes at its usual time."""
        last_success = _started_in(CYCLE)
        last_success["release_rarity"] = CYCLE - DAY  # this cycle's run was interrupted
        restart = CYCLE + timedelta(minutes=40)
        clock = _Clock(restart, stop_after=3)

        runs = await _drive(clock, _LogPool(last_success))

        assert runs == [
            (restart + timedelta(seconds=30), frozenset({"release_rarity"})),
            (CYCLE + DAY, None),
        ]

    @pytest.mark.asyncio
    async def test_a_first_start_or_an_unreadable_log_runs_everything_as_before(self) -> None:
        clock = _Clock(CYCLE, stop_after=2)
        runs = await _drive(clock, _LogPool({}))
        assert runs == [(CYCLE + timedelta(seconds=30), None)]
        assert clock.sleeps[1] == DAY.total_seconds()

        broken = MagicMock()
        broken.connection.side_effect = OSError("connection refused")
        clock = _Clock(CYCLE, stop_after=2)
        assert await _drive(clock, broken) == [(CYCLE + timedelta(seconds=30), None)]

    def test_plan_restart(self) -> None:
        enabled = ("genre_trends", "release_rarity", "activity_summary")
        now = CYCLE + timedelta(hours=7)
        assert module.plan_restart(now, DAY, enabled, {}) == (enabled, None)
        fresh = {"genre_trends": CYCLE, "release_rarity": CYCLE + timedelta(minutes=5), "activity_summary": CYCLE + timedelta(hours=2)}
        assert module.plan_restart(now, DAY, enabled, fresh) == ((), CYCLE + DAY)
        stale = {**fresh, "genre_trends": now - DAY}
        assert module.plan_restart(now, DAY, enabled, stale) == (("genre_trends",), CYCLE + timedelta(minutes=5) + DAY)
        # A disabled computation's runs do not set the phase; a clock running ahead cannot push it past one interval.
        assert module.plan_restart(now, DAY, ("release_rarity",), {**fresh, "genre_trends": now - timedelta(hours=23)}) == (
            (),
            CYCLE + timedelta(minutes=5) + DAY,
        )
        assert module.plan_restart(now, DAY, ("genre_trends",), {"genre_trends": now + DAY}) == ((), now + DAY)


class TestScheduleStart:
    @pytest.mark.asyncio
    async def test_with_a_start_time_a_restart_waits_for_it_and_cycles_stay_on_it(self) -> None:
        """INSIGHTS_SCHEDULE_START=03:00 and a 10:00 restart: nothing runs until 03:00, then daily at 03:00."""
        restart = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
        clock = _Clock(restart, stop_after=3)

        runs = await _drive(clock, _LogPool({}), start_minute=180)

        assert runs == [(datetime(2026, 12, 16, 3, 0, tzinfo=UTC), None), (datetime(2026, 12, 17, 3, 0, tzinfo=UTC), None)]
        assert clock.sleeps[0] == 17 * 3600

    @pytest.mark.asyncio
    async def test_a_cycle_that_outlasts_the_interval_waits_for_the_next_start_time(self) -> None:
        start = datetime(2026, 12, 16, 3, 0, tzinfo=UTC)
        clock = _Clock(start, stop_after=3)
        runs: list[datetime] = []

        async def slow_run_all(_client: object, _pool: object, **_kwargs: Any) -> dict[str, int]:
            runs.append(clock.now)
            clock.now += timedelta(hours=7)  # a 6-hour interval overrun by an hour
            return {}

        with (
            patch.object(module, "run_all_computations", side_effect=slow_run_all),
            patch.object(module, "_now", clock),
            patch("asyncio.sleep", side_effect=clock.sleep),
            pytest.raises(asyncio.CancelledError),
        ):
            await module._scheduler_loop(AsyncMock(), _LogPool({}), interval_hours=6, start_minute=180)

        # 03:00 ran until 10:00, past 09:00's start; the next run is 15:00, not 10:00.
        assert runs == [start, start + timedelta(hours=12)]

    def test_next_scheduled_start(self) -> None:
        def at(hour: int, minute: int = 0, day: int = 15) -> datetime:
            return datetime(2026, 12, day, hour, minute, tzinfo=UTC)

        assert module.next_scheduled_start(at(10), 180, DAY) == at(3, day=16)
        assert module.next_scheduled_start(at(2, 59), 180, DAY) == at(3)
        assert module.next_scheduled_start(at(3), 180, DAY) == at(3)
        assert module.next_scheduled_start(at(10), 210, timedelta(hours=6)) == at(15, 30)
        assert module.next_scheduled_start(at(23, 59), 0, timedelta(hours=1)) == at(0, day=16)


class TestEnabledComputations:
    @pytest.mark.asyncio
    async def test_only_the_enabled_computations_run_on_restart_and_in_every_cycle(self) -> None:
        clock = _Clock(CYCLE, stop_after=2)
        runs = await _drive(clock, _LogPool({}), computations=("release_rarity", "genre_trends"))
        assert runs == [(CYCLE + timedelta(seconds=30), frozenset({"genre_trends", "release_rarity"}))]

        clock = _Clock(CYCLE, stop_after=3)
        runs = await _drive(clock, _LogPool({}), computations=("genre_trends",), start_minute=240)
        assert [only for _, only in runs] == [frozenset({"genre_trends"}), frozenset({"genre_trends"})]

    @pytest.mark.asyncio
    async def test_a_failed_cycle_retries_only_enabled_computations(self) -> None:
        clock = _Clock(CYCLE, stop_after=3)
        seen: list[Any] = []

        async def failing_run_all(_client: object, _pool: object, **kwargs: Any) -> dict[str, int]:
            seen.append(kwargs.get("only"))
            raise RuntimeError("coordinator blew up")

        with (
            patch.object(module, "run_all_computations", side_effect=failing_run_all),
            patch.object(module, "_now", clock),
            patch("asyncio.sleep", side_effect=clock.sleep),
            pytest.raises(asyncio.CancelledError),
        ):
            await module._scheduler_loop(AsyncMock(), _LogPool({}), interval_hours=24, computations=("genre_trends",))

        assert seen == [frozenset({"genre_trends"}), {"genre_trends"}]


class TestConfig:
    def test_parse_schedule_hours(self) -> None:
        assert parse_schedule_hours(None) == 24
        assert parse_schedule_hours("") == 24
        assert parse_schedule_hours("   ") == 24
        assert parse_schedule_hours("1") == 1
        assert parse_schedule_hours("6") == 6
        assert parse_schedule_hours("  12  ") == 12
        assert parse_schedule_hours("168") == 168
        for bad in ("0", "-1", "-24", "three", "2.5", "1.0", "24h", "1e2", "+", "1 2"):
            with pytest.raises(ValueError, match="INSIGHTS_SCHEDULE_HOURS") as info:
                parse_schedule_hours(bad)
            assert repr(bad.strip()) in str(info.value)

    def test_from_env_refuses_a_bad_schedule_hours(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name, value in {
            "POSTGRES_HOST": "postgres-fixture",
            "POSTGRES_USERNAME": "fixture",
            "POSTGRES_PASSWORD": "fixture",
            "POSTGRES_DATABASE": "fixture",
        }.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv("INSIGHTS_SCHEDULE_HOURS", raising=False)
        assert InsightsConfig.from_env().schedule_hours == 24

        monkeypatch.setenv("INSIGHTS_SCHEDULE_HOURS", " ")
        assert InsightsConfig.from_env().schedule_hours == 24

        monkeypatch.setenv("INSIGHTS_SCHEDULE_HOURS", " 6 ")
        assert InsightsConfig.from_env().schedule_hours == 6

        for bad in ("0", "-3", "six", "0.5"):
            monkeypatch.setenv("INSIGHTS_SCHEDULE_HOURS", bad)
            with pytest.raises(ValueError, match="INSIGHTS_SCHEDULE_HOURS"):
                InsightsConfig.from_env()

    def test_parse_schedule_start(self) -> None:
        assert parse_schedule_start(None) is None
        assert parse_schedule_start("  ") is None
        assert parse_schedule_start("3") == 180
        assert parse_schedule_start("03:30") == 210
        assert parse_schedule_start("23:59") == 1439
        for bad in ("24", "3:5", "03:60", "-1", "three", "03:00:00", "3pm"):
            with pytest.raises(ValueError, match="INSIGHTS_SCHEDULE_START"):
                parse_schedule_start(bad)

    def test_parse_computations(self) -> None:
        assert parse_computations(None) == COMPUTATION_NAMES
        assert parse_computations(" , ") == COMPUTATION_NAMES
        assert parse_computations("release_rarity, artist_centrality") == ("artist_centrality", "release_rarity")
        with pytest.raises(ValueError, match="unknown computations rarity"):
            parse_computations("rarity,genre_trends")

    def test_from_env_reads_both(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name, value in {
            "POSTGRES_HOST": "postgres-fixture",
            "POSTGRES_USERNAME": "fixture",
            "POSTGRES_PASSWORD": "fixture",
            "POSTGRES_DATABASE": "fixture",
        }.items():
            monkeypatch.setenv(name, value)
        config = InsightsConfig.from_env()
        assert config.schedule_start_minute is None
        assert config.computations == COMPUTATION_NAMES

        monkeypatch.setenv("INSIGHTS_SCHEDULE_START", "04:15")
        monkeypatch.setenv("INSIGHTS_COMPUTATIONS", "genre_trends")
        config = InsightsConfig.from_env()
        assert config.schedule_start_minute == 255
        assert config.computations == ("genre_trends",)

        monkeypatch.setenv("INSIGHTS_COMPUTATIONS", "genre_trend")
        with pytest.raises(ValueError, match="genre_trend"):
            InsightsConfig.from_env()
