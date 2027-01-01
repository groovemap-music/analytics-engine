"""Tests for the insights scheduler loop."""

import asyncio
from collections.abc import Iterator  # noqa: TC003
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest


@pytest.fixture(autouse=True)
def _no_previous_runs() -> Iterator[None]:
    """These tests start the engine on an empty computation_log, so the first cycle runs everything."""
    with patch("insights.insights._read_last_successes", new=AsyncMock(return_value={})):
        yield


class TestSchedulerLoop:
    @pytest.mark.asyncio
    async def test_runs_computations_then_sleeps(self) -> None:
        from insights.insights import _scheduler_loop

        mock_client = AsyncMock()
        mock_pool = AsyncMock()
        call_count = 0

        async def mock_run_all(_client: object, _pool: object, **_kwargs: object) -> dict[str, int]:
            nonlocal call_count
            call_count += 1
            if call_count >= 2:
                raise asyncio.CancelledError
            return {"test": 1}

        with (
            patch("insights.insights.run_all_computations", side_effect=mock_run_all),
            patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
            pytest.raises(asyncio.CancelledError),
        ):
            await _scheduler_loop(mock_client, mock_pool, interval_hours=1)

        assert call_count == 2
        # Sleep time = max(0, interval - elapsed); elapsed is near-zero in tests
        sleep_arg = mock_sleep.call_args[0][0]
        assert 3599 <= sleep_arg <= 3600

    @pytest.mark.asyncio
    async def test_continues_on_computation_error(self) -> None:
        from insights.insights import _scheduler_loop

        mock_client = AsyncMock()
        mock_pool = AsyncMock()
        call_count = 0

        async def mock_run_all(_client: object, _pool: object, **_kwargs: object) -> dict[str, int]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("API unavailable")
            raise asyncio.CancelledError

        with (
            patch("insights.insights.run_all_computations", side_effect=mock_run_all),
            patch("asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(asyncio.CancelledError),
        ):
            await _scheduler_loop(mock_client, mock_pool, interval_hours=1)

        assert call_count == 2

    @pytest.mark.asyncio
    async def test_hands_the_cache_to_the_computations_instead_of_invalidating_at_cycle_end(self) -> None:
        """The generation advances per computation inside the cycle, not once after it.

        A single invalidation after ``run_all_computations`` returned hid every finished
        computation's new rows behind the old generation's cached answers until the last
        computation (hour-long rarity among them) was done.
        """
        from insights.insights import _scheduler_loop

        mock_client = AsyncMock()
        mock_pool = AsyncMock()
        mock_cache = AsyncMock()
        received: list[object] = []

        async def mock_run_all(_client: object, _pool: object, **kwargs: object) -> dict[str, int]:
            received.append(kwargs.get("cache"))
            if len(received) >= 2:
                raise asyncio.CancelledError
            return {"test": 1}

        with (
            patch("insights.insights.run_all_computations", side_effect=mock_run_all),
            patch("asyncio.sleep", new_callable=AsyncMock),
            pytest.raises(asyncio.CancelledError),
        ):
            await _scheduler_loop(mock_client, mock_pool, interval_hours=1, cache=mock_cache)

        assert received == [mock_cache, mock_cache]
        mock_cache.invalidate_all.assert_not_called()


class TestSchedulerRetriesFailedComputations:
    @pytest.mark.asyncio
    async def test_failed_computations_rerun_on_backoff_and_only_a_clean_cycle_sets_last_computation(self) -> None:
        """catalog-api down at cycle start: re-run just the failures soon, not a whole interval later."""
        from insights import insights as module

        calls: list[object] = []
        seen_last: list[object] = []
        sleeps: list[float] = []

        async def mock_run_all(_client: object, _pool: object, **kwargs: object) -> dict[str, int]:
            calls.append(kwargs.get("only"))
            seen_last.append(module._last_computation)
            errors = kwargs["errors"]
            assert isinstance(errors, dict)
            if len(calls) == 1:
                errors.update({"artist_centrality": "down", "release_rarity": "down"})
                return {"genre_trends": 1}
            if len(calls) == 2:
                errors.update({"release_rarity": "down"})
                return {"artist_centrality": 1}
            return {"release_rarity": 1}

        async def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            if len(calls) >= 3 and seconds > 3000:
                raise asyncio.CancelledError

        module._last_computation = None
        with (
            patch.object(module, "run_all_computations", side_effect=mock_run_all),
            patch("asyncio.sleep", side_effect=fake_sleep),
            pytest.raises(asyncio.CancelledError),
        ):
            await module._scheduler_loop(AsyncMock(), AsyncMock(), interval_hours=1)

        assert calls == [None, {"artist_centrality", "release_rarity"}, {"release_rarity"}]
        # 30 s startup delay, then short, growing backoffs inside the interval, then the interval sleep.
        assert sleeps[0] == 30
        assert 0 < sleeps[1] < sleeps[2] < 3600
        # No cycle with failures counted as a computation; the clean third attempt did.
        assert seen_last == [None, None, None]
        assert module._last_computation is not None
        assert module.get_health_data()["failed_computations"] == []

    @pytest.mark.asyncio
    async def test_health_reports_failures_and_no_last_computation_while_failing(self) -> None:
        from insights import insights as module

        async def mock_run_all(_client: object, _pool: object, **kwargs: object) -> dict[str, int]:
            errors = kwargs["errors"]
            assert isinstance(errors, dict)
            errors["genre_trends"] = "catalog-api unreachable"
            return {}

        async def fake_sleep(seconds: float) -> None:
            if seconds != 30 and seconds < 3000 and module._failed_computations:
                raise asyncio.CancelledError

        module._last_computation = None
        with (
            patch.object(module, "run_all_computations", side_effect=mock_run_all),
            patch("asyncio.sleep", side_effect=fake_sleep),
            pytest.raises(asyncio.CancelledError),
        ):
            await module._scheduler_loop(AsyncMock(), AsyncMock(), interval_hours=1)

        health = module.get_health_data()
        assert health["last_computation"] is None
        assert health["failed_computations"] == ["genre_trends"]


class TestFailuresAreReportedAsTheyHappen:
    @pytest.mark.asyncio
    async def test_health_lists_a_failure_while_the_pass_is_still_running(self) -> None:
        """F4: a failed computation is in health at once, not after the hour-long rarity walk."""
        from insights import insights as module

        seen_during_pass: list[list[str]] = []

        async def mock_run_all(_client: object, _pool: object, **kwargs: Any) -> dict[str, int]:
            on_outcome = kwargs["on_outcome"]
            on_outcome("artist_centrality", "catalog-api down")
            seen_during_pass.append(module.get_health_data()["failed_computations"])
            on_outcome("genre_trends", None)
            on_outcome("artist_centrality", None)
            seen_during_pass.append(module.get_health_data()["failed_computations"])
            return {}

        module._failed_computations = []
        with patch.object(module, "run_all_computations", side_effect=mock_run_all):
            await module._run_cycle(AsyncMock(), AsyncMock(), ("artist_centrality", "genre_trends"), module._now(), None, None)

        assert seen_during_pass == [["artist_centrality"], []]

    @pytest.mark.asyncio
    async def test_quick_failures_are_retried_before_rarity_starts(self) -> None:
        """F4: a ten-second catalog-api outage must not hold the quick computations behind the rarity walk."""
        from datetime import timedelta

        from insights import insights as module

        calls: list[tuple[Any, bool]] = []

        async def mock_run_all(_client: object, _pool: object, **kwargs: Any) -> dict[str, int]:
            calls.append((kwargs.get("only"), kwargs["defer_slow"]))
            if len(calls) == 1:
                kwargs["errors"]["genre_trends"] = "down"
                kwargs["deferred"].append("release_rarity")
            return {}

        async def no_sleep(_seconds: float) -> None:
            return None

        with (
            patch.object(module, "run_all_computations", side_effect=mock_run_all),
            patch("asyncio.sleep", side_effect=no_sleep),
        ):
            await module._run_cycle(AsyncMock(), AsyncMock(), module.COMPUTATION_NAMES, module._now() + timedelta(hours=1), None, None)

        assert calls == [(None, True), ({"genre_trends", "release_rarity"}, True)]

    @pytest.mark.asyncio
    async def test_rarity_is_not_held_back_once_the_quick_retries_are_spent(self) -> None:
        from datetime import timedelta

        from insights import insights as module

        defer_flags: list[bool] = []

        async def mock_run_all(_client: object, _pool: object, **kwargs: Any) -> dict[str, int]:
            defer_flags.append(kwargs["defer_slow"])
            if kwargs["defer_slow"]:
                kwargs["errors"]["genre_trends"] = "down for good"
                kwargs["deferred"].append("release_rarity")
            return {}

        async def no_sleep(_seconds: float) -> None:
            return None

        with (
            patch.object(module, "run_all_computations", side_effect=mock_run_all),
            patch("asyncio.sleep", side_effect=no_sleep),
        ):
            await module._run_cycle(AsyncMock(), AsyncMock(), module.COMPUTATION_NAMES, module._now() + timedelta(days=1), None, None)

        assert defer_flags[: module.QUICK_RETRY_LIMIT + 1] == [True] * module.QUICK_RETRY_LIMIT + [False]
