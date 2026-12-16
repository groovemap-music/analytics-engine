"""Tests for the insights scheduler loop."""

import asyncio
from collections.abc import Iterator  # noqa: TC003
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
