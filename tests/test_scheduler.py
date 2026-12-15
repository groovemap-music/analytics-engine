"""Tests for the insights scheduler loop."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest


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
