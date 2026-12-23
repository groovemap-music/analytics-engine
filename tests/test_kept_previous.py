"""A run that keeps the previous snapshot is recorded as such, not as a fresh completed run (gm-analytics-engine-ue2i).

When the producer answers with nothing a computation can write, the computation leaves the rows of
its last successful run in place. That run must be logged ``kept_previous`` (with its reason, at
warning), not ``completed``: ``/api/insights/status`` takes ``last_computed`` from the last completed
run, and a fresh time there would present the old rows as new.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from insights import computations
from insights.computations import (
    KEPT_PREVIOUS,
    KeptPrevious,
    _record_lifecycle,
    compute_and_store_anniversaries,
    compute_and_store_artist_centrality,
    compute_and_store_data_completeness,
    compute_and_store_genre_trends,
    compute_and_store_label_longevity,
    compute_and_store_rarity,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from fastapi.testclient import TestClient


def _pool() -> MagicMock:
    """A pool whose cursor records every statement, so a test can prove nothing was written."""
    cursor = AsyncMock()
    cursor.__aenter__ = AsyncMock(return_value=cursor)
    cursor.__aexit__ = AsyncMock(return_value=False)
    conn = AsyncMock()
    conn.cursor = MagicMock(return_value=cursor)
    transaction = AsyncMock()
    transaction.__aenter__ = AsyncMock(return_value=None)
    transaction.__aexit__ = AsyncMock(return_value=None)
    conn.transaction = MagicMock(return_value=transaction)
    conn.__aenter__ = AsyncMock(return_value=conn)
    conn.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.connection = MagicMock(return_value=conn)
    return pool


def _statements(pool: MagicMock) -> list[str]:
    cursor = pool.connection.return_value.cursor.return_value
    return [" ".join(str(call.args[0]).split()) for call in cursor.execute.await_args_list]


type Computation = Callable[[Any, Any], Coroutine[Any, Any, int]]

# (insight type, computation, the producer's items) for every computation fed by one `items` list.
ITEMS_COMPUTATIONS: list[tuple[str, Computation, list[dict[str, Any]]]] = [
    ("artist_centrality", compute_and_store_artist_centrality, []),
    # Rows arrive, but none has a name the table can store.
    ("artist_centrality", compute_and_store_artist_centrality, [{"artist_id": "a1", "artist_name": None, "edge_count": 3}]),
    ("genre_trends", compute_and_store_genre_trends, []),
    ("label_longevity", compute_and_store_label_longevity, []),
    ("data_completeness", compute_and_store_data_completeness, []),
    ("anniversaries", compute_and_store_anniversaries, []),
]


class TestTheLifecycle:
    @pytest.mark.asyncio
    async def test_a_kept_snapshot_is_logged_kept_previous_with_its_reason_and_counts_zero(self) -> None:
        @_record_lifecycle("genre_trends", "failed")
        async def operation(_client: Any, _pool: Any) -> int | KeptPrevious:
            return KeptPrevious("the producer returned no genre trend rows")

        with (
            patch.object(computations, "_start_computation", new=AsyncMock(return_value=7)),
            patch.object(computations, "_log_computation", new=AsyncMock()) as log,
            patch.object(computations.logger, "warning") as warning,
        ):
            rows = await operation(AsyncMock(), MagicMock())

        assert rows == 0
        assert log.await_args.args[1:3] == ("genre_trends", KEPT_PREVIOUS)
        assert log.await_args.args[4] == 0
        assert log.await_args.kwargs == {"error_message": "the producer returned no genre trend rows", "run_id": 7}
        warning.assert_called_once()
        assert warning.call_args.kwargs == {"insight_type": "genre_trends", "reason": "the producer returned no genre trend rows"}

    @pytest.mark.asyncio
    async def test_rows_written_are_still_logged_completed(self) -> None:
        @_record_lifecycle("genre_trends", "failed")
        async def operation(_client: Any, _pool: Any) -> int | KeptPrevious:
            return 4

        with (
            patch.object(computations, "_start_computation", new=AsyncMock(return_value=None)),
            patch.object(computations, "_log_computation", new=AsyncMock()) as log,
        ):
            assert await operation(AsyncMock(), MagicMock()) == 4

        assert log.await_args.args[1:3] == ("genre_trends", "completed")
        assert log.await_args.args[4] == 4


class TestAnEmptyAnswerKeepsThePreviousSnapshot:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(("insight_type", "computation", "items"), ITEMS_COMPUTATIONS, ids=lambda v: v if isinstance(v, str) else None)
    async def test_is_logged_kept_previous_and_writes_nothing(self, insight_type: str, computation: Computation, items: list[dict[str, Any]]) -> None:
        pool = _pool()
        with (
            patch.object(computations, "_fetch_from_api", new=AsyncMock(return_value=items)),
            patch.object(computations, "_start_computation", new=AsyncMock(return_value=None)),
            patch.object(computations, "_log_computation", new=AsyncMock()) as log,
            patch.object(computations.logger, "warning") as warning,
        ):
            rows = await computation(AsyncMock(), pool)

        assert rows == 0
        assert log.await_args.args[1:3] == (insight_type, KEPT_PREVIOUS)
        assert log.await_args.kwargs["error_message"]
        assert warning.call_args.kwargs["insight_type"] == insight_type
        assert _statements(pool) == []

    @pytest.mark.asyncio
    async def test_rarity_with_no_releases_is_logged_kept_previous(self) -> None:
        pool = _pool()
        with (
            patch.object(computations, "_sum_rarity_quality_counts", new=AsyncMock(return_value=({}, 0))),
            patch.object(computations, "_start_computation", new=AsyncMock(return_value=None)),
            patch.object(computations, "_log_computation", new=AsyncMock()) as log,
        ):
            assert await compute_and_store_rarity(AsyncMock(), pool) == 0

        assert log.await_args.args[1:3] == ("release_rarity", KEPT_PREVIOUS)
        assert _statements(pool) == []


class TestAnniversariesWithNoMilestone:
    @pytest.mark.asyncio
    async def test_keep_the_month_rather_than_deleting_it(self) -> None:
        """Before, the month's rows were deleted first and every row then skipped: an empty month, logged completed."""
        pool = _pool()
        off_milestone = [{"master_id": "m1", "title": "T", "artist_name": "A", "release_year": 2016}]  # 10 years, not a milestone
        with (
            patch.object(computations, "_fetch_from_api", new=AsyncMock(return_value=off_milestone)),
            patch.object(computations, "_start_computation", new=AsyncMock(return_value=None)),
            patch.object(computations, "_log_computation", new=AsyncMock()) as log,
        ):
            rows = await compute_and_store_anniversaries(AsyncMock(), pool, current_year=2026, current_month=3, milestone_years=[25])

        assert rows == 0
        assert _statements(pool) == []
        assert log.await_args.args[1:3] == ("anniversaries", KEPT_PREVIOUS)
        assert "none of the producer's 1 anniversaries for 2026-03 is a milestone" in log.await_args.kwargs["error_message"]


class TestTheStatusEndpoint:
    def test_a_kept_previous_run_reports_the_last_run_that_wrote_rows(self, test_client: TestClient, mock_pg_pool: MagicMock) -> None:
        written_at = datetime(2026, 12, 14, 16, 47, 19, tzinfo=UTC)
        kept_at = datetime(2026, 12, 14, 16, 47, 57, tzinfo=UTC)
        cursor = mock_pg_pool.connection.return_value.__aenter__.return_value.cursor.return_value.__aenter__.return_value
        latest = ("artist_centrality", KEPT_PREVIOUS, kept_at, 12, kept_at)
        # Per insight type: the latest run, then (for a run that is not completed) the last completed one.
        cursor.fetchone = AsyncMock(side_effect=[latest, (written_at,)] + [None] * 11)

        statuses = test_client.get("/api/insights/status").json()["statuses"]

        assert statuses[0] == {
            "insight_type": "artist_centrality",
            "status": KEPT_PREVIOUS,
            "last_computed": "2026-12-14T16:47:19Z",
            "duration_ms": 12,
        }


WRITTEN_AT = datetime(2026, 12, 14, 16, 47, 19, tzinfo=UTC)
WRITTEN_AT_JSON = "2026-12-14T16:47:19Z"


def _cursor(pool: MagicMock) -> AsyncMock:
    cursor: AsyncMock = pool.connection.return_value.__aenter__.return_value.cursor.return_value.__aenter__.return_value
    return cursor


class TestEveryReadCarriesComputedAt:
    """Without it a consumer cannot tell a kept snapshot from a fresh one."""

    def test_top_artists(self, test_client: TestClient, mock_pg_pool: MagicMock) -> None:
        _cursor(mock_pg_pool).fetchall = AsyncMock(return_value=[(1, "a1", "Artist", 9, WRITTEN_AT)])

        body = test_client.get("/api/insights/top-artists").json()

        assert body["computed_at"] == WRITTEN_AT_JSON
        assert body["items"] == [{"rank": 1, "artist_id": "a1", "artist_name": "Artist", "edge_count": 9}]

    def test_genre_trends_dates_even_an_unknown_genre_by_the_table_snapshot(self, test_client: TestClient, mock_pg_pool: MagicMock) -> None:
        cursor = _cursor(mock_pg_pool)
        cursor.fetchall = AsyncMock(return_value=[])
        cursor.fetchone = AsyncMock(return_value=(WRITTEN_AT,))

        body = test_client.get("/api/insights/genre-trends", params={"genre": "No Such Genre"}).json()

        assert body == {"genre": "No Such Genre", "trends": [], "peak_decade": None, "computed_at": WRITTEN_AT_JSON}
        assert "max(computed_at) FROM insights.genre_trends" in cursor.execute.await_args.args[0]

    def test_genre_trends_before_the_first_run_is_null(self, test_client: TestClient, mock_pg_pool: MagicMock) -> None:
        _cursor(mock_pg_pool).fetchone = AsyncMock(return_value=(None,))

        assert test_client.get("/api/insights/genre-trends", params={"genre": "Jazz"}).json()["computed_at"] is None

    def test_label_longevity(self, test_client: TestClient, mock_pg_pool: MagicMock) -> None:
        row = (1, "1", "Label", 1960, 2025, 66, 4200, 1960, True, False, WRITTEN_AT)
        _cursor(mock_pg_pool).fetchall = AsyncMock(return_value=[row])

        body = test_client.get("/api/insights/label-longevity").json()

        assert body["computed_at"] == WRITTEN_AT_JSON
        assert body["count"] == 1

    @pytest.mark.parametrize(
        "path", ["/api/insights/top-artists", "/api/insights/label-longevity", "/api/insights/release-rarity", "/api/insights/data-completeness"]
    )
    def test_is_null_before_the_first_run(self, test_client: TestClient, path: str) -> None:
        body = test_client.get(path).json()

        assert body["count"] == 0
        assert body["computed_at"] is None
