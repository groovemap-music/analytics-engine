"""``analytics-engine run-now`` against the real schema (gm-analytics-engine-mo5t).

Two claims the unit tests can only fake: the advisory lock really keeps two runs of one
computation apart, and running ``activity_summary`` now removes a revoked subject's counts
without waiting for the scheduler.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from common import AsyncPostgreSQLPool
from groovemap_schema.postgres import create_postgres_schema

import insights.insights as engine
from insights import run_now
from insights.computations import BUSY_MESSAGE, computation_lock, mark_interrupted_runs, run_all_computations
from tests.integration.conftest import fresh_database
from tests.integration.test_activity_consent_integration import _seed


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session"), pytest.mark.timeout(120)]


@pytest_asyncio.fixture(loop_scope="session")
async def run_now_pool() -> AsyncIterator[AsyncPostgreSQLPool]:
    pool = await fresh_database("run_now")
    try:
        assert await create_postgres_schema(pool) == 0
        yield pool
    finally:
        await pool.close()


async def test_the_lock_keeps_a_second_run_out_and_is_released_afterwards(run_now_pool: AsyncPostgreSQLPool) -> None:
    async with computation_lock(run_now_pool, "release_rarity") as first:
        assert first is True
        async with computation_lock(run_now_pool, "release_rarity") as second:
            assert second is False
        # Another computation is not held back.
        async with computation_lock(run_now_pool, "activity_summary") as other:
            assert other is True
    async with computation_lock(run_now_pool, "release_rarity") as again:
        assert again is True


async def test_run_now_reports_a_computation_the_scheduler_holds_as_busy(run_now_pool: AsyncPostgreSQLPool) -> None:
    runtime = (
        MagicMock(milestone_years=()),
        run_now_pool,
        AsyncMock(),
        MagicMock(bump_owed=False, invalidate_all=AsyncMock(return_value=True)),
        None,
    )
    with (
        patch.object(run_now, "_open_runtime", AsyncMock(return_value=runtime)),
        patch.object(run_now, "_close_runtime", AsyncMock()),
    ):
        async with computation_lock(run_now_pool, "activity_summary") as held:
            assert held
            results, errors, _warning = await run_now.run_now(("activity_summary",))
    assert results == {}
    assert errors == {"activity_summary": BUSY_MESSAGE}


async def test_run_now_of_the_activity_summary_removes_a_revoked_subjects_counts(run_now_pool: AsyncPostgreSQLPool) -> None:
    """The documented way to make a revocation take effect before the next scheduled run."""
    moment = datetime.now(UTC)
    seed = await _seed(run_now_pool, moment)
    runtime = (
        MagicMock(milestone_years=()),
        run_now_pool,
        AsyncMock(),
        MagicMock(bump_owed=False, invalidate_all=AsyncMock(return_value=True)),
        None,
    )

    async def serve() -> list[tuple[str, int, int]]:
        with patch.object(engine, "_pool", run_now_pool), patch.object(engine, "_cache", None):
            response = await engine.activity_summary(days=7)
        body = json.loads(bytes(response.body))
        return [(i["dimension_key"], i["record_count"], i["subject_count"]) for i in body["items"]]

    async def run_it() -> None:
        with (
            patch.object(run_now, "_open_runtime", AsyncMock(return_value=runtime)),
            patch.object(run_now, "_close_runtime", AsyncMock()),
        ):
            results, errors, _warning = await run_now.run_now(("activity_summary",))
        assert errors == {}
        assert "activity_summary" in results

    await run_it()
    before = await serve()
    assert ("play", 4, 2) in before

    async with run_now_pool.connection() as conn, conn.cursor() as cursor:
        await cursor.execute(
            "UPDATE activity.consent_grants SET revoked_at = NOW() WHERE user_id = ANY(%s)",
            ([seed.users["consenting"], seed.users["mixed"]],),
        )
    # Until something runs, the stored counts still hold them.
    assert await serve() == before

    await run_it()
    assert await serve() == []


async def test_a_pool_of_one_still_runs_a_computation_under_the_lock(run_now_pool: AsyncPostgreSQLPool) -> None:
    """POSTGRES_POOL_MAX_SIZE=1 is accepted: the lock must not take the only pooled connection the computation needs."""
    single = AsyncPostgreSQLPool(connection_params=run_now_pool.connection_params, max_connections=1, min_connections=1)
    await single.initialize()
    try:
        errors: dict[str, str] = {}
        results = await run_all_computations(AsyncMock(), single, only={"activity_summary"}, errors=errors, guard=partial(computation_lock, single))
    finally:
        await single.close()
    assert errors == {}
    assert "activity_summary" in results


async def test_a_restart_leaves_a_run_alone_while_its_lock_is_held(run_now_pool: AsyncPostgreSQLPool) -> None:
    """run-now in another container is live, whatever the engine's startup sweep would assume."""
    async with run_now_pool.connection() as conn:
        await conn.execute("DELETE FROM insights.computation_log")
        await conn.execute("INSERT INTO insights.computation_log (insight_type, status, started_at) VALUES ('release_rarity', 'running', NOW())")

    async def status() -> str:
        async with run_now_pool.connection() as conn:
            cursor = await conn.execute("SELECT status FROM insights.computation_log WHERE insight_type = 'release_rarity'")
            row = await cursor.fetchone()
        assert row is not None
        return str(row[0])

    async with computation_lock(run_now_pool, "release_rarity") as held:
        assert held
        assert await mark_interrupted_runs(run_now_pool) == 0
        assert await status() == "running"
    # The holder is gone (a crash drops the lock with its connection): now it is an interrupted run.
    assert await mark_interrupted_runs(run_now_pool) == 1
    assert await status() == "interrupted"
