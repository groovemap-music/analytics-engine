"""The README's local run, proved on a real PostgreSQL (gm-analytics-engine-srbo).

Two databases of their own in the integration container, so nothing here touches the shared,
seeded one: a blank database the engine must refuse at startup with one clear line, and one with
database-schema's own ``create_postgres_schema`` applied, which the stub catalog ``just dev-up``
serves must fill with every insight the status endpoint reports.
"""

from __future__ import annotations

import json
import os
import threading
from typing import TYPE_CHECKING
from unittest.mock import patch

import httpx
import psycopg
import pytest
import pytest_asyncio
from common import AsyncPostgreSQLPool, parse_postgres_host_port
from groovemap_schema.postgres import create_postgres_schema
from psycopg import sql

import insights.insights as engine
from insights.computations import run_all_computations
from scripts import stub_catalog


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from http.server import ThreadingHTTPServer

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session"), pytest.mark.timeout(180)]

SECRET = "local-dev-only"
COMPUTATIONS = {
    "artist_centrality",
    "genre_trends",
    "style_year_counts",
    "style_atlas",
    "style_landmarks",
    "style_cotags",
    "label_longevity",
    "anniversaries",
    "data_completeness",
    "community_enrichment",
    "release_rarity",
    "activity_summary",
}


def _params(database: str) -> dict[str, object]:
    host, port = parse_postgres_host_port(os.environ["POSTGRES_HOST"])
    return {"host": host, "port": port, "dbname": database, "user": os.environ["POSTGRES_USERNAME"], "password": os.environ["POSTGRES_PASSWORD"]}


async def _fresh_database(name: str) -> AsyncPostgreSQLPool:
    """Create ``name`` empty (dropping a leftover) and return a pool on it."""
    async with await psycopg.AsyncConnection.connect(**_params(os.environ["POSTGRES_DATABASE"]), autocommit=True) as conn:
        await conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
        await conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    pool = AsyncPostgreSQLPool(connection_params=_params(name), min_connections=1, max_connections=2, max_retries=1, health_check_interval=3600)
    await pool.initialize()
    return pool


@pytest_asyncio.fixture(loop_scope="session")
async def blank_pool() -> AsyncIterator[AsyncPostgreSQLPool]:
    pool = await _fresh_database("dev_stack_blank")
    try:
        yield pool
    finally:
        await pool.close()


@pytest_asyncio.fixture(loop_scope="session")
async def dev_pool() -> AsyncIterator[AsyncPostgreSQLPool]:
    pool = await _fresh_database("dev_stack")
    try:
        assert await create_postgres_schema(pool) == 0
        yield pool
    finally:
        await pool.close()


@pytest.fixture
def stub_server() -> Iterator[ThreadingHTTPServer]:
    server = stub_catalog.make_server("127.0.0.1", 0, secret=SECRET)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


async def test_a_database_without_the_insights_schema_is_refused_at_startup(blank_pool: AsyncPostgreSQLPool) -> None:
    with pytest.raises(
        engine.StartupError, match=r"^PostgreSQL database 'dev_stack_blank' has no insights schema: apply database-schema's create_postgres_schema"
    ):
        await engine._require_insights_schema(blank_pool, "dev_stack_blank")


async def test_the_dev_stack_fills_every_insight_the_status_endpoint_reports(dev_pool: AsyncPostgreSQLPool, stub_server: ThreadingHTTPServer) -> None:
    await engine._require_insights_schema(dev_pool, "dev_stack")  # the schema dev-up applies passes startup

    errors: dict[str, str] = {}
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{stub_server.server_port}", headers={"X-Internal-Secret": SECRET}) as client:
        results = await run_all_computations(client, dev_pool, errors=errors)

    assert errors == {}
    assert set(results) == COMPUTATIONS
    stored = {name for name, rows in results.items() if rows}
    # The stub has nothing to enrich, and a fresh database has no recent activity to summarize.
    assert stored == COMPUTATIONS - {"community_enrichment", "activity_summary"}

    with patch.object(engine, "_pool", dev_pool):
        response = await engine.computation_status()
    statuses = {row["insight_type"]: row["status"] for row in json.loads(response.body)["statuses"]}
    assert statuses == dict.fromkeys(COMPUTATIONS, "completed")


async def _latest_runs(pool: AsyncPostgreSQLPool, insight_type: str) -> list[tuple[object, ...]]:
    async with pool.connection() as conn, conn.cursor() as cursor:
        await cursor.execute(
            "SELECT status, rows_affected, error_message IS NOT NULL FROM insights.computation_log WHERE insight_type = %s ORDER BY id",
            (insight_type,),
        )
        return [tuple(row) for row in await cursor.fetchall()]


async def test_an_empty_upstream_answer_keeps_the_rows_and_says_how_old_they_are(  # gm-analytics-engine-ue2i
    dev_pool: AsyncPostgreSQLPool, stub_server: ThreadingHTTPServer
) -> None:
    """The ship-readiness evidence, replayed: a good run, then the stub answering ``{"items": []}`` for two endpoints.

    Before the fix the second run was logged ``completed`` with 0 rows, so /status showed a fresh
    ``last_computed`` (genre trends logged nothing at all) while the first run's rows were still
    served, and no response carried their age.
    """
    base_url = f"http://127.0.0.1:{stub_server.server_port}"
    async with httpx.AsyncClient(base_url=base_url, headers={"X-Internal-Secret": SECRET}) as client:
        written = await run_all_computations(client, dev_pool, only={"artist_centrality", "genre_trends"})
        assert set(written) == {"artist_centrality", "genre_trends"} and all(written.values())
        with patch.object(engine, "_pool", dev_pool), patch.object(engine, "_cache", None):
            first_status = {row["insight_type"]: row for row in json.loads((await engine.computation_status()).body)["statuses"]}
            first_artists = json.loads((await engine.top_artists(limit=100)).body)
            first_trends = json.loads((await engine.genre_trends(genre="Electronic")).body)
        assert first_artists["count"] and first_trends["trends"]
        assert first_artists["computed_at"] is not None and first_trends["computed_at"] is not None

        empty = {"items": []}
        with patch.dict(stub_catalog.HANDLERS, {"artist_centrality": lambda _q, _b: empty, "genre_trends": lambda _q, _b: empty}):
            errors: dict[str, str] = {}
            results = await run_all_computations(client, dev_pool, only={"artist_centrality", "genre_trends"}, errors=errors)
    assert errors == {}
    assert results == {"artist_centrality": 0, "genre_trends": 0}

    for insight_type in ("artist_centrality", "genre_trends"):
        # Logged, with a reason, as a run that kept the snapshot; genre trends used to log nothing at all.
        assert await _latest_runs(dev_pool, insight_type) == [("completed", written[insight_type], False), ("kept_previous", 0, True)]

    with patch.object(engine, "_pool", dev_pool), patch.object(engine, "_cache", None):
        status = {row["insight_type"]: row for row in json.loads((await engine.computation_status()).body)["statuses"]}
        artists = json.loads((await engine.top_artists(limit=100)).body)
        trends = json.loads((await engine.genre_trends(genre="Electronic")).body)
    for insight_type in ("artist_centrality", "genre_trends"):
        assert status[insight_type]["status"] == "kept_previous"
        # Still the run that wrote the rows being served, not the run that kept them.
        assert status[insight_type]["last_computed"] == first_status[insight_type]["last_computed"]
    # The first run's rows are still served, and say when they were written.
    assert artists == first_artists
    assert trends == first_trends
