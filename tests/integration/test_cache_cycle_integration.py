"""A scheduler cycle against a real Valkey: a slow computation must not hide finished ones (gm-analytics-engine-3fbb).

The unit tier covers the cache with ``fakeredis`` and the cycle with an ``AsyncMock`` cache, so
nothing there shows that the generation bump the cycle makes after each computation retires the
answers a real Valkey holds. This suite runs the real path end to end: the stub catalog over
HTTP, the cycle (``insights.insights._run_cycle``) writing to PostgreSQL, the cache built the way
the service builds it at startup, and the read endpoint answering through it.

The slow computation is the rarity walk, which in production holds a cycle for about an hour.
The stub's first rarity request is held open, so the cycle sits inside it with label longevity,
which runs earlier, already stored. A read then has to see the new labels. Before
gm-analytics-engine-io5l the generation advanced only once the whole cycle ended, so that read
got the previous cycle's cached answer.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from datetime import timedelta
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import httpx
import pytest
import pytest_asyncio
from groovemap_schema.postgres import create_postgres_schema

import insights.insights as engine
from insights.config import InsightsConfig
from scripts import stub_catalog
from tests.integration.conftest import fresh_database


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from http.server import ThreadingHTTPServer

    from common import AsyncPostgreSQLPool

    from insights.cache import InsightsCache

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session"), pytest.mark.timeout(120)]

SECRET = "local-dev-only"
# How long a step may take before the test reports it stuck, rather than the timeout killing it.
WAIT_S = 30.0

# The stub's labels with the top real label renamed: what the catalog answers in the second cycle.
RENAMED = "Stub Blue Note Records (2026 reissue)"
_RENAMED_LABELS = tuple((label_id, RENAMED if label_id == "1" else name, *rest) for label_id, name, *rest in stub_catalog.LABELS)


@pytest_asyncio.fixture(loop_scope="session")
async def cycle_pool() -> AsyncIterator[AsyncPostgreSQLPool]:
    pool = await fresh_database("cache_cycle")
    try:
        assert await create_postgres_schema(pool) == 0
        yield pool
    finally:
        await pool.close()


@pytest_asyncio.fixture(loop_scope="session")
async def cache(valkey_url: str) -> AsyncIterator[InsightsCache]:
    """The cache as the service builds it at startup, on an empty Valkey."""
    config = InsightsConfig(
        api_base_url="http://unused",
        postgres_host=os.environ["POSTGRES_HOST"],
        postgres_username=os.environ["POSTGRES_USERNAME"],
        postgres_password=os.environ["POSTGRES_PASSWORD"],
        postgres_database="cache_cycle",
        valkey_url=valkey_url,
        schedule_hours=1,
    )
    client, built = await engine._initialize_cache(config)
    assert client is not None and built is not None, f"no Valkey answered at {valkey_url}"
    await client.flushdb()
    try:
        yield built
    finally:
        await built.aclose()
        await client.aclose()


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


def _held(handler: Callable[[Any, Any], dict[str, Any]], entered: threading.Event, release: threading.Event) -> Callable[[Any, Any], dict[str, Any]]:
    """Wrap a stub handler so the first request through it waits for ``release``."""

    def handle(query: Any, body: Any) -> dict[str, Any]:
        entered.set()
        if not release.wait(WAIT_S):
            raise TimeoutError("the test never released the held rarity request")
        return handler(query, body)

    return handle


async def _label_names(pool: AsyncPostgreSQLPool, cache: InsightsCache) -> list[str]:
    """Read /api/insights/label-longevity the way a request does: through the cache, then PostgreSQL."""
    with patch.object(engine, "_pool", pool), patch.object(engine, "_cache", cache):
        response = await engine.label_longevity(limit=5, include_placeholders=False)
    assert response.status_code == 200
    return [item["label_name"] for item in json.loads(bytes(response.body))["items"]]


async def _cycle(client: httpx.AsyncClient, pool: AsyncPostgreSQLPool, cache: InsightsCache) -> None:
    """One scheduler cycle of label longevity and the rarity walk, in the order the scheduler runs them."""
    await engine._run_cycle(client, pool, ("label_longevity", "release_rarity"), engine._now() + timedelta(minutes=5), None, cache)


async def test_a_finished_computation_is_served_fresh_while_a_slow_one_still_runs(
    cycle_pool: AsyncPostgreSQLPool, cache: InsightsCache, stub_server: ThreadingHTTPServer
) -> None:
    base_url = f"http://127.0.0.1:{stub_server.server_port}"
    with patch.object(engine, "_last_computation", None), patch.object(engine, "_failed_computations", []):
        async with httpx.AsyncClient(base_url=base_url, headers={"X-Internal-Secret": SECRET}, timeout=WAIT_S) as client:
            # The previous cycle, and a request that cached its answer in Valkey.
            await _cycle(client, cycle_pool, cache)
            before = await _label_names(cycle_pool, cache)
            assert before[0] == "Stub Blue Note Records"
            generation = await cache.generation()
            assert generation is not None
            assert await cache.get("insights:label-longevity:5:real", generation) is not None, "the answer was not cached in Valkey"

            entered, release = threading.Event(), threading.Event()
            held = _held(stub_catalog.HANDLERS["rarity_quality_counts"], entered, release)
            with patch.object(stub_catalog, "LABELS", _RENAMED_LABELS), patch.dict(stub_catalog.HANDLERS, {"rarity_quality_counts": held}):
                cycle = asyncio.create_task(_cycle(client, cycle_pool, cache))
                try:
                    # The cycle is inside the rarity walk, so label longevity has stored the new labels.
                    assert await asyncio.to_thread(entered.wait, WAIT_S), "the cycle never reached the rarity walk"
                    assert not cycle.done()
                    during = await _label_names(cycle_pool, cache)
                finally:
                    release.set()
                await asyncio.wait_for(cycle, WAIT_S)
        assert engine._failed_computations == []

    # Served the rows label longevity just stored, not the previous cycle's cached answer.
    assert during[0] == RENAMED
    assert during[1:] == before[1:]
    # And still served once the cycle is over, from a generation the cycle advanced.
    assert await _label_names(cycle_pool, cache) == during
    after = await cache.generation()
    assert after is not None and after > generation
