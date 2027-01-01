"""The consent filter against the real ``activity`` schema (gm-analytics-engine-3fbb).

``tests/test_activity.py`` checks the SQL the reader builds against a ``MagicMock`` cursor, so
nothing there shows what PostgreSQL returns for it: the grant join through
``activity.user_subjects``, ``revoked_at`` and a grant that has not taken effect yet, the
write-time ``consent_purposes`` snapshot, and the window. This suite seeds one subject for each
way a row can be refused, in a database of its own with database-schema's DDL applied, and checks
the exact rows the reader admits and the exact counts the activity summary stores and serves.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx
import pytest
import pytest_asyncio
from groovemap_schema.postgres import create_postgres_schema

import insights.insights as engine
from insights.activity import MODEL_TRAINING, PRODUCT_ANALYTICS, read_events, read_impressions
from insights.computations import activity_summary_window, compute_and_store_activity_summary
from tests.integration.conftest import fresh_database


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from common import AsyncPostgreSQLPool

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session"), pytest.mark.timeout(120)]

BOTH = [PRODUCT_ANALYTICS, MODEL_TRAINING]


@pytest_asyncio.fixture(loop_scope="session")
async def activity_pool() -> AsyncIterator[AsyncPostgreSQLPool]:
    pool = await fresh_database("activity_consent")
    try:
        assert await create_postgres_schema(pool) == 0
        yield pool
    finally:
        await pool.close()


class _Seed:
    """Writes users, grants, events and impressions, remembering which event and impression ids belong to whom."""

    def __init__(self, cursor: Any, moment: datetime) -> None:
        self.cursor = cursor
        self.moment = moment
        self.events: dict[str, set[UUID]] = {}
        self.impressions: dict[str, set[UUID]] = {}
        self.users: dict[str, UUID] = {}

    async def subject(self, who: str, *grants: tuple[str, timedelta, timedelta | None]) -> UUID:
        """Create user ``who`` with a subject and ``(purpose, granted ago, revoked ago)`` grants."""
        await self.cursor.execute("INSERT INTO users (email, hashed_password) VALUES (%s, 'unused') RETURNING id", (f"{who}@example.test",))
        (user_id,) = await self.cursor.fetchone()
        self.users[who] = user_id
        for purpose, granted_ago, revoked_ago in grants:
            await self.cursor.execute(
                "INSERT INTO activity.consent_grants (user_id, purpose, granted_at, revoked_at) VALUES (%s, %s, %s, %s)",
                (user_id, purpose, self.moment - granted_ago, None if revoked_ago is None else self.moment - revoked_ago),
            )
        await self.cursor.execute("INSERT INTO activity.user_subjects (user_id) VALUES (%s) RETURNING subject_id", (user_id,))
        (subject_id,) = await self.cursor.fetchone()
        return subject_id

    async def event(self, who: str, subject_id: UUID, event_type: str, purposes: list[str], *, ago: timedelta = timedelta(minutes=5)) -> None:
        await self.cursor.execute(
            "INSERT INTO activity.events (event_type, schema_version, subject_id, occurred_at, producer, consent_purposes, idempotency_key) "
            "VALUES (%s, 1, %s, %s, 'integration-test', %s, %s) RETURNING event_id",
            (event_type, subject_id, self.moment - ago, purposes, str(uuid4())),
        )
        (event_id,) = await self.cursor.fetchone()
        self.events.setdefault(who, set()).add(event_id)

    async def impression(self, who: str, subject_id: UUID, policy_id: str, candidate_set_id: UUID, position: int, purposes: list[str]) -> None:
        await self.cursor.execute(
            "INSERT INTO activity.impressions (subject_id, surface, policy_id, candidate_set_id, position, item_id, occurred_at, consent_purposes) "
            "VALUES (%s, 'home', %s, %s, %s, %s, %s, %s) RETURNING impression_id",
            (subject_id, policy_id, candidate_set_id, position, uuid4(), self.moment - timedelta(minutes=5), purposes),
        )
        (impression_id,) = await self.cursor.fetchone()
        self.impressions.setdefault(who, set()).add(impression_id)


async def _seed(pool: AsyncPostgreSQLPool, moment: datetime) -> _Seed:
    """One subject per way a row is admitted or refused. ``moment`` is the seed's "now"."""
    long_ago, yesterday = timedelta(days=30), timedelta(days=1)
    first_set, second_set = uuid4(), uuid4()
    async with pool.connection() as conn:
        await conn.set_autocommit(True)
        async with conn.cursor() as cursor:
            seed = _Seed(cursor, moment)
            # Counted: a standing product-analytics grant and rows that carry it.
            consenting = await seed.subject("consenting", (PRODUCT_ANALYTICS, long_ago, None))
            await seed.event("consenting", consenting, "play", [PRODUCT_ANALYTICS])
            await seed.event("consenting", consenting, "play", BOTH)
            await seed.event("consenting", consenting, "search", [PRODUCT_ANALYTICS])
            await seed.impression("consenting", consenting, "policy-a", first_set, 0, [PRODUCT_ANALYTICS])
            await seed.impression("consenting", consenting, "policy-a", first_set, 1, [PRODUCT_ANALYTICS])
            # Before the seven-day window: never read.
            await seed.event("old", consenting, "play", [PRODUCT_ANALYTICS], ago=timedelta(days=8))
            # Granted, then revoked: refused going forward, though the rows' snapshots carry the purpose.
            revoked = await seed.subject("revoked", (PRODUCT_ANALYTICS, long_ago, yesterday))
            await seed.event("revoked", revoked, "play", [PRODUCT_ANALYTICS])
            await seed.impression("revoked", revoked, "policy-a", second_set, 0, [PRODUCT_ANALYTICS])
            # A grant that takes effect tomorrow does not count today.
            future = await seed.subject("future", (PRODUCT_ANALYTICS, -yesterday, None))
            await seed.event("future", future, "play", [PRODUCT_ANALYTICS])
            # Consented to model training only: not counted by product analytics, though its rows carry both.
            training = await seed.subject("training", (MODEL_TRAINING, long_ago, None))
            await seed.event("training", training, "play", BOTH)
            # Granted both now, but some rows were written under one purpose only: a read for the
            # other purpose, or for both, leaves those rows out.
            mixed = await seed.subject("mixed", (PRODUCT_ANALYTICS, long_ago, None), (MODEL_TRAINING, long_ago, None))
            await seed.event("mixed", mixed, "play", BOTH)
            await seed.event("mixed-training-write", mixed, "play", [MODEL_TRAINING])
            await seed.event("mixed-analytics-write", mixed, "play", [PRODUCT_ANALYTICS])
            await seed.impression("mixed", mixed, "policy-a", second_set, 2, BOTH)
            # A subject no user resolves to (erased): never read, whatever the row says.
            await seed.event("erased", uuid4(), "play", BOTH)
    return seed


async def _summary(pool: AsyncPostgreSQLPool) -> list[tuple[str, str, int, int, int | None]]:
    """Run the computation, then read what /api/insights/activity-summary serves."""
    async with httpx.AsyncClient() as client:
        await compute_and_store_activity_summary(client, pool)
    with patch.object(engine, "_pool", pool), patch.object(engine, "_cache", None):
        response = await engine.activity_summary(days=7)
    assert response.status_code == 200
    body = json.loads(bytes(response.body))
    return [(i["summary_date"], i["dimension_key"], i["record_count"], i["subject_count"], i["candidate_set_count"]) for i in body["items"]]


async def test_the_reader_admits_exactly_the_rows_both_consent_checks_allow(activity_pool: AsyncPostgreSQLPool) -> None:
    moment = datetime.now(UTC)
    seed = await _seed(activity_pool, moment)
    since, until = activity_summary_window(7, moment)

    async with activity_pool.connection() as conn:
        analytics = {e.event_id async for e in read_events(conn, since=since, until=until, purposes=(PRODUCT_ANALYTICS,))}
        training = {e.event_id async for e in read_events(conn, since=since, until=until, purposes=(MODEL_TRAINING,))}
        both = {e.event_id async for e in read_events(conn, since=since, until=until, purposes=BOTH)}
        shown = {i.impression_id async for i in read_impressions(conn, since=since, until=until, purposes=(PRODUCT_ANALYTICS,))}

    assert analytics == seed.events["consenting"] | seed.events["mixed"] | seed.events["mixed-analytics-write"]
    assert training == seed.events["training"] | seed.events["mixed"] | seed.events["mixed-training-write"]
    # Both purposes at once: a row must carry both, from a subject granted both.
    assert len(both) == 1
    assert both == seed.events["mixed"]
    assert shown == seed.impressions["consenting"] | seed.impressions["mixed"]


async def test_the_summary_counts_consented_activity_and_drops_a_subject_who_revokes(activity_pool: AsyncPostgreSQLPool) -> None:
    moment = datetime.now(UTC)
    seed = await _seed(activity_pool, moment)
    day = (moment - timedelta(minutes=5)).date().isoformat()

    # play: two from the consenting subject and two from the mixed one; search: one; policy-a:
    # two impressions in one candidate set and one in another.
    assert await _summary(activity_pool) == [
        (day, "play", 4, 2, None),
        (day, "search", 1, 1, None),
        (day, "policy-a", 3, 2, 2),
    ]

    async with activity_pool.connection() as conn, conn.cursor() as cursor:
        await cursor.execute("UPDATE activity.consent_grants SET revoked_at = NOW() WHERE user_id = %s", (seed.users["mixed"],))
    assert await _summary(activity_pool) == [
        (day, "play", 2, 1, None),
        (day, "search", 1, 1, None),
        (day, "policy-a", 2, 1, 1),
    ]

    # The last consenting subject revokes: the next run leaves nothing of theirs behind.
    async with activity_pool.connection() as conn, conn.cursor() as cursor:
        await cursor.execute("UPDATE activity.consent_grants SET revoked_at = NOW() WHERE user_id = %s", (seed.users["consenting"],))
    assert await _summary(activity_pool) == []


async def test_a_revocation_reaches_days_older_than_the_latest_run_and_old_rows_are_dropped(activity_pool: AsyncPostgreSQLPool) -> None:
    """F1: one event 10 days ago and one today; the run after a revocation must clear both days, and 90+ day rows must go."""
    moment = datetime.now(UTC)
    async with activity_pool.connection() as conn:
        await conn.set_autocommit(True)
        async with conn.cursor() as cursor:
            seed = _Seed(cursor, moment)
            subject = await seed.subject("veteran", (PRODUCT_ANALYTICS, timedelta(days=200), None))
            await seed.event("veteran", subject, "play", [PRODUCT_ANALYTICS], ago=timedelta(days=10))
            await seed.event("veteran", subject, "play", [PRODUCT_ANALYTICS])
            await cursor.execute(
                "INSERT INTO insights.activity_summary (summary_date, dimension, dimension_key, record_count, subject_count) "
                "VALUES (%s, 'event_type', 'play', 1, 1)",
                ((moment - timedelta(days=120)).date(),),
            )

    async with httpx.AsyncClient() as client:
        await compute_and_store_activity_summary(client, activity_pool)

    async def served() -> list[str]:
        with patch.object(engine, "_pool", activity_pool), patch.object(engine, "_cache", None):
            response = await engine.activity_summary(days=30)
        return [i["summary_date"] for i in json.loads(bytes(response.body))["items"]]

    assert len(await served()) == 2
    async with activity_pool.connection() as conn, conn.cursor() as cursor:
        await cursor.execute("SELECT count(*) FROM insights.activity_summary")
        assert (await cursor.fetchone())[0] == 2  # the 120-day-old row is gone

    async with activity_pool.connection() as conn, conn.cursor() as cursor:
        await cursor.execute("UPDATE activity.consent_grants SET revoked_at = NOW() WHERE user_id = %s", (seed.users["veteran"],))
    async with httpx.AsyncClient() as client:
        await compute_and_store_activity_summary(client, activity_pool)

    assert await served() == []


async def test_a_revocation_removes_only_that_subjects_counts_from_an_80_day_old_day(activity_pool: AsyncPostgreSQLPool) -> None:
    """Two subjects were active 80 days ago: one revokes and only that subject's counts go; then the other revokes and the table is empty."""
    moment = datetime.now(UTC)
    async with activity_pool.connection() as conn:
        await conn.set_autocommit(True)
        async with conn.cursor() as cursor:
            await cursor.execute("TRUNCATE insights.activity_summary")
            seed = _Seed(cursor, moment)
            for who in ("first", "second"):
                subject = await seed.subject(who, (PRODUCT_ANALYTICS, timedelta(days=200), None))
                await seed.event(who, subject, "play", [PRODUCT_ANALYTICS], ago=timedelta(days=80))

    async def counts() -> list[tuple[str, int, int]]:
        async with activity_pool.connection() as conn, conn.cursor() as cursor:
            await cursor.execute(
                "SELECT dimension_key, record_count, subject_count FROM insights.activity_summary "
                "WHERE dimension = 'event_type' AND summary_date = %s",
                ((moment - timedelta(days=80)).date(),),
            )
            return [tuple(row) for row in await cursor.fetchall()]

    async def revoke(who: str) -> None:
        async with activity_pool.connection() as conn, conn.cursor() as cursor:
            await cursor.execute("UPDATE activity.consent_grants SET revoked_at = NOW() WHERE user_id = %s", (seed.users[who],))
        async with httpx.AsyncClient() as client:
            await compute_and_store_activity_summary(client, activity_pool)

    async with httpx.AsyncClient() as client:
        await compute_and_store_activity_summary(client, activity_pool)
    assert await counts() == [("play", 2, 2)]

    await revoke("first")
    assert await counts() == [("play", 1, 1)]

    await revoke("second")
    assert await counts() == []
    async with activity_pool.connection() as conn, conn.cursor() as cursor:
        await cursor.execute("SELECT count(*) FROM insights.activity_summary")
        assert (await cursor.fetchone())[0] == 0
