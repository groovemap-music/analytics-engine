"""Fetch, transform, and persist scheduled insight computations."""

from __future__ import annotations

import asyncio
import calendar
import contextlib
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import wraps
from typing import TYPE_CHECKING, Any, Concatenate, Final, ParamSpec, cast

import httpx
import psycopg
import structlog
from psycopg.types.json import Jsonb

from insights.activity import PRODUCT_ANALYTICS, read_events, read_impressions
from insights.catalog_api_contract import (
    ANNIVERSARIES_PATH,
    ARTIST_CENTRALITY_PATH,
    COMMUNITY_ENRICHMENT_MAX_PROCESSING_SECONDS,
    COMMUNITY_ENRICHMENT_PATH,
    DATA_COMPLETENESS_PATH,
    GENRE_TRENDS_PATH,
    LABEL_LONGEVITY_PATH,
    RARITY_PAGE_MAX_PROCESSING_SECONDS,
    RARITY_PAGE_PATH,
    RARITY_QUALITY_COUNTS_MAX_PROCESSING_SECONDS,
    RARITY_QUALITY_COUNTS_PATH,
    STYLE_COTAGS_MAX_PROCESSING_SECONDS,
    STYLE_COTAGS_PATH,
    STYLE_LANDMARKS_MAX_PROCESSING_SECONDS,
    STYLE_LANDMARKS_PATH,
    STYLE_YEAR_COUNTS_MAX_PROCESSING_SECONDS,
    STYLE_YEAR_COUNTS_PATH,
)
from insights.errors import describe_exception
from insights.models import ReleaseRarity
from insights.style_atlas import Sector, build_layout, hull_check, movement, style_positions
from insights.style_lifecycle import last_complete_year, style_lifecycles
from insights.telemetry import computation_span, record_computation


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Collection, Coroutine, Iterable
    from contextlib import AbstractAsyncContextManager
    from datetime import date
    from uuid import UUID

    from insights.cache import InsightsCache


logger = structlog.get_logger(__name__)
P = ParamSpec("P")


# ── Per-endpoint HTTP timeouts ──────────────────────────────────────────────
#
# Every /api/internal/insights/* endpoint runs an uncached full-scan computation
# on a cold cache, so a single scalar timeout for the whole client is wrong in
# both directions: passing ``timeout=300.0`` also gives *connect* 300 seconds
# (a dead API should fail in seconds), while 300s of *read* is far under the
# documented worst-case latency of the heavy endpoints. Production saw
# data_completeness fail once with ReadTimeout and community_enrichment fail
# four times for the same reason.
#
# Split the budget: a short connect/write/pool timeout, and a per-endpoint read
# timeout with generous headroom over the worst observed cold-cache latency.
#
#   endpoint              worst observed cold-cache cost          read budget
#   --------------------  --------------------------------------  -----------
#   data-completeness     ~400s releases seq scan (>600s on bad         1800s
#                         days); API caches the result for 6h
#   community-enrichment  API-published bounded processing time plus    1800s
#                         20% transport/storage headroom
#   rarity pages          API-published bounded processing time plus     360s
#                         20% transport headroom; a walk is many of these
#   style-year-counts     API-published bounded processing time x 3      900s
#                         (a scan of every release-style tag)
#   style-landmarks       API-published bounded processing time x 3      900s
#                         (ranks every style-master pair)
#   style-cotags          API-published bounded processing time x 3      900s
#                         (counts every style-style pair)
#   everything else       full-graph Neo4j aggregations                  900s
_CONNECT_TIMEOUT_SECONDS = 10.0
_WRITE_TIMEOUT_SECONDS = 30.0
_POOL_TIMEOUT_SECONDS = 60.0
DEFAULT_READ_TIMEOUT_SECONDS = 900.0

# A genre is a style's parent when it covers at least this share of the style's releases.
STYLE_PARENT_MIN_SHARE: Final = 0.20

# The table's rank CHECK (1..25) and the producer contract's per-style cap.
STYLE_LANDMARK_MAX_RANK: Final = 25
# insights.style_landmark_masters.title is NOT NULL, but a master can have no title. The empty string
# stands for "no title" rather than display copy, so the UI chooses how to word its absence.
STYLE_LANDMARK_MISSING_TITLE: Final = ""

# The same cap for insights.style_cotags.
STYLE_COTAG_MAX_RANK: Final = 25

ENDPOINT_READ_TIMEOUTS: dict[str, float] = {
    DATA_COMPLETENESS_PATH: 1800.0,
    COMMUNITY_ENRICHMENT_PATH: COMMUNITY_ENRICHMENT_MAX_PROCESSING_SECONDS * 1.2,
    RARITY_QUALITY_COUNTS_PATH: RARITY_QUALITY_COUNTS_MAX_PROCESSING_SECONDS * 1.2,
    RARITY_PAGE_PATH: RARITY_PAGE_MAX_PROCESSING_SECONDS * 1.2,
    STYLE_YEAR_COUNTS_PATH: STYLE_YEAR_COUNTS_MAX_PROCESSING_SECONDS * 3.0,
    STYLE_LANDMARKS_PATH: STYLE_LANDMARKS_MAX_PROCESSING_SECONDS * 3.0,
    STYLE_COTAGS_PATH: STYLE_COTAGS_MAX_PROCESSING_SECONDS * 3.0,
}


def endpoint_timeout(path: str | None = None) -> httpx.Timeout:
    """Return the ``httpx.Timeout`` to use for an internal computation endpoint.

    Args:
        path: The API path being requested. ``None`` yields the default budget,
            which is what the shared client is constructed with.

    Returns:
        A timeout with a short connect/write/pool budget and a read budget sized
        for that endpoint's worst-case cold-cache latency.
    """
    read = ENDPOINT_READ_TIMEOUTS.get(path or "", DEFAULT_READ_TIMEOUT_SECONDS)
    return httpx.Timeout(
        connect=_CONNECT_TIMEOUT_SECONDS,
        read=read,
        write=_WRITE_TIMEOUT_SECONDS,
        pool=_POOL_TIMEOUT_SECONDS,
    )


async def _start_computation(pool: Any, insight_type: str, started_at: datetime) -> int | None:
    """Record that a run began, in its own statement and connection checkout.

    The row is written and committed before the computation does any work and outside the
    computation's own transaction, so neither a rollback nor a killed process can erase it. A run
    that never reaches :func:`_log_computation` leaves this ``running`` row behind, which is what
    makes an interrupted run visible. Returns ``None`` when the row could not be written: the run
    then logs once, at its end, as it did before, and is not blocked by a failing log.
    """
    try:
        async with pool.connection() as conn, conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute(
                "INSERT INTO insights.computation_log (insight_type, status, started_at) VALUES (%s, 'running', %s) RETURNING id",
                (insight_type, started_at),
            )
            row = await cursor.fetchone()
    except Exception as error:
        logger.warning("⚠️ Failed to record computation start", insight_type=insight_type, error=describe_exception(error))
        return None
    run_id = row[0] if row else None
    return run_id if isinstance(run_id, int) else None


async def _log_computation(
    pool: Any,
    insight_type: str,
    status: str,
    started_at: datetime,
    rows_affected: int = 0,
    error_message: str | None = None,
    run_id: int | None = None,
) -> None:
    """Write a computation log entry, finishing the ``running`` row ``run_id`` names when there is one."""
    completed_at = datetime.now(UTC)
    duration_ms = int((completed_at - started_at).total_seconds() * 1000)
    async with pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        if run_id is not None:
            await cursor.execute(
                """
                UPDATE insights.computation_log
                SET status = %s, completed_at = %s, rows_affected = %s, duration_ms = %s, error_message = %s
                WHERE id = %s
                """,
                (status, completed_at, rows_affected, duration_ms, error_message, run_id),
            )
            if cursor.rowcount:
                return
            # The row is gone (or was never this run's): log the outcome as a new row, as a run
            # with no start row does.
        await cursor.execute(
            """
            INSERT INTO insights.computation_log
                (insight_type, status, started_at, completed_at, rows_affected, duration_ms, error_message)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (insight_type, status, started_at, completed_at, rows_affected, duration_ms, error_message),
        )


async def mark_interrupted_runs(pool: Any) -> int:
    """Close every run still marked ``running`` as ``interrupted``, unless a live process holds its lock; returns how many.

    Called once at startup, before the scheduler starts. A ``running`` row is the mark of a run
    whose process is gone, with one exception: ``analytics-engine run-now`` may be running in
    another container, and it holds the computation's lock (see :func:`computation_lock`) for as
    long as it runs. Such a row is left alone; the lock is the proof of life. SIGKILL, an OOM kill
    and a power loss all run no code and drop the lock with the connection, so this sweep is how
    those runs become visible, as soon as the engine is back. SIGTERM is closed by the wrapper itself.
    """
    async with pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        await cursor.execute(
            """
            UPDATE insights.computation_log
            SET status = 'interrupted', completed_at = NOW(),
                duration_ms = (EXTRACT(EPOCH FROM (NOW() - started_at)) * 1000)::bigint,
                error_message = 'the engine stopped before this run finished'
            WHERE status = 'running'
              AND pg_try_advisory_xact_lock(%s, hashtext(insight_type))
            """,
            (COMPUTATION_LOCK_CLASS,),
        )
        count = int(cursor.rowcount or 0)
    if count:
        logger.warning("⚠️ Marked runs from a previous process as interrupted", count=count)
    return count


# The computation_log status of a run that wrote nothing and left the previous snapshot in place.
# It is not "completed": /api/insights/status takes last_computed from the last completed run, and
# that must stay the run that wrote the rows still being served.
KEPT_PREVIOUS: Final = "kept_previous"


@dataclass(frozen=True)
class KeptPrevious:
    """What a computation returns instead of a row count when it keeps the previous snapshot.

    The producer answered, but with nothing this computation can write (no items, or a result
    missing a part it needs), so the stored rows from the last successful run stay as they are.
    ``reason`` says why; it is logged at warning and kept in the run's ``error_message``. An
    ``expected`` keep (the work is already done and nothing changed) is logged at info instead.
    """

    reason: str
    expected: bool = False


type _Operation[**Q] = Callable[Concatenate[httpx.AsyncClient, Any, Q], Coroutine[Any, Any, int | KeptPrevious]]
type _Recorded[**Q] = Callable[Concatenate[httpx.AsyncClient, Any, Q], Coroutine[Any, Any, int]]


def _record_lifecycle(insight_type: str, failure_message: str) -> Callable[[_Operation[P]], _Recorded[P]]:
    """Keep persistence and error reporting consistent across computations.

    The wrapped computation returns the rows it wrote, which the run records as ``completed``, or a
    :class:`KeptPrevious`, which it records as ``kept_previous`` with 0 rows and logs at warning.
    Either way the caller gets a row count: 0 for a kept snapshot.
    """

    def decorate(operation: _Operation[P]) -> _Recorded[P]:
        @wraps(operation)
        async def wrapped(client: httpx.AsyncClient, pool: Any, *args: P.args, **kwargs: P.kwargs) -> int:
            started_at = datetime.now(UTC)
            run_id = await _start_computation(pool, insight_type, started_at)
            try:
                outcome = await operation(client, pool, *args, **kwargs)
                if isinstance(outcome, KeptPrevious):
                    if outcome.expected:
                        logger.info("📊 Nothing changed — keeping the stored snapshot", insight_type=insight_type, reason=outcome.reason)
                    else:
                        logger.warning("⚠️ Nothing to store — keeping the previous snapshot", insight_type=insight_type, reason=outcome.reason)
                    await _log_computation(pool, insight_type, KEPT_PREVIOUS, started_at, 0, error_message=outcome.reason, run_id=run_id)
                    return 0
                await _log_computation(pool, insight_type, "completed", started_at, outcome, run_id=run_id)
                return outcome
            except Exception as error:
                description = describe_exception(error)
                logger.error(failure_message, error=description)
                try:
                    await _log_computation(pool, insight_type, "failed", started_at, error_message=description, run_id=run_id)
                except Exception as log_error:
                    logger.warning("⚠️ Failed to log computation error", error=describe_exception(log_error))
                raise
            except asyncio.CancelledError:
                # SIGTERM reaches a running computation as a cancellation. Finish the row before
                # letting it propagate, shielded so the cancellation cannot cut the write short.
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await asyncio.shield(
                        _log_computation(pool, insight_type, "interrupted", started_at, error_message="cancelled before it finished", run_id=run_id)
                    )
                raise

        return wrapped

    return decorate


async def _get_json(
    client: httpx.AsyncClient,
    path: str,
    params: dict[str, Any] | None = None,
    timeout: httpx.Timeout | float | None = None,
) -> dict[str, Any]:
    """GET a computation endpoint and return its JSON body.

    Unless ``timeout`` is given explicitly, the per-endpoint budget from
    :func:`endpoint_timeout` is applied — never the client's scalar default.
    """
    kwargs: dict[str, Any] = {}
    if params:
        kwargs["params"] = params
    kwargs["timeout"] = endpoint_timeout(path) if timeout is None else timeout
    response = await client.get(path, **kwargs)
    response.raise_for_status()
    data: dict[str, Any] = response.json()
    return data


async def _fetch_from_api(
    client: httpx.AsyncClient,
    path: str,
    params: dict[str, Any] | None = None,
    timeout: httpx.Timeout | float | None = None,
) -> list[dict[str, Any]]:
    """Fetch the ``items`` list of a computation endpoint from the API service."""
    data = await _get_json(client, path, params, timeout)
    items: list[dict[str, Any]] = data.get("items", [])
    return items


# How many rows each ranking stores, and so the most its read endpoint can ever serve. The endpoints'
# ``limit`` maximum is these constants, so a caller is never offered rows that were not stored.
TOP_ARTISTS_STORED = 100
LABEL_LONGEVITY_STORED = 50
# Spare rows fetched beyond TOP_ARTISTS_STORED, so artists dropped for having no name do not leave the
# stored ranking short of its size.
ARTIST_CENTRALITY_SPARE_ROWS = 25


@_record_lifecycle("artist_centrality", "❌ Artist centrality computation failed")
async def compute_and_store_artist_centrality(client: httpx.AsyncClient, pool: Any, limit: int = TOP_ARTISTS_STORED) -> int | KeptPrevious:
    """Compute artist centrality and store the top ``limit`` named artists, keeping the previous snapshot when there are none."""
    results = await _fetch_from_api(client, ARTIST_CENTRALITY_PATH, {"limit": limit + ARTIST_CENTRALITY_SPARE_ROWS})
    if not results:
        return KeptPrevious("the producer returned no artist centrality rows")

    named = [row for row in results if row.get("artist_name")]
    if not named:
        return KeptPrevious(f"none of the producer's {len(results)} artist centrality rows has an artist name")
    results = named[:limit]

    async with pool.connection() as conn:
        await conn.set_autocommit(False)
        async with conn.transaction(), conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute("DELETE FROM insights.artist_centrality")
            for rank, row in enumerate(results, 1):
                await cursor.execute(
                    """
                        INSERT INTO insights.artist_centrality (rank, artist_id, artist_name, edge_count)
                        VALUES (%s, %s, %s, %s)
                        """,
                    (rank, row["artist_id"], row["artist_name"], row["edge_count"]),
                )
    logger.info("💾 Artist centrality stored", count=len(results))
    return len(results)


@_record_lifecycle("genre_trends", "❌ Genre trends computation failed")
async def compute_and_store_genre_trends(client: httpx.AsyncClient, pool: Any) -> int | KeptPrevious:
    """Compute genre trends and store results, keeping the previous snapshot when there are none."""
    results = await _fetch_from_api(client, GENRE_TRENDS_PATH)
    if not results:
        return KeptPrevious("the producer returned no genre trend rows")

    async with pool.connection() as conn:
        await conn.set_autocommit(False)
        async with conn.transaction(), conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute("DELETE FROM insights.genre_trends")
            for row in results:
                await cursor.execute(
                    """
                        INSERT INTO insights.genre_trends (genre, decade, release_count)
                        VALUES (%s, %s, %s)
                        """,
                    (row["genre"], row["decade"], row["release_count"]),
                )
    logger.info("💾 Genre trends stored", count=len(results))
    return len(results)


def _style_parent_rows(shares: Iterable[dict[str, Any]]) -> list[tuple[str, str, float, bool]]:
    """Reduce raw producer shares to the parents worth keeping, one of them dominant.

    The producer publishes every genre that co-occurs with a style and applies no floor; the
    parent threshold is this consumer's. A style keeps each genre at ``share >=
    STYLE_PARENT_MIN_SHARE`` and marks exactly one of those dominant: the highest share, with
    ties broken by genre name so a re-run over the same data picks the same parent. A style
    whose every share is under the threshold has no parent and writes no row.
    """
    by_style: dict[str, list[tuple[str, float]]] = {}
    for row in shares:
        share = float(row["share"])
        if share >= STYLE_PARENT_MIN_SHARE:
            by_style.setdefault(row["style"], []).append((row["genre"], share))

    rows: list[tuple[str, str, float, bool]] = []
    for style, parents in sorted(by_style.items()):
        dominant_genre = min(parents, key=lambda parent: (-parent[1], parent[0]))[0]
        rows.extend((style, genre, share, genre == dominant_genre) for genre, share in sorted(parents))
    return rows


@_record_lifecycle("style_year_counts", "❌ Style year counts computation failed")
async def compute_and_store_style_year_counts(client: httpx.AsyncClient, pool: Any) -> int | KeptPrevious:
    """Compute per-style and per-genre release counts by year and each style's parent genres, and store them.

    One producer read feeds ``insights.style_year_counts``, ``insights.style_parents`` and
    ``insights.genre_year_counts``, replaced together in a single transaction so a reader never
    sees counts from one snapshot beside parents or genre years from another. The genre years
    date each genre's 25-release emergence, which the atlas read compares with its styles'.

    A producer result missing any of the three parts is treated as empty and leaves the previous
    snapshot intact: with real catalog data every style that has dated releases also has genre
    co-occurrences, and every genre tag implies dated genre releases, so a lone part is an
    incomplete read, and writing it would wipe the other tables' good rows.

    Returns:
        The number of rows written across both tables.
    """
    data = await _get_json(client, STYLE_YEAR_COUNTS_PATH)
    style_years: list[dict[str, Any]] = data.get("style_years", [])
    style_parents: list[dict[str, Any]] = data.get("style_parents", [])
    genre_years: list[dict[str, Any]] = data.get("genre_years", [])
    if not style_years or not style_parents or not genre_years:
        return KeptPrevious(
            "the producer's style year counts are missing a part "
            f"(style_years={len(style_years)}, style_parents={len(style_parents)}, genre_years={len(genre_years)})"
        )

    year_rows = [(row["style"], row["year"], row["release_count"], row["master_count"]) for row in style_years]
    parent_rows = _style_parent_rows(style_parents)
    genre_year_rows = [(row["genre"], row["year"], row["release_count"]) for row in genre_years]

    async with pool.connection() as conn:
        await conn.set_autocommit(False)
        async with conn.transaction(), conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute("DELETE FROM insights.style_year_counts")
            await cursor.execute("DELETE FROM insights.style_parents")
            await cursor.execute("DELETE FROM insights.genre_year_counts")
            await cursor.executemany(
                """
                INSERT INTO insights.style_year_counts (style, year, release_count, master_count)
                VALUES (%s, %s, %s, %s)
                """,
                year_rows,
            )
            await cursor.executemany(
                """
                INSERT INTO insights.genre_year_counts (genre, year, release_count)
                VALUES (%s, %s, %s)
                """,
                genre_year_rows,
            )
            if parent_rows:
                await cursor.executemany(
                    """
                    INSERT INTO insights.style_parents (style, genre, share, is_dominant)
                    VALUES (%s, %s, %s, %s)
                    """,
                    parent_rows,
                )
    logger.info("💾 Style year counts stored", style_years=len(year_rows), style_parents=len(parent_rows), genre_years=len(genre_year_rows))
    return len(year_rows) + len(parent_rows) + len(genre_year_rows)


# One writer per month: the lock serialises concurrent runs, and the in-transaction re-check
# turns the loser into a no-op instead of a second, interleaved layout.
_STYLE_ATLAS_LOCK_SQL: Final = "SELECT pg_advisory_xact_lock(hashtext('insights.style_atlas'))"
_STYLE_ATLAS_MONTH_EXISTS_SQL: Final = "SELECT 1 FROM insights.genre_atlas_sectors WHERE month = %s LIMIT 1"
# A style the year-count step stored a parent for that the month's layout has no node for. A few
# are new styles (a reload added them mid-month); a share of the stored styles means the layout
# was drawn from a partial read.
_STYLE_ATLAS_MISSING_STYLES_SQL: Final = """
    SELECT count(*) FROM (
        SELECT style FROM insights.style_parents
        EXCEPT
        SELECT style FROM insights.style_atlas_layout WHERE month = %s AND node_kind = 'style'
    ) AS missing
"""
_STYLE_ATLAS_STORED_STYLES_SQL: Final = "SELECT count(DISTINCT style) FROM insights.style_parents"
_STYLE_ATLAS_DELETE_SECTORS_SQL: Final = "DELETE FROM insights.genre_atlas_sectors WHERE month = %s"
_STYLE_ATLAS_DELETE_NODES_SQL: Final = "DELETE FROM insights.style_atlas_layout WHERE month = %s"
# The month is laid out again when this share of the stored styles, or more, has no node. Below it the
# missing styles are new ones a mid-month reload added: the map holds still and they appear next month.
_STYLE_ATLAS_PARTIAL_SHARE: Final = 0.05
# A read with fewer styles than this share of the stored counts or last month's map is refused.
_STYLE_ATLAS_MIN_READ_SHARE: Final = 0.5
_STYLE_ATLAS_PINNED_SECTORS_SQL: Final = """
    SELECT month, genre, ring_order, sector_start, sector_end, x, y
    FROM insights.genre_atlas_sectors
    WHERE month = (SELECT max(month) FROM insights.genre_atlas_sectors WHERE month < %s)
    ORDER BY ring_order
"""
_STYLE_ATLAS_PREVIOUS_STYLES_SQL: Final = "SELECT style, x, y FROM insights.style_atlas_layout WHERE month = %s AND node_kind = 'style'"


def atlas_month(now: datetime | None = None) -> date:
    """The first day of the UTC month a run at ``now`` lays out."""
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    return moment.date().replace(day=1)


async def _atlas_month_gap(cursor: Any, month: date) -> tuple[int, int, bool]:
    """Count the stored styles the month's layout has no node for.

    Returns ``(missing, stored, partial)``. ``partial`` is true when ``missing`` is at least
    :data:`_STYLE_ATLAS_PARTIAL_SHARE` of ``stored``: that many absent styles means the layout
    was drawn from a partial read. A smaller gap is new styles, which the month's map ignores.
    """
    await cursor.execute(_STYLE_ATLAS_MISSING_STYLES_SQL, (month,))
    missing = int((await cursor.fetchone())[0])
    await cursor.execute(_STYLE_ATLAS_STORED_STYLES_SQL)
    stored = int((await cursor.fetchone())[0])
    return missing, stored, missing > 0 and missing >= stored * _STYLE_ATLAS_PARTIAL_SHARE


@_record_lifecycle("style_atlas", "❌ Style atlas computation failed")
async def compute_and_store_style_atlas(client: httpx.AsyncClient, pool: Any, now: datetime | None = None) -> int | KeptPrevious:
    """Lay out the month's Genre Atlas and store its sectors and nodes, once per month.

    A month that already has ``insights.genre_atlas_sectors`` rows is left alone, before any
    producer read: the layout is the month's frame, so a daily run never moves it. The run is
    recorded ``kept_previous`` (not ``completed``), because nothing was computed. The one
    exception is a month drawn from a partial read: when 5% or more of the styles in
    ``insights.style_parents`` have no node, it is laid out again and replaces its rows. Fewer
    missing styles are new ones a mid-month reload added (the threshold is a share, not zero,
    for that reason); the map keeps holding still, the count goes in the reason, and they
    appear next month. Otherwise the ring order and sector frames are pinned to the latest earlier month's rows (see
    :mod:`insights.style_atlas`), and both tables are written in one transaction.

    A read with fewer than half the styles the database already knows (stored parents, or last
    month's map) is refused the same way, so a partial read cannot replace a good map.

    The layout reads the producer's style-year-counts response itself, not the stored
    ``insights.style_parents``. The lean between ring neighbours and the ring's genre overlap
    need the raw shares under the 0.20 parent threshold, which that table does not keep. The
    parents are reduced with the same rule as the stored table, so hulls match it. Emergence
    is the 25-release year from the same response's release-year counts
    (:mod:`insights.style_lifecycle`).

    Returns:
        The number of rows written across both tables, or :class:`KeptPrevious` when the month's
        layout is already complete or the read is too small to lay out.
    """
    month = atlas_month(now)
    async with pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        await cursor.execute(_STYLE_ATLAS_MONTH_EXISTS_SQL, (month,))
        laid_out = await cursor.fetchone() is not None
        missing, stored_styles, partial = await _atlas_month_gap(cursor, month)
        if laid_out and not partial:
            return KeptPrevious(
                f"{month.isoformat()} is already laid out; {missing} of {stored_styles} stored styles are new and have no node until next month",
                expected=True,
            )
        if laid_out:
            logger.warning(
                "⚠️ Style atlas month lacks stored styles — laying it out again", month=month.isoformat(), missing=missing, stored=stored_styles
            )
        await cursor.execute(_STYLE_ATLAS_PINNED_SECTORS_SQL, (month,))
        pinned_rows = await cursor.fetchall()
        previous_positions: dict[str, tuple[float, float]] = {}
        if pinned_rows:
            await cursor.execute(_STYLE_ATLAS_PREVIOUS_STYLES_SQL, (pinned_rows[0][0],))
            previous_positions = {style: (x, y) for style, x, y in await cursor.fetchall()}

    data = await _get_json(client, STYLE_YEAR_COUNTS_PATH)
    style_years: list[dict[str, Any]] = data.get("style_years", [])
    style_shares: list[dict[str, Any]] = data.get("style_parents", [])
    if not style_years or not style_shares:
        return KeptPrevious(
            f"the style atlas input is missing a half (style_years={len(style_years)}, style_parents={len(style_shares)}); "
            f"{month.isoformat()} is not laid out"
        )

    known_styles = max(stored_styles, len(previous_positions))
    read_styles = len({row["style"] for row in style_shares})
    if read_styles < known_styles * _STYLE_ATLAS_MIN_READ_SHARE:
        return KeptPrevious(
            f"the style atlas read has {read_styles} styles but {known_styles} are already known (stored or in the previous map); "
            f"{month.isoformat()} is not laid out from a partial read"
        )

    pinned = [Sector(genre, ring_order, start, end, x, y) for _month, genre, ring_order, start, end, x, y in pinned_rows]
    shares: dict[str, dict[str, float]] = {}
    for row in style_shares:
        shares.setdefault(row["style"], {})[row["genre"]] = float(row["share"])
    parents = _style_parent_rows(style_shares)
    lifecycles = style_lifecycles(((row["style"], row["year"], row["release_count"]) for row in style_years), last_complete_year(month))
    layout = build_layout(shares, parents, lifecycles.emergence_years(), pinned)

    hulls = hull_check(layout.nodes, parents)
    moved = movement(previous_positions, style_positions(layout.nodes))
    log = logger.warning if hulls.intruding_nodes or hulls.omitted_pairs else logger.info
    log(
        "📐 Style atlas laid out",
        month=month.isoformat(),
        ring_pinned=layout.ring_pinned,
        frames_pinned=layout.frames_pinned,
        intruding_nodes=hulls.intruding_nodes,
        omitted_parent_pairs=hulls.omitted_pairs,
        p95_movement_nn=None if moved is None else round(moved.p95_nn, 3),
        share_moving_over_1nn=None if moved is None else round(moved.share_over_1nn, 4),
    )

    sector_rows = [(month, s.genre, s.ring_order, s.start, s.end, s.x, s.y) for s in layout.sectors]
    node_rows = [(month, n.kind, n.style, n.genre, n.x, n.y) for n in layout.nodes]
    async with pool.connection() as conn:
        await conn.set_autocommit(False)
        async with conn.transaction(), conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute(_STYLE_ATLAS_LOCK_SQL)
            await cursor.execute(_STYLE_ATLAS_MONTH_EXISTS_SQL, (month,))
            if await cursor.fetchone() is not None:
                if not (await _atlas_month_gap(cursor, month))[2]:
                    logger.info("📊 Style atlas written by a concurrent run — leaving it", month=month.isoformat())
                    return 0
                await cursor.execute(_STYLE_ATLAS_DELETE_NODES_SQL, (month,))
                await cursor.execute(_STYLE_ATLAS_DELETE_SECTORS_SQL, (month,))
            await cursor.executemany(
                """
                INSERT INTO insights.genre_atlas_sectors (month, genre, ring_order, sector_start, sector_end, x, y)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                sector_rows,
            )
            if node_rows:
                await cursor.executemany(
                    """
                    INSERT INTO insights.style_atlas_layout (month, node_kind, style, genre, x, y)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    node_rows,
                )
    logger.info("💾 Style atlas stored", month=month.isoformat(), sectors=len(sector_rows), nodes=len(node_rows))
    return len(sector_rows) + len(node_rows)


def _style_landmark_rows(landmarks: Iterable[dict[str, Any]]) -> list[tuple[str, str, str, int | None, int, int]]:
    """Rank the producer's landmark masters 1 to 25 within each style, in the producer's order.

    The producer returns each style's masters by release count descending, then master id, so
    the rank is the position within the style. A master with no title is stored with
    :data:`STYLE_LANDMARK_MISSING_TITLE`, because the table's ``title`` is NOT NULL. A style
    over the cap, which the contract rules out, keeps its first 25 so the rank CHECK holds.
    """
    by_style: dict[str, list[dict[str, Any]]] = {}
    for row in landmarks:
        by_style.setdefault(row["style"], []).append(row)

    rows: list[tuple[str, str, str, int | None, int, int]] = []
    for style, masters in by_style.items():
        if len(masters) > STYLE_LANDMARK_MAX_RANK:
            logger.warning("⚠️ Style landmarks over the per-style cap — keeping the first 25", style=style, masters=len(masters))
        rows.extend(
            (style, row["master_id"], row["title"] or STYLE_LANDMARK_MISSING_TITLE, row["year"], row["release_count"], rank)
            for rank, row in enumerate(masters[:STYLE_LANDMARK_MAX_RANK], 1)
        )
    return rows


@_record_lifecycle("style_landmarks", "❌ Style landmarks computation failed")
async def compute_and_store_style_landmarks(client: httpx.AsyncClient, pool: Any) -> int | KeptPrevious:
    """Fetch each style's landmark masters and replace ``insights.style_landmark_masters`` with them.

    The delete and the inserts share one transaction, so a reader never sees a half-replaced
    table. An empty producer result keeps the previous snapshot: the catalogue always has
    mastered releases, so nothing at all means an incomplete read, and writing it would wipe the
    last good rows.

    Returns:
        The number of rows written, or :class:`KeptPrevious` when the previous snapshot is kept.
    """
    data = await _get_json(client, STYLE_LANDMARKS_PATH)
    landmarks: list[dict[str, Any]] = data.get("landmarks", [])
    if not landmarks:
        return KeptPrevious("the producer returned no style landmarks")

    rows = _style_landmark_rows(landmarks)
    async with pool.connection() as conn:
        await conn.set_autocommit(False)
        async with conn.transaction(), conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute("DELETE FROM insights.style_landmark_masters")
            await cursor.executemany(
                """
                INSERT INTO insights.style_landmark_masters (style, master_id, title, year, release_count, rank)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                rows,
            )
    logger.info("💾 Style landmarks stored", count=len(rows), styles=len({row[0] for row in rows}))
    return len(rows)


def _style_cotag_rows(cotags: Iterable[dict[str, Any]]) -> list[tuple[str, str, int, int]]:
    """Rank the producer's co-tag pairs 1 to 25 within each style, in the producer's order.

    The producer returns each style's co-tags by shared release count descending, then name, so
    the rank is the position within the style. Each pair appears under both of its styles and the
    producer never pairs a style with itself, which the table's ``style <> other`` CHECK also
    enforces: a violation fails the computation and keeps the previous snapshot. A style over the
    cap, which the contract rules out, keeps its first 25 so the rank CHECK holds.
    """
    by_style: dict[str, list[dict[str, Any]]] = {}
    for row in cotags:
        by_style.setdefault(row["style"], []).append(row)

    rows: list[tuple[str, str, int, int]] = []
    for style, others in by_style.items():
        if len(others) > STYLE_COTAG_MAX_RANK:
            logger.warning("⚠️ Style co-tags over the per-style cap — keeping the first 25", style=style, cotags=len(others))
        rows.extend((style, row["other"], row["release_count"], rank) for rank, row in enumerate(others[:STYLE_COTAG_MAX_RANK], 1))
    return rows


@_record_lifecycle("style_cotags", "❌ Style co-tags computation failed")
async def compute_and_store_style_cotags(client: httpx.AsyncClient, pool: Any) -> int | KeptPrevious:
    """Fetch each style's top co-tags and replace ``insights.style_cotags`` with them.

    The delete and the inserts share one transaction, so a reader never sees a half-replaced
    table. An empty producer result keeps the previous snapshot: the catalogue always has
    releases that carry several styles, so nothing at all means an incomplete read, and writing
    it would wipe the last good rows.

    Returns:
        The number of rows written, or :class:`KeptPrevious` when the previous snapshot is kept.
    """
    data = await _get_json(client, STYLE_COTAGS_PATH)
    cotags: list[dict[str, Any]] = data.get("cotags", [])
    if not cotags:
        return KeptPrevious("the producer returned no style co-tags")

    rows = _style_cotag_rows(cotags)
    async with pool.connection() as conn:
        await conn.set_autocommit(False)
        async with conn.transaction(), conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute("DELETE FROM insights.style_cotags")
            await cursor.executemany(
                """
                INSERT INTO insights.style_cotags (style, other, release_count, rank)
                VALUES (%s, %s, %s, %s)
                """,
                rows,
            )
    logger.info("💾 Style co-tags stored", count=len(rows), styles=len({row[0] for row in rows}))
    return len(rows)


def _label_longevity_ranks(results: list[dict[str, Any]]) -> list[int]:
    """Return the stored ``rank`` of each label longevity row, in response order.

    ``rank`` is the table's primary key and a real label's public rank, so a placeholder (a Discogs
    entry such as Not On Label, flagged ``is_placeholder``) must not take a real label's place. Real
    labels keep ``1..N`` by their position among the real rows; placeholders are stored from ``N + 1``
    on, in the order the API ranked them.
    """
    real_count = sum(1 for row in results if not row.get("is_placeholder", False))
    real_rank = 0
    placeholder_rank = real_count
    ranks: list[int] = []
    for row in results:
        if row.get("is_placeholder", False):
            placeholder_rank += 1
            ranks.append(placeholder_rank)
        else:
            real_rank += 1
            ranks.append(real_rank)
    return ranks


@_record_lifecycle("label_longevity", "❌ Label longevity computation failed")
async def compute_and_store_label_longevity(client: httpx.AsyncClient, pool: Any, limit: int = LABEL_LONGEVITY_STORED) -> int | KeptPrevious:
    """Compute label longevity and store results, placeholders included and flagged.

    The stored rows are the top ``limit`` real labels plus the placeholders that rank among them, so
    the table holds more than ``limit`` rows when a placeholder qualifies. The read endpoint hides
    placeholders unless a caller asks for them.
    """
    results = await _fetch_from_api(client, LABEL_LONGEVITY_PATH, {"limit": limit, "include_placeholders": "true"})
    if not results:
        return KeptPrevious("the producer returned no label longevity rows")

    ranks = _label_longevity_ranks(results)
    current_year = datetime.now(UTC).year
    async with pool.connection() as conn:
        await conn.set_autocommit(False)
        async with conn.transaction(), conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute("DELETE FROM insights.label_longevity")
            for rank, row in zip(ranks, results, strict=True):
                still_active = row["last_year"] is not None and row["last_year"] >= current_year - 2
                await cursor.execute(
                    """
                        INSERT INTO insights.label_longevity
                            (rank, label_id, label_name, first_year, last_year,
                             years_active, total_releases, peak_decade, still_active, is_placeholder)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                    (
                        rank,
                        row["label_id"],
                        row["label_name"],
                        row["first_year"],
                        row["last_year"],
                        row["years_active"],
                        row["total_releases"],
                        row.get("peak_decade"),
                        still_active,
                        bool(row.get("is_placeholder", False)),
                    ),
                )
    logger.info(
        "💾 Label longevity stored",
        count=len(results),
        placeholders=sum(1 for row in results if row.get("is_placeholder", False)),
    )
    return len(results)


# Days before a month ends in which a cycle also computes the next month's anniversaries, so
# "this month" is already populated when the month turns over (a cycle starts at an arbitrary
# hour, and may not reach the new month's first day until after the first requests).
ANNIVERSARY_LOOKAHEAD_DAYS: Final = 7


def _next_month(year: int, month: int) -> tuple[int, int]:
    """Return the (year, month) following ``year``/``month``."""
    return (year + 1, 1) if month == 12 else (year, month + 1)


@_record_lifecycle("anniversaries", "❌ Anniversaries computation failed")
async def compute_and_store_anniversaries(
    client: httpx.AsyncClient,
    pool: Any,
    current_year: int | None = None,
    current_month: int | None = None,
    milestone_years: list[int] | None = None,
) -> int | KeptPrevious:
    """Compute monthly anniversaries and replace the month's stored rows with them.

    Rows whose anniversary is not a milestone are skipped. When the producer returns nothing, or
    nothing that is a milestone, the month's previous rows are kept rather than deleted.

    Without an explicit month, the last ``ANNIVERSARY_LOOKAHEAD_DAYS`` days of a month also
    compute the next month's rows, so the first request of the new month finds them. A failure
    of that look-ahead is logged and does not fail the current month's computation.
    """
    now = datetime.now(UTC)
    result = await _store_anniversaries(client, pool, current_year or now.year, current_month or now.month, milestone_years)
    if current_year is None and current_month is None:
        days_left = calendar.monthrange(now.year, now.month)[1] - now.day
        if days_left < ANNIVERSARY_LOOKAHEAD_DAYS:
            next_year, next_month = _next_month(now.year, now.month)
            try:
                await _store_anniversaries(client, pool, next_year, next_month, milestone_years)
            except Exception as error:
                logger.warning("⚠️ Next month's anniversaries failed", year=next_year, month=next_month, error=describe_exception(error))
    return result


async def _store_anniversaries(
    client: httpx.AsyncClient,
    pool: Any,
    year: int,
    month: int,
    milestone_years: list[int] | None,
) -> int | KeptPrevious:
    """Compute and store one month's anniversaries."""
    if milestone_years is None:
        milestone_years = [25, 30, 40, 50, 75, 100]

    milestones_str = ",".join(str(m) for m in milestone_years)
    results = await _fetch_from_api(
        client,
        ANNIVERSARIES_PATH,
        {"year": year, "month": month, "milestones": milestones_str},
    )
    if not results:
        return KeptPrevious(f"the producer returned no anniversaries for {year}-{month:02d}")

    rows: list[tuple[Any, ...]] = []
    for row in results:
        anniversary = year - int(row["release_year"])
        if anniversary not in milestone_years:
            logger.warning(
                "⚠️ Skipping anniversary row — computed anniversary not in milestones",
                master_id=row.get("master_id"),
                anniversary=anniversary,
            )
            continue
        rows.append((row["master_id"], row["title"], row.get("artist_name"), int(row["release_year"]), anniversary, month, year))
    if not rows:
        return KeptPrevious(f"none of the producer's {len(results)} anniversaries for {year}-{month:02d} is a milestone")

    async with pool.connection() as conn:
        await conn.set_autocommit(False)
        async with conn.transaction(), conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute(
                "DELETE FROM insights.monthly_anniversaries WHERE computed_year = %s AND computed_month = %s",
                (year, month),
            )
            for values in rows:
                await cursor.execute(
                    """
                        INSERT INTO insights.monthly_anniversaries
                            (master_id, title, artist_name, release_year, anniversary,
                             computed_month, computed_year)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (master_id, computed_year, computed_month) DO UPDATE
                        SET title = EXCLUDED.title, artist_name = EXCLUDED.artist_name,
                            anniversary = EXCLUDED.anniversary, computed_at = NOW()
                        """,
                    values,
                )
    logger.info("💾 Monthly anniversaries stored", count=len(rows), year=year, month=month)
    return len(rows)


@_record_lifecycle("data_completeness", "❌ Data completeness computation failed")
async def compute_and_store_data_completeness(client: httpx.AsyncClient, pool: Any) -> int | KeptPrevious:
    """Compute data completeness and store results, keeping the previous snapshot when there are none."""
    # This endpoint's cold full scans need the extended read budget above.
    results = await _fetch_from_api(client, DATA_COMPLETENESS_PATH)
    if not results:
        return KeptPrevious("the producer returned no data completeness rows")

    async with pool.connection() as conn:
        await conn.set_autocommit(False)
        async with conn.transaction(), conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute("DELETE FROM insights.data_completeness")
            for row in results:
                await cursor.execute(
                    """
                        INSERT INTO insights.data_completeness
                            (entity_type, total_count, with_image, with_year,
                             with_country, with_genre, completeness_pct)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                    (
                        row["entity_type"],
                        row["total_count"],
                        row["with_image"],
                        row["with_year"],
                        row["with_country"],
                        row["with_genre"],
                        row["completeness_pct"],
                    ),
                )
    logger.info("💾 Data completeness stored", count=len(results))
    return len(results)


@_record_lifecycle("community_enrichment", "❌ Community enrichment failed")
async def compute_and_store_community_enrichment(client: httpx.AsyncClient, pool: Any) -> int:
    """Trigger community enrichment via the API internal endpoint."""
    del pool
    path = COMMUNITY_ENRICHMENT_PATH
    response = await client.get(path, timeout=endpoint_timeout(path))
    response.raise_for_status()
    data: dict[str, Any] = response.json()
    enriched = int(data.get("enriched", 0))
    logger.info("📊 Community enrichment complete", enriched=enriched)
    return enriched


_RARITY_COPY_SQL = """
    COPY insights.release_rarity
        (release_id, title, artist_name, year, rarity_score, tier,
         hidden_gem_score, pressing_scarcity, label_catalog,
         format_rarity, temporal_scarcity, graph_isolation,
         collection_prevalence, media_families, family_signals,
         medium_rarity, label_ids, artist_ids)
    FROM STDIN
"""


def _rarity_copy_row(row: dict[str, Any]) -> tuple[Any, ...]:
    """One `release_rarity` row in `_RARITY_COPY_SQL`'s column order."""
    return (
        row["release_id"],
        row.get("title", ""),
        row.get("artist_name", ""),
        row.get("year"),
        row["rarity_score"],
        row["tier"],
        row.get("hidden_gem_score"),
        # Grooved-only per ADR 0007; null when no family extension claims the release.
        row.get("pressing_scarcity"),
        row.get("label_catalog"),
        row.get("format_rarity"),
        row.get("temporal_scarcity"),
        row.get("graph_isolation"),
        row.get("collection_prevalence"),
        Jsonb(row.get("media_families") or []),
        Jsonb(row.get("family_signals") or {}),
        row.get("medium_rarity"),
        # catalog-api 1.7.0 and later: every distinct label (ON) and artist (BY) of the release,
        # ascending, empty when it has none. A page from an older API omits them; that stays NULL
        # ("not computed"), which an empty list would misreport as "has no label or artist".
        row.get("label_ids"),
        row.get("artist_ids"),
    )


class RarityWalkShortError(RuntimeError):
    """A rarity walk ended with fewer rows than the catalog held when it started."""


# The contract's largest page. One page is the unit of retry and of memory here, and it stays far
# inside the API's processing budget: 20,000 releases took under 5 s of Neo4j time on lux.
RARITY_PAGE_SIZE: Final = 20_000

# Ten attempts wait up to about four minutes in all, which covers an API restart or redeploy. A walk
# that gave up early would throw away the hours already written.
_RARITY_REQUEST_ATTEMPTS: Final = 10
_RARITY_BACKOFF_MAX_SECONDS: Final = 60.0
_RARITY_PROGRESS_PAGES: Final = 50

# Applies to everything the replacement transaction takes: the DELETE's table lock and row locks, and
# the COPY's unique-index waits. Waiting behind DDL or a second run would hold the transaction open
# for nothing, so the run fails, keeps the old table, and tries again next cycle.
RARITY_LOCK_TIMEOUT: Final = "30s"

_RARITY_SIGNALS: Final = ("artist", "label", "genre")


async def _rarity_request(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    *,
    after: str,
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send one page of the rarity walk, repeating the same page on a 429, 5xx or dropped connection.

    Any other status is a request the API will never accept, so it fails at once. A page is whole or
    it fails, and nothing is written until it has arrived, so repeating one cannot duplicate a row.
    """
    params: dict[str, str | int] = {"after": after, "limit": RARITY_PAGE_SIZE}
    attempt = 1
    while True:
        try:
            response = await client.request(method, path, params=params, json=body, timeout=endpoint_timeout(path))
            response.raise_for_status()
            data: dict[str, Any] = response.json()
            return data
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status != httpx.codes.TOO_MANY_REQUESTS and status < httpx.codes.INTERNAL_SERVER_ERROR:
                raise
            failure: httpx.HTTPError = error
        except httpx.TransportError as error:
            failure = error
        if attempt == _RARITY_REQUEST_ATTEMPTS:
            raise failure
        delay = min(2.0 ** (attempt - 1), _RARITY_BACKOFF_MAX_SECONDS)
        logger.warning("⚠️ Rarity page failed, retrying", path=path, after=after, attempt=attempt, delay=delay, error=describe_exception(failure))
        await asyncio.sleep(delay)
        attempt += 1


async def _sum_rarity_quality_counts(client: httpx.AsyncClient) -> tuple[dict[str, list[tuple[float, int]]], int]:
    """Walk the first pass, returning the catalog-wide signal counts and the first ``release_total``."""
    totals: dict[str, Counter[float]] = {signal: Counter() for signal in _RARITY_SIGNALS}
    release_total: int | None = None
    after: str | None = ""
    while after is not None:
        page = await _rarity_request(client, "GET", RARITY_QUALITY_COUNTS_PATH, after=after)
        if release_total is None:
            release_total = int(page["release_total"])
        for signal, counts in totals.items():
            for value, count in page[signal]:
                counts[value] += count
        after = page["next_after"]
    return {signal: sorted(counts.items()) for signal, counts in totals.items()}, release_total or 0


async def _copy_rarity_pages(client: httpx.AsyncClient, cursor: Any, distributions: dict[str, list[tuple[float, int]]]) -> int:
    """Walk the second pass into the open transaction, one COPY per page, and return the rows written."""
    written = 0
    pages = 0
    after: str | None = ""
    while after is not None:
        page = await _rarity_request(client, "POST", RARITY_PAGE_PATH, after=after, body=distributions)
        # A row the endpoint could not serve is a failed run, not a stored one: the error rolls the
        # transaction back and the previous table stays. Validate before the COPY opens.
        for row in page["items"]:
            ReleaseRarity.model_validate(row)
        async with cursor.copy(_RARITY_COPY_SQL) as copy:
            for row in page["items"]:
                await copy.write_row(_rarity_copy_row(row))
        written += len(page["items"])
        pages += 1
        after = page["next_after"]
        if pages % _RARITY_PROGRESS_PAGES == 0:
            logger.info("📊 Storing release rarity scores", rows=written)
    return written


@_record_lifecycle("release_rarity", "❌ Release rarity computation failed")
async def compute_and_store_rarity(client: httpx.AsyncClient, pool: Any) -> int | KeptPrevious:
    """Walk the rarity pages from catalog-api and replace ``insights.release_rarity`` in one transaction.

    The counts come first because every page is ranked against them, and because the walk over them
    needs no transaction. Then one transaction deletes the old rows and copies each page: readers keep
    the old table until the commit, and any failure, or a walk shorter than the first ``release_total``,
    rolls back to it. See ``docs/architecture.md`` for what holding that transaction costs.
    """
    distributions, release_total = await _sum_rarity_quality_counts(client)
    if not release_total:
        return KeptPrevious("the producer's rarity quality counts cover no releases")

    logger.info("📊 Replacing release rarity scores", release_total=release_total)
    async with pool.connection() as conn:
        await conn.set_autocommit(False)
        async with conn.transaction(), conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute(f"SET LOCAL lock_timeout = '{RARITY_LOCK_TIMEOUT}'")
            await cursor.execute("DELETE FROM insights.release_rarity")
            written = await _copy_rarity_pages(client, cursor, distributions)
            if written < release_total:
                raise RarityWalkShortError(f"rarity walk wrote {written} rows of {release_total} releases")
    logger.info("💾 Release rarity scores stored", count=written)
    return written


# ── Activity summary ────────────────────────────────────────────────────────
#
# The one computation that reads PostgreSQL rather than catalog-api. Its inputs are
# `activity.events` and `activity.impressions`, reached only through insights/activity.py
# so ADR 0010's two consent checks are both applied, and filtered on `product_analytics`:
# counting what happened is product analytics, and a subject who consented to model
# training has not thereby consented to being counted here.

# The table this computation writes and `/api/insights/activity-summary` reads. It is
# DECLARED IN `database-schema`, not here: this repository contains no DDL and every other
# `insights.*` table is created by that repository's `create_postgres_schema`, which has
# declared this one since the pinned 0.15.1. `tests/test_activity_summary.py` checks that
# the pinned schema still declares it and keeps the SQL below agreeing with this name.
ACTIVITY_SUMMARY_TABLE: Final = "insights.activity_summary"

# The span `/api/insights/activity-summary` serves when the caller names none.
ACTIVITY_SUMMARY_DEFAULT_DAYS: Final = 7

# The most days the endpoint will serve, and so the span EVERY run re-summarises and keeps.
# A run that rewrote fewer days than the endpoint can serve would leave the older days counting
# a subject who has since revoked consent, for good. Rows older than this span are deleted.
ACTIVITY_SUMMARY_MAX_DAYS: Final = 90

# The two groupings the summary carries, distinguished by the `dimension` column: events
# grouped by type, impressions grouped by ranking policy.
EVENT_TYPE_DIMENSION: Final = "event_type"
POLICY_ID_DIMENSION: Final = "policy_id"


@dataclass
class _ActivityBucket:
    """The running counts for one ``(day, dimension, key)`` group."""

    records: int = 0
    subjects: set[UUID] = field(default_factory=set)
    candidate_sets: set[UUID] = field(default_factory=set)


def activity_summary_window(days: int, now: datetime | None = None) -> tuple[datetime, datetime]:
    """Return the half-open ``occurred_at`` bound covering the last ``days`` whole UTC days.

    Whole days, because the summary is keyed by date and a window that started mid-day would
    make the oldest row mean something different from the rest. The upper bound is the start
    of tomorrow, so today is included in full and is simply incomplete until the day ends —
    each run rewrites it.

    Args:
        days: Number of whole UTC days to cover, including today.
        now: The moment to anchor on. Defaults to the current time.

    Returns:
        ``(since, until)``, inclusive lower and exclusive upper.

    Raises:
        ValueError: If ``days`` is not positive.
    """
    if days < 1:
        raise ValueError(f"days must be positive, got {days}")
    moment = now or datetime.now(UTC)
    midnight = moment.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    until = midnight + timedelta(days=1)
    return until - timedelta(days=days), until


def _activity_summary_rows(buckets: dict[tuple[date, str, str], _ActivityBucket]) -> list[tuple[Any, ...]]:
    """Flatten the accumulated buckets into insertable rows, in a stable order.

    ``candidate_set_count`` is null for the event rows: a candidate set is a property of a
    ranking decision, so counting them for an event would be counting nothing rather than
    counting zero.
    """
    return [
        (
            summary_date,
            dimension,
            dimension_key,
            bucket.records,
            len(bucket.subjects),
            len(bucket.candidate_sets) if dimension == POLICY_ID_DIMENSION else None,
        )
        for (summary_date, dimension, dimension_key), bucket in sorted(buckets.items())
    ]


async def _store_activity_summary(pool: Any, until: date, rows: Iterable[tuple[Any, ...]]) -> None:
    """Replace every summary row before ``until`` with ``rows``, in one transaction.

    ``rows`` cover the whole span the endpoint serves, so the delete takes the older rows with
    it: nothing is left that no later run would recompute and that could go stale.

    The table is rewritten even when ``rows`` is empty, which is where this differs from the
    catalog-derived computations above: those keep the previous snapshot on an empty producer
    result (see :class:`KeptPrevious`), because an empty result there means the producer had
    nothing to say. An empty result here can mean a subject revoked consent, and the previous
    run's counts for that subject must not survive it.
    """
    async with pool.connection() as conn:
        await conn.set_autocommit(False)
        async with conn.transaction(), conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute(
                "DELETE FROM insights.activity_summary WHERE summary_date < %s",
                (until,),
            )
            for row in rows:
                await cursor.execute(
                    """
                        INSERT INTO insights.activity_summary
                            (summary_date, dimension, dimension_key, record_count, subject_count, candidate_set_count)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                    row,
                )


@_record_lifecycle("activity_summary", "❌ Activity summary computation failed")
async def compute_and_store_activity_summary(client: httpx.AsyncClient, pool: Any, days: int = ACTIVITY_SUMMARY_MAX_DAYS) -> int:
    """Summarise consented first-party activity, so operators can see it flowing.

    Per day and event type, the number of events and the number of distinct subjects. Per
    day and ranking policy, the number of impressions, the distinct subjects, and the
    distinct candidate sets. Nothing here reaches a raw activity row: the summary is what
    an operator reads, and the consent filter is what produced it.

    Args:
        client: Unused. Every other computation fetches from catalog-api; this one reads the
            shared database, and keeps the signature so ``_record_lifecycle`` and
            ``run_all_computations`` treat all twelve computations identically.
        pool: The shared PostgreSQL pool. The ``activity`` and ``insights`` schemas live in
            the same database.
        days: Whole UTC days to summarise, including today. Defaults to the most the
            endpoint serves, so no served day outlives a consent revocation.

    Returns:
        The number of summary rows written.
    """
    del client
    since, until = activity_summary_window(days)
    buckets: dict[tuple[date, str, str], _ActivityBucket] = {}

    async with pool.connection() as conn:
        async for event in read_events(conn, since=since, until=until, purposes=(PRODUCT_ANALYTICS,)):
            bucket = buckets.setdefault((event.occurred_at.astimezone(UTC).date(), EVENT_TYPE_DIMENSION, event.event_type), _ActivityBucket())
            bucket.records += 1
            bucket.subjects.add(event.subject_id)
        async for impression in read_impressions(conn, since=since, until=until, purposes=(PRODUCT_ANALYTICS,)):
            bucket = buckets.setdefault((impression.occurred_at.astimezone(UTC).date(), POLICY_ID_DIMENSION, impression.policy_id), _ActivityBucket())
            bucket.records += 1
            bucket.subjects.add(impression.subject_id)
            bucket.candidate_sets.add(impression.candidate_set_id)

    rows = _activity_summary_rows(buckets)
    await _store_activity_summary(pool, until.date(), rows)
    logger.info("💾 Activity summary stored", count=len(rows), since=since.date().isoformat(), until=until.date().isoformat())
    return len(rows)


# Computations that replace their stored rows even when they report none written. The activity
# summary rewrites its whole window on an empty result (see `_store_activity_summary`), so a run
# that summarises nothing can still remove counts a cached answer holds.
_REWRITES_WHEN_EMPTY: Final = frozenset({"activity_summary"})


def _may_have_changed_rows(name: str, rows: int | None) -> bool:
    """Whether computation ``name``'s run, which reported ``rows`` (``None``: it failed), may have changed stored rows.

    Only a run known to have changed nothing keeps the cache generation: one that reported zero
    rows (a kept previous snapshot, or an atlas month already laid out), from a computation that
    leaves its stored rows intact when it has nothing to write. A failed run counts as a possible change, because "failed" does not prove its
    transaction rolled back: one whose rows committed and whose ``completed`` status write then
    failed is reported as failed too.
    """
    return rows is None or rows > 0 or name in _REWRITES_WHEN_EMPTY


# Every scheduled computation, in the order a cycle runs them. Each is also its
# ``computation_log.insight_type``, the name ``INSIGHTS_COMPUTATIONS`` takes, and an
# ``/api/insights/status`` entry.
COMPUTATION_NAMES: Final[tuple[str, ...]] = (
    "activity_summary",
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
)

# Computations that hold a transaction open for an hour or more. A cycle runs them last, and holds them
# back while a quick computation is still failing, so a short catalog-api outage does not park the
# quick results behind the walk.
SLOW_COMPUTATIONS: Final = frozenset({"release_rarity"})

# ``errors`` value for a computation that another process is already running.
BUSY_MESSAGE: Final = "already running in another process"
# First key of the PostgreSQL advisory lock that keeps two processes from running the same computation
# at once (the second key is a hash of the computation's name). "INSG" in ASCII.
COMPUTATION_LOCK_CLASS: Final = 0x494E5347


@asynccontextmanager
async def computation_lock(pool: Any, name: str) -> AsyncIterator[bool]:
    """Hold the database lock for computation ``name``, yielding False at once when another process holds it.

    The scheduler takes it for each computation it runs and so does ``analytics-engine run-now``,
    so the two never run the same computation together (two rarity walks would each hold an
    hour-long transaction). It is a session advisory lock on a connection of its own, opened from
    the pool's connection parameters and closed at the end: it never takes one of the shared
    pool's connections, so a pool of one still runs the computation and the read API keeps its
    connections during an hour-long walk. The server drops the lock if that connection or the
    process dies.
    """
    conn = await psycopg.AsyncConnection.connect(**pool.connection_params, autocommit=True)
    try:
        cursor = await conn.execute("SELECT pg_try_advisory_lock(%s, hashtext(%s))", (COMPUTATION_LOCK_CLASS, name))
        row = await cursor.fetchone()
        yield bool(row and row[0])
    finally:
        # Unlock before closing, so the next taker does not race the server noticing the closed
        # connection. Closing releases it anyway if the unlock fails.
        with contextlib.suppress(Exception):
            await conn.execute("SELECT pg_advisory_unlock_all()")
        with contextlib.suppress(Exception):
            await conn.close()


class _ComputationBusyError(Exception):
    """Another process holds the computation's lock."""


@asynccontextmanager
async def _unguarded() -> AsyncIterator[bool]:
    yield True


async def run_all_computations(
    client: httpx.AsyncClient,
    pool: Any,
    *,
    milestone_years: list[int] | None = None,
    cache: InsightsCache | None = None,
    only: Collection[str] | None = None,
    errors: dict[str, str] | None = None,
    on_outcome: Callable[[str, str | None], None] | None = None,
    defer_slow: bool = False,
    deferred: list[str] | None = None,
    guard: Callable[[str], AbstractAsyncContextManager[bool]] | None = None,
) -> dict[str, int]:
    """Run all insight computations and return row counts per type.

    ``only`` restricts the run to the named computations (the scheduler re-runs just the ones
    that failed). Failures never stop the others; pass an ``errors`` dict to learn which
    computations failed (name -> error), since the return value holds only those that succeeded.
    ``on_outcome(name, error)`` is called as each computation finishes (``error`` is ``None`` on
    success), so a caller can report a failure while the rest of the pass is still running.

    With ``defer_slow``, a slow computation (see ``SLOW_COMPUTATIONS``) is skipped once any
    computation has failed in this pass, and appended to ``deferred``, so the caller can retry the
    quick ones before the walk begins.

    With a ``guard``, each computation runs only while ``guard(name)`` yields True; a computation
    another process is already running is reported in ``errors`` as ``BUSY_MESSAGE`` and skipped.

    With a ``cache``, its generation advances as soon as each computation that may have changed
    its stored rows returns (see :func:`_may_have_changed_rows`), so the endpoints serve the new
    rows from then on. Advancing once at the end of the cycle instead would keep every earlier
    computation's fresh rows behind the previous generation's cached answers for the rest of
    the cycle, which in production includes the hour-long rarity walk.
    """
    logger.info("🔄 Starting all insight computations...")
    results: dict[str, int] = {}
    if errors is None:
        errors = {}
    errors.clear()

    computations: list[tuple[str, Callable[[], Coroutine[Any, Any, int]]]] = [
        ("activity_summary", lambda: compute_and_store_activity_summary(client, pool)),
        ("artist_centrality", lambda: compute_and_store_artist_centrality(client, pool)),
        ("genre_trends", lambda: compute_and_store_genre_trends(client, pool)),
        ("style_year_counts", lambda: compute_and_store_style_year_counts(client, pool)),
        ("style_atlas", lambda: compute_and_store_style_atlas(client, pool)),
        ("style_landmarks", lambda: compute_and_store_style_landmarks(client, pool)),
        ("style_cotags", lambda: compute_and_store_style_cotags(client, pool)),
        ("label_longevity", lambda: compute_and_store_label_longevity(client, pool)),
        (
            "anniversaries",
            lambda: compute_and_store_anniversaries(client, pool, milestone_years=milestone_years),
        ),
        ("data_completeness", lambda: compute_and_store_data_completeness(client, pool)),
        ("community_enrichment", lambda: compute_and_store_community_enrichment(client, pool)),
        ("release_rarity", lambda: compute_and_store_rarity(client, pool)),
    ]

    for name, factory in computations:
        if only is not None and name not in only:
            continue
        if defer_slow and errors and name in SLOW_COMPUTATIONS:
            logger.warning(
                "⏸️ Holding back a slow computation until the quick ones that failed have been retried", computation=name, failed=sorted(errors)
            )
            if deferred is not None:
                deferred.append(name)
            continue
        started = time.perf_counter()
        rows: int | None = None
        try:
            # The `insights {computation}` root span wraps exactly what the duration histogram
            # measures, so a slow computation is attributable to the calls it made. The
            # exception is re-raised through the span (which marks it ERROR) and caught here,
            # because one failed computation must not stop the remaining ones.
            async with guard(name) if guard is not None else _unguarded() as acquired:
                if not acquired:
                    raise _ComputationBusyError(name)
                with computation_span(name):
                    results[name] = rows = await factory()
        except _ComputationBusyError:
            logger.warning("⚠️ Computation skipped: it is already running in another process", computation=name)
            errors[name] = BUSY_MESSAGE
            if on_outcome is not None:
                on_outcome(name, BUSY_MESSAGE)
            continue
        except Exception as e:
            record_computation(name, time.perf_counter() - started, success=False)
            logger.error("❌ Computation failed — continuing with remaining computations", computation=name, error=describe_exception(e))
            errors[name] = describe_exception(e)
        else:
            record_computation(name, time.perf_counter() - started, success=True)
        if on_outcome is not None:
            on_outcome(name, errors.get(name))
        if cache is not None and _may_have_changed_rows(name, rows):
            # Never raises. A failed bump is owed: the cache is bypassed until a background retry
            # advances the generation, so the endpoints answer from these rows either way.
            if await cache.invalidate_all():
                logger.info("🔄 Cache generation advanced after computation", computation=name)
            else:
                logger.warning("⚠️ Cache generation not advanced after computation; cache bypassed until a retry succeeds", computation=name)

    total = sum(results.values())
    logger.info("✅ All insight computations complete", total_rows=total, breakdown=results, failed=list(errors.keys()) or None)
    return results
