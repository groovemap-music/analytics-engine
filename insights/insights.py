"""GrooveMap analytics engine — precomputed analytics and music trends.

Runs scheduled batch computations by fetching raw query results
from the API service over HTTP, stores precomputed results in
insights.* PostgreSQL tables, and exposes them via read-only
API endpoints.
"""

import asyncio
import contextlib
import functools
import os
import sys
import threading
from collections.abc import AsyncGenerator, Collection, Mapping, Sequence  # noqa: TC003  # Python 3.14 resolves lifespan annotations at runtime.
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

import httpx
import structlog
import uvicorn
import valkey.asyncio as aiovalkey
from common import (
    AsyncPostgreSQLPool,
    DatabaseUnavailableError,
    HealthServer,
    instrument_fastapi_app,
    instrument_httpx,
    parse_postgres_host_port,
    setup_logging,
    setup_telemetry,
    shutdown_telemetry,
    start_event_loop_monitor,
)
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from psycopg import InterfaceError, OperationalError
from psycopg.errors import InsufficientPrivilege, InvalidSchemaName, UndefinedTable
from pydantic import TypeAdapter

from insights import __version__
from insights.cache import InsightsCache
from insights.computations import (
    ACTIVITY_SUMMARY_DEFAULT_DAYS,
    ACTIVITY_SUMMARY_MAX_DAYS,
    COMPUTATION_NAMES,
    KEPT_PREVIOUS,
    LABEL_LONGEVITY_STORED,
    TOP_ARTISTS_STORED,
    computation_lock,
    endpoint_timeout,
    mark_interrupted_runs,
    run_all_computations,
)
from insights.config import (
    DEFAULT_DATABASE_PROBE_TIMEOUT_S,
    DEFAULT_READ_DEADLINE_S,
    DEFAULT_RETRY_BACKOFF_S,
    DEFAULT_RUNNING_STALE_AFTER_S,
    InsightsConfig,
)
from insights.errors import describe_exception, redact_secrets, redacted_traceback
from insights.models import (
    ActivitySummaryItem,
    AnniversaryItem,
    ArtistCentralityItem,
    ComputationStatus,
    DataCompletenessItem,
    GenreTrendItem,
    GenreTrendsResponse,
    LabelLongevityItem,
    ReleaseRarity,
)
from insights.style_atlas_read import read_style_atlas, read_style_cotags


if TYPE_CHECKING:
    import concurrent.futures
    from collections.abc import Awaitable, Callable, Iterable

    from starlette.types import ASGIApp, Message, Receive, Scope, Send


logger = structlog.get_logger(__name__)

SERVICE_NAME = "analytics-engine"
SOURCE_URL = "https://github.com/groovemap-music/analytics-engine"
USER_AGENT = f"{SERVICE_NAME}/{__version__} (+{SOURCE_URL})"

STARTUP_BANNER = r"""
                _      _   _                         _
 __ _ _ _  __ _| |_  _| |_(_)__ ______ ___ _ _  __ _(_)_ _  ___
/ _` | ' \/ _` | | || |  _| / _(_-<___/ -_) ' \/ _` | | ' \/ -_)
\__,_|_||_\__,_|_|\_, |\__|_\__/__/   \___|_||_\__, |_|_||_\___|
                  |__/                         |___/
                         analytics-engine
""".strip("\n")

INSIGHTS_PORT = 8008
INSIGHTS_HEALTH_PORT = 8009
# The read API has no authentication, so a bare process listens on loopback only. The image sets
# INSIGHTS_BIND_HOST=0.0.0.0, because inside a container its peers (catalog-api's insights proxy)
# reach it over the container network; that network, not the process, is then the boundary.
DEFAULT_BIND_HOST = "127.0.0.1"
_TRUE_TOKENS = frozenset({"true", "1", "yes", "on"})


def bind_host() -> str:
    """Address the API listens on: ``INSIGHTS_BIND_HOST``, or loopback when it is unset or empty."""
    return os.getenv("INSIGHTS_BIND_HOST", "").strip() or DEFAULT_BIND_HOST


class ApiDocsUrls(TypedDict):
    """FastAPI's keyword arguments for its docs routes; ``None`` turns a route off."""

    docs_url: str | None
    redoc_url: str | None
    openapi_url: str | None


def api_docs_urls(value: str | None) -> ApiDocsUrls:
    """FastAPI's docs routes: served only when ``INSIGHTS_API_DOCS`` is an explicit true token.

    Anything else, a typo included, leaves ``/docs``, ``/redoc`` and ``/openapi.json`` off, because
    they map the unauthenticated read API for whoever reaches the port.
    """
    if (value or "").strip().lower() in _TRUE_TOKENS:
        return {"docs_url": "/docs", "redoc_url": "/redoc", "openapi_url": "/openapi.json"}
    return {"docs_url": None, "redoc_url": None, "openapi_url": None}


# A run still marked "running" after this long is reported as "stale". The longest computation (release
# rarity) runs a little over an hour, so six hours leaves room without letting a lost run pose as live.
# A restart marks such runs "interrupted" at once; this covers an engine that has not restarted.
RUNNING_STALE_AFTER_S = DEFAULT_RUNNING_STALE_AFTER_S  # INSIGHTS_RUNNING_STALE_AFTER_S, applied by the lifespan (see _apply_timings)

_config: InsightsConfig | None = None
_pool: AsyncPostgreSQLPool | None = None
_http_client: httpx.AsyncClient | None = None
_valkey: aiovalkey.Valkey | None = None
_cache: InsightsCache | None = None

# A cache call must never cost a request noticeable time: a hung Valkey fails fast to PostgreSQL.
VALKEY_SOCKET_TIMEOUT_S = 0.25
_scheduler_task: asyncio.Task[None] | None = None
_last_computation: datetime | None = None
_failed_computations: list[str] = []
# Failed computations are re-run after this long, doubling up to the cap, within the interval.
RETRY_BACKOFF_BASE_S = DEFAULT_RETRY_BACKOFF_S  # INSIGHTS_RETRY_BACKOFF_S, applied by the lifespan
RETRY_BACKOFF_MAX_S = 900.0


# Readiness: each probe checks out a pooled connection and runs one query, bounded so a vanished
# server cannot hold the probe past the container healthcheck's own 5 s read timeout.
DATABASE_PROBE_TIMEOUT_S = DEFAULT_DATABASE_PROBE_TIMEOUT_S  # INSIGHTS_DATABASE_PROBE_TIMEOUT_S, applied by the lifespan
# The insights tables the read endpoints query. database-schema creates them; until it has, every
# read would fail, so the service is not ready. Checked once, then only liveness is probed.
REQUIRED_TABLES: tuple[str, ...] = (
    "activity_summary",
    "artist_centrality",
    "computation_log",
    "data_completeness",
    "genre_atlas_sectors",
    "genre_trends",
    "genre_year_counts",
    "label_longevity",
    "monthly_anniversaries",
    "release_rarity",
    "style_atlas_layout",
    "style_cotags",
    "style_landmark_masters",
    "style_parents",
    "style_year_counts",
)
_SCHEMA_PROBE_SQL = (
    "SELECT c.relname FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
    "WHERE n.nspname = 'insights' AND c.relname = ANY(%s)"
)
# ``database_error`` codes. The health payload carries only these: the exception text can name the
# server, port and account, and /health on 8008 is reachable wherever the API port is. The log has the detail.
_NOT_CONNECTED = "not_connected"
_UNAVAILABLE = "unavailable"
_TIMEOUT = "timeout"
_SCHEMA_MISSING = "schema_missing"

_loop: asyncio.AbstractEventLoop | None = None
_schema_verified = False
# The latest probe's code, or None when PostgreSQL answered with the schema present.
_database_error: str | None = _NOT_CONNECTED
_database_detail: str | None = None
_probe_lock = threading.Lock()
_probe_future: concurrent.futures.Future[str | None] | None = None
# The one probe task in flight, and when it started (loop time). See _probe_database.
_probe_task: asyncio.Task[str | None] | None = None
_probe_started = 0.0
# A probe that has used its ``DATABASE_PROBE_TIMEOUT_S`` is given this long to wind down before callers stop waiting for it.
PROBE_GRACE_S = 0.5

# Errors meaning PostgreSQL cannot serve a read right now (down, unreachable, pool circuit open, or
# the insights schema not created yet), as opposed to a bug in a query.
DATABASE_UNAVAILABLE_ERRORS: tuple[type[Exception], ...] = (
    OperationalError,
    InterfaceError,
    DatabaseUnavailableError,
    UndefinedTable,
    InvalidSchemaName,
    InsufficientPrivilege,
)


class StartupError(RuntimeError):
    """A condition that stops the service from starting. Its message is the whole explanation."""


async def _missing_tables(cursor: Any) -> list[str]:
    """Return the ``REQUIRED_TABLES`` that do not exist in the ``insights`` schema, in declared order."""
    await cursor.execute(_SCHEMA_PROBE_SQL, (list(REQUIRED_TABLES),))
    present = {row[0] for row in await cursor.fetchall()}
    return [table for table in REQUIRED_TABLES if table not in present]


def _schema_missing_message(database: str, missing: list[str]) -> str:
    """The one line that tells an operator the database has no (or an incomplete) insights schema, and what to do."""
    if len(missing) == len(REQUIRED_TABLES):
        problem = "has no insights schema"
    else:
        problem = "has an incomplete insights schema (missing " + ", ".join(f"insights.{table}" for table in missing) + ")"
    return (
        f"PostgreSQL database {database!r} {problem}: apply database-schema's create_postgres_schema to it "
        "(locally, `just dev-up` does), then start the engine again"
    )


async def _require_insights_schema(pool: AsyncPostgreSQLPool, database: str) -> None:
    """Refuse to start against a PostgreSQL that answers but lacks the insights tables.

    Without them every computation and every read fails, so serving would only hide the cause.
    A database that does not answer yet is not refused: that can be transient, the readiness
    probe reports it, and the probe also reports a schema that goes missing later.
    """
    try:
        async with asyncio.timeout(DATABASE_PROBE_TIMEOUT_S), pool.connection() as conn, conn.cursor() as cursor:
            missing = await _missing_tables(cursor)
    except Exception as error:
        logger.warning("⚠️ Could not check the insights schema at startup; readiness will report it", error=describe_exception(error))
        return
    if missing:
        raise StartupError(_schema_missing_message(database, missing))


async def _probe_database_once() -> tuple[str | None, str | None]:
    """Ask PostgreSQL once; return ``(database_error, detail)``, with ``database_error`` None when it answered."""
    global _schema_verified
    pool = _pool
    if pool is None:
        return _NOT_CONNECTED, None
    try:
        async with asyncio.timeout(DATABASE_PROBE_TIMEOUT_S), pool.connection() as conn, conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            if _schema_verified:
                await cursor.execute("SELECT 1")
                await cursor.fetchone()
            else:
                missing = await _missing_tables(cursor)
                if missing:
                    return _SCHEMA_MISSING, "missing " + ", ".join(f"insights.{table}" for table in missing)
                _schema_verified = True
    except TimeoutError:
        return _TIMEOUT, f"no answer within {DATABASE_PROBE_TIMEOUT_S:g}s"
    except Exception as exc:
        return _UNAVAILABLE, describe_exception(exc)
    return None, None


def _record_probe(error: str | None, detail: str | None) -> str | None:
    """Remember the latest probe result and log it when it changed."""
    global _database_error, _database_detail
    if (error, detail) != (_database_error, _database_detail):
        if error is None:
            logger.info("✅ PostgreSQL ready")
        else:
            logger.warning("⚠️ PostgreSQL not ready", database_error=error, detail=detail)
    _database_error, _database_detail = error, detail
    return error


async def _run_probe() -> str | None:
    result = await _probe_database_once()
    return _record_probe(*result)


async def _probe_database() -> str | None:
    """Return None when PostgreSQL answers and the insights schema is present, else a ``database_error`` code.

    The detail behind a code is logged when it changes, never returned. The answer is bounded by
    ``DATABASE_PROBE_TIMEOUT_S`` (plus a short grace) whatever the driver is doing: the probe runs as its
    own task, and when the time is up this stops waiting for it rather than for the driver's cleanup
    of a query it cancelled, which can take minutes against a server that accepted the connection and
    never answers. One probe runs at a time and callers share it; while a timed-out one is still
    cleaning up, callers are told ``timeout`` at once and no second probe (or connection) is started.
    """
    global _probe_task, _probe_started
    if _pool is None:
        return _record_probe(_NOT_CONNECTED, None)
    loop_time = asyncio.get_running_loop().time
    task = _probe_task
    if task is None or task.done():
        task = _probe_task = asyncio.create_task(_run_probe(), name="insights-database-probe")
        _probe_started = loop_time()
    budget = _probe_started + DATABASE_PROBE_TIMEOUT_S + PROBE_GRACE_S - loop_time()
    if budget > 0:
        done, _ = await asyncio.wait({task}, timeout=budget)
        if task in done:
            return task.result()
    return _record_probe(_TIMEOUT, f"no answer within {DATABASE_PROBE_TIMEOUT_S:g}s")


def _probe_database_from_thread() -> str | None:
    """Run the database probe on the service's event loop and wait for it, from another thread.

    The health listener runs in its own thread. A caller on the event loop itself cannot block
    on it, so it gets the latest probe's result instead; so does a probe the loop does not run
    in time, which is itself a reason not to be ready.
    """
    global _probe_future
    loop = _loop
    if loop is None or loop.is_closed():
        return _database_error
    with contextlib.suppress(RuntimeError):
        if asyncio.get_running_loop() is loop:
            return _database_error
    with _probe_lock:
        # Concurrent probes share one query rather than stacking up behind a slow server.
        if _probe_future is None or _probe_future.done():
            _probe_future = asyncio.run_coroutine_threadsafe(_probe_database(), loop)
        future = _probe_future
    try:
        return future.result(timeout=DATABASE_PROBE_TIMEOUT_S + 1)
    except TimeoutError:
        logger.warning("⚠️ Event loop did not run the database probe in time", timeout_s=DATABASE_PROBE_TIMEOUT_S + 1)
        return _TIMEOUT


def _health_data(database_error: str | None) -> dict[str, Any]:
    if not (_pool and _http_client):
        status = "starting"
    elif database_error:
        status = "unhealthy"
    else:
        status = "healthy"
    return {
        "service": SERVICE_NAME,
        "status": status,
        "timestamp": datetime.now(UTC).isoformat(),
        # None when PostgreSQL answered the latest probe and the insights schema is present, else
        # not_connected, unavailable, timeout or schema_missing.
        "database_error": database_error,
        # Set only by a cycle in which every computation succeeded.
        "last_computation": _last_computation.isoformat() if _last_computation else None,
        "failed_computations": list(_failed_computations),
        # on, bypassed (Valkey is not answering or a generation bump is owed) or off (no Valkey client).
        # Informational only: reads are correct without the cache, so it never changes ``status``.
        "cache": _cache.state if _cache else "off",
    }


def get_health_data() -> dict[str, Any]:
    """Return health data for the health listener, probing PostgreSQL first.

    ``healthy`` (HTTP 200 on the listener) means the pool and catalog client exist, PostgreSQL
    answered a query just now, and the insights tables exist. Anything else is 503.
    """
    database_error = _probe_database_from_thread() if _pool else _NOT_CONNECTED
    return _health_data(database_error)


# Without a start time, the first cycle starts this long after startup (catalog-api may still be coming up).
SCHEDULER_STARTUP_DELAY_S = 30.0
# The computation_log statuses of a run that succeeded: the scheduler re-ran neither.
_SUCCEEDED_STATUSES: tuple[str, ...] = ("completed", KEPT_PREVIOUS)
_LAST_SUCCESS_SQL = (
    "SELECT insight_type, MAX(started_at) FROM insights.computation_log WHERE status = ANY(%s) AND insight_type = ANY(%s) GROUP BY insight_type"
)
_LAST_COMPLETION_SQL = (
    "SELECT insight_type, MAX(completed_at) FROM insights.computation_log WHERE status = ANY(%s) AND insight_type = ANY(%s) GROUP BY insight_type"
)
# While anything is failing or owed, the scheduler checks the log this often for a run made elsewhere.
SETTLE_POLL_S = 300.0
_HISTORY_SQL = "SELECT EXISTS (SELECT 1 FROM insights.computation_log WHERE insight_type = ANY(%s))"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
# With a start time, a restart still finishes the hour-long rarity walk the missed cycle owed only if it
# comes this soon after that cycle's start. The start time is chosen so the walk and a catalog reload never
# meet (see docs/operations.md), and the walk takes up to 1.5 hours: three hours after the start it is
# still night, the run ends before the working day, and a deploy that lands later waits for the next
# start instead of beginning 1.5 hours of heavy reads in the daytime.
RARITY_RESTART_WINDOW = timedelta(hours=3)
# Quick computations that failed are retried this many times, on the backoff, before the rarity
# walk starts anyway. Beyond it a catalog-api that stays down would hold rarity back for the interval.
QUICK_RETRY_LIMIT = 3


def _now() -> datetime:
    return datetime.now(UTC)


def next_scheduled_start(now: datetime, start_minute: int, interval: timedelta) -> datetime:
    """The first cycle start at or after ``now`` for a schedule anchored at ``start_minute`` past midnight UTC.

    Starts fall at that time of day and every ``interval`` after it, counted from 1970-01-01, so
    an interval that divides 24 hours (or is a whole number of days) starts at the same times
    every day: 03:00 with 24 hours is 03:00 daily, with 6 hours 03:00, 09:00, 15:00 and 21:00.
    """
    anchor = _EPOCH + timedelta(minutes=start_minute)
    periods = -((anchor - now) // interval)  # ceil((now - anchor) / interval) in exact integer arithmetic
    return anchor + periods * interval


def plan_restart(
    now: datetime,
    interval: timedelta,
    enabled: Sequence[str],
    last_success: Mapping[str, datetime],
) -> tuple[tuple[str, ...], datetime | None]:
    """Decide what a freshly started engine runs before its next full cycle.

    Returns the computations to run now, those with no successful run started within the last
    ``interval``, in run order; and when the next full cycle starts. That is one interval after the
    earliest still-fresh run started, which is when the previous process's own next cycle was due,
    or None when nothing is fresh and the cycle run now is a full one. A deploy or a crash restart
    therefore re-runs only what is due, and keeps the cycle's time of day.
    """
    fresh = [started for name, started in last_success.items() if name in enabled and started > now - interval]
    due = tuple(name for name in enabled if not (name in last_success and last_success[name] > now - interval))
    if not fresh:
        return due, None
    return due, min(min(fresh) + interval, now + interval)


def plan_scheduled_restart(
    now: datetime,
    interval: timedelta,
    start_minute: int,
    enabled: Sequence[str],
    last_success: Mapping[str, datetime],
    *,
    has_history: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """What a restart owes under ``INSIGHTS_SCHEDULE_START``: ``(owed, run_now)``.

    ``owed`` is every enabled computation with no successful run started since the latest scheduled
    cycle began: interrupted, failed, never started because the crash came before its turn, or last
    run by an earlier cycle. ``run_now`` is the part of it to run at once, in run order. It leaves
    out ``release_rarity`` when ``now`` is more than ``RARITY_RESTART_WINDOW`` after that cycle's start.

    With no history at all (``has_history`` False: nothing in ``insights.computation_log`` for an
    enabled computation, a fresh install) nothing is owed: the first cycle runs at the next start time,
    as it always did, rather than a first start running everything at whatever hour it happens.
    """
    if not has_history:
        return (), ()
    cycle_start = next_scheduled_start(now, start_minute, interval) - interval
    owed = tuple(name for name in enabled if not (name in last_success and last_success[name] >= cycle_start))
    rarity_in_time = now - cycle_start <= RARITY_RESTART_WINDOW
    return owed, tuple(name for name in owed if name != "release_rarity" or rarity_in_time)


async def _read_has_history(pool: Any, names: Sequence[str]) -> bool:
    """Whether ``insights.computation_log`` holds any run of ``names``, whatever its status."""
    async with pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        await cursor.execute(_HISTORY_SQL, (list(names),))
        row = await cursor.fetchone()
    return bool(row and row[0])


async def _read_last_successes(pool: Any, names: Sequence[str]) -> dict[str, datetime]:
    """When each of ``names`` last started a run that succeeded, from ``insights.computation_log``."""
    async with pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        await cursor.execute(_LAST_SUCCESS_SQL, (list(_SUCCEEDED_STATUSES), list(names)))
        rows = await cursor.fetchall()
    return {row[0]: row[1] for row in rows if row[1] is not None}


async def _names_succeeded_since(pool: Any, names: Collection[str], since: datetime) -> set[str]:
    """The ``names`` with a successful run that finished at or after ``since``, whoever ran it.

    ``insights.computation_log`` is the truth about what ran: an operator's ``analytics-engine
    run-now`` in another process writes to it, and this process's own lists of what is failing or
    owed know nothing of it. A run that started before ``since`` but finished after it (one the
    scheduler found busy, running elsewhere) counts. An unreadable log settles nothing.
    """
    if not names:
        return set()
    try:
        async with pool.connection() as conn, conn.cursor() as cursor:
            cursor = cast("Any", cursor)
            await cursor.execute(_LAST_COMPLETION_SQL, (list(_SUCCEEDED_STATUSES), sorted(names)))
            rows = await cursor.fetchall()
    except Exception as error:
        logger.warning("⚠️ Scheduler: could not read the computation log", error=describe_exception(error))
        return set()
    return {row[0] for row in rows if row[1] is not None and row[1] >= since}


async def _forget_settled(pool: Any, since: datetime) -> None:
    """Drop from health's failed list what has succeeded since ``since`` (for instance by ``run-now``)."""
    global _failed_computations, _last_computation
    if not _failed_computations:
        return
    settled = await _names_succeeded_since(pool, _failed_computations, since)
    if not settled:
        return
    _failed_computations = sorted(set(_failed_computations) - settled)
    logger.info("✅ Scheduler: computations found succeeded elsewhere", computations=sorted(settled))
    if not _failed_computations:
        _last_computation = _now()


async def _wait_for(pool: Any, when: datetime, since: datetime) -> None:
    """Sleep until ``when``; while anything is failing or owed, look in the log now and then for a run made elsewhere."""
    while _failed_computations and (when - _now()).total_seconds() > SETTLE_POLL_S:
        await asyncio.sleep(SETTLE_POLL_S)
        await _forget_settled(pool, since)
    await _sleep_until(when)


async def _sleep_until(when: datetime) -> None:
    await asyncio.sleep(max(0.0, (when - _now()).total_seconds()))


def _record_outcome(name: str, error: str | None) -> None:
    """Keep health's failed list current as each computation finishes, not after the whole pass."""
    global _failed_computations
    current = set(_failed_computations)
    if error is None:
        current.discard(name)
    else:
        current.add(name)
    _failed_computations = sorted(current)


async def _run_cycle(
    client: httpx.AsyncClient,
    pool: Any,
    names: Sequence[str],
    retry_until: datetime,
    milestone_years: list[int] | None,
    cache: InsightsCache | None,
    owed: Collection[str] = (),
    since: datetime | None = None,
) -> None:
    """Run ``names``, re-running the ones that fail on a backoff until ``retry_until``.

    Only the failed ones are re-run, and ``last_computation`` advances only once nothing has failed.
    A slow computation (rarity) waits while a quick one is failing, for up to ``QUICK_RETRY_LIMIT``
    retries, so a short catalog-api outage does not hold the quick results behind it. ``owed`` names
    computations not in this run that still have no success; they stay in health's failed list.

    Before each retry the log is read: a computation that has succeeded since ``since`` (default:
    now, the cycle's start), whether run elsewhere by ``run-now`` or finished while this cycle found
    it busy, is not run again and leaves the failed and owed lists.
    """
    global _last_computation, _failed_computations
    initial: frozenset[str] | None = None if set(names) == set(COMPUTATION_NAMES) else frozenset(names)  # None = run everything
    pending: Collection[str] | None = initial
    attempt = 0
    quick_retries = 0
    since = since or _now()
    remaining_owed = set(owed)
    guard = functools.partial(computation_lock, pool)
    while True:
        errors: dict[str, str] = {}
        deferred: list[str] = []
        try:
            logger.info("🔄 Scheduler: starting insight computations...", attempt=attempt + 1, only=sorted(pending) if pending is not None else None)
            # The cache generation advances inside, after each computation that changed rows,
            # so a finished computation's results are served without waiting for the cycle.
            await run_all_computations(
                client,
                pool,
                milestone_years=milestone_years,
                cache=cache,
                only=pending,
                errors=errors,
                on_outcome=_record_outcome,
                defer_slow=quick_retries < QUICK_RETRY_LIMIT,
                deferred=deferred,
                guard=guard,
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.error("❌ Scheduler: computation cycle failed", traceback=redacted_traceback(error))
            errors = dict.fromkeys(pending, "cycle failed") if pending is not None else {"*": "cycle failed"}
            deferred = []

        if not errors and not deferred:
            _failed_computations = sorted(remaining_owed)
            if not remaining_owed:
                _last_computation = _now()
            logger.info("✅ Scheduler: computations complete")
            return

        if errors and deferred:
            quick_retries += 1
        pending = (set(errors) | set(deferred)) if "*" not in errors else initial
        _failed_computations = sorted({*errors, *deferred, *remaining_owed} - {"*"})
        backoff = min(RETRY_BACKOFF_BASE_S * 2**attempt, RETRY_BACKOFF_MAX_S)
        attempt += 1
        remaining = (retry_until - _now()).total_seconds()
        if remaining <= backoff:
            logger.error("❌ Scheduler: computations still failing at the end of the interval", failed=_failed_computations)
            return
        logger.warning("⚠️ Scheduler: re-running failed computations after backoff", failed=_failed_computations, retry_in_s=backoff)
        await asyncio.sleep(backoff)

        current = set(names) if pending is None else set(pending)
        settled = await _names_succeeded_since(pool, current | remaining_owed, since)
        if settled:
            logger.info("✅ Scheduler: computations found succeeded elsewhere; not running them again", computations=sorted(settled))
            remaining_owed -= settled
            current -= settled
            _failed_computations = sorted(set(_failed_computations) - settled)
            if not current:
                if not remaining_owed:
                    _failed_computations = []
                    _last_computation = _now()
                return
            pending = None if current == set(COMPUTATION_NAMES) else current


async def _scheduler_loop(
    client: httpx.AsyncClient,
    pool: Any,
    interval_hours: int = 24,
    milestone_years: list[int] | None = None,
    cache: InsightsCache | None = None,
    *,
    computations: Sequence[str] = COMPUTATION_NAMES,
    start_minute: int | None = None,
) -> None:
    """Run the enabled insight computations on a recurring schedule.

    With ``start_minute`` (``INSIGHTS_SCHEDULE_START``), cycles start only at that time of day UTC
    and every interval after it (see :func:`next_scheduled_start`); a restart finishes what the last
    cycle owed and then waits for the next start (see :func:`plan_scheduled_restart`). Without it, the first cycle starts shortly after startup, but runs only the
    computations with no successful run in the last interval, and the following cycles keep the
    previous process's time of day (see :func:`plan_restart`).

    A computation that fails (catalog-api not up yet, a restart mid-cycle) is re-run on a short
    backoff inside the interval instead of waiting a whole interval for the next cycle.
    """
    global _failed_computations
    interval = timedelta(hours=interval_hours)
    enabled = tuple(name for name in COMPUTATION_NAMES if name in set(computations))

    if start_minute is not None:
        now = _now()
        next_start = next_scheduled_start(now, start_minute, interval)
        try:
            last_success = await _read_last_successes(pool, enabled)
            has_history = await _read_has_history(pool, enabled)
        except Exception as error:
            # Without the log nothing can be said to be owed: wait for the start time, as before.
            logger.warning("⚠️ Scheduler: could not read the last runs; waiting for the next start time", error=describe_exception(error))
            last_success, has_history = {}, False
        cycle_started = next_start - interval  # the missed cycle's start: a run since then settles what it owed
        owed, due = plan_scheduled_restart(now, interval, start_minute, enabled, last_success, has_history=has_history)
        _failed_computations = list(owed)
        if "release_rarity" in owed and "release_rarity" not in due:
            logger.warning(
                "⚠️ Scheduler: release_rarity is owed from the last cycle but this restart is too long after its start to begin the walk; "
                "it runs at the next start time, or now with: analytics-engine run-now release_rarity",
                next_cycle_at=next_start.isoformat(),
            )
        if due:
            logger.info("↩️ Scheduler: finishing what the last scheduled cycle owed", computations=list(due), next_cycle_at=next_start.isoformat())
            await asyncio.sleep(SCHEDULER_STARTUP_DELAY_S)
            await _run_cycle(client, pool, due, next_start, milestone_years, cache, owed=set(owed) - set(due), since=cycle_started)
    else:
        await asyncio.sleep(SCHEDULER_STARTUP_DELAY_S)
        now = _now()
        try:
            last_success = await _read_last_successes(pool, enabled)
        except Exception as error:
            # Not knowing what ran is no reason to run nothing: run everything, as a first start does.
            logger.warning("⚠️ Scheduler: could not read the last successful runs; running every computation", error=describe_exception(error))
            last_success = {}
        due, resume_at = plan_restart(now, interval, enabled, last_success)
        next_start = resume_at or now + interval
        _failed_computations = list(due)
        if len(due) < len(enabled):
            logger.info(
                "⏭️ Scheduler: skipping computations that succeeded within the interval",
                skipped=[name for name in enabled if name not in due],
                next_cycle_at=next_start.isoformat(),
            )
        cycle_started = now
        if due:
            await _run_cycle(client, pool, due, next_start, milestone_years, cache, since=cycle_started)

    while True:
        logger.info("⏰ Scheduler: next cycle scheduled", at=next_start.isoformat())
        await _wait_for(pool, next_start, cycle_started)
        following = next_start + interval
        cycle_started = _now()
        await _run_cycle(client, pool, enabled, following, milestone_years, cache, since=cycle_started)
        if start_minute is not None and following <= _now():
            # The cycle outlasted the interval: wait for the next chosen start rather than start off-schedule.
            following = next_scheduled_start(_now(), start_minute, interval)
        next_start = following


async def _initialize_pool(config: InsightsConfig) -> AsyncPostgreSQLPool:
    """Connect the runtime database pool."""
    host, port = parse_postgres_host_port(config.postgres_host)
    pool = AsyncPostgreSQLPool(
        connection_params={
            "host": host,
            "port": port,
            "dbname": config.postgres_database,
            "user": config.postgres_username,
            "password": config.postgres_password,
        },
        max_connections=config.postgres_pool_max_size,
        min_connections=config.postgres_pool_min_size,
    )
    await pool.initialize()
    logger.info("🐘 PostgreSQL pool initialized")
    return pool


def _initialize_http_client(config: InsightsConfig) -> httpx.AsyncClient:
    """Build the authenticated client used by scheduled computations."""
    headers = {"User-Agent": USER_AGENT}
    if config.internal_secret:
        headers["X-Internal-Secret"] = config.internal_secret
    else:
        logger.warning("⚠️ INSIGHTS_INTERNAL_SECRET is not set — internal API calls will be rejected by the API")

    # Individual computations override this fallback with endpoint-specific read budgets.
    client = httpx.AsyncClient(base_url=config.api_base_url, timeout=endpoint_timeout(), headers=headers)
    logger.info("🔧 API HTTP client initialized", base_url=config.api_base_url)
    return client


async def _initialize_cache(config: InsightsConfig) -> tuple[aiovalkey.Valkey | None, InsightsCache | None]:
    """Build the Valkey cache. A Valkey that does not answer now is retried in the background, not given up on.

    The client connects lazily, so it is kept whether or not Valkey answers at startup. Retiring the
    previous generation is the first thing the cache does; when it fails the bump is owed, the cache is
    bypassed, and the same background retry that makes good any failed bump brings caching back once
    Valkey answers (a start-order race of seconds then costs seconds, not the life of the process).
    Only a client that cannot be built at all (an unusable URL) leaves caching off.
    """
    try:
        valkey_client = await aiovalkey.from_url(
            config.valkey_url,
            decode_responses=True,
            socket_timeout=VALKEY_SOCKET_TIMEOUT_S,
            socket_connect_timeout=VALKEY_SOCKET_TIMEOUT_S,
        )
    except Exception as error:
        logger.warning("⚠️ Valkey unavailable — caching disabled, falling back to PostgreSQL", error=describe_exception(error))
        return None, None
    cache = InsightsCache(valkey_client, ttl_seconds=config.schedule_hours * 3600)
    # A bump owed by a previous process died with it, and that process may have committed
    # rows its cached answers predate. Start in a fresh generation; a failure here is owed
    # and retried like any other (the cache is bypassed until it succeeds).
    if await cache.invalidate_all():
        logger.info("✅ Valkey cache initialized", ttl_hours=config.schedule_hours)
        if config.valkey_legacy_keys == "migrate":
            try:
                await cache.purge_legacy_keys()
            except Exception as error:
                logger.warning("⚠️ Could not purge legacy cache keys; they stay until the next restart", error=describe_exception(error))
    else:
        logger.warning(
            "⚠️ Valkey unavailable — caching is off and reads fall back to PostgreSQL; retrying in the background, health shows cache=bypassed until it answers"
        )
    return valkey_client, cache


async def _shutdown_runtime(
    scheduler_task: asyncio.Task[None] | None,
    valkey_client: aiovalkey.Valkey | None,
    http_client: httpx.AsyncClient | None,
    pool: AsyncPostgreSQLPool | None,
    health_server: HealthServer,
    cache: InsightsCache | None = None,
) -> None:
    """Release runtime resources in dependency order."""
    if scheduler_task:
        scheduler_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await scheduler_task
    if cache:
        # Its retry of an owed generation bump uses the Valkey client closed next.
        await cache.aclose()
    if valkey_client:
        await valkey_client.aclose()
    if http_client:
        await http_client.aclose()
    if pool:
        await pool.close()
    health_server.stop()
    shutdown_telemetry()


def _apply_timings(config: InsightsConfig) -> None:
    """Take the four time settings from the validated configuration (they are parsed there, not at import)."""
    global DATABASE_PROBE_TIMEOUT_S, READ_DEADLINE_S, RUNNING_STALE_AFTER_S, RETRY_BACKOFF_BASE_S
    DATABASE_PROBE_TIMEOUT_S = config.database_probe_timeout_s
    READ_DEADLINE_S = config.read_deadline_s
    RUNNING_STALE_AFTER_S = config.running_stale_after_s
    RETRY_BACKOFF_BASE_S = config.retry_backoff_s


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    """Manage service lifecycle — connect to databases and start scheduler."""
    global _config, _pool, _http_client, _valkey, _cache, _scheduler_task, _loop, _schema_verified, _database_error, _database_detail, _probe_task

    setup_logging(SERVICE_NAME, log_file=Path(f"/logs/{SERVICE_NAME}.log"))
    setup_telemetry(SERVICE_NAME)
    instrument_fastapi_app(_app)
    instrument_httpx()
    # The event-loop monitor must start from the running loop after telemetry setup.
    start_event_loop_monitor()
    logger.info("🚀 Analytics engine starting...")

    try:
        _config = InsightsConfig.from_env()
    except ValueError as error:
        reason = redact_secrets(str(error))
        logger.critical(f"❌ Analytics engine cannot start: {reason}")
        raise StartupError(reason) from error
    _apply_timings(_config)
    _loop = asyncio.get_running_loop()
    _schema_verified = False
    _probe_task = None
    _database_error, _database_detail = _NOT_CONNECTED, None

    health_srv = HealthServer(INSIGHTS_HEALTH_PORT, get_health_data)
    health_srv.start_background()
    logger.info("🏥 Health server started", port=INSIGHTS_HEALTH_PORT)

    _pool = await _initialize_pool(_config)
    try:
        await _require_insights_schema(_pool, _config.postgres_database)
    except StartupError as error:
        logger.critical(f"❌ Analytics engine cannot start: {error}")
        pool, _pool = _pool, None
        await _shutdown_runtime(None, None, None, pool, health_srv)
        raise
    try:
        await mark_interrupted_runs(_pool)
    except Exception as error:
        logger.warning("⚠️ Could not close runs left over from a previous process", error=describe_exception(error))
    _http_client = _initialize_http_client(_config)
    _valkey, _cache = await _initialize_cache(_config)

    _scheduler_task = asyncio.create_task(
        _scheduler_loop(
            _http_client,
            _pool,
            interval_hours=_config.schedule_hours,
            milestone_years=list(_config.milestone_years),
            cache=_cache,
            computations=_config.computations,
            start_minute=_config.schedule_start_minute,
        )
    )
    start_minute = _config.schedule_start_minute
    logger.info(
        "🔄 Scheduler started",
        interval_hours=_config.schedule_hours,
        start_utc=f"{start_minute // 60:02d}:{start_minute % 60:02d}" if isinstance(start_minute, int) else None,
        disabled=[name for name in COMPUTATION_NAMES if name not in _config.computations] or None,
    )

    logger.info("✅ Analytics engine ready", port=INSIGHTS_PORT)
    yield

    logger.info("🔧 Analytics engine shutting down...")
    await _shutdown_runtime(_scheduler_task, _valkey, _http_client, _pool, health_srv, _cache)
    logger.info("✅ Analytics engine stopped")


app = FastAPI(
    title="GrooveMap Analytics Engine",
    version=__version__,
    description="Precomputed analytics and music trends",
    default_response_class=JSONResponse,
    lifespan=lifespan,
    **api_docs_urls(os.getenv("INSIGHTS_API_DOCS")),
)


async def database_unavailable(request: Request, exc: Exception) -> JSONResponse:
    """Answer a read that PostgreSQL cannot serve with a JSON 503 rather than a bare 500."""
    logger.warning("⚠️ Read failed: PostgreSQL unavailable", path=request.url.path, error=describe_exception(exc))
    return JSONResponse(content={"error": "Database unavailable"}, status_code=503)


for _error in DATABASE_UNAVAILABLE_ERRORS:
    app.add_exception_handler(_error, database_unavailable)


# One overall deadline for a read that needs PostgreSQL: the pool's connection retries and a query the
# server never answers would otherwise hold a request for 16 to 20 s or more, long past what a caller
# (catalog-api's proxy) waits. It covers the cache lookup too, which has its own much shorter bounds.
READ_DEADLINE_S = DEFAULT_READ_DEADLINE_S  # INSIGHTS_READ_DEADLINE_S, applied by the lifespan


def _settled(task: asyncio.Future[Any]) -> None:
    """Retrieve a finished abandoned task's outcome so nothing logs it as never retrieved."""
    if not task.cancelled():
        task.exception()


def within_read_deadline(handler: Callable[..., Awaitable[JSONResponse]]) -> Callable[..., Awaitable[JSONResponse]]:
    """Answer 503 ``Database unavailable`` when ``handler`` has not finished within ``READ_DEADLINE_S``.

    The handler runs as its own task and the request stops waiting for it when the time is up,
    whatever cleanup the driver still has to do for the query it cancels.
    """

    @functools.wraps(handler)
    async def bounded(*args: Any, **kwargs: Any) -> JSONResponse:
        task = asyncio.ensure_future(handler(*args, **kwargs))
        try:
            done, _ = await asyncio.wait({task}, timeout=READ_DEADLINE_S)
        except asyncio.CancelledError:  # the client went away
            task.cancel()
            task.add_done_callback(_settled)
            raise
        if task in done:
            return task.result()
        task.cancel()
        task.add_done_callback(_settled)
        logger.warning("⚠️ Read failed: PostgreSQL did not answer in time", handler=handler.__name__, deadline_s=READ_DEADLINE_S)
        return JSONResponse(content={"error": "Database unavailable"}, status_code=503)

    return bounded


class ExplainedStartupFailureMiddleware:
    """Pure ASGI middleware: a :class:`StartupError` reaches the server without its traceback.

    Starlette hands a failed lifespan startup to the server as the formatted traceback, and
    uvicorn logs it whole. For a ``StartupError`` the lifespan has already logged the one line an
    operator needs, so the server gets no text: it logs only "Application startup failed.
    Exiting." and exits with status 3. Any other startup failure keeps its traceback.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "lifespan":
            await self.app(scope, receive, send)
            return

        async def send_explained(message: Message) -> None:
            # Starlette sends this from inside its ``except`` block, so the failure is the one being handled.
            if message["type"] == "lifespan.startup.failed" and isinstance(sys.exception(), StartupError):
                message = {**message, "message": ""}
            await send(message)

        await self.app(scope, receive, send_explained)


app.add_middleware(ExplainedStartupFailureMiddleware)


@app.get("/health")
async def health_check() -> JSONResponse:
    """Service health check endpoint (always HTTP 200; the readiness listener on 8009 maps status to 503)."""
    database_error = await _probe_database() if _pool else _NOT_CONNECTED
    return JSONResponse(content=_health_data(database_error))


_TIMESTAMP: TypeAdapter[datetime | None] = TypeAdapter(datetime | None)


def _computed_at(stamps: Iterable[datetime]) -> str | None:
    """The newest ``computed_at`` among the rows a response serves, as JSON, or null when it serves none.

    Every response carries it, so a consumer can tell how old the data is: a run that kept the
    previous snapshot leaves the rows, and so this time, where the run that wrote them put it.
    """
    newest: datetime | None = max(stamps, default=None)
    return cast("str | None", _TIMESTAMP.dump_python(newest, mode="json"))


@app.get("/api/insights/top-artists")
@within_read_deadline
async def top_artists(
    limit: int = Query(TOP_ARTISTS_STORED, ge=1, le=TOP_ARTISTS_STORED),
) -> JSONResponse:
    """Return top artists by centrality (precomputed)."""
    if not _pool:
        return JSONResponse(content={"error": "Service not ready"}, status_code=503)

    cache_key = f"insights:top-artists:{limit}"
    # Capture the cache generation BEFORE reading Postgres. A request that
    # straddles a recompute then writes back into the generation it actually
    # read from, which the scheduler has already retired — so it can never
    # re-cache pre-update data over fresh results.
    generation = await _cache.generation() if _cache else 0
    if _cache:
        cached = await _cache.get(cache_key, generation)
        if cached is not None:
            return JSONResponse(content=cached)

    async with _pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        await cursor.execute(
            "SELECT rank, artist_id, artist_name, edge_count, computed_at FROM insights.artist_centrality ORDER BY rank LIMIT %s",
            (limit,),
        )
        rows = await cursor.fetchall()

    items = [ArtistCentralityItem(rank=r[0], artist_id=r[1], artist_name=r[2], edge_count=r[3]).model_dump() for r in rows]
    result = {"metric": "centrality", "computed_at": _computed_at(r[4] for r in rows), "items": items, "count": len(items)}
    if _cache:
        await _cache.set(cache_key, result, generation)
    return JSONResponse(content=result)


@app.get("/api/insights/genre-trends")
@within_read_deadline
async def genre_trends(genre: str = Query(...)) -> JSONResponse:
    """Return release count per decade for a specific genre (precomputed)."""
    if not _pool:
        return JSONResponse(content={"error": "Service not ready"}, status_code=503)

    # No sanitization here on purpose: InsightsCache.versioned_key only strips
    # the fixed "insights:" literal prefix (removeprefix, not a split), and the
    # invalidation scan matches the constant glob "insights:g*" — interior
    # colons in `genre` are harmless. A prior `.replace(':', '_')` was a lossy,
    # non-injective mapping ("A:B" and "A_B" collided onto one key) that
    # defended against nothing while corrupting distinct genres' cached
    # responses (genre-cache-key collision regression).
    cache_key = f"insights:genre-trends:{genre}"
    # Capture the generation before the DB read so cache writes use one snapshot.
    generation = await _cache.generation() if _cache else 0
    if _cache:
        cached = await _cache.get(cache_key, generation)
        if cached is not None:
            return JSONResponse(content=cached)

    async with _pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        await cursor.execute(
            "SELECT genre, decade, release_count FROM insights.genre_trends WHERE genre = %s ORDER BY decade",
            (genre,),
        )
        rows = await cursor.fetchall()
        # The table is replaced as a whole, so its snapshot time dates this answer even for a genre
        # it has no rows for.
        await cursor.execute("SELECT max(computed_at) FROM insights.genre_trends")
        snapshot = await cursor.fetchone()

    trends = [GenreTrendItem(decade=r[1], release_count=r[2]).model_dump() for r in rows]
    peak = max(trends, key=lambda t: t["release_count"])["decade"] if trends else None
    resp = GenreTrendsResponse(
        genre=genre, trends=[GenreTrendItem(**t) for t in trends], peak_decade=peak, computed_at=snapshot[0] if snapshot else None
    )
    result = resp.model_dump(mode="json")
    # The genre is caller-supplied free text: an unknown one has no rows, and caching its empty answer
    # would let any caller mint a day-long key in a Valkey shared with catalog-api.
    if _cache and trends:
        await _cache.set(cache_key, result, generation)
    return JSONResponse(content=result)


@app.get("/api/insights/label-longevity")
@within_read_deadline
async def label_longevity(
    limit: int = Query(LABEL_LONGEVITY_STORED, ge=1, le=LABEL_LONGEVITY_STORED),
    include_placeholders: bool = Query(False),
) -> JSONResponse:
    """Return labels ranked by years of active operation (precomputed).

    Placeholders (Discogs entries for releases with no label, such as Not On Label) are left out
    unless ``include_placeholders`` is true. Then the top ``limit`` real labels come back with the
    placeholders that rank among them, in ranking order (years active, then releases, then label id),
    each flagged ``is_placeholder``. A real label's ``rank`` is the same either way.
    """
    if not _pool:
        return JSONResponse(content={"error": "Service not ready"}, status_code=503)

    # The two responses differ, so the flag is part of the key.
    cache_key = f"insights:label-longevity:{limit}:{'placeholders' if include_placeholders else 'real'}"
    # Read the generation BEFORE the DB read — see insights/cache.py.
    generation = await _cache.generation() if _cache else 0
    if _cache:
        cached = await _cache.get(cache_key, generation)
        if cached is not None:
            return JSONResponse(content=cached)

    columns = (
        "rank, label_id, label_name, first_year, last_year, years_active, total_releases, peak_decade, still_active, is_placeholder, computed_at"
    )
    async with _pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        if include_placeholders:
            # Real labels hold ranks 1..N and placeholders N+1 on, so rank alone would put a
            # placeholder last. Order by the ranking's own key so it appears where it ranks, and
            # keep only the placeholders that sort at or before the limit-th real label.
            await cursor.execute(
                f"SELECT {columns} FROM insights.label_longevity "  # noqa: S608 -- constant column list
                "WHERE rank <= %s OR is_placeholder "
                "ORDER BY years_active DESC, total_releases DESC, label_id ASC",
                (limit,),
            )
            rows = _trim_trailing_placeholders(list(await cursor.fetchall()), limit)
        else:
            await cursor.execute(
                f"SELECT {columns} FROM insights.label_longevity "  # noqa: S608 -- constant column list
                "WHERE NOT is_placeholder ORDER BY rank LIMIT %s",
                (limit,),
            )
            rows = await cursor.fetchall()

    items = [
        LabelLongevityItem(
            rank=r[0],
            label_id=r[1],
            label_name=r[2],
            first_year=r[3],
            last_year=r[4],
            years_active=r[5],
            total_releases=r[6],
            peak_decade=r[7],
            still_active=r[8],
            is_placeholder=r[9],
        ).model_dump()
        for r in rows
    ]
    result = {"computed_at": _computed_at(r[10] for r in rows), "items": items, "count": len(items)}
    if _cache:
        await _cache.set(cache_key, result, generation)
    return JSONResponse(content=result)


def _trim_trailing_placeholders(rows: list[Any], limit: int) -> list[Any]:
    """Drop the placeholders that rank after the last of the first ``limit`` real labels.

    ``rows`` is every real label up to ``rank <= limit`` plus every stored placeholder, in ranking
    order. With ``limit`` real labels, a placeholder ranking behind the last of them is not among
    them; with fewer, every label is listed and so is every placeholder.
    """
    real = [r for r in rows if not r[9]]
    if len(real) < limit:
        return rows
    last_real = max(i for i, r in enumerate(rows) if not r[9])
    return rows[: last_real + 1]


@app.get("/api/insights/release-rarity")
@within_read_deadline
async def release_rarity(limit: int = Query(50, ge=1, le=500)) -> JSONResponse:
    """Return releases ranked by rarity score (precomputed)."""
    if not _pool:
        return JSONResponse(content={"error": "Service not ready"}, status_code=503)

    cache_key = f"insights:release-rarity:{limit}"
    # Read the generation BEFORE the DB read — see insights/cache.py.
    generation = await _cache.generation() if _cache else 0
    if _cache:
        cached = await _cache.get(cache_key, generation)
        if cached is not None:
            return JSONResponse(content=cached)

    async with _pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        await cursor.execute(
            "SELECT release_id, title, artist_name, year, rarity_score, tier, "
            "hidden_gem_score, pressing_scarcity, label_catalog, "
            "format_rarity, temporal_scarcity, graph_isolation, "
            "collection_prevalence, media_families, family_signals, medium_rarity, computed_at "
            "FROM insights.release_rarity ORDER BY rarity_score DESC, release_id ASC LIMIT %s",
            (limit,),
        )
        rows = await cursor.fetchall()

    items = [
        ReleaseRarity(
            release_id=r[0],
            title=r[1],
            artist_name=r[2],
            year=r[3],
            rarity_score=r[4],
            tier=r[5],
            hidden_gem_score=r[6],
            pressing_scarcity=r[7],
            label_catalog=r[8],
            format_rarity=r[9],
            temporal_scarcity=r[10],
            graph_isolation=r[11],
            collection_prevalence=r[12],
            media_families=r[13] or [],
            family_signals=r[14] or {},
            medium_rarity=r[15],
        ).model_dump()
        for r in rows
    ]
    result = {"computed_at": _computed_at(r[16] for r in rows), "items": items, "count": len(items)}
    if _cache:
        await _cache.set(cache_key, result, generation)
    return JSONResponse(content=result)


@app.get("/api/insights/this-month")
@within_read_deadline
async def this_month() -> JSONResponse:
    """Return releases with notable anniversaries this calendar month (precomputed)."""
    if not _pool:
        return JSONResponse(content={"error": "Service not ready"}, status_code=503)

    now = datetime.now(UTC)
    cache_key = f"insights:this-month:{now.year}-{now.month}"
    # Read the generation BEFORE the DB read — see insights/cache.py.
    generation = await _cache.generation() if _cache else 0
    if _cache:
        cached = await _cache.get(cache_key, generation)
        if cached is not None:
            return JSONResponse(content=cached)

    async with _pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        await cursor.execute(
            "SELECT master_id, title, artist_name, release_year, anniversary, computed_at "
            "FROM insights.monthly_anniversaries "
            "WHERE computed_year = %s AND computed_month = %s "
            "ORDER BY anniversary DESC, release_year ASC",
            (now.year, now.month),
        )
        rows = await cursor.fetchall()

    items = [
        AnniversaryItem(
            master_id=r[0],
            title=r[1],
            artist_name=r[2],
            release_year=r[3],
            anniversary=r[4],
        ).model_dump()
        for r in rows
    ]
    result = {"month": now.month, "year": now.year, "computed_at": _computed_at(r[5] for r in rows), "items": items, "count": len(items)}
    if _cache and items:
        # Only cache non-empty results to avoid caching stale empty data
        # on the 1st of a new month before the scheduler has run
        await _cache.set(cache_key, result, generation)
    return JSONResponse(content=result)


@app.get("/api/insights/data-completeness")
@within_read_deadline
async def data_completeness() -> JSONResponse:
    """Return data completeness scores per entity type (precomputed)."""
    if not _pool:
        return JSONResponse(content={"error": "Service not ready"}, status_code=503)

    cache_key = "insights:data-completeness"
    # Read the generation BEFORE the DB read — see insights/cache.py.
    generation = await _cache.generation() if _cache else 0
    if _cache:
        cached = await _cache.get(cache_key, generation)
        if cached is not None:
            return JSONResponse(content=cached)

    async with _pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        await cursor.execute(
            "SELECT entity_type, total_count, with_image, with_year, "
            "with_country, with_genre, completeness_pct, computed_at "
            "FROM insights.data_completeness ORDER BY entity_type"
        )
        rows = await cursor.fetchall()

    items = [
        DataCompletenessItem(
            entity_type=r[0],
            total_count=r[1],
            with_image=r[2],
            with_year=r[3],
            with_country=r[4],
            with_genre=r[5],
            completeness_pct=float(r[6]) if r[6] is not None else None,
        ).model_dump()
        for r in rows
    ]
    result = {"computed_at": _computed_at(r[7] for r in rows), "items": items, "count": len(items)}
    if _cache:
        await _cache.set(cache_key, result, generation)
    return JSONResponse(content=result)


@app.get("/api/insights/activity-summary")
@within_read_deadline
async def activity_summary(days: int = Query(ACTIVITY_SUMMARY_DEFAULT_DAYS, ge=1, le=ACTIVITY_SUMMARY_MAX_DAYS)) -> JSONResponse:
    """Return consented first-party activity per day, by event type and by ranking policy.

    Reads only the precomputed summary. The raw `activity` tables are never touched on a
    request path: the consent filter runs in the scheduled computation, and what an operator
    sees here is its output.
    """
    if not _pool:
        return JSONResponse(content={"error": "Service not ready"}, status_code=503)

    cutoff = (datetime.now(UTC) - timedelta(days=days - 1)).date()
    # The cutoff moves with the date, so the date is in the key: after UTC midnight an entry
    # cached under yesterday's cutoff is no longer the answer for the same `days`.
    cache_key = f"insights:activity-summary:{days}:{cutoff.isoformat()}"
    # Read the generation BEFORE the DB read — see insights/cache.py.
    generation = await _cache.generation() if _cache else 0
    if _cache:
        cached = await _cache.get(cache_key, generation)
        if cached is not None:
            return JSONResponse(content=cached)

    async with _pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        await cursor.execute(
            "SELECT summary_date, dimension, dimension_key, record_count, subject_count, candidate_set_count, computed_at "
            "FROM insights.activity_summary "
            "WHERE summary_date >= %s "
            "ORDER BY summary_date DESC, dimension, dimension_key",
            (cutoff,),
        )
        rows = await cursor.fetchall()

    items = [
        ActivitySummaryItem(
            summary_date=r[0],
            dimension=r[1],
            dimension_key=r[2],
            record_count=r[3],
            subject_count=r[4],
            candidate_set_count=r[5],
        ).model_dump(mode="json")
        for r in rows
    ]
    result = {"days": days, "since": cutoff.isoformat(), "computed_at": _computed_at(r[6] for r in rows), "items": items, "count": len(items)}
    if _cache:
        await _cache.set(cache_key, result, generation)
    return JSONResponse(content=result)


@app.get("/api/insights/style-atlas")
@within_read_deadline
async def style_atlas() -> JSONResponse:
    """Return the latest month's Genre Atlas: sectors, style and ghost nodes, lifecycles, and landmark masters.

    Stages are derived on read from the stored release-year counts. Before the first monthly
    run the response is empty (no month, no genres or styles), not an error.
    """
    if not _pool:
        return JSONResponse(content={"error": "Service not ready"}, status_code=503)

    cache_key = "insights:style-atlas"
    # Read the generation BEFORE the DB read — see insights/cache.py.
    generation = await _cache.generation() if _cache else 0
    if _cache:
        cached = await _cache.get(cache_key, generation)
        if cached is not None:
            return JSONResponse(content=cached)

    async with _pool.connection() as conn, conn.cursor() as cursor:
        atlas = await read_style_atlas(cursor)

    result = atlas.model_dump(mode="json")
    if _cache:
        await _cache.set(cache_key, result, generation)
    return JSONResponse(content=result)


@app.get("/api/insights/style-atlas/cotags")
@within_read_deadline
async def style_atlas_cotags(style: str = Query(...)) -> JSONResponse:
    """Return the styles that most often share releases with ``style``, ranked 1 to 25.

    A style with no stored co-tags, including an unknown one, gets an empty list rather than
    an error. The catalog API's proxy forwards to this path.
    """
    if not _pool:
        return JSONResponse(content={"error": "Service not ready"}, status_code=503)

    # See genre_trends: interior colons in `style` are harmless in the cache key.
    cache_key = f"insights:style-atlas:cotags:{style}"
    # Read the generation BEFORE the DB read — see insights/cache.py.
    generation = await _cache.generation() if _cache else 0
    if _cache:
        cached = await _cache.get(cache_key, generation)
        if cached is not None:
            return JSONResponse(content=cached)

    async with _pool.connection() as conn, conn.cursor() as cursor:
        cotags = await read_style_cotags(cursor, style)

    result = [cotag.model_dump(mode="json") for cotag in cotags]
    # Caller-supplied free text: an unknown style has no co-tags, and its empty answer is not cached
    # (see genre_trends).
    if _cache and result:
        await _cache.set(cache_key, result, generation)
    return JSONResponse(content=result)


@app.get("/api/insights/status")
@within_read_deadline
async def computation_status() -> JSONResponse:
    """Return the latest computation status for each insight type."""
    if not _pool:
        return JSONResponse(content={"error": "Service not ready"}, status_code=503)

    insight_types = COMPUTATION_NAMES
    statuses: list[dict[str, Any]] = []

    stale_before = datetime.now(UTC) - timedelta(seconds=RUNNING_STALE_AFTER_S)
    async with _pool.connection() as conn, conn.cursor() as cursor:
        cursor = cast("Any", cursor)
        for itype in insight_types:
            await cursor.execute(
                "SELECT insight_type, status, completed_at, duration_ms, started_at "
                "FROM insights.computation_log "
                "WHERE insight_type = %s ORDER BY started_at DESC LIMIT 1",
                (itype,),
            )
            row = await cursor.fetchone()
            if not row:
                statuses.append(ComputationStatus(insight_type=itype, status="never_run").model_dump(mode="json"))
                continue
            status, last_computed = row[1], row[2]
            if status != "completed":
                # A run that did not finish says nothing about when the data was last computed, so
                # last_computed always names the last run that did. An unfinished run is reported as
                # such: a run older than any computation takes has lost its process, whether or not a
                # restart has swept it yet.
                if status == "running":
                    status = "stale" if row[4] < stale_before else "running"
                await cursor.execute(
                    "SELECT completed_at FROM insights.computation_log "
                    "WHERE insight_type = %s AND status = 'completed' ORDER BY started_at DESC LIMIT 1",
                    (itype,),
                )
                completed = await cursor.fetchone()
                last_computed = completed[0] if completed else None
            statuses.append(
                ComputationStatus(
                    insight_type=row[0],
                    status=status,
                    last_computed=last_computed,
                    duration_ms=row[3],
                ).model_dump(mode="json")
            )

    return JSONResponse(content={"statuses": statuses})


def main() -> None:
    """Run the GrooveMap analytics engine."""
    print(STARTUP_BANNER)
    uvicorn.run(app, host=bind_host(), port=INSIGHTS_PORT, log_level=os.getenv("LOG_LEVEL", "INFO").lower())


if __name__ == "__main__":
    main()
