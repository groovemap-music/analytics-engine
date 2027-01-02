"""``analytics-engine run-now``: run computations at once, outside the schedule.

The scheduler decides when computations run: a restart inside the interval skips what succeeded,
and with ``INSIGHTS_SCHEDULE_START`` a computation waits for the next start time. This is the
operator's lever for the rest: after a catalog reload, after a consent revocation, or to finish a
computation a restart left owed::

    analytics-engine run-now activity_summary
    analytics-engine run-now genre_trends artist_centrality
    analytics-engine run-now --all

It is safe beside a running engine. Each computation takes a database lock
(:func:`insights.computations.computation_lock`) that the scheduler takes too, so the same
computation never runs twice at once: a busy one is reported and the exit code is 1. The cache
generation advances as in a cycle, so the running engine serves the new rows. It does not touch the
engine's own state, so ``/health`` there still reports what its scheduler did.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from common import setup_logging

from insights.computations import BUSY_MESSAGE, COMPUTATION_NAMES, computation_lock, run_all_computations
from insights.errors import describe_exception


if TYPE_CHECKING:
    from collections.abc import Sequence

USAGE = f"""\
usage: analytics-engine run-now (--all | COMPUTATION [COMPUTATION ...])

  --all         run every computation, including release_rarity (1 to 1.5 hours)
  COMPUTATION   one or more of: {", ".join(COMPUTATION_NAMES)}

Exits 0 when every computation succeeded, 1 when one failed or is already running elsewhere
(the scheduler or another run-now holds it), 2 on a usage error, 3 when the computations
succeeded but the engine's cache could not be told (answers it cached may be stale until they expire).
"""

EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_CACHE_STALE = 3
# A generation bump that failed is retried this often, a second apart, before run-now gives up on the cache.
CACHE_BUMP_ATTEMPTS = 3


def parse_names(args: Sequence[str]) -> tuple[str, ...]:
    """The computations ``args`` select, in cycle order. Raises ``ValueError`` with the reason when they select none or an unknown one."""
    names = [arg for arg in args if arg != "--all"]
    if "--all" in args:
        if names:
            raise ValueError("give --all or computation names, not both")
        return COMPUTATION_NAMES
    if not names:
        raise ValueError("name at least one computation, or pass --all")
    unknown = [name for name in names if name not in COMPUTATION_NAMES]
    if unknown:
        raise ValueError(f"unknown computations {', '.join(unknown)}")
    return tuple(name for name in COMPUTATION_NAMES if name in names)


async def _open_runtime() -> tuple[Any, Any, Any, Any, Any]:
    """Connect what a computation needs: ``(config, pool, client, cache, valkey)``. Valkey is optional."""
    from insights.config import InsightsConfig  # noqa: PLC0415
    from insights.insights import _initialize_cache, _initialize_http_client, _initialize_pool, _require_insights_schema  # noqa: PLC0415

    config = InsightsConfig.from_env()
    pool = await _initialize_pool(config)
    try:
        await _require_insights_schema(pool, config.postgres_database)
    except BaseException:
        await pool.close()
        raise
    client = _initialize_http_client(config)
    valkey, cache = await _initialize_cache(config)
    return config, pool, client, cache, valkey


async def _close_runtime(pool: Any, client: Any, cache: Any, valkey: Any) -> None:
    if cache is not None:
        await cache.aclose()
    if valkey is not None:
        await valkey.aclose()
    await client.aclose()
    await pool.close()


async def _settle_cache(cache: Any) -> str | None:
    """Make sure the running engine's cache generation advanced; the reason it may not have, or None.

    A run that changed rows but could not advance the generation leaves the engine answering from
    cached results that still hold what the run removed (a revoked subject's counts, for one), until
    they expire. The engine's own cache retries an owed bump in the background; this process is
    about to exit, so it retries a few times and then says so.
    """
    if cache is None:
        return "Valkey could not be reached from here, so the running engine's cache was not told; answers it cached stay until they expire"
    for attempt in range(CACHE_BUMP_ATTEMPTS):
        if not cache.bump_owed:
            return None
        if attempt:
            await asyncio.sleep(1.0)
        await cache.invalidate_all()
    if cache.bump_owed:
        return "the cache generation could not be advanced, so the running engine may serve answers cached before this run until they expire"
    return None


async def run_now(names: Sequence[str]) -> tuple[dict[str, int], dict[str, str], str | None]:
    """Run ``names`` once; return ``(rows per computation that succeeded, error per computation that did not, a warning about the cache or None)``."""
    config, pool, client, cache, valkey = await _open_runtime()
    errors: dict[str, str] = {}
    try:
        results = await run_all_computations(
            client,
            pool,
            milestone_years=list(config.milestone_years),
            cache=cache,
            only=set(names),
            errors=errors,
            guard=partial(computation_lock, pool),
        )
        cache_warning = await _settle_cache(cache)
    finally:
        await _close_runtime(pool, client, cache, valkey)
    return results, errors, cache_warning


def main(argv: Sequence[str]) -> NoReturn:
    """Run the computations ``argv`` names, print one line each, and exit with the code in :data:`USAGE`."""
    if list(argv) in (["-h"], ["--help"]):
        sys.stdout.write(USAGE)
        sys.exit(0)
    try:
        names = parse_names(argv)
    except ValueError as error:
        sys.stderr.write(f"analytics-engine run-now: {error}\n{USAGE}")
        sys.exit(EXIT_USAGE)
    with contextlib.suppress(Exception):
        setup_logging("analytics-engine-run-now", log_file=Path("/logs/analytics-engine-run-now.log"))
    try:
        results, errors, cache_warning = asyncio.run(run_now(names))
    except Exception as error:
        sys.stderr.write(f"analytics-engine run-now: could not start: {describe_exception(error)}\n")
        sys.exit(EXIT_FAILED)
    for name in names:
        if name in errors:
            note = (
                "busy: already running (the scheduler or another run-now holds it); try again when it finishes"
                if errors[name] == BUSY_MESSAGE
                else errors[name]
            )
            sys.stdout.write(f"{name}: FAILED {note}\n")
        else:
            sys.stdout.write(f"{name}: ok ({results.get(name, 0)} rows)\n")
    if cache_warning:
        sys.stderr.write(f"analytics-engine run-now: WARNING: {cache_warning}\n")
    if errors:
        sys.exit(EXIT_FAILED)
    sys.exit(EXIT_CACHE_STALE if cache_warning else 0)
