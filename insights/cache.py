"""Valkey cache for precomputed insight results.

Uses cache-aside (lazy loading) with a **generation-versioned key namespace**.
All operations are safe — Valkey failures fall through silently so the service
can always fall back to PostgreSQL. After a failed call the cache is skipped for a short
cooldown, so a hung Valkey costs one client timeout, not one per cache call per request.

Why a generation, not a plain DELETE
------------------------------------
Cache-aside is a read-then-populate pair with an unbounded gap between the two
(the endpoint reads Postgres, exits the connection context — a real cooperative
scheduling yield — then serialises and writes to Valkey). The scheduler
concurrently does DELETE+INSERT in a transaction and then invalidates.

With a plain SCAN+DELETE invalidation the two can interleave as:

1. endpoint reads the OLD rows from Postgres,
2. scheduler commits the NEW rows and invalidates the cache,
3. endpoint's ``set`` lands — writing the stale result *after* the invalidation.

That stale entry then survives with TTL = ``schedule_hours`` (24h by default)
and is served to every subsequent request until the *next* cycle's
invalidation, masking freshly computed data for a full day.

Versioning the namespace removes the race instead of narrowing it. Every key is
written as ``insights:g{generation}:...``, and the scheduler bumps the
generation on invalidation. A request captures the generation *before* its
database read, so a request that straddles a recompute writes into the OLD
generation's namespace — which nobody reads any more — while readers arriving
after the bump miss cleanly and repopulate from the new data. There is no
ordering requirement between the endpoint's ``set`` and the scheduler's
invalidation at all.

A bump that fails is owed, not forgotten
----------------------------------------
The bump is the only thing that retires answers cached before a recompute, and
those answers live for a full schedule interval. When the INCR fails (Valkey
restarting, a dropped connection), the scheduler cannot just log it and move on:
the previous generation's entries would keep answering with the old rows until
their TTL, behind a computation reported ``completed``. So a failed bump is
*owed*. While one is owed the cache is bypassed entirely — reads miss and writes
are dropped, so every request answers from PostgreSQL — and a background task
retries the bump with backoff until it succeeds. Only a successful bump settles
the debt, and only if no later bump failed meanwhile (that one retired rows the
successful INCR may have preceded).

The debt lives in this process, which runs both the scheduler and the read
endpoints. A restart would lose it, so the service also advances the generation
once at startup (see ``insights.insights._initialize_cache``).
"""

import asyncio
import contextlib
import json
import re
import time
from typing import Any

import structlog
from common.config import valkey_key, valkey_key_prefix, valkey_pattern

from insights.telemetry import record_cache_read


logger = structlog.get_logger(__name__)

# A cached response body: an object, or a bare list for the endpoints that return one.
type CachedValue = dict[str, Any] | list[Any]

# Every key and scan pattern below goes through ``valkey_key`` / ``valkey_pattern``
# so it lives under the configured ``VALKEY_KEY_PREFIX`` (default ``groovemap:``).
# The names here are the unprefixed suffixes; SCAN returns keys that already carry
# the prefix, so they are never prefixed a second time.

# The monotonically increasing cache generation.
#
# Deliberately OUTSIDE the "insights:g*" sweep: invalidate_all scans and
# deletes that namespace, and deleting the generation counter would roll the
# namespace back to g0 and resurrect keys from an earlier generation.
GENERATION_KEY_NAME = "insights-generation"

# Only generation-scoped keys belong to this cache. Scanning "insights:*" would
# also sweep the API service's own "insights:data-completeness" entry (a 6h
# cache) when both services share a Valkey. The glob "insights:g*" is still wider
# than that ("insights:genre-..."), so matches are re-checked against the regex.
_VERSIONED_KEY_GLOB = "insights:g*"
_VERSIONED_KEY_RE = re.compile(r"insights:g\d+:")


def generation_key() -> str:
    """Return the prefixed key holding the cache generation counter."""
    return valkey_key(GENERATION_KEY_NAME)


# Backoff for retrying an owed generation bump: the first retry comes quickly (a Valkey
# restart is usually brief), later ones settle at a pace that does not flood the log.
RETRY_INITIAL_DELAY_S = 1.0
RETRY_MAX_DELAY_S = 60.0


# After a Valkey call fails, skip the cache for this long. A hung Valkey otherwise costs every
# request one client timeout per cache call (generation, get, set) for as long as the hang lasts.
FAILURE_COOLDOWN_S = 5.0


class InsightsCache:
    """Valkey cache for precomputed insight results, keyed by generation."""

    def __init__(
        self,
        valkey: Any,
        ttl_seconds: int,
        *,
        retry_initial_delay_s: float = RETRY_INITIAL_DELAY_S,
        retry_max_delay_s: float = RETRY_MAX_DELAY_S,
        failure_cooldown_s: float = FAILURE_COOLDOWN_S,
    ) -> None:
        self._valkey = valkey
        self._ttl = ttl_seconds
        self._retry_initial_delay_s = retry_initial_delay_s
        self._retry_max_delay_s = retry_max_delay_s
        # True from a failed generation bump until a later one succeeds; the cache is bypassed meanwhile.
        self._bump_owed = False
        # Counts failed bumps, so a success can tell whether one failed while its INCR was in flight.
        self._failed_bumps = 0
        self._retry_task: asyncio.Task[None] | None = None
        self._failure_cooldown_s = failure_cooldown_s
        # time.monotonic() before which the cache is skipped, set by a failed read or write.
        self._skip_until = 0.0

    def _in_cooldown(self) -> bool:
        return time.monotonic() < self._skip_until

    def _note_failure(self) -> None:
        self._skip_until = time.monotonic() + self._failure_cooldown_s

    @property
    def bump_owed(self) -> bool:
        """Whether a generation bump failed and has not yet been made good (the cache is bypassed)."""
        return self._bump_owed

    @property
    def state(self) -> str:
        """``on`` while the cache serves, ``bypassed`` while a bump is owed or Valkey recently failed."""
        return "bypassed" if self._bump_owed or self._in_cooldown() else "on"

    @staticmethod
    def versioned_key(key: str, generation: int) -> str:
        """Return ``key`` rewritten into ``generation``'s namespace.

        Accepts keys with or without the legacy ``insights:`` prefix so call
        sites can keep using their existing cache-key strings.
        """
        suffix = key.removeprefix("insights:")
        return valkey_key("insights", f"g{generation}", suffix)

    async def generation(self) -> int | None:
        """Return the current cache generation, or ``None`` when it is not known.

        Callers MUST read this *before* their database read, and pass the same
        value to both :meth:`get` and :meth:`set`, so a request that straddles a
        recompute writes to the generation it actually read from.

        Returns ``0`` when the counter is unset. Returns ``None`` — which :meth:`get`
        and :meth:`set` treat as "bypass the cache" — while a generation bump is
        owed (the stored counter still names the generation holding superseded
        answers) or when the counter cannot be read (any guess could name a
        generation holding superseded answers).
        """
        if self._bump_owed or self._in_cooldown():
            return None
        try:
            raw = await self._valkey.get(generation_key())
            if raw is None:
                return 0
            return int(raw)
        except Exception:
            self._note_failure()
            logger.debug("⚠️ Cache generation read failed, bypassing the cache")
            return None

    async def get(self, key: str, generation: int | None) -> CachedValue | None:
        """Get a cached value from ``generation``. Returns None on miss, bypass or Valkey error.

        The cache is bypassed (a miss, without touching Valkey) when ``generation`` is
        unknown or a generation bump is owed — checked here too, because the bump may
        have failed after the caller read the generation.

        Records ``groovemap.api.cache`` for every read; a Valkey error or a bypass counts
        as a miss, matching this method's own fall-through-to-database behavior.
        """
        if generation is None or self._bump_owed or self._in_cooldown():
            record_cache_read(hit=False)
            return None
        try:
            raw = await self._valkey.get(self.versioned_key(key, generation))
            if raw is None:
                record_cache_read(hit=False)
                return None
            result: CachedValue = json.loads(raw)
            record_cache_read(hit=True)
            return result
        except Exception:
            self._note_failure()
            logger.debug("⚠️ Cache get failed, falling through to database", key=key)
            record_cache_read(hit=False)
            return None

    async def set(self, key: str, value: CachedValue, generation: int | None) -> None:
        """Cache a value in ``generation`` with TTL. Silently fails if Valkey is down.

        Writing into a superseded generation is harmless by construction: those
        keys are unreachable and expire on their own. Nothing is written when
        ``generation`` is unknown or a bump is owed: the generation still being
        served would then hold the value, whatever rows it was read from.
        """
        if generation is None or self._bump_owed or self._in_cooldown():
            return
        try:
            await self._valkey.set(
                self.versioned_key(key, generation),
                json.dumps(value, default=str),
                ex=self._ttl,
            )
        except Exception:
            self._note_failure()
            logger.debug("⚠️ Cache set failed", key=key)

    async def invalidate_all(self) -> bool:
        """Retire the current generation and reclaim its keys; return whether the generation advanced.

        Bumping the generation is what actually invalidates: it happens
        atomically (INCR) and takes effect for every subsequent reader
        immediately. The SCAN+DELETE that follows is only housekeeping to free
        memory sooner than the TTL would; keys belonging to the new generation
        are deliberately skipped, since a request may already have populated
        them from freshly committed data.

        Never raises. When the bump fails it is owed: the cache is bypassed and a
        background task retries it until it succeeds (see the module docstring).
        """
        failed_before = self._failed_bumps
        try:
            generation = int(await self._valkey.incr(generation_key()))
        except Exception:
            self._owe_bump()
            return False

        # A bump that failed while this INCR was in flight may have retired rows committed
        # after it, so only a bump with no later failure settles the debt.
        if self._bump_owed and self._failed_bumps == failed_before:
            self._bump_owed = False
            logger.info("✅ Owed cache generation bump made good, cache back in use", generation=generation)
        logger.info("🔄 Cache generation advanced", generation=generation)

        await self._reclaim_superseded(generation)
        return True

    async def aclose(self) -> None:
        """Stop retrying an owed bump. Call before closing the Valkey client."""
        task, self._retry_task = self._retry_task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def _owe_bump(self) -> None:
        """Record a failed bump: bypass the cache and make sure a retry is scheduled."""
        self._failed_bumps += 1
        if not self._bump_owed:
            logger.warning("⚠️ Cache generation bump failed — bypassing the cache until a retry succeeds")
        self._bump_owed = True
        if self._retry_task is None or self._retry_task.done():
            self._retry_task = asyncio.create_task(self._retry_owed_bump(), name="insights-cache-bump-retry")

    async def _retry_owed_bump(self) -> None:
        """Retry the owed bump with capped exponential backoff until one settles it."""
        delay = self._retry_initial_delay_s
        attempts = 0
        while self._bump_owed:
            await asyncio.sleep(delay)
            attempts += 1
            if not await self.invalidate_all():
                logger.debug("⚠️ Owed cache generation bump retry failed", attempts=attempts, next_retry_s=delay)
            delay = min(delay * 2, self._retry_max_delay_s)

    async def _reclaim_superseded(self, generation: int) -> None:
        """Delete keys from generations before ``generation`` (housekeeping; failures are non-fatal)."""
        current_prefix = valkey_key("insights", f"g{generation}") + ":"
        try:
            cursor: str | int = "0"
            deleted = 0
            while True:
                cursor, keys = await self._valkey.scan(cursor=int(cursor), match=valkey_pattern(_VERSIONED_KEY_GLOB), count=100)
                stale = [k for k in keys if _is_versioned(_as_str(k)) and not _as_str(k).startswith(current_prefix)]
                if stale:
                    await self._valkey.delete(*stale)
                    deleted += len(stale)
                if int(cursor) == 0:
                    break
            if deleted:
                logger.info("🔄 Cache invalidated", keys_deleted=deleted, generation=generation)
        except Exception:
            # Non-fatal: the generation bump already invalidated the cache.
            logger.debug("⚠️ Cache key reclamation failed")

    async def purge_legacy_keys(self) -> int:
        """Delete keys this service wrote before key prefixes existed; return how many.

        Only for a stack that previously ran unprefixed on its own dedicated Valkey,
        enabled explicitly through ``VALKEY_LEGACY_KEYS=migrate``. The prefixed namespace
        starts empty with its own generation counter, so nothing stale is ever served;
        what the old keys would leave behind is memory: the generation counter has no
        TTL, and on a ``noeviction`` instance it would stay forever.

        Touches only the exact known legacy shapes: the ``insights-generation`` counter
        and ``insights:g<digits>:*`` entries (which carry a TTL and would age out on
        their own). Never runs without a prefix, because then the "legacy" names are
        the live ones.
        """
        if not valkey_key_prefix():
            logger.warning("⚠️ Legacy key cleanup skipped: VALKEY_KEY_PREFIX is empty, unprefixed keys are the live ones")
            return 0
        deleted = 0
        try:
            deleted += int(await self._valkey.delete(GENERATION_KEY_NAME))
            cursor: str | int = "0"
            while True:
                cursor, keys = await self._valkey.scan(cursor=int(cursor), match=_VERSIONED_KEY_GLOB, count=100)
                legacy = [k for k in keys if _VERSIONED_KEY_RE.match(_as_str(k))]
                if legacy:
                    deleted += int(await self._valkey.delete(*legacy))
                if int(cursor) == 0:
                    break
        except Exception:
            logger.warning("⚠️ Legacy key cleanup failed", deleted=deleted)
            return deleted
        logger.info("🧹 Legacy unprefixed cache keys removed", keys_deleted=deleted)
        return deleted


def _is_versioned(key: str) -> bool:
    """Whether ``key`` (as returned by SCAN, prefix included) is a generation-scoped cache key."""
    return _VERSIONED_KEY_RE.match(key, len(valkey_key_prefix())) is not None


def _as_str(key: Any) -> str:
    """Normalise a Valkey key to str (clients may return bytes)."""
    return key.decode() if isinstance(key, bytes) else str(key)
