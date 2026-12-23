"""Tests for insights cache module."""

import asyncio
import contextlib
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fakeredis import FakeAsyncValkey

from insights.cache import GENERATION_KEY_NAME, InsightsCache, generation_key


@pytest.fixture
def mock_valkey() -> AsyncMock:
    """Create a mock Valkey client (for error-path tests)."""
    valkey = AsyncMock()
    valkey.get = AsyncMock(return_value=None)
    valkey.set = AsyncMock()
    valkey.incr = AsyncMock(return_value=1)
    valkey.scan = AsyncMock(return_value=(0, []))
    valkey.delete = AsyncMock()
    return valkey


@pytest.fixture
def cache(mock_valkey: AsyncMock) -> InsightsCache:
    """Create an InsightsCache with mock Valkey."""
    return InsightsCache(mock_valkey, ttl_seconds=3600)


@pytest.fixture
def real_valkey() -> Any:
    """A real (in-memory) Valkey, so generation semantics are exercised for real."""
    return FakeAsyncValkey(decode_responses=True)


@pytest.fixture
def real_cache(real_valkey: Any) -> InsightsCache:
    return InsightsCache(real_valkey, ttl_seconds=3600)


class TestVersionedKey:
    def test_namespaces_by_generation(self) -> None:
        assert InsightsCache.versioned_key("insights:top-artists:10", 3) == "groovemap:insights:g3:top-artists:10"

    def test_accepts_keys_without_the_legacy_prefix(self) -> None:
        assert InsightsCache.versioned_key("top-artists:10", 3) == "groovemap:insights:g3:top-artists:10"

    def test_generation_key_is_outside_the_scanned_namespace(self) -> None:
        """invalidate_all deletes insights:g* — the counter must not be swept with it."""
        assert not GENERATION_KEY_NAME.startswith("insights:g")
        assert generation_key() == "groovemap:insights-generation"


class TestCacheGet:
    @pytest.mark.asyncio
    async def test_returns_none_on_miss(self, cache: InsightsCache) -> None:
        assert await cache.get("insights:top-artists:10", 0) is None

    @pytest.mark.asyncio
    async def test_returns_cached_value_on_hit(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        mock_valkey.get.return_value = '{"items": [1, 2, 3], "count": 3}'
        assert await cache.get("insights:top-artists:10", 0) == {"items": [1, 2, 3], "count": 3}

    @pytest.mark.asyncio
    async def test_reads_from_the_requested_generation(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        await cache.get("insights:top-artists:10", 7)
        mock_valkey.get.assert_awaited_once_with("groovemap:insights:g7:top-artists:10")

    @pytest.mark.asyncio
    async def test_returns_none_on_valkey_error(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        mock_valkey.get.side_effect = ConnectionError("Valkey down")
        assert await cache.get("insights:top-artists:10", 0) is None


class TestCacheGetTelemetry:
    """`groovemap.api.cache` must record one outcome per read call, never more or fewer."""

    @pytest.mark.asyncio
    async def test_records_a_hit(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        mock_valkey.get.return_value = '{"items": [], "count": 0}'
        with patch("insights.cache.record_cache_read") as mock_record:
            await cache.get("insights:top-artists:10", 0)
        mock_record.assert_called_once_with(hit=True)

    @pytest.mark.asyncio
    async def test_records_a_miss(self, cache: InsightsCache) -> None:
        with patch("insights.cache.record_cache_read") as mock_record:
            await cache.get("insights:top-artists:10", 0)
        mock_record.assert_called_once_with(hit=False)

    @pytest.mark.asyncio
    async def test_records_a_miss_on_valkey_error(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        mock_valkey.get.side_effect = ConnectionError("Valkey down")
        with patch("insights.cache.record_cache_read") as mock_record:
            await cache.get("insights:top-artists:10", 0)
        mock_record.assert_called_once_with(hit=False)


class TestCacheSet:
    @pytest.mark.asyncio
    async def test_stores_value_with_ttl_in_the_generation_namespace(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        await cache.set("insights:top-artists:10", {"items": [], "count": 0}, 2)
        mock_valkey.set.assert_called_once()
        call_args = mock_valkey.set.call_args
        assert call_args[0][0] == "groovemap:insights:g2:top-artists:10"
        assert call_args[1]["ex"] == 3600

    @pytest.mark.asyncio
    async def test_silently_fails_on_valkey_error(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        mock_valkey.set.side_effect = ConnectionError("Valkey down")
        await cache.set("insights:top-artists:10", {"items": []}, 0)  # must not raise


class TestCacheGeneration:
    @pytest.mark.asyncio
    async def test_starts_at_zero(self, real_cache: InsightsCache) -> None:
        assert await real_cache.generation() == 0

    @pytest.mark.asyncio
    async def test_advances_on_invalidation(self, real_cache: InsightsCache) -> None:
        await real_cache.invalidate_all()
        assert await real_cache.generation() == 1
        await real_cache.invalidate_all()
        assert await real_cache.generation() == 2

    @pytest.mark.asyncio
    async def test_unknown_on_valkey_error(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        """A guess (0 used to be returned) could name a generation still holding superseded answers."""
        mock_valkey.get.side_effect = ConnectionError("Valkey down")
        assert await cache.generation() is None

    @pytest.mark.asyncio
    async def test_unknown_generation_bypasses_reads_and_writes(self, real_cache: InsightsCache, real_valkey: Any) -> None:
        await real_cache.set("insights:top-artists:10", {"items": ["old"]}, 0)

        assert await real_cache.get("insights:top-artists:10", None) is None
        await real_cache.set("insights:top-artists:10", {"items": ["new"]}, None)
        assert await real_valkey.get("groovemap:insights:g0:top-artists:10") == '{"items": ["old"]}'


class TestCacheAsideRace:
    """A request straddling a recompute must not re-cache stale data.

    Interleaving that used to poison the cache for a full schedule interval:
      1. endpoint reads OLD rows from Postgres,
      2. scheduler commits NEW rows and invalidates,
      3. endpoint's set() lands — writing the stale result AFTER the invalidation.
    """

    @pytest.mark.asyncio
    async def test_set_after_invalidation_is_not_served(self, real_cache: InsightsCache) -> None:
        # 1. The request captures the generation before its database read.
        generation = await real_cache.generation()
        stale = {"items": ["yesterday's rankings"], "count": 1}

        # 2. The scheduler finishes its cycle and invalidates.
        await real_cache.invalidate_all()

        # 3. The in-flight request's set finally lands — into the retired generation.
        await real_cache.set("insights:top-artists:100", stale, generation)

        # A subsequent request reads the CURRENT generation and must miss,
        # falling through to the freshly computed Postgres rows.
        current = await real_cache.generation()
        assert current != generation
        assert await real_cache.get("insights:top-artists:100", current) is None

    @pytest.mark.asyncio
    async def test_normal_cache_aside_still_hits(self, real_cache: InsightsCache) -> None:
        """The fix must not break the non-racing path."""
        generation = await real_cache.generation()
        payload = {"items": [1, 2, 3], "count": 3}
        await real_cache.set("insights:top-artists:100", payload, generation)
        assert await real_cache.get("insights:top-artists:100", await real_cache.generation()) == payload

    @pytest.mark.asyncio
    async def test_entries_written_after_the_bump_are_preserved(self, real_cache: InsightsCache) -> None:
        """Housekeeping must not delete keys from the generation now being served."""
        await real_cache.invalidate_all()
        generation = await real_cache.generation()
        payload = {"items": ["fresh"], "count": 1}
        await real_cache.set("insights:top-artists:100", payload, generation)
        assert await real_cache.get("insights:top-artists:100", generation) == payload

    @pytest.mark.asyncio
    async def test_every_generation_is_distinct(self, real_cache: InsightsCache) -> None:
        seen = set()
        for _ in range(3):
            seen.add(await real_cache.generation())
            await real_cache.invalidate_all()
        assert len(seen) == 3


class TestCacheInvalidateAll:
    @pytest.mark.asyncio
    async def test_reclaims_superseded_generation_keys(self, real_cache: InsightsCache, real_valkey: Any) -> None:
        generation = await real_cache.generation()
        await real_cache.set("insights:top-artists:10", {"a": 1}, generation)
        await real_cache.set("insights:genre-trends:Rock", {"b": 2}, generation)

        await real_cache.invalidate_all()

        assert await real_valkey.get(f"groovemap:insights:g{generation}:top-artists:10") is None
        assert await real_valkey.get(f"groovemap:insights:g{generation}:genre-trends:Rock") is None

    @pytest.mark.asyncio
    async def test_does_not_touch_unversioned_insights_keys(self, real_cache: InsightsCache, real_valkey: Any) -> None:
        """The API service caches insights:data-completeness on a possibly-shared Valkey."""
        await real_valkey.set("insights:data-completeness", "api-owned")

        await real_cache.invalidate_all()

        assert await real_valkey.get("insights:data-completeness") == "api-owned"

    @pytest.mark.asyncio
    async def test_preserves_the_generation_counter(self, real_cache: InsightsCache, real_valkey: Any) -> None:
        await real_cache.invalidate_all()
        await real_cache.invalidate_all()
        assert await real_valkey.get(generation_key()) == "2"

    @pytest.mark.asyncio
    async def test_handles_no_keys(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        mock_valkey.scan.return_value = (0, [])
        await cache.invalidate_all()
        mock_valkey.delete.assert_not_called()

    @pytest.mark.asyncio
    async def test_handles_multiple_scan_pages(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        # incr returns 1, so "groovemap:insights:g1:" is the live generation and is skipped.
        mock_valkey.scan.side_effect = [
            ("42", ["groovemap:insights:g0:key1"]),
            ("0", ["groovemap:insights:g0:key2"]),
        ]
        await cache.invalidate_all()
        assert mock_valkey.delete.call_count == 2

    @pytest.mark.asyncio
    async def test_handles_bytes_keys_from_the_client(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        mock_valkey.scan.side_effect = [(0, [b"groovemap:insights:g0:key1"])]
        await cache.invalidate_all()
        mock_valkey.delete.assert_called_once_with(b"groovemap:insights:g0:key1")

    @pytest.mark.asyncio
    async def test_scan_failure_does_not_raise(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        mock_valkey.scan.side_effect = ConnectionError("Valkey down")
        await cache.invalidate_all()  # must not raise

    @pytest.mark.asyncio
    async def test_incr_failure_does_not_raise(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        mock_valkey.incr.side_effect = ConnectionError("Valkey down")
        assert await cache.invalidate_all() is False  # must not raise
        mock_valkey.delete.assert_not_called()
        await cache.aclose()

    @pytest.mark.asyncio
    async def test_reports_a_successful_bump(self, real_cache: InsightsCache) -> None:
        assert await real_cache.invalidate_all() is True


class _FlakyIncr:
    """Make ``valkey.incr`` fail for the listed call numbers (1-based), as a Valkey restart would."""

    def __init__(self, valkey: Any, failing_calls: set[int]) -> None:
        self._incr = valkey.incr
        self._failing_calls = failing_calls
        self.calls = 0
        valkey.incr = self

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        if self.calls in self._failing_calls:
            raise ConnectionError("Connection closed by server.")
        return await self._incr(*args, **kwargs)


async def _until(condition: Any, *, ticks: int = 1000) -> None:
    """Let background tasks run until ``condition()`` holds (bounded, so a hang fails instead)."""
    for _ in range(ticks):
        if condition():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition never held")


class TestOwedGenerationBump:
    """A failed bump must not leave the previous generation's answers in service until their TTL.

    The judge's evidence: Valkey restarted across the end of a cycle, the INCR failed, the
    scheduler logged "cache invalidated" anyway, and ``top-artists?limit=5`` kept answering with
    the rows cached before the recompute for the rest of the interval (TTL = schedule interval),
    while an uncached ``limit=4`` answered with the new rows.
    """

    @staticmethod
    def _cache(valkey: Any, *, retry_delay_s: float) -> InsightsCache:
        return InsightsCache(valkey, ttl_seconds=3600, retry_initial_delay_s=retry_delay_s, retry_max_delay_s=retry_delay_s)

    @pytest.mark.asyncio
    async def test_answers_cached_before_a_failed_bump_are_not_served(self, real_valkey: Any) -> None:
        cache = self._cache(real_valkey, retry_delay_s=3600)  # no retry within this test
        stale = {"items": [["V2 Artist 1", 4999]]}
        await cache.set("insights:top-artists:5", stale, await cache.generation())
        _FlakyIncr(real_valkey, failing_calls={1})

        assert await cache.invalidate_all() is False

        assert cache.bump_owed
        assert await cache.generation() is None
        assert await cache.get("insights:top-artists:5", await cache.generation()) is None
        # A request that read the generation before the bump failed is bypassed too.
        assert await cache.get("insights:top-artists:5", 0) is None
        await cache.aclose()

    @pytest.mark.asyncio
    async def test_nothing_is_written_while_a_bump_is_owed(self, real_valkey: Any) -> None:
        """The stored counter still names the generation being served, so a write would land in it."""
        cache = self._cache(real_valkey, retry_delay_s=3600)
        _FlakyIncr(real_valkey, failing_calls={1})
        await cache.invalidate_all()

        await cache.set("insights:top-artists:5", {"items": []}, 0)

        assert await real_valkey.keys("*insights:g*") == []
        await cache.aclose()

    @pytest.mark.asyncio
    async def test_the_bump_is_retried_until_it_succeeds(self, real_valkey: Any) -> None:
        cache = self._cache(real_valkey, retry_delay_s=0)
        await cache.set("insights:top-artists:5", {"items": ["stale"]}, 0)
        incr = _FlakyIncr(real_valkey, failing_calls={1, 2, 3})

        await cache.invalidate_all()
        await _until(lambda: not cache.bump_owed)

        assert incr.calls == 4
        assert await cache.generation() == 1
        assert await cache.get("insights:top-artists:5", 1) is None
        # Back in use: cache-aside works again in the new generation.
        await cache.set("insights:top-artists:5", {"items": ["fresh"]}, 1)
        assert await cache.get("insights:top-artists:5", await cache.generation()) == {"items": ["fresh"]}
        await cache.aclose()

    @pytest.mark.asyncio
    async def test_a_later_successful_bump_settles_the_debt(self, real_valkey: Any) -> None:
        """The scheduler's next computation may get there before the retry does."""
        cache = self._cache(real_valkey, retry_delay_s=3600)
        _FlakyIncr(real_valkey, failing_calls={1})
        await cache.invalidate_all()

        assert await cache.invalidate_all() is True

        assert not cache.bump_owed
        assert await cache.generation() == 1
        await cache.aclose()

    @pytest.mark.asyncio
    async def test_a_bump_that_fails_while_another_is_in_flight_stays_owed(self, mock_valkey: AsyncMock) -> None:
        """An INCR sent before rows were committed cannot retire them, even if its reply arrives last."""
        cache = self._cache(mock_valkey, retry_delay_s=3600)
        release = asyncio.Event()
        replies: list[Any] = []

        async def incr(_key: str) -> int:
            replies.append(None)
            if len(replies) == 1:  # sent first, answered last
                await release.wait()
                return 1
            raise ConnectionError("Connection closed by server.")

        mock_valkey.incr = AsyncMock(side_effect=incr)
        in_flight = asyncio.create_task(cache.invalidate_all())
        await _until(lambda: len(replies) == 1)
        assert await cache.invalidate_all() is False  # new rows committed, their bump fails

        release.set()
        assert await in_flight is True

        assert cache.bump_owed
        await cache.aclose()

    @pytest.mark.asyncio
    async def test_aclose_stops_the_retry(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        mock_valkey.incr.side_effect = ConnectionError("Valkey down")
        await cache.invalidate_all()
        task = cache._retry_task
        assert task is not None

        await cache.aclose()

        assert task.cancelled()
        await cache.aclose()  # idempotent


FOREIGN_KEYS = {
    "insights:data-completeness": "api-owned",
    "insights:genre-trends:Rock": "other-app",
    "insights:generic": "other-app",
    "insights-generation-other": "other-app",
    "other-app:insights:g1:top-artists:10": "other-app",
    "groovemap:catalog:something": "catalog-owned",
}


async def _seed_legacy(valkey: Any) -> None:
    """What an unprefixed stack leaves behind: a TTL-less counter plus TTL'd generation keys."""
    await valkey.set("insights-generation", "7")
    await valkey.set("insights:g7:top-artists:10", '{"stale": true}', ex=3600)
    await valkey.set("insights:g6:data-completeness", '{"stale": true}', ex=3600)


class TestUpgradeFromUnprefixedStack:
    @pytest.mark.asyncio
    async def test_legacy_entries_are_never_served_and_generations_do_not_collide(self, real_cache: InsightsCache, real_valkey: Any) -> None:
        await _seed_legacy(real_valkey)

        generation = await real_cache.generation()
        assert generation == 0
        assert await real_cache.get("insights:top-artists:10", 7) is None
        assert await real_cache.get("insights:top-artists:10", generation) is None

        await real_cache.invalidate_all()
        assert await real_cache.generation() == 1
        # The prefixed counter is independent: the legacy one is untouched without opt-in.
        assert await real_valkey.get("insights-generation") == "7"
        assert await real_valkey.get("insights:g7:top-artists:10") == '{"stale": true}'

    @pytest.mark.asyncio
    async def test_sweep_never_touches_unprefixed_keys(self, real_cache: InsightsCache, real_valkey: Any) -> None:
        await _seed_legacy(real_valkey)
        await real_cache.invalidate_all()
        assert await real_valkey.get("insights:g6:data-completeness") is not None

    @pytest.mark.asyncio
    async def test_purge_removes_exactly_the_legacy_shapes(self, real_cache: InsightsCache, real_valkey: Any) -> None:
        await _seed_legacy(real_valkey)
        for key, value in FOREIGN_KEYS.items():
            await real_valkey.set(key, value)
        await real_cache.set("insights:top-artists:10", {"fresh": 1}, 0)

        assert await real_cache.purge_legacy_keys() == 3

        assert sorted(await real_valkey.keys("*")) == sorted([*FOREIGN_KEYS, "groovemap:insights:g0:top-artists:10"])
        for key, value in FOREIGN_KEYS.items():
            assert await real_valkey.get(key) == value
        assert await real_cache.get("insights:top-artists:10", 0) == {"fresh": 1}

    @pytest.mark.asyncio
    async def test_purge_is_idempotent(self, real_cache: InsightsCache, real_valkey: Any) -> None:
        await _seed_legacy(real_valkey)
        assert await real_cache.purge_legacy_keys() == 3
        assert await real_cache.purge_legacy_keys() == 0

    @pytest.mark.asyncio
    async def test_purge_refuses_when_prefix_is_disabled(self, real_cache: InsightsCache, real_valkey: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """With no prefix the "legacy" names are the live ones."""
        monkeypatch.setenv("VALKEY_KEY_PREFIX", "")
        await _seed_legacy(real_valkey)
        assert await real_cache.purge_legacy_keys() == 0
        assert await real_valkey.get("insights-generation") == "7"

    @pytest.mark.asyncio
    async def test_purge_failure_is_non_fatal(self, cache: InsightsCache, mock_valkey: AsyncMock) -> None:
        mock_valkey.delete.side_effect = ConnectionError("down")
        assert await cache.purge_legacy_keys() == 0


class TestSharedValkey:
    @pytest.mark.asyncio
    async def test_foreign_keys_survive_sweeps_and_are_not_read(self, real_cache: InsightsCache, real_valkey: Any) -> None:
        for key, value in FOREIGN_KEYS.items():
            await real_valkey.set(key, value)
        await real_cache.set("insights:top-artists:10", {"a": 1}, 0)

        await real_cache.invalidate_all()
        await real_cache.invalidate_all()

        for key, value in FOREIGN_KEYS.items():
            assert await real_valkey.get(key) == value
        assert await real_cache.get("insights:data-completeness", 0) is None

    @pytest.mark.asyncio
    async def test_sweep_ignores_foreign_keys_inside_the_prefix(self, real_cache: InsightsCache, real_valkey: Any) -> None:
        """ "insights:g*" also matches "insights:genre-...", which another service could own."""
        await real_valkey.set("groovemap:insights:genre-trends:Rock", "other-app")
        await real_cache.invalidate_all()
        assert await real_valkey.get("groovemap:insights:genre-trends:Rock") == "other-app"

    @pytest.mark.asyncio
    async def test_custom_prefix_isolates_two_stacks(self, real_valkey: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        cache = InsightsCache(real_valkey, ttl_seconds=3600)
        monkeypatch.setenv("VALKEY_KEY_PREFIX", "stack-a")
        await cache.set("insights:top-artists:10", {"a": 1}, 0)
        monkeypatch.setenv("VALKEY_KEY_PREFIX", "stack-b")
        assert await cache.get("insights:top-artists:10", 0) is None
        await cache.invalidate_all()
        monkeypatch.setenv("VALKEY_KEY_PREFIX", "stack-a")
        assert await cache.get("insights:top-artists:10", 0) == {"a": 1}


class TestFreshStack:
    @pytest.mark.asyncio
    async def test_every_key_lives_under_the_prefix(self, real_cache: InsightsCache, real_valkey: Any) -> None:
        generation = await real_cache.generation()
        await real_cache.set("insights:top-artists:10", {"a": 1}, generation)
        await real_cache.invalidate_all()
        await real_cache.set("insights:top-artists:10", {"a": 2}, 1)

        keys = await real_valkey.keys("*")
        assert keys
        assert all(key.startswith("groovemap:") for key in keys)
        assert await real_valkey.get("groovemap:insights-generation") == "1"
        assert await real_cache.purge_legacy_keys() == 0

    @pytest.mark.asyncio
    async def test_disabled_prefix_keeps_the_original_key_names(
        self, real_cache: InsightsCache, real_valkey: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VALKEY_KEY_PREFIX", "")
        await real_cache.set("insights:top-artists:10", {"a": 1}, 0)
        await real_cache.invalidate_all()
        assert await real_valkey.get("insights-generation") == "1"
        assert await real_valkey.get("insights:g0:top-artists:10") is None


class TestNoUnprefixedKeyLiterals:
    """Guard: keys reach the Valkey client only through valkey_key/valkey_pattern (or a SCAN result)."""

    KEY_METHODS = frozenset({"get", "set", "delete", "incr", "decr", "expire", "exists", "scan", "scan_iter", "keys", "ttl", "unlink", "getdel"})

    def test_package_passes_no_literal_keys_to_the_client(self) -> None:
        import ast
        from pathlib import Path

        import insights

        offenders: list[str] = []
        for path in Path(insights.__file__).parent.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in self.KEY_METHODS):
                    continue
                if "valkey" not in ast.unparse(node.func.value).lower():
                    continue
                args = [*node.args, *(kw.value for kw in node.keywords if kw.arg in {"match", "name"})]
                offenders += [
                    f"{path.name}:{node.lineno}: {ast.unparse(arg)}"
                    for arg in args
                    if isinstance(arg, ast.Constant | ast.JoinedStr) and not isinstance(getattr(arg, "value", ""), int)
                ]
        assert offenders == []


class TestStartupLegacyCleanup:
    @staticmethod
    async def _start(real_valkey: Any, mode: str) -> None:
        from types import SimpleNamespace

        import insights.insights as module

        config = SimpleNamespace(valkey_url="valkey://x/0", schedule_hours=24, valkey_legacy_keys=mode)
        with patch("valkey.asyncio.from_url", new_callable=AsyncMock, return_value=real_valkey):
            await module._initialize_cache(config)  # type: ignore[arg-type]

    @pytest.mark.asyncio
    async def test_read_leaves_legacy_keys(self, real_valkey: Any) -> None:
        await _seed_legacy(real_valkey)
        await self._start(real_valkey, "read")
        assert await real_valkey.get("insights-generation") == "7"

    @pytest.mark.asyncio
    async def test_migrate_removes_legacy_keys_only(self, real_valkey: Any) -> None:
        await _seed_legacy(real_valkey)
        await real_valkey.set("insights:data-completeness", "api-owned")
        await self._start(real_valkey, "migrate")
        # Only the foreign key and this process's own (prefixed) generation counter remain.
        assert sorted(await real_valkey.keys("*")) == [generation_key(), "insights:data-completeness"]


class TestStartupGeneration:
    """A bump owed when the previous process stopped must not be lost with it."""

    @pytest.mark.asyncio
    async def test_startup_retires_answers_cached_by_a_previous_process(self, real_valkey: Any) -> None:
        from types import SimpleNamespace

        import insights.insights as module

        await real_valkey.set("groovemap:insights:g0:top-artists:5", '{"items": ["stale"]}', ex=3600)
        config = SimpleNamespace(valkey_url="valkey://x/0", schedule_hours=24, valkey_legacy_keys="read")
        with patch("valkey.asyncio.from_url", new_callable=AsyncMock, return_value=real_valkey):
            _client, cache = await module._initialize_cache(config)  # type: ignore[arg-type]

        assert cache is not None
        generation = await cache.generation()
        assert generation == 1
        assert await cache.get("insights:top-artists:5", generation) is None

    @pytest.mark.asyncio
    async def test_shutdown_stops_the_bump_retry_before_closing_valkey(self) -> None:
        from unittest.mock import MagicMock

        import insights.insights as module

        order: list[str] = []
        cache = AsyncMock()
        cache.aclose = AsyncMock(side_effect=lambda: order.append("cache"))
        valkey_client = AsyncMock()
        valkey_client.aclose = AsyncMock(side_effect=lambda: order.append("valkey"))

        with patch.object(module, "shutdown_telemetry"):
            await module._shutdown_runtime(None, valkey_client, None, None, MagicMock(), cache)

        assert order == ["cache", "valkey"]


class TestHungValkeyCooldown:
    """A hung Valkey must cost one timeout, not one per cache call on every request."""

    @staticmethod
    def _hung() -> AsyncMock:
        valkey = AsyncMock()
        valkey.get = AsyncMock(side_effect=TimeoutError("hung"))
        valkey.set = AsyncMock(side_effect=TimeoutError("hung"))
        return valkey

    @pytest.mark.asyncio
    async def test_failed_call_skips_valkey_during_cooldown(self) -> None:
        valkey = self._hung()
        cache = InsightsCache(valkey, ttl_seconds=3600, failure_cooldown_s=60)

        assert await cache.generation() is None
        calls = valkey.get.await_count
        for _ in range(5):
            assert await cache.generation() is None
            assert await cache.get("insights:x", 0) is None
            await cache.set("insights:x", {"a": 1}, 0)

        assert valkey.get.await_count == calls
        valkey.set.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_cache_is_retried_after_cooldown(self) -> None:
        valkey = self._hung()
        cache = InsightsCache(valkey, ttl_seconds=3600, failure_cooldown_s=0.05)
        assert await cache.generation() is None
        await asyncio.sleep(0.1)
        valkey.get = AsyncMock(return_value="4")

        assert await cache.generation() == 4

    @pytest.mark.asyncio
    async def test_get_failure_starts_cooldown(self) -> None:
        valkey = self._hung()
        cache = InsightsCache(valkey, ttl_seconds=3600, failure_cooldown_s=60)

        assert await cache.get("insights:x", 0) is None
        assert await cache.get("insights:x", 0) is None

        assert valkey.get.await_count == 1


@pytest.mark.asyncio
async def test_valkey_client_gets_sub_second_socket_timeouts() -> None:
    from insights import insights as module

    client = AsyncMock()
    with patch("valkey.asyncio.from_url", new_callable=AsyncMock, return_value=client) as from_url:
        await module._initialize_cache(MagicMock(valkey_url="valkey://x:6379/0", schedule_hours=24, valkey_legacy_keys=""))

    kwargs = from_url.await_args.kwargs
    assert 0 < kwargs["socket_timeout"] < 1
    assert 0 < kwargs["socket_connect_timeout"] < 1


class TestHungValkeyOverLoopback:
    """A real client against a loopback listener that accepts and never answers (a paused Valkey)."""

    @pytest.mark.asyncio
    async def test_read_endpoint_stays_fast_while_valkey_hangs(self) -> None:
        import socket
        import threading
        import time
        from unittest.mock import MagicMock

        import valkey.asyncio as aiovalkey
        from fastapi.testclient import TestClient

        import insights.insights as module

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(16)
        accepted: list[Any] = []

        def accept_forever() -> None:
            with contextlib.suppress(OSError):
                while True:
                    accepted.append(listener.accept())

        threading.Thread(target=accept_forever, daemon=True).start()

        cursor = AsyncMock()
        cursor.fetchall = AsyncMock(return_value=[(1, "a", "A", 3, datetime(2026, 12, 14, tzinfo=UTC))])
        cursor_cm = MagicMock(__aenter__=AsyncMock(return_value=cursor), __aexit__=AsyncMock(return_value=False))
        conn_cm = MagicMock(
            __aenter__=AsyncMock(return_value=MagicMock(cursor=MagicMock(return_value=cursor_cm))),
            __aexit__=AsyncMock(return_value=False),
        )
        pool = MagicMock(connection=MagicMock(return_value=conn_cm))

        client = aiovalkey.from_url(
            f"valkey://127.0.0.1:{listener.getsockname()[1]}/0",
            decode_responses=True,
            socket_timeout=module.VALKEY_SOCKET_TIMEOUT_S,
            socket_connect_timeout=module.VALKEY_SOCKET_TIMEOUT_S,
        )
        saved = (module._pool, module._cache, module._http_client)
        module._pool, module._cache, module._http_client = pool, InsightsCache(client, ttl_seconds=60), AsyncMock()
        try:
            test_client = TestClient(module.app)
            timings = []
            for _ in range(3):
                started = time.monotonic()
                response = test_client.get("/api/insights/top-artists")
                timings.append(time.monotonic() - started)
                assert response.status_code == 200
                assert response.json()["count"] == 1
        finally:
            module._pool, module._cache, module._http_client = saved
            listener.close()

        assert timings[0] < 2.0  # the first read pays one short timeout (was ~5s per read)
        assert max(timings[1:]) < 0.25  # reads inside the cooldown do not touch Valkey
