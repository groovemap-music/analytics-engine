"""``analytics-engine run-now``: run computations at once, outside the schedule (gm-analytics-engine-mo5t, F3)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from insights import cli, run_now
from insights.computations import BUSY_MESSAGE, COMPUTATION_NAMES


def test_names_must_be_known_and_at_least_one_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in ([], ["nonsense"], ["genre_trends", "nonsense"]):
        with pytest.raises(SystemExit) as exc:
            run_now.main(argv)
        assert exc.value.code == 2
        assert "usage: analytics-engine run-now" in capsys.readouterr().err


def test_all_selects_every_computation_and_names_keep_the_cycle_order() -> None:
    assert run_now.parse_names(["--all"]) == COMPUTATION_NAMES
    assert run_now.parse_names(["release_rarity", "genre_trends", "genre_trends"]) == ("genre_trends", "release_rarity")
    with pytest.raises(ValueError, match="not both"):
        run_now.parse_names(["--all", "genre_trends"])


def test_the_cli_dispatches_run_now(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def fake(argv: list[str]) -> None:
        seen.append(list(argv))
        raise SystemExit(0)

    monkeypatch.setattr(run_now, "main", fake)
    with pytest.raises(SystemExit):
        cli.main(["run-now", "activity_summary"])
    assert seen == [["activity_summary"]]


@pytest.mark.asyncio
async def test_run_now_runs_only_the_named_computations_and_reports_failures() -> None:
    pool, client, cache = MagicMock(), MagicMock(), MagicMock(bump_owed=False)
    calls: list[dict[str, Any]] = []

    async def fake_run_all(_client: object, _pool: object, **kwargs: Any) -> dict[str, int]:
        calls.append(kwargs)
        kwargs["errors"]["genre_trends"] = "catalog-api down"
        return {"activity_summary": 3}

    config = MagicMock(milestone_years=(5, 10))
    with (
        patch.object(run_now, "run_all_computations", side_effect=fake_run_all),
        patch.object(run_now, "_open_runtime", AsyncMock(return_value=(config, pool, client, cache, None))),
        patch.object(run_now, "_close_runtime", AsyncMock()),
    ):
        results, errors, warning = await run_now.run_now(("genre_trends", "activity_summary"))

    assert results == {"activity_summary": 3}
    assert errors == {"genre_trends": "catalog-api down"}
    assert warning is None
    assert calls[0]["only"] == {"genre_trends", "activity_summary"}
    assert calls[0]["cache"] is cache
    assert calls[0]["milestone_years"] == [5, 10]
    assert calls[0]["guard"] is not None


@pytest.fixture(autouse=True)
def _no_logging_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    """``main`` configures process-wide logging, which would leak into every later test."""
    monkeypatch.setattr(run_now, "setup_logging", lambda *_a, **_k: None)


def test_the_exit_code_says_whether_every_computation_succeeded(capsys: pytest.CaptureFixture[str]) -> None:
    for errors, code in (({}, 0), ({"genre_trends": "down"}, 1)):
        with patch.object(run_now, "run_now", AsyncMock(return_value=({"activity_summary": 1}, errors, None))), pytest.raises(SystemExit) as exc:
            run_now.main(["activity_summary"])
        assert exc.value.code == code
        assert "activity_summary" in capsys.readouterr().out


def test_a_busy_computation_is_named_as_busy(capsys: pytest.CaptureFixture[str]) -> None:
    busy = {"release_rarity": BUSY_MESSAGE}
    with patch.object(run_now, "run_now", AsyncMock(return_value=({}, busy, None))), pytest.raises(SystemExit) as exc:
        run_now.main(["release_rarity"])
    assert exc.value.code == 1
    assert "busy: already running" in capsys.readouterr().out


def test_a_failure_to_connect_exits_non_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(run_now, "run_now", AsyncMock(side_effect=OSError("connection refused"))), pytest.raises(SystemExit) as exc:
        run_now.main(["activity_summary"])
    assert exc.value.code == 1
    assert "could not start" in capsys.readouterr().err


def test_a_cache_that_could_not_be_told_is_a_non_zero_exit_with_a_warning(capsys: pytest.CaptureFixture[str]) -> None:
    """A revoked subject's counts may still sit in the engine's cache: say so, and do not exit 0."""
    done = ({"activity_summary": 1}, {}, "the cache generation could not be advanced")
    with patch.object(run_now, "run_now", AsyncMock(return_value=done)), pytest.raises(SystemExit) as exc:
        run_now.main(["activity_summary"])
    assert exc.value.code == 3
    assert "WARNING: the cache generation could not be advanced" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_an_owed_bump_is_retried_and_then_reported() -> None:
    cache = MagicMock(bump_owed=True)
    cache.invalidate_all = AsyncMock(return_value=False)
    with patch("asyncio.sleep", AsyncMock()):
        assert "could not be advanced" in str(await run_now._settle_cache(cache))
    assert cache.invalidate_all.await_count == run_now.CACHE_BUMP_ATTEMPTS

    settled = MagicMock(bump_owed=True)

    async def invalidate() -> bool:
        settled.bump_owed = False
        return True

    settled.invalidate_all = invalidate
    assert await run_now._settle_cache(settled) is None
    assert "could not be reached" in str(await run_now._settle_cache(None))
