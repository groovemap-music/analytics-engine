"""Nothing this service logs, stores or prints about an exception carries a credential.

The shared runtime (v0.4.0) cleans only its own log lines and leaves the exception text a caller
receives unchanged, so these tests drive the service's own paths with an exception that quotes one.
"""

import asyncio
import json
from pathlib import Path  # noqa: TC003
from typing import Any
from unittest.mock import AsyncMock, patch
from urllib.request import urlopen

import pytest
import structlog
from common import HealthServer

from insights import insights as engine
from insights import run_now, similar_artists_job
from insights.config import InsightsConfig
from insights.errors import describe_exception


SECRET = "hunter2-fixture"
LEAKY = f"connection failed: postgresql://engine:{SECRET}@db:5432/groovemap password={SECRET}"


def test_description_keeps_the_type_host_and_database_and_drops_the_credentials() -> None:
    described = describe_exception(RuntimeError(LEAKY))
    assert SECRET not in described
    assert described.startswith("RuntimeError: connection failed: ")
    assert "db:5432/groovemap" in described


def test_description_without_a_credential_is_unchanged() -> None:
    text = 'password authentication failed for user "engine"'
    assert describe_exception(RuntimeError(text)) == f"RuntimeError: {text}"
    assert describe_exception(TimeoutError()) == "TimeoutError"


@pytest.mark.asyncio
async def test_a_failed_cycle_logs_a_cleaned_traceback() -> None:
    run = AsyncMock(side_effect=[RuntimeError(LEAKY), asyncio.CancelledError])
    with (
        patch.object(engine, "_read_last_successes", new=AsyncMock(return_value={})),
        patch.object(engine, "run_all_computations", new=run),
        patch("asyncio.sleep", new_callable=AsyncMock),
        structlog.testing.capture_logs() as logs,
        pytest.raises(asyncio.CancelledError),
    ):
        await engine._scheduler_loop(AsyncMock(), AsyncMock(), interval_hours=1)
    (failure,) = [entry for entry in logs if "computation cycle failed" in entry["event"]]
    assert "Traceback" in failure["traceback"]
    assert "RuntimeError: connection failed" in failure["traceback"]
    assert "exc_info" not in failure
    assert SECRET not in str(logs)


def test_run_now_prints_a_cleaned_startup_error(capsys: pytest.CaptureFixture[str]) -> None:
    with (
        patch.object(run_now, "setup_logging"),
        patch.object(run_now, "_open_runtime", new=AsyncMock(side_effect=RuntimeError(LEAKY))),
        pytest.raises(SystemExit) as stopped,
    ):
        run_now.main(["activity_summary"])
    assert stopped.value.code == run_now.EXIT_FAILED
    printed = capsys.readouterr().err
    assert "could not start: RuntimeError: connection failed" in printed
    assert SECRET not in printed


def test_similar_artist_job_status_and_log_are_cleaned(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(similar_artists_job, "NON_PERSISTENT_ROOTS", ())  # pytest's tmp_path is under /tmp on Linux

    async def fail(*_args: Any) -> Any:
        raise RuntimeError(LEAKY)

    with (
        patch.object(similar_artists_job, "setup_logging"),
        structlog.testing.capture_logs() as logs,
        pytest.raises(SystemExit) as stopped,
    ):
        similar_artists_job.main(["--spool-dir", str(tmp_path)], run=fail)
    assert stopped.value.code == similar_artists_job.EXIT_FAILED
    status = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert status["error"].startswith("RuntimeError: connection failed")
    assert SECRET not in status["error"]
    (failure,) = [entry for entry in logs if "Similar-artist run failed" in entry["event"]]
    assert "Traceback" in failure["traceback"]
    assert SECRET not in str(logs)


def test_health_listener_serves_a_fixed_code_when_the_health_function_raises() -> None:
    def broken() -> dict[str, Any]:
        raise RuntimeError(LEAKY)

    server = HealthServer(0, broken, host="127.0.0.1")
    server.start_background()
    try:
        with pytest.raises(OSError, match="503") as answer:
            urlopen(f"http://127.0.0.1:{server.server_address[1]}/health", timeout=5)
        body = json.loads(answer.value.read())  # type: ignore[attr-defined]
    finally:
        server.stop()
    assert body["status"] == "unhealthy"
    assert body["error"] == "health_check_failed"


@pytest.mark.parametrize(
    ("variable", "value"),
    [("POSTGRES_PORT", "abc"), ("POSTGRES_PORT", "0"), ("POSTGRES_PORT", "65536"), ("POSTGRES_HOST", "db:abc"), ("POSTGRES_HOST", "db:99999")],
)
def test_an_invalid_postgres_port_is_refused_by_name(monkeypatch: pytest.MonkeyPatch, variable: str, value: str) -> None:
    for name in ("POSTGRES_USERNAME", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"):
        monkeypatch.setenv(name, "fixture")
    monkeypatch.setenv("POSTGRES_HOST", "db")
    monkeypatch.delenv("POSTGRES_PORT", raising=False)
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError, match=variable):
        InsightsConfig.from_env()


def test_a_blank_postgres_port_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("POSTGRES_USERNAME", "POSTGRES_PASSWORD", "POSTGRES_DATABASE"):
        monkeypatch.setenv(name, "fixture")
    monkeypatch.setenv("POSTGRES_HOST", "db")
    monkeypatch.setenv("POSTGRES_PORT", "")
    assert InsightsConfig.from_env().postgres_host == "db:5432"
