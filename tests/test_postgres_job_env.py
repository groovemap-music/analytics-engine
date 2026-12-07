"""The shared job-Postgres env check: names exactly what is missing, and says so when no job env arrived."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from insights.postgres_job_env import require_postgres_job_env
from insights.similar_artists_job import UsageError


if TYPE_CHECKING:
    from pathlib import Path

USERNAME = "EMBEDDING_PIPELINE_POSTGRES_USERNAME"
PASSWORD = "EMBEDDING_PIPELINE_POSTGRES_PASSWORD"
DATABASE = "POSTGRES_DATABASE"


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in (USERNAME, PASSWORD, DATABASE, f"{USERNAME}_FILE", f"{PASSWORD}_FILE"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_returns_values_when_everything_is_set(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv(USERNAME, "embed_user")
    clean_env.setenv(PASSWORD, "s3cret-pass")
    clean_env.setenv(DATABASE, "groovemap")

    assert require_postgres_job_env(UsageError) == ("embed_user", "s3cret-pass", "groovemap")


def test_one_missing_variable_is_named_alone(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv(USERNAME, "embed_user")
    clean_env.setenv(PASSWORD, "s3cret-pass")

    with pytest.raises(UsageError) as excinfo:
        require_postgres_job_env(UsageError)

    message = str(excinfo.value)
    assert message == "POSTGRES_DATABASE is required (set it)"
    assert "no job environment" not in message


def test_missing_secret_names_its_file_variant(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv(USERNAME, "embed_user")
    clean_env.setenv(DATABASE, "groovemap")

    with pytest.raises(ValueError, match="EMBEDDING_PIPELINE_POSTGRES_PASSWORD is required") as excinfo:
        require_postgres_job_env(ValueError)

    assert f"{PASSWORD}_FILE" in str(excinfo.value)
    assert USERNAME not in str(excinfo.value)


def test_file_variant_satisfies_the_secret(clean_env: pytest.MonkeyPatch, tmp_path: Path) -> None:
    secret_file = tmp_path / "password"
    secret_file.write_text("from-docker-secret\n")
    clean_env.setenv(USERNAME, "embed_user")
    clean_env.setenv(f"{PASSWORD}_FILE", str(secret_file))
    clean_env.setenv(DATABASE, "groovemap")

    assert require_postgres_job_env(UsageError) == ("embed_user", "from-docker-secret", "groovemap")


def test_all_missing_says_no_job_env_arrived(clean_env: pytest.MonkeyPatch) -> None:
    with pytest.raises(UsageError) as excinfo:
        require_postgres_job_env(UsageError)

    message = str(excinfo.value)
    assert "no job environment reached the container" in message
    for name in (USERNAME, PASSWORD, DATABASE):
        assert name in message
    assert "Cronduit >= 1.3.2" in message
    assert "[jobs.env]" in message


def test_error_message_never_contains_secret_values(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv(PASSWORD, "hunter2-do-not-print")
    clean_env.setenv(DATABASE, "groovemap")

    with pytest.raises(UsageError) as excinfo:
        require_postgres_job_env(UsageError)

    assert "hunter2-do-not-print" not in str(excinfo.value)
    assert USERNAME in str(excinfo.value)
