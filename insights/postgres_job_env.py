"""The Postgres credentials a scheduled insights job needs, and an error that names what is missing.

Shared by the similar-artists job and its sizing harness so both report a missing variable the
same way. The message names variables only: secret values never reach it.
"""

from __future__ import annotations

from os import getenv
from typing import Final

from common.config import get_secret


USERNAME_VAR: Final = "EMBEDDING_PIPELINE_POSTGRES_USERNAME"
PASSWORD_VAR: Final = "EMBEDDING_PIPELINE_POSTGRES_PASSWORD"  # noqa: S105 -- a variable name, not a secret value.
DATABASE_VAR: Final = "POSTGRES_DATABASE"

_SECRET_VARS: Final = (USERNAME_VAR, PASSWORD_VAR)
_PLAIN_VARS: Final = (DATABASE_VAR,)
_SCHEDULER_HINT: Final = "Check that the scheduler passes the job's env to the container (Cronduit >= 1.3.2 for [jobs.env])."


def _read_values() -> dict[str, str | None]:
    """Read each variable the way the job always has: secrets via get_secret (which honours <VAR>_FILE)."""
    values: dict[str, str | None] = {name: get_secret(name) for name in _SECRET_VARS}
    values[DATABASE_VAR] = getenv(DATABASE_VAR)
    return values


def _missing_message(missing: list[str]) -> str:
    """Name each missing variable, with the way to supply it. Only names, never values."""
    if len(missing) == len(_SECRET_VARS) + len(_PLAIN_VARS):
        names = ", ".join(missing)
        return f"no job environment reached the container: {names} are all unset (secrets also unset as <VAR>_FILE). {_SCHEDULER_HINT}"
    parts = []
    for name in missing:
        if name in _SECRET_VARS:
            parts.append(f"{name} is required (set it, or {name}_FILE for a secret file)")
        else:
            parts.append(f"{name} is required (set it)")
    return "; ".join(parts)


def require_postgres_job_env(error: type[Exception]) -> tuple[str, str, str]:
    """Return (username, password, database), or raise `error` naming exactly the variables that are missing.

    The caller picks the exception type, so each job keeps its own contract (the similar-artists
    job raises `UsageError`, which the job maps to exit 2).
    """
    values = _read_values()
    missing = [name for name, value in values.items() if not value]
    username, password, database = values[USERNAME_VAR], values[PASSWORD_VAR], values[DATABASE_VAR]
    if not username or not password or not database:
        raise error(_missing_message(missing))
    return username, password, database
