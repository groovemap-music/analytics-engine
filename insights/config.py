"""Configuration for the GrooveMap analytics engine."""

import math
from dataclasses import dataclass, field
from os import getenv
from typing import cast

from common.config import _build_postgres_connstr, _build_valkey_url, get_secret, resolve_postgres_pool_sizes

from insights.computations import COMPUTATION_NAMES


# VALKEY_LEGACY_KEYS, shared with catalog-api: off | read (default) | migrate. This service
# only caches recomputable results, so there is nothing to read or copy across: "off" and
# "read" both leave keys written before key prefixes existed alone, and "migrate" deletes
# them, which is only for a stack that ran unprefixed on its own dedicated Valkey.
LEGACY_KEY_MODES = ("off", "read", "migrate")


def parse_schedule_hours(value: str | None) -> int:
    """Parse ``INSIGHTS_SCHEDULE_HOURS``, the whole number of hours between cycles (1 or more).

    Unset or blank means 24. Anything else that is not a whole number of 1 or more (zero, a
    negative number, text, a decimal) is refused rather than replaced by 24, because a typo would
    otherwise change the schedule without a word.
    """
    text = (value or "").strip()
    if not text:
        return 24
    if not (text.isascii() and text.isdigit()) or int(text) < 1:
        raise ValueError(f"INSIGHTS_SCHEDULE_HOURS must be a whole number of hours, 1 or more, got {text!r}")
    return int(text)


def parse_schedule_start(value: str | None) -> int | None:
    """Parse ``INSIGHTS_SCHEDULE_START`` (``H``, ``HH`` or ``HH:MM``, UTC) into minutes after midnight.

    Unset or blank means no start time: the first cycle runs shortly after startup. Anything else
    that is not a valid time of day is refused rather than ignored, because the operator set it
    to keep the cycle away from something (a catalog reload), and silently running at another
    time would defeat that.
    """
    text = (value or "").strip()
    if not text:
        return None
    hour_text, _, minute_text = text.partition(":")
    try:
        hour = int(hour_text)
        minute = int(minute_text) if minute_text else 0
    except ValueError:
        hour = minute = -1
    if not (0 <= hour <= 23 and 0 <= minute <= 59) or (minute_text and len(minute_text) != 2):
        raise ValueError(f"INSIGHTS_SCHEDULE_START must be a UTC time of day as HH or HH:MM (00:00 to 23:59), got {text!r}")
    return hour * 60 + minute


DEFAULT_MILESTONE_YEARS = (25, 30, 40, 50, 75, 100)


def parse_milestone_years(value: str | None) -> tuple[int, ...]:
    """Parse ``INSIGHTS_MILESTONE_YEARS``, the comma-separated anniversary milestones in whole years.

    Unset or blank means 25, 30, 40, 50, 75 and 100. The result is sorted and free of duplicates.
    Anything else that is not a comma-separated list of whole numbers of 1 or more is refused
    rather than replaced by the default, because a typo would otherwise change which
    anniversaries are reported without a word.
    """
    text = (value or "").strip()
    if not text:
        return DEFAULT_MILESTONE_YEARS
    years: set[int] = set()
    for part in text.split(","):
        item = part.strip()
        if not (item.isascii() and item.isdigit()) or int(item) < 1:
            raise ValueError(f"INSIGHTS_MILESTONE_YEARS must be comma-separated whole numbers of years, 1 or more, got {text!r}")
        years.add(int(item))
    return tuple(sorted(years))


DEFAULT_DATABASE_PROBE_TIMEOUT_S = 3.0
DEFAULT_READ_DEADLINE_S = 5.0
DEFAULT_RUNNING_STALE_AFTER_S = 21600.0
DEFAULT_RETRY_BACKOFF_S = 60.0


def parse_positive_seconds(name: str, value: str | None, default: float) -> float:
    """Parse a time setting in seconds: a finite number above 0. Unset or blank means ``default``.

    Text, zero, a negative number, ``nan`` and ``inf`` are refused rather than replaced or accepted:
    a zero or ``nan`` deadline would fail every read or probe, and ``inf`` would never time out.
    """
    text = (value or "").strip()
    if not text:
        return default
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{name} must be a number of seconds above 0, got {text!r}")
    return seconds


def parse_computations(value: str | None) -> tuple[str, ...]:
    """Parse ``INSIGHTS_COMPUTATIONS``, the comma-separated computations the scheduler runs.

    Unset or blank enables every computation. The result is in run order, whatever order the
    names were given in. An unknown name is refused, since a misspelt one would otherwise
    disable the computation it meant without a word.
    """
    names = {name.strip() for name in (value or "").split(",") if name.strip()}
    if not names:
        return COMPUTATION_NAMES
    unknown = sorted(names.difference(COMPUTATION_NAMES))
    if unknown:
        raise ValueError(f"INSIGHTS_COMPUTATIONS names unknown computations {', '.join(unknown)}; choose from {', '.join(COMPUTATION_NAMES)}")
    return tuple(name for name in COMPUTATION_NAMES if name in names)


@dataclass(frozen=True)
class InsightsConfig:
    """Configuration for scheduled analytics computation."""

    api_base_url: str
    postgres_host: str
    postgres_username: str
    postgres_password: str = field(repr=False)
    postgres_database: str
    postgres_pool_min_size: int = 1
    postgres_pool_max_size: int = 4
    valkey_url: str = "valkey://localhost:6379/0"
    valkey_legacy_keys: str = "read"
    schedule_hours: int = 24
    # Minutes after midnight UTC at which cycles start (every ``schedule_hours`` from then), or
    # None to start the first cycle shortly after startup.
    schedule_start_minute: int | None = None
    computations: tuple[str, ...] = COMPUTATION_NAMES
    milestone_years: tuple[int, ...] = DEFAULT_MILESTONE_YEARS
    internal_secret: str | None = field(default=None, repr=False)
    database_probe_timeout_s: float = DEFAULT_DATABASE_PROBE_TIMEOUT_S
    read_deadline_s: float = DEFAULT_READ_DEADLINE_S
    running_stale_after_s: float = DEFAULT_RUNNING_STALE_AFTER_S
    retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S

    @classmethod
    def from_env(cls) -> InsightsConfig:
        """Create configuration from environment variables."""
        postgres_username = get_secret("POSTGRES_USERNAME")
        postgres_password = get_secret("POSTGRES_PASSWORD")
        postgres_database = getenv("POSTGRES_DATABASE")
        missing_vars = [
            name
            for name, value in (
                ("POSTGRES_HOST", getenv("POSTGRES_HOST")),
                ("POSTGRES_USERNAME", postgres_username),
                ("POSTGRES_PASSWORD", postgres_password),
                ("POSTGRES_DATABASE", postgres_database),
            )
            if not value
        ]
        if missing_vars:
            raise ValueError(f"Missing required environment variables: {', '.join(missing_vars)}")

        schedule_hours = parse_schedule_hours(getenv("INSIGHTS_SCHEDULE_HOURS"))
        valkey_legacy_keys = (getenv("VALKEY_LEGACY_KEYS") or "read").strip().lower()
        if valkey_legacy_keys not in LEGACY_KEY_MODES:
            raise ValueError(f"VALKEY_LEGACY_KEYS must be one of {', '.join(LEGACY_KEY_MODES)}, got {valkey_legacy_keys!r}")
        pool_min, pool_max = resolve_postgres_pool_sizes(default_min=1, default_max=4)
        return cls(
            api_base_url=getenv("API_BASE_URL", "http://api:8004"),
            postgres_host=_build_postgres_connstr(),
            postgres_username=cast("str", postgres_username),
            postgres_password=cast("str", postgres_password),
            postgres_database=cast("str", postgres_database),
            postgres_pool_min_size=pool_min,
            postgres_pool_max_size=pool_max,
            valkey_url=_build_valkey_url(),
            valkey_legacy_keys=valkey_legacy_keys,
            schedule_hours=schedule_hours,
            schedule_start_minute=parse_schedule_start(getenv("INSIGHTS_SCHEDULE_START")),
            computations=parse_computations(getenv("INSIGHTS_COMPUTATIONS")),
            milestone_years=parse_milestone_years(getenv("INSIGHTS_MILESTONE_YEARS")),
            internal_secret=get_secret("INSIGHTS_INTERNAL_SECRET") or None,
            database_probe_timeout_s=parse_positive_seconds(
                "INSIGHTS_DATABASE_PROBE_TIMEOUT_S", getenv("INSIGHTS_DATABASE_PROBE_TIMEOUT_S"), DEFAULT_DATABASE_PROBE_TIMEOUT_S
            ),
            read_deadline_s=parse_positive_seconds("INSIGHTS_READ_DEADLINE_S", getenv("INSIGHTS_READ_DEADLINE_S"), DEFAULT_READ_DEADLINE_S),
            running_stale_after_s=parse_positive_seconds(
                "INSIGHTS_RUNNING_STALE_AFTER_S", getenv("INSIGHTS_RUNNING_STALE_AFTER_S"), DEFAULT_RUNNING_STALE_AFTER_S
            ),
            retry_backoff_s=parse_positive_seconds("INSIGHTS_RETRY_BACKOFF_S", getenv("INSIGHTS_RETRY_BACKOFF_S"), DEFAULT_RETRY_BACKOFF_S),
        )
