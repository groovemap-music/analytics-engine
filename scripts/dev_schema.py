"""Apply database-schema's ``create_postgres_schema`` to the local development database.

``just dev-up`` runs it against the disposable PostgreSQL it starts, with the same ``POSTGRES_*``
variables the engine reads (``.env.example``, or ``.env`` when there is one). The schema is the
producer's own, from the pinned ``groovemap-database-schema`` dependency, exactly as the integration
tier applies it. Every statement is idempotent, so running it again is harmless. Without pgvector it
skips the vector extension and ``public.artist_embeddings``, which the insights service never reads.
"""

import asyncio
import sys

from common import AsyncPostgreSQLPool, parse_postgres_host_port
from groovemap_schema.postgres import create_postgres_schema

from insights.config import InsightsConfig


async def apply_schema() -> int:
    """Apply the schema and return the number of statements that failed."""
    config = InsightsConfig.from_env()
    host, port = parse_postgres_host_port(config.postgres_host)
    pool = AsyncPostgreSQLPool(
        connection_params={
            "host": host,
            "port": port,
            "dbname": config.postgres_database,
            "user": config.postgres_username,
            "password": config.postgres_password,
        },
        min_connections=1,
        max_connections=2,
        max_retries=1,
        health_check_interval=3600,
    )
    await pool.initialize()
    try:
        return await create_postgres_schema(pool)
    finally:
        await pool.close()


def main() -> None:
    """Apply the schema; exit 1 when any statement failed."""
    failures = asyncio.run(apply_schema())
    if failures:
        print(f"dev_schema: {failures} schema statements failed; see the log above", file=sys.stderr)
        sys.exit(1)
    print("dev_schema: insights schema applied", file=sys.stderr)


if __name__ == "__main__":
    main()
