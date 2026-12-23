# GrooveMap analytics engine

Independently versioned service for scheduled music analytics. This README is for developers and operators of the service. It obtains raw graph and catalog inputs from `catalog-api`, stores precomputed results in PostgreSQL, uses Valkey for cache-aside reads, and exposes a FastAPI service on port 8008 with a separate health listener on port 8009.

This project is licensed under the [GNU Affero General Public License v3.0 only](LICENSE). Commercial use is permitted under the AGPL when its terms are followed; [alternative commercial terms may be negotiated](COMMERCIAL-LICENSING.md).

External contributions are temporarily paused until a relicensing-capable contributor agreement is approved. See [CONTRIBUTING.md](CONTRIBUTING.md) before proposing changes.

## Development

**Public-library cutover: complete.** Prerequisites are pinned in `.mise.toml`, and the
first-party `groovemap-runtime` dependency comes from the public `python-libraries` repository at
an immutable commit. Local setup and CI require no private-package credentials.

```bash
mise install
just setup
just check
```

The stable repository interface is:

- `just setup` — install the locked development environment.
- `just check` — run the authoritative pre-merge gate.
- `just test` — run the isolated test suite with coverage.
- `just coverage` — produce the same test coverage report used by CI.
- `just contract-check` — verify the promoted `catalog-api` contract and generated binding.
- `just test-integration-pg18` — run the similar-artist, style-atlas and rarity integration tier against a disposable PostgreSQL 18 container, plus a scheduler cycle against a disposable Valkey and the activity summary's consent reads.
- `just test-integration-pg19` — run the whole integration suite, including the embedding pipeline's, against the advisory PostgreSQL 19 + pgvector image database-schema builds.
- `just dev-up` / `just dev-run` / `just dev-down` — start a local PostgreSQL with the insights schema, Valkey and a stub catalog, run the engine against them, and remove them again; see [Local development](#local-development).
- `just secret-scan` — scan Git history and the working tree with Gitleaks.
- `just build` — create wheel and source distributions.
- `just image` — build and inspect the non-root production image.
- `just release-dry-run` — build checksums, SBOM, notices, and provenance without publishing.
- `just bump-preview` — preview the Conventional Commits version and changelog without changing files.

## Local development

The engine needs three things to do any work: PostgreSQL with the `insights` schema, which `database-schema` owns and creates with its `create_postgres_schema`; Valkey; and a `catalog-api` to compute from. `just dev-up` provides all three on 127.0.0.1, so you can see the service work without a catalog, Neo4j or a deployment:

```bash
just dev-up    # PostgreSQL 18 + database-schema's create_postgres_schema, Valkey 9, stub catalog
just dev-run   # the engine, configured from .env.example
# about a minute later, in another terminal:
curl http://localhost:8009/health                 # readiness: 200, "status": "healthy"
curl http://localhost:8008/api/insights/status    # every computation "completed"
curl http://localhost:8008/api/insights/top-artists
just dev-down  # stop it all and delete its data
```

- The values live in the tracked [`.env.example`](.env.example); `just dev-up` and `just dev-run` read it, then `.env` (ignored) when there is one, so copy it to `.env` only to change a port or a password.
- The schema is `database-schema`'s own, applied by `scripts/dev_schema.py` from the pinned `groovemap-database-schema` dependency, exactly as the integration tier applies it.
- The stub catalog, `scripts/stub_catalog.py`, serves every operation in the promoted contract under `contracts/catalog-api/internal-insights/v1/` with a small synthetic catalog, and checks `X-Internal-Secret` as `catalog-api` does. It refuses to start if the contract gains an operation it does not serve, and its tests validate each response against the contract's schemas. Its log is `.dev/stub-catalog.log`.
- The first computation cycle starts about 30 seconds after startup and takes a second or two against the stub. A restart within the interval (`INSIGHTS_SCHEDULE_HOURS`) re-runs only the computations that have not succeeded in it; see [Scheduling](docs/operations.md#scheduling) to choose the start time or the computations.
- The containers use the same pinned images as the rest of the Justfile, and the script never pulls one: a missing image is reported with its `docker pull` command. `DEV_POSTGRES_IMAGE` and `DEV_VALKEY_IMAGE` override them.

## Runtime

Run after setup, with the required variables below exported (for the local stack, `just dev-run` does this):

```bash
uv run analytics-engine
curl http://localhost:8009/health   # readiness probe
curl http://localhost:8008/api/insights/status   # latest run of each computation
```

- The read API on port 8008 has no authentication. It listens on `127.0.0.1` unless `INSIGHTS_BIND_HOST` says otherwise (the image sets `0.0.0.0` for its container network), and its `/docs` and `/openapi.json` are off unless `INSIGHTS_API_DOCS=true`. Keep 8008 on the internal network and never publish it; see [Runtime interfaces](docs/operations.md#runtime-interfaces).
- The database must already hold the `insights` schema from `database-schema` (`create_postgres_schema`). Against a database that answers without it, the engine does not start: it logs one line, `❌ Analytics engine cannot start: PostgreSQL database '<name>' has no insights schema: apply database-schema's create_postgres_schema to it ...`, and exits with status 3.
- The readiness probe queries PostgreSQL on every request. It returns 200 when the service is healthy, and 503 while PostgreSQL does not answer, the `insights` schema is missing, or the catalog client is not set up; `database_error` in the body says which (`unavailable`, `timeout`, `schema_missing`), and the log has the detail.
- The status endpoint returns 200 once the database pool is up and 503 (`Service not ready`) before that. Like every read endpoint, it also returns 503 (`Database unavailable`) while PostgreSQL is down or the `insights` schema is missing. On a fresh database, until the first cycle finishes, about 30 seconds after startup plus compute time (or after the `INSIGHTS_SCHEDULE_START` time, when set), the computations show no completed run.
- A computation whose producer answers with nothing to store keeps its previous rows and shows `kept_previous`, not `completed`; its `last_computed` stays the time of the run that wrote those rows. Every read endpoint returns `computed_at`, the time the rows it serves were written. See [operations](docs/operations.md).

The package has a second, one-shot entry point, `analytics-engine-embeddings`. The deployment layer runs it once per catalog dump to build FastRP artist embeddings and, optionally, similar-artist lists. It is not part of the service process. See [the embeddings guide](docs/embeddings.md) and [its configuration](docs/operations.md#the-embedding-pipeline-analytics-engine-embeddings).

A third, `analytics-engine-similar-artists`, computes the exact similar-artist lists on their own for an already loaded `model_version`, a deadline-bounded window at a time, resuming across nights and publishing once. See [Nightly runs](docs/similar_artists.md#nightly-runs).

Required configuration includes `POSTGRES_HOST`, `POSTGRES_USERNAME`, `POSTGRES_PASSWORD`, and `POSTGRES_DATABASE`. Valkey is configured with `VALKEY_HOST`, `VALKEY_PORT`, `VALKEY_PASSWORD`, and `VALKEY_PASSWORD_FILE`; an explicitly empty password is honored, and an unreadable password file fails closed. Username, password, Valkey password, and the internal API secret support the shared `_FILE` secret convention. The complete runtime and telemetry variable table, including defaults and validation behavior, is in [the operations guide](docs/operations.md#configuration). Supply real secrets through the deployment layer; never commit them here.

OpenTelemetry metrics and traces export to a collector when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. Alongside the HTTP, database, and computation metrics, the service reports the process view and its event-loop lag, and opens one `insights {computation}` root span per scheduled computation so a slow insight is attributable to the calls it made. See [docs/operations.md](docs/operations.md#telemetry) for the full variable list, the metrics, and the spans this service emits. Each signal can be turned off on its own, and with no endpoint configured telemetry is a no-op and the service behaves exactly as it does today.

## Repository boundary

`catalog-api` owns the internal HTTP interface and query implementations. This repository consumes the promoted contract in `contracts/catalog-api/internal-insights/v1/`; it does not import API source or rely on a sibling checkout. Database schema ownership belongs to `database-schema`; runtime and resilience helpers belong to `python-libraries`; service orchestration and secret examples belong to `deployment`.

The Docker build only needs this repository plus locally prepared wheels for the pinned public
runtime and the pinned `database-schema` release helpers. `scripts/prepare-runtime-wheel.sh`
verifies each source checkout is clean and at the expected commit before staging its wheel in the
ignored `.build/` directory. Its optional `GROOVEMAP_RUNTIME_REPO` override (and
`GROOVEMAP_SCHEMA_REPO` for database-schema) accepts an explicit matching checkout; without the
override, the script uses a matching adjacent checkout or creates a temporary checkout from the
public source.

## Releases

The project is independently versioned from PEP 621 metadata with Commitizen and approved `v$version` annotated tags. Migration and release-readiness verification are deliberately non-publishing; the hosted workflow only responds to an explicitly created version tag.

See the [documentation index](docs/README.md) for architecture, operations, extraction provenance, and release-compliance guidance.
