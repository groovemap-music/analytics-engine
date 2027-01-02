# Changelog

All notable changes to this project will be documented here by Commitizen.

## v0.13.0 (2027-01-02)

### Release notes

#### Before you upgrade

Each setting below now stops the start when its value is invalid, with one log line that names it. Before, most bad values were silently replaced or accepted, so a typo you never noticed can keep this version from starting. Unset or blank still means the default.

| Setting | Accepted | Default |
| --- | --- | --- |
| `INSIGHTS_SCHEDULE_HOURS` | a whole number of hours, `1` or more | `24` |
| `INSIGHTS_MILESTONE_YEARS` | whole numbers of years, `1` or more, separated by commas; no empty items, so no trailing comma | `25,30,40,50,75,100` |
| `INSIGHTS_DATABASE_PROBE_TIMEOUT_S` | a number of seconds above `0`; not `nan` or `inf` | `3` |
| `INSIGHTS_RUNNING_STALE_AFTER_S` | the same | `21600` (6 hours) |
| `INSIGHTS_RETRY_BACKOFF_S` | the same | `60` |
| `INSIGHTS_READ_DEADLINE_S` (new) | the same | `5` |
| `POSTGRES_PORT`, and a port written in `POSTGRES_HOST` | a whole number from `1` to `65535` | `5432` |

- **Check `POSTGRES_PORT` even if `POSTGRES_HOST` already contains a port.** Both are checked. The embeddings and similar-artists jobs check them too.
- **`INSIGHTS_READ_DEADLINE_S` is the only new setting.** It is the longest a read endpoint may take before it answers `503` with `Database unavailable`.
- **Upgrade graph-explorer to v0.11.0 first.** It is the first version that shows `running` and `kept_previous` as healthy. Older versions report an issue in the Insights footer for both, and the Genre Atlas is now `kept_previous` on most days.
- **With `INSIGHTS_SCHEDULE_START`, a restart now catches up.** 30 seconds after startup it runs every computation that has not succeeded since the last scheduled start, so a midday deploy can start work at midday. The long `release_rarity` run (1 to 1.5 hours) is included only within 3 hours of that start; later it waits for the next one. A fresh install still waits for its first start time.
- **Log queries: read `traceback` instead of `exception`** for a failed cycle, embeddings job or similar-artists job. It is now text, not a list.
- **Health checks:** if building the health answer itself fails, port 8009 answers `503` with `"error": "health_check_failed"` and no longer shows the exception text; the cause is in the log. Health answers also have a new field, `cache` (`on`, `bypassed` or `off`), which never changes `status`.
- **`failed_computations` in the health answer now also lists computations that are due but have not run yet**, and shows a failure as it happens. If you alert on it, expect entries shortly after a restart. It does not change `status` or the HTTP code.

#### What changes when you use it

- **Withdrawn consent reaches all 90 days of the activity summary** at the next run, not only the last seven. Rows older than 90 days are deleted at the first run after the upgrade.
- **You can run computations at once** with `analytics-engine run-now (--all | NAME ...)`, next to the running engine. To apply a withdrawn consent right away, use `analytics-engine run-now activity_summary`. See [Running computations now](docs/operations.md#running-computations-now).
- **A Genre Atlas drawn from incomplete data repairs itself** at the next run instead of staying wrong for the month. An unchanged map no longer gets a new `last_computed` date.
- **Quick results no longer wait behind the long one.** The activity summary runs first and `release_rarity` last, after up to three retries of anything quick that failed.

#### Fixes

- `GET /health` on port 8008 and the read endpoints answer in time when PostgreSQL accepts a connection but never replies. Before, health could hang for minutes and reads for 16 to 20 seconds.
- Caching comes back by itself when Valkey was not reachable at startup. Before, it stayed off until the next restart.
- Passwords are removed from the errors this service logs, prints or stores in `insights.computation_log`.
- `just dev-up` names the setting to change when a port is taken.
- urllib3 2.8.1 fixes four security problems, among them CVE-2026-141414. The shared runtime is now python-libraries v0.4.0, with psycopg 3.3.11.

### Feat

- **deps**: move the shared runtime to python-libraries v0.4.0
- **insights**: run computations on demand, finish what a restart cut short, report failures live
- **insights**: refuse an invalid INSIGHTS_SCHEDULE_HOURS at startup

### Fix

- **insights**: check the four time settings at startup and refuse a bad one
- **deps**: update urllib3 to 2.8.1
- **insights**: keep health and reads within their time limit, recover the cache after a late Valkey, refuse bad settings
- **insights**: lay the Genre Atlas out again when a partial read left styles out
- **insights**: summarise every servable activity day so a revocation reaches it

## v0.12.0 (2026-12-25)

### Release notes

#### Breaking changes

These changes need action from existing deployments and callers. Each item says what to do.

- **The read API listens on loopback and hides its docs by default.** Outside the image, the API on port 8008 binds `127.0.0.1` unless `INSIGHTS_BIND_HOST` names an address. Set `INSIGHTS_BIND_HOST` to the address a non-container peer reaches, and keep the port on a private network: the API has no authentication. The image now sets `INSIGHTS_BIND_HOST=0.0.0.0`, so the container deployment (catalog-api's insights proxy at `http://insights:8008`) needs no change. `/docs`, `/redoc` and `/openapi.json` are off; set `INSIGHTS_API_DOCS=true` only for local work.
- **The engine refuses to start without the insights schema.** A PostgreSQL database that answers without the `insights` tables stops startup with exit status 3 and one log line naming the missing tables. Apply database-schema's `create_postgres_schema` to the database before the first start (locally, `just dev-up` does this). A database that does not answer yet is not refused; readiness reports it.
- **Restarts no longer re-run every computation.** Without `INSIGHTS_SCHEDULE_START`, a restart runs only the computations with no successful run in the last `INSIGHTS_SCHEDULE_HOURS`, and the next full cycle keeps the previous time of day. To run cycles at a fixed time of day, set `INSIGHTS_SCHEDULE_START` (a UTC time such as `03:00`). Deployments that run the rarity reload must set it, so that a start or restart never lands in the reload window; see [Running the rarity computation](docs/operations.md#running-the-rarity-computation).

#### Other changes

- New settings: `INSIGHTS_SCHEDULE_START` (cycle start time of day), `INSIGHTS_COMPUTATIONS` (the computations the scheduler runs), `INSIGHTS_RETRY_BACKOFF_S` (retry backoff for a failed computation), `INSIGHTS_DATABASE_PROBE_TIMEOUT_S` (health probe timeout) and `INSIGHTS_BIND_HOST` / `INSIGHTS_API_DOCS` above. An invalid value for `INSIGHTS_SCHEDULE_START` or `INSIGHTS_COMPUTATIONS` stops startup, and unset values keep the defaults.
- A failed computation is re-run on its own after a backoff; `last_computation` in the health response advances only when a cycle finishes with no failures, and `failed_computations` lists the ones still failing.
- A run whose producer returns nothing to store keeps the previous snapshot and is recorded as `kept_previous`, not `completed`. Clients that switch on the status value should accept `kept_previous`. Read endpoints return `computed_at`, the time their rows were written.
- A read endpoint that PostgreSQL cannot serve (down, schema missing, privileges missing) returns 503 with `{"error": "Database unavailable"}` instead of a bare 500. `{"error": "Service not ready"}` is still returned, with 503, only before the database pool exists.
- Health responses gain `database_error`. The readiness listener on port 8009 returns 503 while PostgreSQL or the `insights` schema is unavailable.
- A rarity run that meets a page row breaking the catalog contract fails and keeps the previous snapshot, rather than writing the bad row.
- The OpenAPI document reports the package version.

### Feat

- **scheduler**: choose the cycle start time and computations, and skip fresh ones on restart
- **dev**: add just dev-up with the real schema, Valkey and a contract stub catalog

### Fix

- **insights**: report the package version in the OpenAPI document
- **insights**: bind the unauthenticated read API to loopback and hide its docs by default
- **insights**: do not cache empty answers for caller-supplied genre and style keys
- **insights**: fail the rarity run on a page row that breaks the contract
- **insights**: compute next month's anniversaries in the last days of a month
- **insights**: order the rarest releases by release_id among tied scores
- **insights**: cap limit at the rows stored and fetch spare rows for unnamed artists
- **insights**: record a run that keeps the previous snapshot as kept_previous and date every read
- **insights**: refuse to start against a database without the insights schema
- **insights**: fail fast and skip the cache briefly when Valkey hangs
- **insights**: report PostgreSQL's real state on the readiness probe and answer unservable reads with a JSON 503
- **insights**: re-run failed computations on a backoff and report last_computation only for clean cycles
- **insights**: retry a failed cache generation bump and bypass the cache until it succeeds
- **insights**: advance the cache generation after each computation that changed rows
- **packaging**: promote patched JSON runtime metadata (#39)
- **packaging**: promote patched runtime dependency metadata
- **security**: replace vulnerable JSON codec with patched compatibility bridge

## v0.11.1 (2026-12-07)

### Release notes

The similar-artists job and its sizing harness now report a missing Postgres job variable by name: the message lists exactly which of `EMBEDDING_PIPELINE_POSTGRES_USERNAME`, `EMBEDDING_PIPELINE_POSTGRES_PASSWORD` and `POSTGRES_DATABASE` are unset (a secret counts as set when its `<VAR>_FILE` is set). When none of them reached the container, the message says so and points at the scheduler's `[jobs.env]` pass-through (Cronduit 1.3.2 or later). Exit codes are unchanged, and the message carries variable names only, never values. Dependency updates (httpx 0.29.0 and commitizen) are included; no configuration change is needed.

This release publishes `analytics-engine` as a multi-platform image index covering `linux/amd64` and `linux/arm64`. Operators should pin the image index digest when deploying, not a single platform's digest.

### Fix

- **insights**: name the missing job env vars, and flag an absent job env

## v0.11.0 (2026-12-01)

### Release notes

This release publishes `analytics-engine` as a multi-platform image index covering `linux/amd64` and `linux/arm64`, and the release workflow now attests that index as a whole, so each published tag carries provenance for the index, not only for its platform images. Operators should pin the image index digest when deploying, not a single platform's digest. The reusable release workflow is pinned to the automation revision that adds this attestation.

### Fix

- **image**: keep buildx plugin discovery under isolated docker config
- **telemetry**: give computation duration histogram seconds-scale buckets
- **deps**: upgrade groovemap-runtime to python-libraries c440b6f

## v0.10.0 (2026-11-12)

### Release notes

`analytics-engine` (the image's ENTRYPOINT) is now a subcommand dispatcher (`insights/cli.py`, gm-analytics-engine-ej6s): `similar-artists [args]` runs `analytics-engine-similar-artists`, `embeddings` runs `analytics-engine-embeddings`, no arguments still starts insights, and an unknown subcommand prints usage and exits 2 without binding a port. Schedulers that can only set arguments (Cronduit, Kubernetes args, Ofelia) can now run the jobs from the published image. The two job scripts are unchanged.

### Feat

- **cli**: dispatch similar-artists and embeddings subcommands from the image entrypoint

## v0.9.0 (2026-11-11)

### Release notes

Adds `analytics-engine-similar-artists` (`insights/similar_artists_job.py`, gm-analytics-engine-dhit), the exact similar-artist job run on its own for an existing embeddings `model_version`, without recomputing embeddings. It is bounded by `--deadline` or `--max-runtime`: at the first block boundary past the deadline it checkpoints atomically and exits 75 (paused), and the next run resumes from the spool. It needs a persistent `--spool-dir` (a `/tmp` spool is refused for resumable runs), publishes once, idempotently, when complete, and ends with a JSON status line. Exit 0 means done or skipped, 75 paused, 1 or 2 failed; see docs/similar_artists.md "Nightly runs". Before each run it checks for load activity (gm-analytics-engine-d6vm): it skips with `status=skipped` and exit 0 while a Discogs or MusicBrainz `loader_extraction_latch` is unrefreshed and under 48 h old, or while the embeddings pipeline holds its run lock. The embeddings pipeline now holds a session advisory lock (key 7419286113405217) for its whole run, so two embeddings runs serialise, and its pool grows from 1 to 2 connections (`embedding_pipeline_login` allows 5 on lux). **Paired floor:** the load check reads `public.loader_extraction_latch` as `embedding_pipeline`, which needs the database-schema release with that grant (gm-database-schema-37cl); without it the job exits failed. Nothing schedules the job yet (gm-deployment-h0d4, homelab-dfmy), and `ENABLE_SIMILAR_ARTISTS` is unchanged.

### Feat

- **similar-artists**: run the exact job on its own, deadline-bounded and resumable
- **similar-artists**: skip the nightly run while a load or embeddings write is running
- **similar-artists**: hold an advisory lock for the embeddings run and check it in the load check

## v0.8.0 (2026-11-10)

### Release notes

The embeddings job's memory estimate now models the whole run, not only FastRP's arrays: it counted about half of the 15.8 GiB peak lux measured at 9,152,168 rows, and is now pinned to that run (gm-analytics-engine-y01w). The edge stream is merged into ~4M-edge mapped arrays so freed batches no longer fragment the heap and keep the stream resident through compute; output edges and embeddings are unchanged (pinned by tests across chunk sizes). Re-measure the peak on the next monthly embeddings run. Adds `python -m insights.similar_artists_sizing`, a read-only sizing and exactness pass for the exact similar-artist job (gm-analytics-engine-3am): it connects with `default_transaction_read_only=on`, writes nothing to PostgreSQL, publishes nothing, and reports per-phase timing, peak RSS and a full-catalog extrapolation for a slice of artists, plus a seeded 2,000-artist check against an independent brute force. `ENABLE_SIMILAR_ARTISTS` stays off; the full-catalog run needs its own operator approval. The PostgreSQL 18 and pgvector integration suites now run in CI. No schema dependency.

### Feat

- **embeddings**: add a read-only slice sizing pass for the exact similar-artist job

### Fix

- **embeddings**: model the whole job's peak and stop the edge stream fragmenting the heap
- **release**: keep breaking changes below 1.0 with major_version_zero

## v0.7.0 (2026-11-07)

### Release notes

Needs the database-schema release with `label_longevity.is_placeholder` first. Stores placeholder labels after the real ranks and adds include_placeholders to /api/insights/label-longevity, off by default. Promotes internal-insights 1.10.0.

### Feat

- **insights**: let callers include placeholder labels in label longevity
- **contracts**: promote internal-insights 1.10.0 and pin database-schema 0810604

## v0.6.2 (2026-11-06)

### Release notes

Stores and serves a null completeness_pct. Needs database-schema v0.8.0 or later, and must be live before catalog-api v0.8.1, which returns null for artists and labels.

### Fix

- **insights**: store and serve a null completeness_pct

## v0.6.1 (2026-11-06)

### Release notes

No schema change. The insights status reports interrupted computations and the last completed time for an unfinished latest run.

### Fix

- **status**: report the last completed time for any unfinished latest run
- **status**: show interrupted computations in the insights status

## v0.6.0 (2026-11-05)

### Feat

- **insights**: write label_ids and artist_ids in the rarity COPY
- **contracts**: promote internal-insights 1.7.0 and pin database-schema v0.7.0

### Fix

- **insights**: walk rarity pages instead of the whole-catalog route

### Perf

- **insights**: store release_rarity with one COPY instead of a round trip per row
- **embeddings**: binary read-back, COPY write and binary similar-artist COPY
- **embeddings**: derive credited artist ids from the edge stream, drop server DISTINCT

## v0.5.0 (2026-10-30)

### Feat

- **cache**: document and test Valkey TLS configuration

## v0.4.0 (2026-10-30)

### Feat

- **cache**: prefix all Valkey keys and scans via python-libraries helpers
- **insights**: store style co-tags and serve them per style
- **contracts**: promote internal-insights 1.5.0 for style-cotags
- **insights**: store landmark masters and serve them in the style atlas
- **contracts**: promote internal-insights 1.4.0 for style-landmarks
- **insights**: mark atlas emergence edges from stored genre years
- **contracts**: promote internal-insights 1.3.0 and test settled vs latest stage
- **insights**: serve GET /api/insights/style-atlas with generation-keyed caching
- **insights**: derive style lifecycle stages and the month-pinned Genre Atlas layout
- **insights**: compute style year counts and dominant parent genres
- **embeddings**: default the monthly pipeline to the self-term config

### Fix

- **deps**: upgrade msgpack past CVE-2026-114613
- **deps**: upgrade filelock to 4.2.1 past CVE-2026-112940
- **deps**: upgrade certifi and opentelemetry-api past PYSEC-2026-4320 and CVE-2026-114603

## v0.3.0 (2026-10-05)

### Feat

- **cache**: migrate analytics client and naming to Valkey
- **embeddings**: run the similar-artist stage after each monthly load
- **embeddings**: spool, COPY and publish exact similar-artist lists
- **embeddings**: default the monthly pipeline to the 0.05 self term
- **embeddings**: add an exact all-pairs top-K cosine kernel

### Fix

- **build**: align analytics image runtime wheel with Valkey helper pin
- **embeddings**: keep unaccepted similar artist publishing off by default
- **embeddings**: write compact release arrays and retain displaced current

### Perf

- **embeddings**: narrow exact column candidate segments

## v0.2.0 (2026-10-03)

### Feat

- **scripts**: thread --self-weight through embeddings_from_dump
- **embeddings**: add a deterministic FastRP self term
- **embeddings**: harden the sweep pipeline and drop the m=32 recall variant
- **embeddings**: measure tie-tolerant ANN recall on the September embeddings
- **embeddings**: add track-level credits and track performers to the edge set
- **embeddings**: apply the real database-schema to the pg19 integration tier
- **embeddings**: checkpoint August's result so a restart can skip it
- **embeddings**: configurable per-month maintenance_work_mem + container restart
- **embeddings**: add the Docker/pgvector recall and churn measurement script
- **embeddings**: add release-level credited-artist edges to the graph
- **embeddings**: stream-parse dumps for real-embedding recall/churn measurement
- **embeddings**: load embeddings monthly with lineage under the pipeline role
- **telemetry**: add embedding-pipeline rows-written and failure counters
- **embeddings**: add deterministic column-blocked FastRP
- **insights**: compute and expose the activity summary
- **insights**: add the consent-aware activity read path
- **telemetry**: trace insights computations and sample the event loop
- **insights**: persist and expose media families, family signals, and medium rarity
- **telemetry**: adopt common.telemetry and record insights domain metrics

### Fix

- **logging**: pin thread-safe runtime context
- **scripts**: use the monotonic getrusage peak for the memory guard
- **scripts**: persist self_weight in the shipped npz
- **embeddings**: use memorystatus_level, not free swap, for the host-pressure guard
- **embeddings**: stream a month's vectors instead of holding them all in RAM
- **embeddings**: build the real per-model_version PARTIAL HNSW index
- **embeddings**: drop the COPY fallback's explicit NULL computed_at
- **embeddings**: compose the real stored model_version, not the bare one
- **embeddings**: self-exclude ANN results client-side, not via a WHERE filter
- **embeddings**: align credited_by_artist with ieu.6's real name-join rule
- **embeddings**: derive the HNSW index name from a hash, not a truncated slug
- **embeddings**: key the stored model_version per dump, not per algorithm
- **ci**: accept commitizen's no-eligible-commits bump-preview state
- **ci**: use public python libraries

### Refactor

- **insights**: simplify computation lifecycle

## v0.1.1 (2026-08-31)

### Fix

- **ci**: accept release-boundary bump states

## v0.1.0 (2026-08-31)

The `v0.1.0` workflow failed before publishing artifacts or images. The tag is retained as an immutable record of that release attempt.
