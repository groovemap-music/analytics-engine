# Changelog

All notable changes to this project will be documented here by Commitizen.

## Unreleased

### Release notes

#### Breaking changes

- **An invalid `INSIGHTS_SCHEDULE_HOURS` stops startup.** Before, zero, a negative number, text or a decimal (`0`, `-3`, `six`, `2.5`) was silently replaced by `24`, so a typo changed the cycle without a word. Now the engine exits at startup with a message such as `INSIGHTS_SCHEDULE_HOURS must be a whole number of hours, 1 or more, got '2.5'`. What to do: set it to a whole number of hours (for example `6`), or unset it or leave it blank for the 24-hour default. Check the logs for the message if the engine does not come up after a deploy. Unset, blank and values with surrounding spaces behave as before.
- **An invalid `INSIGHTS_MILESTONE_YEARS` stops startup.** Before, a list with any item that was not a whole number (`25,3O,50`, `abc`, `2.5`) was silently replaced by the default `25,30,40,50,75,100`, and `0`, negative numbers and empty items (`25,,50`, or `,` alone) were accepted or skipped without a word. Now every value that is not a comma-separated list of whole numbers of 1 or more is refused at startup with one line naming the setting. Unset or blank still means the default. An installation that carries one of the old, tolerated values (a typo, a trailing comma, a `0`) will not start until it is corrected, so check the value before upgrading.
- **The four time settings are now checked at startup, and a bad one stops it.** `INSIGHTS_DATABASE_PROBE_TIMEOUT_S`, `INSIGHTS_RUNNING_STALE_AFTER_S`, `INSIGHTS_RETRY_BACKOFF_S` and the new `INSIGHTS_READ_DEADLINE_S` must be a number of seconds above 0 (unset or blank keeps the default). Before, text such as `abc` ended in a traceback at import, and `0`, a negative number, `nan` and `inf` were accepted in silence (a zero or `nan` limit fails every probe or read; `inf` never times out). Now each is refused with one line naming the setting. An installation that sets one of them to such a value will not start until it is corrected.
- **A restart with `INSIGHTS_SCHEDULE_START` now runs what the last cycle owed, at once.** Before, it ran nothing until the next start time, so a run cut short by a deploy or crash left its remaining computations a day behind while health stayed green. Now, 30 seconds after startup, it runs every computation without a successful run since the last scheduled start (interrupted, failed, never started, or last run by an earlier cycle). A deploy at midday can therefore start the quick computations right away; plan deploys accordingly. `release_rarity` (1 to 1.5 hours of heavy reads) is included only when the restart is within 3 hours of that start (`RARITY_RESTART_WINDOW`); later it is logged, listed in `failed_computations`, and left for the next start time or `analytics-engine run-now release_rarity`. A fresh install (nothing yet in `insights.computation_log`) is unchanged: it waits for the first start time.
- **An invalid PostgreSQL port stops startup.** Before, a port in `POSTGRES_HOST` or `POSTGRES_PORT` that was not a number was silently replaced by `5432`, and one outside `1` to `65535` was passed on to fail at connect time. Now the engine, `run-now` and both jobs stop with a message such as `POSTGRES_PORT must be an integer, got 'abc'`. Blank still means `5432`. Check both settings before upgrading.
- **The tracebacks of a failed cycle and of a failed embeddings or similar-artists job are now in the log field `traceback`, as text.** Before, they were a structured list in the field `exception`. Change any log query that reads it.
- **The cycle order changed.** `activity_summary` runs first (it does not use catalog-api) and `release_rarity` last. A quick computation that fails is retried, up to three times on the backoff, before the rarity walk starts.
- **`failed_computations` in the health response now also lists owed computations**, those with no success since the last scheduled cycle (or, without a start time, none within the interval, including right after a first start until they have run), and a failure appears as it happens, not when the pass ends. The health `status` and the HTTP code do not depend on it: a non-empty list does not make the health check fail. `last_computation` advances only when nothing is failing or owed.

### Fix

- The shared runtime moves from python-libraries `a813144` (0.1.0) to v0.4.0, and `psycopg` from 3.3.5 to 3.3.11. Credentials are removed from every connection error the runtime logs, and from every exception text this service logs, stores in `insights.computation_log` or prints. If building the health answer itself fails, the listener on port 8009 answers 503 with `"error": "health_check_failed"` instead of the exception text, and the cause is in the log.
- `GET /health` on port 8008 now answers within `INSIGHTS_DATABASE_PROBE_TIMEOUT_S` against a PostgreSQL that accepts the connection and never answers; it used to hang for minutes while the driver cleaned up. Read endpoints have one overall deadline, `INSIGHTS_READ_DEADLINE_S` (default 5 s), and answer `503 Database unavailable` instead of hanging for 16 to 20 s. A timed-out probe is shared, so a paused database leaves one probe winding down, not one per request.
- A Valkey that does not answer at startup no longer leaves caching off until the next restart: the client is kept and the existing background retry brings caching back once Valkey answers. The health response gains a `cache` field (`on`, `bypassed` or `off`) and the startup log says the cache is off; it is information only and never changes `status`. Other consumers of the health response must ignore fields they do not know.
- Every configuration error now stops the start with one logged line and no traceback (before, `INSIGHTS_SCHEDULE_HOURS=2.5` printed a 20-line traceback), and `just dev-up` names the setting to change when a port is taken.
- Documentation: `last_computation`, the health time bound, and the counts of computations (twelve) now match the code.
- A revoked consent now leaves all 90 served days of the activity summary at the next run, not only the last seven. Rows older than 90 days are deleted at the first run after the upgrade, and the response cache key carries the date.
- A Genre Atlas laid out from a partial read no longer stays wrong for the month: a run that finds 5% or more of the stored styles missing from the month's layout lays it out again (fewer are new styles and wait for next month), and a read far smaller than what is stored or in last month's map is refused. A month already laid out is recorded `kept_previous`, not `completed`, so `/status` no longer shows a new `last_computed` for an unchanged map. Clients that switch on the status value need to accept `kept_previous`: graph-explorer counts only `completed` and `never_run` as healthy, so it needs the release that accepts `kept_previous`.

### Feat

- Refuse an invalid `INSIGHTS_SCHEDULE_HOURS` at startup, following the same rule as `INSIGHTS_SCHEDULE_START`.
- `analytics-engine run-now (--all | NAME ...)` runs computations at once, beside the running engine, under a per-computation database lock shared with the scheduler (a busy computation is reported and exits 1). For a consent revocation: `analytics-engine run-now activity_summary`. The engine reads `insights.computation_log`, so a run made this way leaves `failed_computations` and is not retried. Exit 3 means the computations ran but the cache could not be told.
- A restart no longer marks a `running` row `interrupted` while its computation's lock is held (a `run-now` in another container).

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
