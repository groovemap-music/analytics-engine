# Analytics-engine operations

## Runtime interfaces

At startup, once the pool is up, the engine checks that PostgreSQL holds every `insights` table the read endpoints query. A database that answers without them, such as a blank one, stops startup with one log line, `❌ Analytics engine cannot start: PostgreSQL database '<name>' has no insights schema: apply database-schema's create_postgres_schema to it ...` (or `has an incomplete insights schema (missing insights.<table>, ...)`), after which uvicorn prints `Application startup failed. Exiting.` and the process exits with status 3. Nothing runs against such a database: computations and reads would only fail one by one. A PostgreSQL that does not answer yet is not refused, since that can be transient; the readiness probe below reports it, and also reports a schema that goes missing after startup.

The FastAPI application listens on port 8008 and serves the read endpoints documented in [architecture.md](architecture.md#repository-boundary), including `GET /health`. A separate lightweight listener serves `GET /health` on port 8009 for container readiness. Both health responses contain `service`, `status`, `timestamp`, `database_error`, `last_computation`, `failed_computations` and `cache`. Each request to either route probes PostgreSQL: it checks out a pooled connection and runs one query, bounded by `INSIGHTS_DATABASE_PROBE_TIMEOUT_S` (default 3 s, inside the container healthcheck's 5 s read timeout). The bound holds against a PostgreSQL that accepts the connection and then never answers: the probe is its own task and the request stops waiting for it when the time is up (plus half a second), whatever cleanup the driver still has to do. One probe runs at a time and every request shares it, so a paused database leaves one winding-down probe, not one per request. Until a probe has found every `insights` table the read endpoints query, the probe looks them up in `pg_catalog`; after that it runs `SELECT 1`. `status` is `starting` until the pool and catalog client exist, `unhealthy` while PostgreSQL does not answer or the `insights` schema is missing, and `healthy` otherwise. `database_error` is `null` when healthy and otherwise one of `not_connected` (no pool yet), `unavailable` (the query or checkout failed), `timeout` (no answer within the probe timeout) or `schema_missing` (some `insights` table does not exist, as on a blank database). The payload carries only that code, because the exception text can name the server, port and account; the log line `PostgreSQL not ready` has the detail, including the exception or the missing tables, each time it changes, and `PostgreSQL ready` marks recovery. Credentials (URL user-info, `password=` and similar) are removed from every exception text the service logs, stores in `insights.computation_log` or prints. The FastAPI route always returns HTTP 200; the readiness listener returns 200 only for `status=healthy` and 503 otherwise, so it turns 503 when PostgreSQL goes away and back to 200 when it returns. A read endpoint that PostgreSQL cannot serve (server down or unreachable, pool circuit open, schema missing, privileges missing) returns 503 with `{"error": "Database unavailable"}`; a request still waits for the pool's connection retries, several seconds, before it gets that answer. `last_computation` is the completion time of the latest scheduler cycle in which nothing failed and nothing was left owed, or `null` before this process's first such cycle finishes (it stays `null` while any computation is failing). `cache` is `on`, `bypassed` (Valkey is not answering, or a cache generation bump is owed and being retried) or `off` (no Valkey client could be built, or the value is unusable). It is information only: reads are correct without the cache, so it never changes `status` or the HTTP code of the readiness listener. A read endpoint also has one overall deadline, `INSIGHTS_READ_DEADLINE_S` (default 5 s), after which it answers the same 503 even if PostgreSQL accepted the connection and never answered; the log says `PostgreSQL did not answer in time`.

**The read API on port 8008 has no authentication.** Anyone who can reach the port can read every endpoint, so it must stay on the internal network and be reached only by its consumers, which today is `catalog-api`'s insights proxy (`http://insights:8008`). Never publish 8008 to a host interface or put it behind a public reverse proxy; serve the data to users through `catalog-api`. Outside a container the API listens on loopback (`127.0.0.1`) unless `INSIGHTS_BIND_HOST` names another address. The image sets `INSIGHTS_BIND_HOST=0.0.0.0`, because its peers connect over the container network, and that network (the deployment's `groovemap` network, with no `ports:` entry for 8008) is then the boundary. The `/docs`, `/redoc` and `/openapi.json` routes are off unless `INSIGHTS_API_DOCS` is `true`, `1`, `yes` or `on`; turn them on only for local work. The readiness listener on 8009 is also unauthenticated and listens on every interface; it serves only the health payload described above.

The outbound client identifies itself as `analytics-engine/<version>` with the canonical repository URL. Calls to the promoted `catalog-api` internal endpoints also include `X-Internal-Secret` when `INSIGHTS_INTERNAL_SECRET` is configured.

## Configuration

| Variable | Required | Purpose |
| --- | --- | --- |
| `POSTGRES_HOST` | yes | PostgreSQL host, optionally including a port; an embedded port takes precedence over `POSTGRES_PORT` |
| `POSTGRES_PORT` | no | PostgreSQL port when `POSTGRES_HOST` does not include one; defaults to `5432`. A port here or in `POSTGRES_HOST` that is not a whole number from `1` to `65535` stops startup, naming the setting; blank uses the default |
| `POSTGRES_USERNAME` / `POSTGRES_USERNAME_FILE` | yes | PostgreSQL account name; the `_FILE` value takes precedence |
| `POSTGRES_PASSWORD` / `POSTGRES_PASSWORD_FILE` | yes | PostgreSQL password; the `_FILE` value takes precedence |
| `POSTGRES_DATABASE` | yes | Database containing the `insights` schema |
| `API_BASE_URL` | no | `catalog-api` base URL; defaults to `http://api:8004` |
| `VALKEY_HOST` | no | Valkey hostname, not a URL; defaults to `localhost` |
| `VALKEY_PORT` | no | Valkey port; defaults to `6379` |
| `VALKEY_PASSWORD` / `VALKEY_PASSWORD_FILE` | no | Valkey password; the `_FILE` value takes precedence and the password is URL-escaped |
| `VALKEY_DB` | no | Valkey database index, `0` to `255`; defaults to `0` |
| `VALKEY_TLS` | no | `true` switches the URL to `valkeys://` with certificate and hostname verification; defaults to `false`; see [Valkey TLS](#valkey-tls) |
| `VALKEY_TLS_CA_FILE` | no | Private CA bundle for the Valkey server certificate; unset trusts the system CAs |
| `VALKEY_TLS_CERT_FILE` / `VALKEY_TLS_KEY_FILE` | no | Client certificate and key; set both or neither |
| `VALKEY_TLS_VERIFY_HOSTNAME` | no | `false` disables server hostname checking while keeping certificate verification; defaults to `true` |
| `VALKEY_KEY_PREFIX` | no | Namespace for every key and scan pattern; defaults to `groovemap:`, empty disables it |
| `VALKEY_LEGACY_KEYS` | no | `off`, `read` (default) or `migrate`, shared with catalog-api; see [Valkey key prefix](#valkey-key-prefix) |
| `INSIGHTS_BIND_HOST` | no | Address the read API on port 8008 listens on; unset or empty is `127.0.0.1`. The image sets `0.0.0.0` for its container-network peers. The API is unauthenticated: see [Runtime interfaces](#runtime-interfaces) |
| `INSIGHTS_API_DOCS` | no | `true`, `1`, `yes` or `on` (case-insensitive) serves `/docs`, `/redoc` and `/openapi.json`; any other value, or none, leaves them off |
| `INSIGHTS_INTERNAL_SECRET` / `INSIGHTS_INTERNAL_SECRET_FILE` | no | Shared secret for internal catalog endpoints; the `_FILE` value takes precedence |
| `INSIGHTS_SCHEDULE_HOURS` | no | Whole number of hours, `1` or more, between cycles; unset or blank uses `24`. Any other value (zero, a negative number, text, a decimal) stops startup, naming the setting and the value. Surrounding spaces are ignored |
| `INSIGHTS_SCHEDULE_START` | no | UTC time of day (`HH` or `HH:MM`) at which cycles start, then every `INSIGHTS_SCHEDULE_HOURS` after it; unset starts the first cycle 30 s after startup. Any other value stops startup. See [Scheduling](#scheduling) |
| `INSIGHTS_COMPUTATIONS` | no | Comma-separated computations the scheduler runs, by `insight_type` name; unset or empty runs all twelve. An unknown name stops startup. See [Scheduling](#scheduling) |
| `INSIGHTS_DATABASE_PROBE_TIMEOUT_S` | no | Seconds a health probe waits for PostgreSQL before reporting it unavailable; defaults to `3` |
| `INSIGHTS_READ_DEADLINE_S` | no | Seconds a read endpoint may take in all (connection checkout, retries and query) before it answers `503 Database unavailable`; defaults to `5`; a value that is not a number above 0 stops startup, as do the other three time settings (`INSIGHTS_DATABASE_PROBE_TIMEOUT_S`, `INSIGHTS_RUNNING_STALE_AFTER_S`, `INSIGHTS_RETRY_BACKOFF_S`). It is shorter than the 30 s catalog-api's insights proxy waits, and 25 times the slowest read measured on a full-size Genre Atlas (0.2 s) |
| `INSIGHTS_MILESTONE_YEARS` | no | Comma-separated integer anniversary milestones; values are deduplicated and sorted; unset or blank uses `25,30,40,50,75,100`, and anything that is not a comma-separated list of whole numbers of 1 or more stops startup |
| `POSTGRES_POOL_MIN_SIZE` | no | Minimum shared PostgreSQL pool size; defaults to `1` and is clamped to the maximum |
| `POSTGRES_POOL_MAX_SIZE` | no | Maximum shared PostgreSQL pool size; defaults to `4`; invalid or non-positive values use the default |
| `LOG_LEVEL` | no | Uvicorn and application log level; defaults to `INFO` |
| `LOG_FILE` | no | Overrides the log file path (default `/logs/analytics-engine.log`, the container path); an empty value disables the file. When the file cannot be opened, as when running locally without `/logs`, the service logs one warning and continues with console logging only |
| `PROFILING_LOG_FILE` | no | Overrides the query-profiling log path (default `/logs/profiling.log`); an empty value disables the file. When the file cannot be opened, the runtime logs one warning and discards profiling output; there is no console fallback |
| `LOG_FILE_MAX_BYTES` | no | Size in bytes at which the `/logs/analytics-engine.log` file rolls over; defaults to `104857600` (100 MiB); a non-numeric or non-positive override falls back to the default |
| `LOG_FILE_BACKUP_COUNT` | no | Number of rotated log backups retained; defaults to `5`; a non-numeric or non-positive override falls back to the default |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | no | Collector base URL (for example `http://otel-collector:4318`); unset disables both metrics and trace export |
| `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` | no | Metrics-only collector override; falls back to `OTEL_EXPORTER_OTLP_ENDPOINT` |
| `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | no | Traces-only collector override; falls back to `OTEL_EXPORTER_OTLP_ENDPOINT` |
| `OTEL_METRICS_EXPORTER` | no | `otlp` (default) or `none` to force metrics export off |
| `OTEL_METRIC_EXPORT_INTERVAL` | no | Push interval in milliseconds (SDK default) |
| `OTEL_TRACES_EXPORTER` | no | `otlp` (default) or `none` to force trace export off, leaving metrics untouched |
| `OTEL_TRACES_SAMPLER` | no | Sampler name; defaults to `parentbased_traceidratio` |
| `OTEL_TRACES_SAMPLER_ARG` | no | Sampling ratio; defaults to `1.0` |
| `OTEL_PROPAGATORS` | no | Propagator selection; otherwise W3C TraceContext plus baggage is installed |
| `OTEL_SDK_DISABLED` | no | Standard SDK kill switch; `true` makes configured telemetry a no-op |
| `OTEL_SERVICE_NAME` | no | Overrides the `service.name` resource attribute (`analytics-engine` by default) |
| `OTEL_RESOURCE_ATTRIBUTES` | no | Extra resource attributes, for example `service.namespace=groovemap,deployment.environment.name=dev` |
| `OTEL_SEMCONV_STABILITY_OPT_IN` | no | HTTP semantic-convention selection; defaults to `http` before instrumentation |

Secrets must be delivered by the deployment layer. Do not place credentials in repository files or image environment instructions.

### The embedding pipeline (`analytics-engine-embeddings`)

A separate, one-shot entry point (`insights.embedding_pipeline:main`), not the FastAPI process above — see [The monthly load pipeline](embeddings.md#the-monthly-load-pipeline) for the full design. It shares `POSTGRES_HOST`/`POSTGRES_PORT`/`POSTGRES_DATABASE` above but authenticates with its own, narrower credentials.

| Variable | Required | Purpose |
| --- | --- | --- |
| `EMBEDDING_PIPELINE_POSTGRES_USERNAME` / `_FILE` | yes | The `embedding_pipeline`-scoped login; the `_FILE` value takes precedence |
| `EMBEDDING_PIPELINE_POSTGRES_PASSWORD` / `_FILE` | yes | That login's password; the `_FILE` value takes precedence |
| `SOURCE_DUMP_ID` | yes | The current dump's identifier, recorded as `artist_embeddings.source_dump_id` lineage and as this run's idempotency key alongside the FastRP `model_version` |
| `SOURCE_DUMP_DATE` | yes | The current dump's date (`YYYY-MM-DD`), recorded as `artist_embeddings.source_dump_date` |
| `ENABLE_SIMILAR_ARTISTS` | no | Default `false`; only exact `true` opts into exact-list computation, COPY, publication and rotation. Absent or `false` runs the embedding load alone; other values fail closed. The FastRP self-weight is 0.05 either way (`PRODUCTION_FASTRP_CONFIG`). Keep production disabled until the unchanged six-hour admission and real stored recall/Jaccard/publication acceptance pass. |
| `SIMILAR_ARTISTS_SPOOL_DIR` | no | Does not enable the stage. Local scratch for the exact top-K similar-artist spool and its checkpoint (default `/tmp/analytics-engine-similar-artists`). Needs about 7.5 GB free for the full catalog at K=50; must survive a restart for a stopped run to resume. See [similar_artists.md](similar_artists.md) |

### The nightly similar-artist run (`analytics-engine-similar-artists`)

A third one-shot entry point (`insights.similar_artists_job:main`) that computes, or resumes, the exact similar-artist lists for a `model_version` already in `artist_embeddings`, bounded by `--deadline`/`--max-runtime`, and publishes them once every block is done. It uses the same `POSTGRES_*` connection settings and `EMBEDDING_PIPELINE_POSTGRES_USERNAME`/`_PASSWORD` login as the embedding pipeline, and needs an explicit, persistent `--spool-dir` (or `SIMILAR_ARTISTS_SPOOL_DIR`); it refuses `/tmp`. `SOURCE_DUMP_*` and `ENABLE_SIMILAR_ARTISTS` are not read. Exit codes: 0 done, 75 paused (run again next window), 1 failed, 2 refused (configuration). Options, the status JSON and scheduling notes are in [similar_artists.md](similar_artists.md#nightly-runs).

## Telemetry

Metrics and traces are bootstrapped by `groovemap-runtime`'s `common.telemetry` (the `otel` and `otel-http` extras) and pushed over OTLP/HTTP-protobuf — there is no local `/metrics` scrape endpoint. Both signals are configured entirely from the standard environment variables above and independently of each other: `OTEL_TRACES_EXPORTER=none` silences spans while metrics keep flowing, and the reverse holds. With `OTEL_EXPORTER_OTLP_ENDPOINT` unset, every instrument and every span is a local no-op and the service starts and behaves exactly as it does today.

`insights.insights.lifespan` calls `setup_telemetry("analytics-engine")` immediately after `setup_logging`, instruments the FastAPI app and every httpx client, starts the event-loop monitor on its own running loop, and calls `shutdown_telemetry()` on shutdown so the last export of both signals lands.

### Metrics

| Metric | Instrument | Attributes | Emitted from |
| --- | --- | --- | --- |
| `http.server.request.duration` | histogram, s | `http.route`, `http.response.status_code` | inbound FastAPI requests |
| `http.client.request.duration` | histogram, s | `server.address`, `http.response.status_code` | outbound calls to `catalog-api` |
| `db.client.operation.duration` | histogram, s | `db.system.name=postgresql`, `db.operation.name`, and `error.type` on failures | the shared PostgreSQL pool wrapper |
| `db.client.connection.wait_time` | histogram, s | `db.system.name=postgresql`, `db.client.connection.pool.name=postgresql`, and `error.type` on failures | each pool checkout, excluding the time the connection is held |
| `db.client.connection.count` | observable gauge, connections | `db.system.name`, `db.client.connection.pool.name`, `db.client.connection.state=idle\|used` | the shared PostgreSQL pool |
| `db.client.connection.max` | observable gauge, connections | `db.system.name`, `db.client.connection.pool.name` | the shared PostgreSQL pool |
| `db.client.connection.pending_requests` | observable gauge, requests | `db.system.name`, `db.client.connection.pool.name` | checkouts waiting for a connection |
| `groovemap.pipeline.pool.connections_closed` | counter | `db.client.connection.pool.name`, `reason=idle\|lifetime` | connections the pool closed on its own |
| `groovemap.insights.computation.duration` | histogram, s | `computation`, `outcome=success\|failure` | `run_all_computations`, around each scheduled computation |
| `groovemap.insights.last_success` | observable gauge, unix s | `computation` | in-memory state updated on each successful computation |
| `groovemap.api.cache` | counter | `outcome=hit\|miss`, `cache=insights` | `InsightsCache.get` on every cache-aside read |
| `groovemap.insights.computation.duration` | histogram, s | `computation=embedding_pipeline`, `outcome=success\|failure` | `run_embedding_pipeline`, around one embedding-pipeline run (same instrument the scheduled computations above use) |
| `groovemap.insights.embedding_pipeline.rows_written` | counter, row | none | `run_embedding_pipeline`, after a run completes (0 on a no-op skip) |
| `groovemap.insights.embedding_pipeline.failures` | counter | none | `run_embedding_pipeline`, when a run raises before completing |

`db.client.operation.duration` and `db.client.connection.wait_time` use seconds-scale bucket boundaries from 0.1 ms to 60 s (`common.runtime_metrics.SECONDS_DURATION_BUCKETS`). `groovemap.insights.computation.duration` uses the same boundaries extended to 6 hours (`insights.telemetry.COMPUTATION_DURATION_BUCKETS`: 120, 300, 600, 1800, 3600, 7200, 14400 and 21600 s added above 60 s), because scheduled computations such as rarity and the embedding pipeline run for over an hour. This service uses no RabbitMQ, so it emits no `messaging.client.operation.duration`.

### PostgreSQL pool behaviour

All three entry points (the service, the embedding pipeline and the similar-artist job) use `groovemap-runtime`'s `AsyncPostgreSQLPool` with its default lifecycle settings:

- A connection verified in the last 30 seconds is handed out without a `SELECT 1` probe. After a PostgreSQL restart or failover, the first query on such a connection can fail; the pool then discards it and probes the others again on their next checkout. In the scheduler, that fails one computation, and the rest of the cycle continues.
- The pool's health check closes an idle connection after 30 minutes of age, and closes idle connections above the minimum after 5 minutes unused, then restores the minimum. A checked-out connection is never closed this way, so the embedding run's advisory-lock connection lasts for the whole run.
- Every connection gets TCP keepalives (30 s idle, 10 s interval, 3 probes) and a 90 s `tcp_user_timeout`, so a vanished peer fails the connection instead of hanging it. These do not limit how long a healthy server may take to run a statement.

### Runtime metrics

`setup_telemetry` installs the process view with no code in this repository; `start_event_loop_monitor()` adds the one signal no instrumentor supplies. No `system.*` host metric is collected — node-exporter owns the host.

| Metric | Instrument | Attributes |
| --- | --- | --- |
| `process.cpu.time` | observable counter, s | `type=user\|system` |
| `process.cpu.utilization` | observable gauge, ratio | none |
| `process.memory.usage` | observable up-down counter, By | none |
| `process.memory.virtual` | observable up-down counter, By | none |
| `process.thread.count` | observable up-down counter | none |
| `process.open_file_descriptor.count` | observable up-down counter | none |
| `process.context_switches` | observable counter | `type=involuntary\|voluntary` |
| `cpython.gc.collections` | observable counter | `generation`, `cpython.gc.generation` |
| `groovemap.runtime.event_loop.lag` | histogram, s | none |

### Spans

| Span | Kind | Attributes | Emitted from |
| --- | --- | --- | --- |
| `GET /api/insights/{route}` and the other route-templated names | `SERVER` | from the FastAPI instrumentor | inbound requests, `/health` excluded |
| `GET` | `CLIENT` | from the httpx instrumentor | outbound calls to `catalog-api`, carrying `traceparent` |
| `{db.operation.name} postgresql` | `CLIENT` | `db.system.name`, `db.operation.name` | the shared PostgreSQL pool wrapper |
| `insights {computation}` | `INTERNAL` | `computation`, `outcome=success\|failure`, `error.type` on failure | `run_all_computations`, one root span per scheduled computation |

`insights {computation}` is the root of its own trace, so the client and database spans a computation makes hang off it and a slow insight is attributable to the call that cost the time. A failure sets status `ERROR` with `error.type` and nothing else; the span never carries a message, a stack trace, or an event with a payload. Per-span call and duration series are derived by the collector's spanmetrics connector, never emitted here.

Attribute values are a closed, low-cardinality set — never ids, hosts, or free text.

## Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Starting
    Starting --> ReadyWithoutCache: PostgreSQL and catalog ready; Valkey unavailable
    Starting --> ReadyWithCache: PostgreSQL, catalog, and Valkey ready; cache generation advanced
    ReadyWithoutCache --> Computing: cycle start reached
    ReadyWithCache --> Computing: cycle start reached
    Computing --> ReadyWithoutCache: cycle returns; results and statuses recorded
    Computing --> ReadyWithCache: cycle returns; cache generation advanced after each computation that changed rows
    Computing --> WaitingAfterFatalError: cycle-level exception
    WaitingAfterFatalError --> Computing: next interval
    ReadyWithoutCache --> Stopping: shutdown requested
    ReadyWithCache --> Stopping: shutdown requested
    WaitingAfterFatalError --> Stopping: shutdown requested
    Stopping --> [*]: scheduler cancelled and clients closed
```

When cycles start is described under [Scheduling](#scheduling). A computation that fails (for example because catalog-api is not up yet) is re-run on its own after a backoff that starts at 60 s (`INSIGHTS_RETRY_BACKOFF_S`), doubles up to 15 min, and stays inside the interval. A failure is in the health response's `failed_computations` as soon as it happens, not when the pass ends, and leaves the list when that computation next succeeds. While a quick computation is failing, `release_rarity` (the hour-long walk) waits, for up to three retries, so a short catalog-api outage does not hold the quick results behind it; after that the walk starts and the retries continue beside it. `activity_summary` runs first, because it does not use catalog-api. `last_computation` advances only when a cycle finishes with no failures and nothing owed (below), and `failed_computations` lists every computation that is failing or owed.

`ReadyWithCache` and `ReadyWithoutCache` are explanatory states in this diagram, not health payload values: both report `status=healthy` because PostgreSQL answers, the `insights` schema is present, and the catalog client is ready. Valkey failure does not prevent service startup: a Valkey that does not answer at startup leaves caching bypassed (the log says `Valkey unavailable — caching is off`, and `cache` in the health response is `bypassed`), and the same background retry that remakes a failed generation bump brings caching back by itself, with the log line `Owed cache generation bump made good`, as soon as Valkey answers. A cache generation bump that fails is retried in the background until it succeeds, and the cache is bypassed meanwhile (see [cache consistency](architecture.md#cache-consistency)); the log says `Cache generation bump failed — bypassing the cache until a retry succeeds`, then `Owed cache generation bump made good` once it has. Within a cycle, each failed computation records failure and the remaining computations continue; the scheduler's cycle-level error path is reserved for an exception that escapes that coordinator. Shutdown cancels the scheduler and any pending bump retry, closes Valkey, HTTP, and PostgreSQL resources, stops the health listener, and flushes telemetry.

## Scheduling

Each cycle runs the computations named in `INSIGHTS_COMPUTATIONS` (all twelve when it is unset), in the fixed order given in [architecture.md](architecture.md#scheduled-precomputation), and the next cycle starts `INSIGHTS_SCHEDULE_HOURS` after the previous one was due to start. A cycle that outlasts the interval is followed by the next one at once, or, with a start time set, at the next start time.

**With `INSIGHTS_SCHEDULE_START`** (a UTC time, such as `03:00`), cycles start only at that time of day and every interval after it, counted from that time on 1970-01-01: with 24 hours that is 03:00 every day, and with 6 hours 03:00, 09:00, 15:00 and 21:00. An interval that does not divide 24 hours (or is not a whole number of days) does not land at the same times every day. A restart finishes what the last scheduled cycle owed, 30 seconds after startup, and then waits for the next start time. Owed means every computation without a successful run (`completed` or `kept_previous`) that started since that cycle began: interrupted by the crash, failed, never started because the crash came before its turn, or last run by an earlier cycle. They run in the usual order and the next cycle stays on its start time. So a deploy or crash during the 03:00 cycle does not leave the rest of the computations for a day, and health does not read green meanwhile: `failed_computations` lists them until they succeed.

`release_rarity` is owed like the others but is only started by a restart within `RARITY_RESTART_WINDOW` (3 hours) of the missed cycle's start. The start time is the one you chose so the walk and a catalog reload never meet, and the walk takes up to 1.5 hours, so within three hours of the start it is still night and the run ends before the working day. A restart later than that does not begin 1.5 hours of heavy reads in the daytime: it logs `release_rarity is owed from the last cycle ...`, lists it in `failed_computations`, and leaves it for the next start time. To run it yourself, at a time you judge safe, use `analytics-engine run-now release_rarity`; the engine sees that run in `insights.computation_log` and stops listing it as owed within five minutes of it finishing, without a restart. The window governs only what a restart starts. A walk that fails is retried on the same backoff as any computation (up to 15 minutes apart) until the next start, exactly as in a normal cycle, so a walk that fails inside the window can still begin again later in the day.

A first start on an empty `insights.computation_log` (a fresh install, nothing run yet) owes nothing and is unchanged: the first cycle runs at the next start time, and `failed_computations` is empty until then. A log with any run in it, even one interrupted before anything succeeded, is not a fresh install. If the engine cannot read the log at startup, it waits for the next start time. The log line `Scheduler: next cycle scheduled` gives the time of each next cycle.

**Without it**, the first cycle starts 30 seconds after startup, but runs only the computations that have no successful run (`completed` or `kept_previous` in `insights.computation_log`) started within the last interval. The next full cycle then starts one interval after the earliest of those successful runs, which is when the previous process would have started it, so a restart keeps the cycle's time of day. A first start, or one after more than an interval down, runs everything at once, as before. If the engine cannot read `insights.computation_log` at that point, it runs everything. A restart that skips computations logs `Scheduler: skipping computations that succeeded within the interval` with the skipped names and the next cycle time.

Leaving a computation out of `INSIGHTS_COMPUTATIONS` stops the scheduler running it; its stored rows stay in place and keep being served, `/api/insights/status` keeps reporting its last run, and the `computed_at` on its reads shows their age. `last_computation` in the health response is set by this process's own cycles, so it stays `null` after a restart that skipped everything until the next cycle finishes.

## Running computations now

The scheduler decides when computations run. To run some at once, for example after a catalog reload, after a consent revocation, or to finish what a late restart left owed, use the image's own command:

```sh
analytics-engine run-now activity_summary
analytics-engine run-now genre_trends artist_centrality
analytics-engine run-now --all
```

In a running deployment, run it in the engine's container with the same environment (for example `docker compose exec analytics-engine analytics-engine run-now activity_summary`). It prints one line per computation, and exits 0 when all succeeded, 1 when one failed, could not start, or is already running, 2 on a usage error, and 3 when the computations succeeded but the engine's cache could not be told (below). `--all` includes `release_rarity` (1 to 1.5 hours; see [Running the rarity computation](#running-the-rarity-computation) for when not to run it).

It is safe beside the running engine. Each computation first takes a PostgreSQL advisory lock that the scheduler takes too, so the same computation never runs twice at once. If the scheduler (or another `run-now`) holds it, the line says `busy: already running` and the exit code is 1; run it again when the other finishes. The scheduler in turn treats a computation `run-now` holds as failed-and-retried, and once `run-now` has succeeded with it, drops it instead of running it again (next sentences). The cache generation advances after each computation as in a cycle, so the running engine serves the new rows from then on. `run-now` writes `insights.computation_log` like any run, and the engine treats that log as the truth. Before each retry, and every five minutes while it waits for the next start with anything failing or owed, the engine drops a computation that has a successful run finished since its cycle began, whoever ran it: it leaves `failed_computations`, is not retried, and a `release_rarity` walk the scheduler found busy is not started again once `run-now` has finished it. `last_computation` advances when that empties the list, as it does for a cycle. If the cache cannot be told (Valkey unreachable from `run-now`, or the generation bump keeps failing), the computations are done but the engine may keep serving answers it cached before, until they expire; `run-now` then prints a warning on stderr and exits 3. For a revocation, run it again once Valkey answers, or wait out the cache TTL (`INSIGHTS_SCHEDULE_HOURS`).

The lock uses a connection of its own, not one from the engine's pool, so `POSTGRES_POOL_MAX_SIZE` needs no room for it, and the read API keeps its connections during an hour-long walk. A restart does not mark a run `interrupted` while its lock is held, so a `run-now` in another container (for example `docker compose run`) survives an engine restart; a run whose process died holds no lock and is marked as before.

## Running the rarity computation

`release_rarity` replaces every row of `insights.release_rarity` in one PostgreSQL transaction. Readers keep the previous table until commit, so they see no partial results, and any failure costs only the run. On a catalog the size of production the transaction stays open for about an hour, and that is what the rules below are about.

Deploy `catalog-api` 1.7.0 first. Against an older API the paged routes return `404`, the run fails at once, and the previous table stays in place.

**Each row also carries `label_ids` and `artist_ids`.** They are the release's distinct labels (ON) and artists (BY), ascending, from catalog-api 1.7.0; the schema's GIN indexes `idx_release_rarity_label_ids` and `idx_release_rarity_artist_ids` answer the catalog-api filters on them. The indexes make the load dearer: on PostgreSQL 18 with the real schema, copying 500,000 rows took 3.3 to 4.9 s without the two columns and 6.8 to 7.2 s with them (the design review measured 16 s to 29 s at 2M rows). A page from an older API omits the fields and stores NULL, which means "not computed", while an empty list means "none". The schema must be v0.7.0 or later or the COPY fails with `UndefinedColumn`.

**Don't run it during a reload.** While the transaction is open, PostgreSQL can't remove dead rows from any table in the database, not only the rarity table, so updates elsewhere pile up as bloat. Autovacuum keeps running but reclaims nothing. In a 60-minute held transaction, a test table taking about 420 updates a second went from 16.7k to 1.53M dead rows, 59 autovacuums reclaimed nothing, and the table grew from 51.6 MB to 405 MB and stayed that size after commit. Dead rows cleared about 90 seconds after commit, but only `VACUUM FULL` or a rewrite returns the space. A reload rewrites far more rows than that test did, so the two must not overlap. Set `INSIGHTS_SCHEDULE_START` to a time that the reload and the hour or more rarity takes never reach (rarity runs late in the cycle, after the other computations), so that neither a start nor a restart during a reload runs it. Without a start time, a restart during a reload re-runs rarity only if it has not succeeded within the last interval, but the next cycle comes at whatever time of day the engine was first started.

**Don't set `idle_in_transaction_session_timeout` on the role.** The connection sits idle in transaction while each page is scored, for as long as the catalog-api takes and through any retries. A timeout on the role kills the run, or leaves it unable to finish, and every other computation shares that role. The same applies to PgBouncer's `idle_transaction_timeout`. The deployment repository sets neither, so keep it that way.

**The run does not queue for locks.** It sets `lock_timeout` to 30 seconds for its own transaction, so if another session holds a conflicting lock, the run fails with `LockNotAvailable`, keeps the previous table, and tries again next cycle.

**Schema changes wait behind the run.** The transaction holds `ROW EXCLUSIVE` on the table for its whole length. An `ALTER TABLE` queued behind it then blocks every later reader of the table for as long as it waits: measured reads took 2.96, 9.96 and 30.02 seconds for 3, 10 and 30 second waits, against a normal 6.5 ms. Give any such statement a short `lock_timeout`, or wait for the run to finish. `CREATE INDEX IF NOT EXISTS` in the schema initializer also waits behind the run, though readers aren't affected. That is tracked in database-schema.

**Space.** Rows take about 243 bytes each including indexes, so about 4.8 GB at 19.6 million releases. After a replacing run the table holds about double that until vacuum reuses the old rows' space. The row width comes from local data, so treat this as an estimate.

**Memory.** The engine holds one page at a time, so its memory doesn't grow with the catalog. A 120-page walk of 2.4 million rows, replaying a captured real page into real PostgreSQL, reached 276 MB within 10 seconds and stayed between 276 and 292 MB to the end. Real 200,000-release runs peaked at 143 to 184 MB. The old single response reached 530 MB at that size and grew with the catalog.

**Expected time.** About 1 to 1.5 hours at 19.6 million releases, with the transaction open for about 50 to 75 minutes. This is extrapolated from real 20,000-row pages sampled at five catalog positions, not from a full production run.

### What a failed run leaves behind

All of these were measured on a 200,000-release run with real Neo4j, `catalog-api`, and PostgreSQL 18, connected directly rather than through PgBouncer. In every case readers kept the complete previous table, and no locks remained.

| Failure mid-run | What happened | `computation_log` |
| --- | --- | --- |
| Engine killed (`SIGKILL`) between pages | Backend gone in 0.013 s | No new row |
| Engine killed (`SIGKILL`) during a `COPY` | Backend gone in 0.011 s | No new row |
| Engine stopped (`SIGTERM`) | Exited in 0.13 s, backend gone in 0.012 s | No new row |
| PostgreSQL restarted | Run failed in 6.5 s with `AdminShutdown`; the next run wrote all 200,000 rows | `failed` |
| `catalog-api` killed, back after 8 s | Four retries on the same cursor; the run finished with all 200,000 rows | `completed` |
| `catalog-api` stays down | Nine retries, gave up after 243 s | `failed` |

Every computation writes a `running` `computation_log` row, committed before it starts and outside its own transaction, and finishes that row as `completed`, `failed` or `interrupted`. SIGTERM finishes it as `interrupted` within a second. SIGKILL, an OOM kill and a power loss run no code, so the engine marks every leftover `running` row `interrupted` when it next starts, before the scheduler runs; `/api/insights/status` reports it as `interrupted` from then. An engine that stays down is reported `stale` once a `running` row is older than `INSIGHTS_RUNNING_STALE_AFTER_S` (default 21600, six hours; rarity takes a little over one). While a run is live the status is `running`. For every status except `completed` (running, stale, interrupted, failed, kept_previous), `last_computed` is the completion time of the last run that finished, never the unfinished run's own time. An interrupted run is not a success: without `INSIGHTS_SCHEDULE_START`, a restart runs it again 30 seconds after startup unless an earlier run succeeded within the interval; with a start time, it runs again at the next start time (see [Scheduling](#scheduling)).

A run whose producer answers but gives it nothing to write (no items, or a style year counts result missing a part) keeps the rows it already has and finishes its row as `kept_previous`, not `completed`, with 0 rows and the reason in `error_message`. The engine logs it at warning (`Nothing to store — keeping the previous snapshot`, with `insight_type` and `reason`). `/api/insights/status` reports `kept_previous`, and its `last_computed` stays the completion time of the last run that wrote rows, so it never presents the kept rows as fresh. Every read endpoint also returns `computed_at`, the time the rows it serves were written (null when it serves none; on the co-tag list, on each item), so a consumer can see the data's age without the status endpoint. A `kept_previous` run is not a failure and is not retried before the next cycle.

A lost network or host wasn't measured. In that case the backend can't see the client go, so the transaction can stay open until TCP keepalive ends it. If dead rows climb with no run in progress, check `pg_stat_activity` for an old `idle in transaction` session.

### Consent changes and the activity summary

A revocation takes effect at the next `activity_summary` run, not at the moment the grant is revoked, so up to one interval later (24 hours by default, see [Scheduling](#scheduling)). Until that run, the stored counts and `GET /api/insights/activity-summary` still include the subject. The run rewrites all 90 days the endpoint serves and deletes every older row, so after it no served day holds the revoked subject's counts. Rows older than 90 days are deleted at the first run after an upgrade to this behaviour. To make it take effect at once, run the summary now (safe while the engine is running; see [Running computations now](#running-computations-now)):

```sh
analytics-engine run-now activity_summary
```

It exits 0 once the counts are rewritten, and the running engine serves them from then on. A restart does not do this: it skips what succeeded within the interval. There is no per-subject delete.

When consent is granted again, the subject is counted again from the next run: the run reads the activity tables as they stand and the re-check finds a grant in effect, so their events inside the last 90 days (whose write-time consent snapshot is unchanged) reappear in every day they belong to. Events older than 90 days were removed with the old rows and do not come back.

### The Genre Atlas month

The atlas computation lays the month out once and then leaves it alone, recorded as `kept_previous` (reason: already laid out), not `completed`, so `/api/insights/status` keeps the `last_computed` of the run that did the layout. A month laid out from a partial catalog read (a cycle that overlapped a reload, or the first cycle after a fresh deploy) repairs itself: when 5% or more of the styles in `insights.style_parents` have no node in the month's layout, the next run lays the month out again from a fresh read and replaces the month's rows. Fewer missing styles are new ones a mid-month reload added: the map holds still, the reason on the `kept_previous` row says how many, and they appear next month (or after the redo below). A read with fewer than half the styles already known (stored, or in last month's map) is refused with `kept_previous` and a reason naming the partial read; the previous month's map stays the one served.

To redo a month by hand, for example to bring in new styles early, delete its rows and let the next cycle lay it out:

```sql
DELETE FROM insights.style_atlas_layout WHERE month = '2027-01-01';
DELETE FROM insights.genre_atlas_sectors WHERE month = '2027-01-01';
```

A catalog that really is smaller (under half the styles of last month's map) is refused every month. To accept it, delete last month's node rows, which are the reference the run compares with. Keep last month's sector rows, which still pin the ring order. The map served until the next run lays the new month out is then empty, so do it just before a cycle:

```sql
DELETE FROM insights.style_atlas_layout WHERE month = '2026-12-01';
```

`tests/integration/test_style_atlas_integration.py` runs both sets of statements.

## Operator checks

The recipes below are the maintained repository interface. `just --summary` lists them, and `just --dry-run check` shows the authoritative dependency graph without executing it.

| Recipe | Contract |
| --- | --- |
| `just setup` | Install the frozen development environment from `uv.lock`. |
| `just source-check` | Run `format-check`, `lint`, `contract-check`, and `repository-check`. |
| `just test` / `just coverage` | Run the isolated test suite and write `coverage.xml`; `coverage` is the CI-facing alias. |
| `just secret-scan` | Scan Git history and the working directory with Gitleaks. |
| `just check` | Run source, type, coverage, secret, build, install, license, release-artifact, and version-preview checks. This is the authoritative pre-merge gate. `just test`/`just coverage` (and therefore `just check`) exclude `integration`-marked tests. |
| `just test-integration-pg18` | Similar-artist, style-atlas and rarity tier: runs the synthetic compact-COPY, publish and retire suite, the style atlas's once-a-month and pinned writes, and the rarity replacement with its dropped connection, short walk and lock timeout runs, against a disposable official PostgreSQL 18 container (the oldest server database-schema supports) with the real `embedding_pipeline` role, applying database-schema's own DDL. Also runs a scheduler cycle with a held rarity walk against a disposable Valkey (the `just dev-up` pin), asserting that label longevity's new rows are served before the cycle ends, and the activity summary's consent reads against the real `activity` tables. The images must already be present locally; the script never pulls or builds them. PostgreSQL 19 is covered by the next row. |
| `just test-integration-pg19` | Advisory tier: runs the whole integration suite, including the embedding pipeline's, against a disposable PostgreSQL 19 GA + pgvector container and the pinned Valkey with the real `embedding_pipeline` role, applying database-schema's own DDL. Reuses the existing local `database-schema-postgres19-pgvector:local` image, which database-schema's `just test-integration` builds onto the official `postgres:19-alpine`; never builds it (see `scripts/test-integration.sh`). |
| `just hygiene --base origin/main` | Repository extension: automation's publication-hygiene scanner, fetched at the `reusable-ci.yml` pin by `just setup` (`just hygiene --fetch`, after `scripts/verify_automation_pin.py` shows the pin's `# vX.Y.Z` tag peels to that SHA) and run offline by `just check` over the worktree and every commit not on `origin/main`. |
| `just audit` | Run the network-backed dependency vulnerability scan. |
| `just image` | Build the repository-named image and verify its import, non-root user, repository, license, and exact-revision annotations. |
| `just release-dry-run` | Run `just check` and assemble release artifacts without tagging, uploading, or publishing. |

`just build`, `just install-check`, `just license-check`, `just release-artifacts`, and `just bump-preview` remain directly invocable focused checks and are also dependencies of `just check`. `just image-context` creates everything the Dockerfile copies (it runs `build` and `prepare-runtime-wheel`); `just image` depends on it, and `release.yml` passes it as `prepare-image-command` so that each native `linux/amd64` and `linux/arm64` job of a tag release can build from a fresh checkout. `just prepare-runtime-wheel` stages the two first-party git dependencies as wheels: `python-libraries` and `database-schema`. It accepts `GROOVEMAP_RUNTIME_REPO` and `GROOVEMAP_SCHEMA_REPO` only as optional build-time overrides; each must name a clean checkout at its pinned revision. Without an override, the recipe uses a matching adjacent checkout or creates a temporary one.

## Valkey TLS

TLS is off by default and the plaintext `valkey://` URL is unchanged. With `VALKEY_TLS=true` (`true`, `1`, `yes` or `on`), the shared `get_valkey_url()` builder returns a `valkeys://` URL carrying `ssl_cert_reqs=required` and `ssl_check_hostname=true`, and the cache client connects through the same `from_url()` call. Certificate chain and hostname are both verified. `VALKEY_TLS_VERIFY_HOSTNAME=false` is the only way to skip hostname checking; the chain is still verified.

`VALKEY_TLS` and `VALKEY_TLS_VERIFY_HOSTNAME` accept only the explicit tokens listed above (case-insensitive). Any other value, such as a typo like `ture`, fails at startup rather than falling back to plaintext. A configured CA, certificate or key file that does not exist also fails at startup, and `VALKEY_TLS_CERT_FILE` and `VALKEY_TLS_KEY_FILE` must be set together.

## Valkey key prefix

Every key and scan pattern goes through `valkey_key` / `valkey_pattern`, so the cache lives under `VALKEY_KEY_PREFIX` (default `groovemap:`):

| Key | Name |
| --- | --- |
| Generation counter | `groovemap:insights-generation` |
| Cached results, including data completeness | `groovemap:insights:g{generation}:{name}` |

Generation sweeps scan `groovemap:insights:g*` and delete only keys matching `insights:g<digits>:` inside the prefix, so a shared Valkey's other keys (including `insights:data-completeness` written by another service) are never touched.

### Upgrading a stack that ran unprefixed

The prefixed namespace starts empty with its own counter at generation 0, so the service never serves or collides with pre-upgrade entries. The old cached `insights:g*:*` entries carry a TTL (`INSIGHTS_SCHEDULE_HOURS`, 24h by default) and expire on their own. The old `insights-generation` counter has no TTL and would stay forever, which matters on a `noeviction` Valkey.

`off` and `read` leave legacy keys alone (this service caches only recomputable results, so there is nothing to read across). Set `VALKEY_LEGACY_KEYS=migrate` for one start to delete exactly `insights-generation` and `insights:g<digits>:*`. Enable it only for a stack that previously ran unprefixed on its own dedicated Valkey; never on a shared instance, where those names could belong to someone else. It is skipped when `VALKEY_KEY_PREFIX` is empty, because then those are the live keys. It is idempotent, and a failure is logged without stopping startup. Remove the setting afterwards.

## Staged Valkey compatibility

Valkey settings are read from `VALKEY_HOST`, `VALKEY_PORT`, `VALKEY_PASSWORD` and `VALKEY_PASSWORD_FILE`. An explicitly empty password is honored; a nonempty password `_FILE` path wins and unreadable files fail closed. PostgreSQL fallback behavior is unchanged; key naming is described under [Valkey key prefix](#valkey-key-prefix).

The consumer overrides the database-schema runtime dependency's older runtime source with immutable python-libraries revision `767308d482e39b00ad5d956515f02264da8b251b` (v0.4.0), retaining the existing `neo4j,otel,otel-http,postgres` extras. This selects the Valkey-only runtime without changing the schema producer commit. `groovemap-database-schema` itself is a first-party runtime dependency pinned to database-schema `c3a76c9971e7c781d028ba4b488e0073793e755d`; the similar-artist stage imports its release helpers (see [similar artists](similar_artists.md#pipeline-stage)).
