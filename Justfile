set shell := ["bash", "-euo", "pipefail", "-c"]

# Digest-pinned official PostgreSQL 18 image for the integration tier. CI pulls it; the local script never does.
pg18_image := "postgres:18-alpine@sha256:d3e1620b530c944afa6e887d22eb899824da68e19c52024bf98f5220c88a65b2"
# Official pgvector image on PostgreSQL 18 (linux/amd64 manifest verified), for the embedding-pipeline suite.
pgvector_pg18_image := "pgvector/pgvector:pg18@sha256:c29f30688a9ad961691bdf0ec1650717cc132a5814619d80f80463d6e4c42e47"
# Official Valkey 9 image for the local development stack (`just dev-up`).
valkey_image := "valkey/valkey:9-alpine@sha256:bf09d58e96d6b4524a15396b65b242bbe18beebbcc15a04d8ee75ddac62fae0b"

default:
    @just --list

setup:
    just hygiene --fetch
    uv sync --dev --frozen

source-check: format-check lint contract-check repository-check

format-check:
    uv run ruff format --check .

lint:
    uv run ruff check .

contract-check:
    uv run python scripts/check-contracts.py

repository-check:
    uv run python scripts/check-repository-compliance.py

secret-scan:
    gitleaks git --redact --no-banner
    gitleaks dir . --redact --no-banner

check: source-check typecheck coverage secret-scan build install-check license-check release-artifacts bump-preview && (hygiene "--base" "origin/main")

format:
    uv run ruff format .
    uv run ruff check --fix .

typecheck:
    uv run mypy

test:
    uv run pytest -m "not integration" --cov=insights --cov-report=term-missing --cov-report=xml

coverage: test

# Similar-artist tier: applies database-schema's own create_postgres_schema (the pinned
# groovemap-database-schema runtime dependency; see tests/integration/conftest.py) to a
# disposable official PostgreSQL 18 container -- the oldest server database-schema supports --
# and runs the synthetic compact-COPY, publish and retire suite under the real
# embedding_pipeline role, the style atlas's monthly writes against the real atlas tables, and the
# rarity replacement, including a dropped connection mid-run.
# Neither needs pgvector, so the bare image is enough.
# PostgreSQL 19 is covered by test-integration-pg19 below, on the 19.0 GA release.
# Also runs the data-completeness and interrupted-run suites, which need only the shared schema, and
# the cache-cycle and consent suites: a scheduler cycle against a real Valkey (the dev stack's pinned
# image, started beside PostgreSQL), and the activity summary's consent reads against the real
# activity schema.
# Not run here: test_embedding_pipeline_integration.py and test_similar_artists_job_role_integration.py, which need pgvector (artist_embeddings, halfvec).
test-integration-pg18:
    POSTGRES_INTEGRATION_IMAGE={{pg18_image}} \
        VALKEY_INTEGRATION_IMAGE={{valkey_image}} \
        INTEGRATION_TESTS="tests/integration/test_similar_artists_integration.py tests/integration/test_style_atlas_integration.py tests/integration/test_rarity_integration.py tests/integration/test_label_longevity_integration.py tests/integration/test_data_completeness_integration.py tests/integration/test_interrupted_runs_integration.py tests/integration/test_dev_stack_integration.py tests/integration/test_cache_cycle_integration.py tests/integration/test_activity_consent_integration.py" \
        bash scripts/test-integration.sh -v

# CI entry point: pull the pinned images (the script itself never pulls), then run the PG18 and pgvector tiers verbosely.
test-integration-ci:
    docker pull {{pg18_image}}
    docker pull {{pgvector_pg18_image}}
    docker pull {{valkey_image}}
    just test-integration-pg18
    just test-integration-pgvector

# pgvector tier: the embedding-pipeline suite and the nightly similar-artist job run as the restricted
# embedding_pipeline LOGIN role, on the digest-pinned pgvector PG18 image. CI-only: it pulls the image
# first, because the local script never does.
test-integration-pgvector:
    docker pull {{pgvector_pg18_image}}
    POSTGRES_INTEGRATION_IMAGE={{pgvector_pg18_image}} \
        INTEGRATION_TESTS="tests/integration/test_embedding_pipeline_integration.py tests/integration/test_similar_artists_job_role_integration.py" \
        bash scripts/test-integration.sh -v

# Advisory tier: the same schema, plus the vector extension and public.artist_embeddings, on
# the existing local PostgreSQL 19 GA + pgvector image, running the whole integration suite
# including the embedding pipeline's. Never builds the image itself -- reuses database-schema's
# own `database-schema-postgres19-pgvector:local` tag, built onto the official
# postgres:19-alpine by that repository's `test-integration` recipe.
test-integration-pg19:
    POSTGRES_INTEGRATION_IMAGE=database-schema-postgres19-pgvector:local VALKEY_INTEGRATION_IMAGE={{valkey_image}} bash scripts/test-integration.sh

# PostgreSQL 18 with database-schema's own create_postgres_schema applied, Valkey, and a stub
# catalog-api serving contracts/catalog-api/internal-insights/v1/ with synthetic data, all on
# 127.0.0.1 with the values in .env.example (.env overrides). Never pulls an image: a missing one is
# reported with its docker pull command. DEV_POSTGRES_IMAGE / DEV_VALKEY_IMAGE override the pins.
# Start the local development stack (PostgreSQL + insights schema, Valkey, stub catalog).
dev-up:
    @DEV_POSTGRES_IMAGE="${DEV_POSTGRES_IMAGE:-{{pg18_image}}}" DEV_VALKEY_IMAGE="${DEV_VALKEY_IMAGE:-{{valkey_image}}}" bash scripts/dev-stack.sh up

# Run the engine against the `just dev-up` stack.
dev-run:
    @bash scripts/dev-stack.sh run

# Stop the `just dev-up` stack and delete its data.
dev-down:
    @bash scripts/dev-stack.sh down

build:
    uv build --out-dir dist --clear

install-check: build
    bash scripts/install-check.sh

license-check: build
    uv run python scripts/check-license.py
    uv run pip-licenses --ignore-packages groovemap-analytics-engine --fail-on "GPL-2.0-only;GPL-3.0-only;AGPL-3.0-only"

audit:
    uv run pip-audit

prepare-runtime-wheel:
    bash scripts/prepare-runtime-wheel.sh

# Everything the Dockerfile copies: the project wheel (dist/) and the staged runtime wheels and hashed
# requirements (.build/). release.yml runs this as prepare-image-command, because each native platform
# job of a multi-platform release starts from a fresh checkout and does not run release-command.
image-context: build prepare-runtime-wheel

image: image-context
    bash scripts/build-image.sh
    docker run --rm --entrypoint /app/.venv/bin/python analytics-engine:local -c 'import insights.insights'
    test "$(docker run --rm --entrypoint /usr/bin/id analytics-engine:local -u):$(docker run --rm --entrypoint /usr/bin/id analytics-engine:local -g)" = "1000:1000"
    # The default entrypoint dispatches subcommands (args-only schedulers); an unknown one exits 2, never serving.
    docker run --rm analytics-engine:local similar-artists --help | grep -q -- --spool-dir
    docker run --rm analytics-engine:local --help | grep -q 'usage: analytics-engine'
    test "$(docker run --rm analytics-engine:local bogus >/dev/null 2>&1; echo $?)" = "2"
    uv run python scripts/check-image-metadata.py analytics-engine:local

# CI's required publication-hygiene step, at the revision this repository pins reusable-ci.yml to.
hygiene *args:
    #!/usr/bin/env bash
    set -euo pipefail
    set -- {{args}}
    # Offline: the strictly parsed reusable-ci.yml pin names the cached script. Fetching verifies the tag first.
    pin="$(python3 -I -B scripts/verify_automation_pin.py)" || exit 2
    if [[ ! "$pin" =~ ^[0-9a-f]{40}$ ]]; then
      echo "ERROR .github/workflows/*.yml must pin reusable-ci.yml to exactly one full commit SHA" >&2
      exit 2
    fi
    cache="$(git rev-parse --git-common-dir)/publication-hygiene"
    script="$cache/$pin.py"
    if [[ "${1:-}" == --fetch ]]; then
      if [[ ! -s "$script" ]]; then
        # Nothing from groovemap-music/automation is fetched or run until its '# vX.Y.Z' tag is shown to peel to the pin.
        verified="$(python3 -I -B scripts/verify_automation_pin.py --verify)" || exit 2
        if [[ "$verified" != "$pin" ]]; then
          echo "ERROR the verified pin $verified is not the pin to fetch $pin" >&2
          exit 2
        fi
        mkdir -p "$cache"
        work="$(mktemp -d "$cache/fetch.XXXXXX")"
        trap 'rm -rf "$work"' EXIT
        git init --quiet --bare "$work/source"
        git --git-dir="$work/source" fetch --quiet --depth=1 --no-tags https://github.com/groovemap-music/automation.git "$pin"
        git --git-dir="$work/source" show "$pin:scripts/publication-hygiene.py" > "$work/script.py"
        mv "$work/script.py" "$script"
      fi
      exit 0
    fi
    if [[ ! -s "$script" ]]; then
      echo "ERROR publication hygiene for $pin is not fetched; run: just hygiene --fetch" >&2
      exit 2
    fi
    exec python3 -I -B "$script" "$@"

bump-preview:
    uv run python scripts/check_bump_preview.py

# Update local version metadata and changelog only; do not commit, tag, push, or publish.
bump:
    uv run cz bump --version-files-only --changelog --yes --check-consistency
    uv lock

release-artifacts: build install-check
    bash scripts/release-dry-run.sh

release-dry-run: check
