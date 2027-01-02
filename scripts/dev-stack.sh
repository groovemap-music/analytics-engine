#!/usr/bin/env bash
set -euo pipefail

# Local development stack, for seeing the service work without catalog-api, Neo4j or a deployment:
#
#   just dev-up     PostgreSQL with database-schema's insights schema, Valkey, and the stub catalog
#   just dev-run    the engine itself, configured for that stack
#   just dev-down   stop all of it and delete its data
#
# Every value comes from .env.example, then .env when there is one, so the stack and the engine
# always agree. The two containers are disposable (--rm, no volume) and publish only on 127.0.0.1.
# Like the integration tier, this script never pulls an image (disk budget): a missing one is
# reported with the command that fetches it. The Justfile passes the pinned images in.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

state_dir="${repo_root}/.dev"
stub_pid_file="${state_dir}/stub-catalog.pid"
stub_log="${state_dir}/stub-catalog.log"
postgres_container="analytics-engine-dev-postgres"
valkey_container="analytics-engine-dev-valkey"

load_env() {
    set -a
    # shellcheck source=/dev/null
    source "${repo_root}/.env.example"
    if [[ -f "${repo_root}/.env" ]]; then
        # shellcheck source=/dev/null
        source "${repo_root}/.env"
    fi
    set +a
    postgres_port="${POSTGRES_HOST##*:}"
    stub_port="${API_BASE_URL##*:}"
    stub_port="${stub_port%%/*}"
}

require_image() {
    if ! docker image inspect "$1" >/dev/null 2>&1; then
        echo "dev-up: image $1 is not present locally; fetch it once with: docker pull $1" >&2
        echo "dev-up: this script never pulls images itself (disk budget)." >&2
        exit 1
    fi
}

# Run a container; when Docker refuses (most often because the published port is taken), say which
# setting picks that port instead of leaving only Docker's own message.
start_container() {
    local setting="$1" port="$2"
    shift 2
    local output
    if ! output="$(docker run --detach --rm "$@" 2>&1)"; then
        printf '%s\n' "${output}" >&2
        echo "dev-up: could not start the container; if port ${port} is in use, change ${setting} in .env (copy .env.example to .env first) and run just dev-up again" >&2
        exit 1
    fi
}

container_running() {
    [[ "$(docker container inspect --format '{{.State.Running}}' "$1" 2>/dev/null || true)" == true ]]
}

stub_running() {
    [[ -f "${stub_pid_file}" ]] && kill -0 "$(cat "${stub_pid_file}")" 2>/dev/null
}

stub_answers() {
    curl --silent --fail --max-time 2 --header "X-Internal-Secret: ${INSIGHTS_INTERNAL_SECRET:-}" \
        "${API_BASE_URL}/api/internal/insights/data-completeness" >/dev/null 2>&1
}

up() {
    load_env
    local postgres_image="${DEV_POSTGRES_IMAGE:?set DEV_POSTGRES_IMAGE; use just dev-up}"
    local valkey_image="${DEV_VALKEY_IMAGE:?set DEV_VALKEY_IMAGE; use just dev-up}"
    require_image "${postgres_image}"
    require_image "${valkey_image}"
    mkdir -p "${state_dir}"

    if ! container_running "${postgres_container}"; then
        start_container "the port in POSTGRES_HOST" "${postgres_port}" \
            --name "${postgres_container}" \
            --publish "127.0.0.1:${postgres_port}:5432" \
            --env "POSTGRES_USER=${POSTGRES_USERNAME}" \
            --env "POSTGRES_PASSWORD=${POSTGRES_PASSWORD}" \
            --env "POSTGRES_DB=${POSTGRES_DATABASE}" \
            "${postgres_image}"
    fi
    if ! container_running "${valkey_container}"; then
        local valkey_args=()
        if [[ -n "${VALKEY_PASSWORD:-}" ]]; then
            valkey_args=(valkey-server --requirepass "${VALKEY_PASSWORD}")
        fi
        start_container "VALKEY_PORT" "${VALKEY_PORT}" \
            --name "${valkey_container}" \
            --publish "127.0.0.1:${VALKEY_PORT}:6379" \
            "${valkey_image}" ${valkey_args[@]+"${valkey_args[@]}"}
    fi

    local ready=false
    for _attempt in $(seq 1 60); do
        # pg_isready answers during the image's init restart too; a real query only after it.
        if docker exec "${postgres_container}" psql --username "${POSTGRES_USERNAME}" --dbname "${POSTGRES_DATABASE}" \
            --host 127.0.0.1 --tuples-only --command "SELECT 1" >/dev/null 2>&1; then
            ready=true
            break
        fi
        sleep 1
    done
    if [[ "${ready}" != true ]]; then
        docker logs "${postgres_container}" >&2
        echo "dev-up: PostgreSQL did not become ready within 60 seconds" >&2
        exit 1
    fi
    uv run python scripts/dev_schema.py

    if ! stub_running; then
        # The venv's interpreter directly, so the recorded PID is the server's own.
        nohup "${repo_root}/.venv/bin/python" scripts/stub_catalog.py --host 127.0.0.1 --port "${stub_port}" >"${stub_log}" 2>&1 &
        echo $! >"${stub_pid_file}"
    fi
    for _attempt in $(seq 1 20); do
        stub_answers && break
        sleep 0.5
    done
    if ! stub_answers; then
        cat "${stub_log}" >&2
        echo "dev-up: the stub catalog did not answer on ${API_BASE_URL}; if its port is in use, change the port in API_BASE_URL in .env" >&2
        exit 1
    fi

    cat <<EOF
dev-up: ready
  PostgreSQL    127.0.0.1:${postgres_port}  (${POSTGRES_DATABASE}, insights schema applied)
  Valkey        127.0.0.1:${VALKEY_PORT}
  stub catalog  ${API_BASE_URL}  (log: .dev/stub-catalog.log)
Next: just dev-run, then about a minute later:
  curl http://localhost:8008/api/insights/status
Stop it all with: just dev-down
EOF
}

run() {
    load_env
    exec uv run analytics-engine
}

down() {
    if stub_running; then
        kill "$(cat "${stub_pid_file}")"
    fi
    docker rm --force --volumes "${postgres_container}" "${valkey_container}" >/dev/null 2>&1 || true
    rm -rf "${state_dir}"
    echo "dev-down: stopped and removed"
}

case "${1:-}" in
    up) up ;;
    run) run ;;
    down) down ;;
    *)
        echo "usage: $0 up|run|down" >&2
        exit 2
        ;;
esac
