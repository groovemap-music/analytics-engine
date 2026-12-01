#!/usr/bin/env bash
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
bash "${repo_root}/scripts/check-image-source.sh"

vcs_ref="$(git -C "${repo_root}" rev-parse --verify 'HEAD^{commit}')"
if [[ ! "${vcs_ref}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "Expected a full 40-character source revision, got: ${vcs_ref}" >&2
  exit 2
fi

build_date="$(git -C "${repo_root}" show -s --format=%cI "${vcs_ref}")"
build_version="$(uv version --short)"
docker_config="$(mktemp -d)"
trap 'rm -rf "${docker_config}"' EXIT

# An isolated --config hides the operator's CLI plugins: Docker only searches
# <config>/cli-plugins and system dirs, so buildx (linked from ~/.docker/cli-plugins
# on Homebrew) disappears and `docker build` silently falls back to the legacy
# builder, which cannot cross-build. The temp config points at the operator's plugin
# directory and nothing else: no credsStore, no auths.
# Plugin path escaping: backslashes and double quotes are the only JSON hazards in a path.
operator_plugins="${DOCKER_CONFIG:-${HOME}/.docker}/cli-plugins"
plugin_path="${operator_plugins//\\/\\\\}"
plugin_path="${plugin_path//\"/\\\"}"
printf '{\n  "cliPluginsExtraDirs": ["%s"]\n}\n' "${plugin_path}" > "${docker_config}/config.json"

# Preflight: fail loudly here if buildx is not discoverable, rather than building
# with the legacy builder further down.
docker --config "${docker_config}" buildx version >/dev/null

active_context="$(docker context ls --format '{{if .Current}}{{.Name}}{{end}}' | sed -n '1p')"
docker_host="$(docker context inspect "${active_context}" --format '{{.Endpoints.docker.Host}}')"

# buildx (not plain `docker build`) so a missing plugin fails loudly instead of
# falling back to the legacy builder; --load puts the image into the local daemon.
DOCKER_HOST="${docker_host}" docker --config "${docker_config}" buildx build --load \
  --build-arg "BUILD_DATE=${build_date}" \
  --build-arg "BUILD_VERSION=${build_version}" \
  --build-arg "VCS_REF=${vcs_ref}" \
  --tag analytics-engine:local \
  .
