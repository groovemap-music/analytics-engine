"""Static regression tests for the repository-owned runtime image."""

import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).parent.parent
DOCKERFILE = (ROOT / "Dockerfile").read_text()
BUILD_SCRIPT = (ROOT / "scripts" / "build-image.sh").read_text()
SENSITIVE_ENV = re.compile(r"(?:PASSWORD|USERNAME|SECRET|TOKEN|CREDENTIAL|PRIVATE_KEY)(?:$|_)")
GIT = shutil.which("git")
BASH = shutil.which("bash")
if GIT is None or BASH is None:  # pragma: no cover - repository test prerequisites
    raise RuntimeError("git and bash are required for container contract tests")


def _instructions() -> list[str]:
    instructions: list[str] = []
    parts: list[str] = []
    for raw_line in DOCKERFILE.splitlines():
        line = raw_line.strip()
        if not parts and (not line or line.startswith("#")):
            continue
        continued = line.endswith("\\")
        parts.append(line.removesuffix("\\").rstrip())
        if not continued:
            instructions.append(" ".join(parts))
            parts.clear()
    return instructions


def test_image_metadata_uses_repository_name() -> None:
    assert 'org.opencontainers.image.title="analytics-engine"' in DOCKERFILE
    assert "github.com/groovemap-music/analytics-engine" in DOCKERFILE


def test_image_metadata_identifies_license_and_exact_source_revision() -> None:
    assert 'org.opencontainers.image.licenses="AGPL-3.0-only"' in DOCKERFILE
    assert 'org.opencontainers.image.revision="${VCS_REF}"' in DOCKERFILE
    assert "rev-parse --verify 'HEAD^{commit}'" in BUILD_SCRIPT
    assert 'bash "${repo_root}/scripts/check-image-source.sh"' in BUILD_SCRIPT
    assert '--build-arg "VCS_REF=${vcs_ref}"' in BUILD_SCRIPT
    assert 'case "${VCS_REF}" in *[!0-9a-f]*|"") exit 1 ;; esac' in DOCKERFILE
    assert '[ "${#VCS_REF}" -eq 40 ]' in DOCKERFILE


def _image_source_repository(tmp_path: Path) -> Path:
    repository = tmp_path / "repository"
    scripts = repository / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "check-image-source.sh", scripts)
    (repository / "tracked.txt").write_text("committed\n")
    subprocess.run([GIT, "init", "--quiet"], cwd=repository, check=True)  # noqa: S603
    subprocess.run([GIT, "add", "."], cwd=repository, check=True)  # noqa: S603
    subprocess.run(  # noqa: S603
        [
            GIT,
            "-c",
            "user.name=GrooveMap Test",
            "-c",
            "user.email=test@groovemap.music",
            "commit",
            "--quiet",
            "-m",
            "test: establish image source boundary",
        ],
        cwd=repository,
        check=True,
    )
    return repository


def test_image_source_allows_ci_dependency_checkout_and_generated_artifacts(tmp_path: Path) -> None:
    repository = _image_source_repository(tmp_path)
    dependency = repository / "python-libraries"
    dependency.mkdir()
    (dependency / "README.md").write_text("workflow dependency\n")
    (repository / "dist").mkdir()
    (repository / "dist" / "analytics.whl").write_text("generated\n")

    subprocess.run([BASH, "scripts/check-image-source.sh"], cwd=repository, check=True)  # noqa: S603


@pytest.mark.parametrize("staged", [False, True], ids=["unstaged", "staged"])
def test_image_source_rejects_modified_tracked_source(tmp_path: Path, staged: bool) -> None:
    repository = _image_source_repository(tmp_path)
    (repository / "tracked.txt").write_text("modified\n")
    if staged:
        subprocess.run([GIT, "add", "tracked.txt"], cwd=repository, check=True)  # noqa: S603

    result = subprocess.run(  # noqa: S603
        [BASH, "scripts/check-image-source.sh"],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "modified tracked source" in result.stderr


def test_image_source_rejects_repository_without_commit(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    scripts = repository / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "check-image-source.sh", scripts)
    subprocess.run([GIT, "init", "--quiet"], cwd=repository, check=True)  # noqa: S603

    result = subprocess.run(  # noqa: S603
        [BASH, "scripts/check-image-source.sh"],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2
    assert "without a verifiable source revision" in result.stderr


def test_wheel_is_available_to_the_docker_build_context() -> None:
    ignored = {line.strip().removeprefix("/") for line in (ROOT / ".dockerignore").read_text().splitlines()}
    assert "dist" not in ignored


def test_runtime_user_is_numeric_and_non_root() -> None:
    users = [line.removeprefix("USER ") for line in _instructions() if line.startswith("USER ")]
    assert users
    assert users[-1] in {"1000:1000", "${UID}:${GID}"}


def test_healthcheck_uses_exec_form() -> None:
    healthchecks = [line for line in _instructions() if line.startswith("HEALTHCHECK ")]
    assert healthchecks
    assert 'CMD ["' in healthchecks[0]


def test_image_does_not_persist_credential_placeholders() -> None:
    for instruction in _instructions():
        if instruction.startswith("ENV "):
            keys = (assignment.split("=", 1)[0] for assignment in shlex.split(instruction.removeprefix("ENV ")))
            assert not [key for key in keys if SENSITIVE_ENV.search(key)]


def test_image_binds_the_api_for_its_container_network_peers() -> None:
    # The process defaults to loopback; catalog-api reaches insights:8008 over the compose network,
    # so the image (and only the image) widens the bind. Without this, the deployed proxy breaks.
    env_keys = {
        key: value
        for instruction in _instructions()
        if instruction.startswith("ENV ")
        for key, _, value in (assignment.partition("=") for assignment in shlex.split(instruction.removeprefix("ENV ")))
    }
    assert env_keys.get("INSIGHTS_BIND_HOST") == "0.0.0.0"  # noqa: S104 - the image's documented bind


FAKE_DOCKER = r"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == context ]]; then
  if [[ "$2" == ls ]]; then echo default; else echo unix:///test.sock; fi
  exit 0
fi
config_dir=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  if [[ "${args[i]}" == --config ]]; then config_dir="${args[i + 1]}"; fi
done
RECORD_ARGS="$*" RECORD_CONFIG_DIR="${config_dir}" python3 -I -c '
import json, os, pathlib
d = pathlib.Path(os.environ["RECORD_CONFIG_DIR"])
cfg = d / "config.json"
out = {
    "args": os.environ["RECORD_ARGS"],
    "config": json.loads(cfg.read_text()) if cfg.exists() else None,
    "entries": sorted(p.name for p in d.iterdir()),
}
pathlib.Path(os.environ["RECORD_FILE"]).write_text(json.dumps(out))
'
"""


def _build_image_repository(tmp_path: Path) -> Path:
    repository = _image_source_repository(tmp_path)
    shutil.copy(ROOT / "scripts" / "build-image.sh", repository / "scripts")
    subprocess.run([GIT, "add", "."], cwd=repository, check=True)  # noqa: S603
    subprocess.run(  # noqa: S603
        [
            GIT,
            "-c",
            "user.name=GrooveMap Test",
            "-c",
            "user.email=test@groovemap.music",
            "commit",
            "--quiet",
            "-m",
            "test: add build script",
        ],
        cwd=repository,
        check=True,
    )
    return repository


def _run_build_image(tmp_path: Path, *, operator_plugins: bool) -> tuple[subprocess.CompletedProcess[str], dict]:
    repository = _build_image_repository(tmp_path)
    home = tmp_path / "home"
    if operator_plugins:
        (home / ".docker" / "cli-plugins").mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Fake docker records its argv and the isolated --config contents seen at invocation time.
    (bin_dir / "docker").write_text(FAKE_DOCKER, encoding="utf-8")
    (bin_dir / "uv").write_text("#!/usr/bin/env bash\necho 1.2.3\n", encoding="utf-8")
    for name in ("docker", "uv"):
        (bin_dir / name).chmod(0o755)
    record = tmp_path / "record.json"
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(home),
        "RECORD_FILE": str(record),
        "TMPDIR": str(tmp_path),
    }
    result = subprocess.run(  # noqa: S603
        [BASH, "scripts/build-image.sh"],
        cwd=repository,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    return result, json.loads(record.read_text()) if record.exists() else {}


@pytest.mark.parametrize("operator_plugins", [True, False], ids=["homebrew-plugins", "system-plugins"])
def test_build_image_keeps_buildx_plugin_discovery_without_credentials(tmp_path: Path, operator_plugins: bool) -> None:
    result, record = _run_build_image(tmp_path, operator_plugins=operator_plugins)

    assert result.returncode == 0, result.stderr
    assert "buildx build --load" in record["args"]
    # The isolated config names the operator's plugin dir and nothing else (no credentials),
    # whether or not that dir exists here; on CI, where plugins live in system dirs, the entry is inert.
    expected_dir = str(tmp_path / "home" / ".docker" / "cli-plugins")
    assert record["config"] == {"cliPluginsExtraDirs": [expected_dir]}
    assert record["entries"] == ["config.json"]


def test_build_image_fails_loudly_when_buildx_is_not_discoverable(tmp_path: Path) -> None:
    repository = _build_image_repository(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Fake docker that cannot find buildx, as with a config that hides the plugin.
    (bin_dir / "docker").write_text(
        '#!/usr/bin/env bash\nif [[ "$1" == context ]]; then echo default; exit 0; fi\n'
        'if [[ "$3" == buildx && "$4" == version ]]; then echo "unknown command: docker buildx" >&2; exit 1; fi\n'
        "echo legacy-build-attempted >&2; exit 0\n",
        encoding="utf-8",
    )
    (bin_dir / "uv").write_text("#!/usr/bin/env bash\necho 1.2.3\n", encoding="utf-8")
    for name in ("docker", "uv"):
        (bin_dir / name).chmod(0o755)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path / "home"), "TMPDIR": str(tmp_path)}

    result = subprocess.run(  # noqa: S603
        [BASH, "scripts/build-image.sh"], cwd=repository, env=env, check=False, capture_output=True, text=True
    )

    assert result.returncode != 0
    assert "legacy-build-attempted" not in result.stderr
