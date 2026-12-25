"""Validate repository identity, documentation, and automation policy."""

import re
import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKOUT_PIN = "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1"
PYTHON_LIBRARIES_REVISION = "a81314453ac6d72870d415567d0fac330e5a9278"
DATABASE_SCHEMA_REVISION = "c3a76c9971e7c781d028ba4b488e0073793e755d"


def workflow_jobs(text: str) -> set[str]:
    """Return top-level job ids from a workflow's jobs section."""
    jobs = text.split("\njobs:\n", 1)[1]
    return set(re.findall(r"(?m)^  ([a-zA-Z0-9_-]+):\s*$", jobs))


# The automation pin is checked for shape only ('@<40 lowercase hex> # vX.Y.Z'), so a Dependabot bump to a newer
# release does not break this check. That the SHA is the release its tag names is verify_automation_pin.py's job.
verifier = runpy.run_path(str(ROOT / "scripts/verify_automation_pin.py"))
for workflow_file, expected_workflow in (("ci.yml", "reusable-ci.yml"), ("release.yml", "reusable-release.yml")):
    try:
        file_pins = verifier["parse_workflow"](workflow_file, (ROOT / ".github/workflows" / workflow_file).read_text())
    except verifier["PinError"] as error:
        raise AssertionError(str(error)) from error
    assert [workflow for workflow, _, _ in file_pins] == [expected_workflow], f"{workflow_file} must pin exactly {expected_workflow}"

ci = (ROOT / ".github/workflows/ci.yml").read_text()
assert re.search(r"(?m)^  pull_request:\s*$", ci)
assert 'cron: "0 1 * * 6"' in ci
assert 'cron: "0 4 * * 1"' in ci
assert "github.actor" not in ci
assert "dependabot" not in ci.lower()
assert "fallback-command" not in ci
assert workflow_jobs(ci) == {"required", "automation-pin"}
# The caller-owned pin check sits next to the reusable job, not inside it: a plain runner job with read-only
# permissions, no secrets, and nothing routed through check-command or setup-command.
pin_job = ci.split("\n  automation-pin:\n", 1)[1]
assert "\n  required:" not in pin_job
assert re.search(r"(?m)^    name: Automation pin$", pin_job)
assert re.search(r"(?m)^    runs-on: ubuntu-24\.04$", pin_job)
assert re.search(r"(?m)^    permissions:\n      contents: read\n    steps:$", pin_job)
assert re.findall(r"(?m)^\s*(?:-\s+)?uses: (.*)$", pin_job) == [CHECKOUT_PIN]
assert re.search(r"(?m)^          persist-credentials: false$", pin_job)
assert re.findall(r"(?m)^        run: (.*)$", pin_job) == ["python3 -I -B scripts/verify_automation_pin.py --verify"]
assert "secrets" not in pin_job and "setup-" not in pin_job
assert "CODECOV_TOKEN: ${{ secrets.CODECOV_TOKEN }}" in ci
assert "secrets: inherit" not in ci

release = (ROOT / ".github/workflows/release.yml").read_text()
assert "attestations: write" in release
assert "secrets: inherit" not in release
assert re.findall(r"(?m)^      platforms: (.*)$", release) == ["linux/amd64,linux/arm64"]
# The reusable workflow's native platform jobs run only setup-command and prepare-image-command
# on a fresh checkout, so that command alone must create the whole image build context.
assert re.findall(r"(?m)^      prepare-image-command: (.*)$", release) == ["just image-context"]
justfile = (ROOT / "Justfile").read_text()
assert re.search(r"(?m)^image-context: build prepare-runtime-wheel$", justfile)
assert re.search(r"(?m)^image: image-context$", justfile)

private_library_markers = (
    "requires-private-library",
    "private-library-client-id",
    "private-library-revision",
    "PRIVATE_LIBRARY_PRIVATE_KEY",
    "GROOVEMAP_CI_APP_CLIENT_ID",
    "GROOVEMAP_CI_APP_PRIVATE_KEY",
)
assert not any(marker in ci for marker in private_library_markers)
assert not any(marker in release for marker in private_library_markers)

pyproject = (ROOT / "pyproject.toml").read_text()
assert 'git = "https://github.com/groovemap-music/python-libraries.git"' in pyproject
assert f'rev = "{PYTHON_LIBRARIES_REVISION}"' in pyproject
runtime_wheel_script = (ROOT / "scripts/prepare-runtime-wheel.sh").read_text()
assert f'expected="{PYTHON_LIBRARIES_REVISION}"' in runtime_wheel_script
# database-schema is a first-party runtime dependency: the lock and the staged wheel share one pin.
assert (
    f'groovemap-database-schema = {{ git = "https://github.com/groovemap-music/database-schema.git", rev = "{DATABASE_SCHEMA_REVISION}" }}'
    in pyproject
)
assert f'schema_expected="{DATABASE_SCHEMA_REVISION}"' in runtime_wheel_script
assert "--no-emit-package groovemap-database-schema" in runtime_wheel_script

release_script = (ROOT / "scripts/release-dry-run.sh").read_text()
assert "--require-hashes" in release_script
assert "--requirements .build/requirements.txt" in release_script
assert "--no-deps" in release_script
assert '"${notices_tmp}/venv/bin/python"' in release_script

workflow_names = {path.name.lower() for path in (ROOT / ".github/workflows").iterdir()}
assert not any("renovate" in name or "claude" in name for name in workflow_names)
assert not any(path.name.lower().startswith("renovate") for path in ROOT.iterdir())

build_image = (ROOT / "scripts/build-image.sh").read_text()
assert 'bash "${repo_root}/scripts/check-image-source.sh"' in build_image

private_planning = (
    ROOT / ".planning",
    ROOT / "docs/superpowers/plans",
    ROOT / "docs/superpowers/specs",
)
assert not any(path.exists() for path in private_planning)
assert (ROOT / "scripts/rehearse-history-sanitization.sh").is_file()

readme = (ROOT / "README.md").read_text()
assert "docs/README.md" in readme
assert "Private, independently" not in readme
assert "**Public-library cutover: complete.**" in readme
assert "public `python-libraries` repository" in readme
assert "require no private-package credentials" in readme
assert "pinned private runtime" not in readme
assert "`GROOVEMAP_RUNTIME_REPO` override" in readme

active_docs = "\n".join(path.read_text() for path in sorted((ROOT / "docs").glob("*.md")))
for legacy_service in ("Graphinator", "Tableinator", "Brainzgraphinator", "Brainztableinator", "Dashboard Service"):
    assert legacy_service not in active_docs

source = (ROOT / "insights/insights.py").read_text()
assert 'SERVICE_NAME = "analytics-engine"' in source
assert '"User-Agent": USER_AGENT' in source
assert "Insights service" not in source
