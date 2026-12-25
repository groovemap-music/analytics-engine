"""Regression tests for the tracked first-party compliance boundary."""

import runpy
from pathlib import Path

import pytest


ROOT = Path(__file__).parent.parent


def _checker_functions() -> dict[str, object]:
    return runpy.run_path(str(ROOT / "scripts" / "check-repository-compliance.py"))


def test_current_ci_and_existing_release_pass_actual_checker() -> None:
    _checker_functions()


def test_checker_accepts_a_different_well_formed_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture_path = ROOT / ".github/workflows/ci.yml"
    original_read = Path.read_text
    fixture = original_read(fixture_path).replace("8e00573c94eac5e4f9a5cad6b989b51f6572fde5 # v0.1.0", "a" * 40 + " # v9.9.9")

    def read_fixture(path: Path, *args: object, **kwargs: object) -> str:
        return fixture if path == fixture_path else original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_fixture)
    _checker_functions()


@pytest.mark.parametrize(
    ("old", "replacement"),
    [
        ("  automation-pin:\n", "  automation-pin-renamed:\n"),
        ("    name: Automation pin\n", "    name: Pin\n"),
        ("    permissions:\n      contents: read\n    steps:", "    permissions:\n      contents: write\n    steps:"),
        ("          persist-credentials: false\n", ""),
        ("actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1", "actions/checkout@v7"),
        ("python3 -I -B scripts/verify_automation_pin.py --verify", "just check"),
        ("    runs-on: ubuntu-24.04\n    permissions:", "    uses: ./.github/workflows/other.yml\n    permissions:"),
    ],
)
def test_actual_checker_requires_the_caller_owned_automation_pin_job(monkeypatch: pytest.MonkeyPatch, old: str, replacement: str) -> None:
    fixture_path = ROOT / ".github/workflows/ci.yml"
    original_read = Path.read_text
    original = original_read(fixture_path)
    assert old in original
    fixture = original.replace(old, replacement)

    def read_fixture(path: Path, *args: object, **kwargs: object) -> str:
        return fixture if path == fixture_path else original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_fixture)
    with pytest.raises(AssertionError):
        _checker_functions()


@pytest.mark.parametrize(
    ("workflow", "old", "replacement"),
    [
        ("ci.yml", "8e00573c94eac5e4f9a5cad6b989b51f6572fde5 # v0.1.0", "8e00573c94eac5e4f9a5cad6b989b51f6572fde5"),
        ("ci.yml", "8e00573c94eac5e4f9a5cad6b989b51f6572fde5 # v0.1.0", "8E00573C94EAC5E4F9A5CAD6B989B51F6572FDE5 # v0.1.0"),
        ("ci.yml", "8e00573c94eac5e4f9a5cad6b989b51f6572fde5 # v0.1.0", "8e00573c94eac5e4f9a5cad6b989b51f6572fde # v0.1.0"),
        ("ci.yml", "8e00573c94eac5e4f9a5cad6b989b51f6572fde5 # v0.1.0", "8e00573c94eac5e4f9a5cad6b989b51f6572fde5 # 0.1.0"),
        ("ci.yml", "groovemap-music/automation/", "foreign/automation/"),
        ("release.yml", "8e00573c94eac5e4f9a5cad6b989b51f6572fde5 # v0.1.0", "8e00573c94eac5e4f9a5cad6b989b51f6572fde5"),
        ("release.yml", "8e00573c94eac5e4f9a5cad6b989b51f6572fde5 # v0.1.0", "8E00573C94EAC5E4F9A5CAD6B989B51F6572FDE5 # v0.1.0"),
        ("release.yml", "8e00573c94eac5e4f9a5cad6b989b51f6572fde5 # v0.1.0", "8e00573c94eac5e4f9a5cad6b989b51f6572fde # v0.1.0"),
        ("release.yml", "8e00573c94eac5e4f9a5cad6b989b51f6572fde5 # v0.1.0", "8e00573c94eac5e4f9a5cad6b989b51f6572fde5 # 0.1.0"),
        ("release.yml", "      platforms: linux/amd64,linux/arm64\n", ""),
        ("release.yml", "platforms: linux/amd64,linux/arm64", "platforms: linux/amd64"),
        ("release.yml", "just image-context", "just prepare-runtime-wheel"),
        ("release.yml", "groovemap-music/automation/", "foreign/automation/"),
    ],
)
def test_actual_checker_rejects_stale_or_foreign_workflow_pins(monkeypatch: pytest.MonkeyPatch, workflow: str, old: str, replacement: str) -> None:
    fixture_path = ROOT / ".github/workflows" / workflow
    original_read = Path.read_text
    original = original_read(fixture_path)
    assert old in original
    fixture = original.replace(old, replacement)

    def read_fixture(path: Path, *args: object, **kwargs: object) -> str:
        if path == fixture_path:
            return fixture
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_fixture)
    with pytest.raises(AssertionError):
        _checker_functions()


@pytest.mark.parametrize(
    ("old", "replacement"),
    [
        ("image-context: build prepare-runtime-wheel", "image-context: prepare-runtime-wheel"),
        ("image: image-context", "image: build prepare-runtime-wheel"),
    ],
)
def test_actual_checker_rejects_an_incomplete_or_bypassed_image_context(monkeypatch: pytest.MonkeyPatch, old: str, replacement: str) -> None:
    fixture_path = ROOT / "Justfile"
    original_read = Path.read_text
    original = original_read(fixture_path)
    assert old in original
    fixture = original.replace(old, replacement)

    def read_fixture(path: Path, *args: object, **kwargs: object) -> str:
        if path == fixture_path:
            return fixture
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_fixture)
    with pytest.raises(AssertionError):
        _checker_functions()


@pytest.mark.parametrize("replacement", ["77e5b53f469ddcf0b96fc559306aeefa4a4e7008", "a" * 40])
def test_actual_checker_rejects_stale_or_foreign_runtime_wheel_pin(monkeypatch: pytest.MonkeyPatch, replacement: str) -> None:
    fixture_path = ROOT / "scripts/prepare-runtime-wheel.sh"
    original_read = Path.read_text
    original = original_read(fixture_path)
    expected = "a81314453ac6d72870d415567d0fac330e5a9278"
    assert expected in original
    fixture = original.replace(expected, replacement)

    def read_fixture(path: Path, *args: object, **kwargs: object) -> str:
        if path == fixture_path:
            return fixture
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_fixture)
    with pytest.raises(AssertionError):
        _checker_functions()


@pytest.mark.parametrize("path", ["scripts/prepare-runtime-wheel.sh", "pyproject.toml"])
def test_actual_checker_rejects_a_schema_pin_that_differs_between_lock_and_staged_wheel(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    fixture_path = ROOT / path
    original_read = Path.read_text
    original = original_read(fixture_path)
    expected = "c3a76c9971e7c781d028ba4b488e0073793e755d"
    assert expected in original
    fixture = original.replace(expected, "4e9720d838c7da8a6bde139c64a69d781c0f67f0")

    def read_fixture(path: Path, *args: object, **kwargs: object) -> str:
        if path == fixture_path:
            return fixture
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_fixture)
    with pytest.raises(AssertionError):
        _checker_functions()
