"""Regression tests for the tracked first-party compliance boundary."""

import runpy
from pathlib import Path

import pytest


ROOT = Path(__file__).parent.parent


def _checker_functions() -> dict[str, object]:
    return runpy.run_path(str(ROOT / "scripts" / "check-repository-compliance.py"))


def test_current_ci_and_existing_release_pass_actual_checker() -> None:
    _checker_functions()


@pytest.mark.parametrize(
    ("workflow", "old", "replacement"),
    [
        ("ci.yml", "9c0473aa7042f4cd78939d4a4e8254af879c501d", "dbf22ed83d486e9484fc8c6385c7c3e5995700e4"),
        ("ci.yml", "9c0473aa7042f4cd78939d4a4e8254af879c501d", "a" * 40),
        ("ci.yml", "groovemap-music/automation/", "foreign/automation/"),
        ("release.yml", "d55ef787d397054b781473162aa6d475a9f376d9", "9c0473aa7042f4cd78939d4a4e8254af879c501d"),
        ("release.yml", "d55ef787d397054b781473162aa6d475a9f376d9", "a" * 40),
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
    expected = "c440b6f8c23850ab20eb2851d4603cb63a58ce91"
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
