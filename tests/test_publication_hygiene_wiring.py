"""Publication hygiene is the pinned automation recipe, wired into setup and check, never a vendored copy."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _justfile() -> str:
    return (ROOT / "Justfile").read_text()


def _recipe_body(justfile: str, name: str) -> str:
    match = re.search(rf"(?ms)^{re.escape(name)}\b[^\n]*:\n((?:[ \t]+.*\n|\n)*)", justfile)
    assert match is not None, f"recipe {name} is missing"
    return match.group(1)


def test_hygiene_is_a_repository_extension_recipe() -> None:
    # Declared as a repository extension (automation docs/justfile-contract.md): the recipe exists under its lowercase name.
    assert re.search(r"(?m)^hygiene \*args:$", _justfile())


def test_setup_fetches_the_pinned_script_before_syncing() -> None:
    setup = _recipe_body(_justfile(), "setup")
    assert setup.splitlines()[0].strip() == "just hygiene --fetch"


def test_check_runs_hygiene_offline_against_origin_main_after_its_dependencies() -> None:
    justfile = _justfile()
    check_line = re.search(r"(?m)^check: [^\n]*$", justfile)
    assert check_line is not None
    assert check_line.group(0).endswith('&& (hygiene "--base" "origin/main")')


def test_no_vendored_publication_hygiene_copy_is_tracked() -> None:
    assert not (ROOT / "scripts/publication-hygiene.py").exists()
    assert not (ROOT / "scripts/publication-hygiene.sha").exists()
