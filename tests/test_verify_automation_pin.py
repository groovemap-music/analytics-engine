"""The automation pin verifier: strict parsing, and the tag-to-commit check on recorded ls-remote output (no network)."""

import runpy
from pathlib import Path
from typing import Any

import pytest


ROOT = Path(__file__).parent.parent
V: dict[str, Any] = runpy.run_path(str(ROOT / "scripts" / "verify_automation_pin.py"))
PinError = V["PinError"]

SHA = "8e00573c94eac5e4f9a5cad6b989b51f6572fde5"
TAG_OBJECT = "1127a8f8a7e9a9202bbe69aed94aa52ffb01795a"
FORK = "f" * 40
USES = "uses: groovemap-music/automation/.github/workflows/reusable-ci.yml"
GOOD = f"{USES}@{SHA} # v0.1.0"


def _workflow(*lines: str) -> str:
    return "name: x\njobs:\n  j:\n    " + "\n    ".join(lines) + "\n"


ANNOTATED = f"{TAG_OBJECT}\trefs/tags/v0.1.0\n{SHA}\trefs/tags/v0.1.0^{{}}\n"
LIGHTWEIGHT = f"{SHA}\trefs/tags/v0.1.0\n"


def test_the_actual_workflows_parse_and_are_pinned_to_one_ci_commit() -> None:
    pins = V["collect_pins"](ROOT / ".github" / "workflows")
    assert {workflow for workflow, _, _ in pins} == {"reusable-ci.yml", "reusable-release.yml"}
    assert all(len(sha) == 40 and tag.startswith("v") for _, sha, tag in pins)


def test_a_well_formed_pin_parses() -> None:
    assert V["parse_workflow"]("w.yml", _workflow(GOOD)) == [("reusable-ci.yml", SHA, "v0.1.0")]
    assert V["parse_workflow"]("w.yml", _workflow("- " + GOOD)) == [("reusable-ci.yml", SHA, "v0.1.0")]


def test_other_actions_are_left_alone() -> None:
    text = _workflow("- uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1", "- uses: ./local/action", "- run: echo hi")
    assert V["parse_workflow"]("w.yml", text) == []


@pytest.mark.parametrize(
    "line",
    [
        f"{USES}@{SHA}",  # no tag comment
        f"{USES}@{SHA} #v0.1.0",
        f"{USES}@{SHA}  # v0.1.0 extra",
        f"{USES}@{SHA} # 0.1.0",
        f"{USES}@{SHA} # v0.1",
        f"{USES}@{SHA.upper()} # v0.1.0",
        f"{USES}@{SHA[:39]} # v0.1.0",
        f"{USES}@main # v0.1.0",
        f"{USES}@{SHA}\t# v0.1.0\t",  # trailing tab
        f"{USES}@{SHA} # v0.1.0 ",  # trailing space
        f"uses: GrooveMap-Music/Automation/.github/workflows/reusable-ci.yml@{SHA} # v0.1.0",
        f"uses: groovemap-music/automation/.github/workflows/sub/reusable-ci.yml@{SHA} # v0.1.0",
        f"uses: other/automation/.github/workflows/reusable-ci.yml@{SHA} # v0.1.0 groovemap-music/automation",
        f"# was groovemap-music/automation/x@{SHA}",
        f"uses: 'groovemap-music/automation/.github/workflows/reusable-ci.yml@{SHA}' # v0.1.0",
        f'uses: "groovemap-music/automation/.github/workflows/reusable-ci.yml@{SHA}" # v0.1.0',
        f"{{uses: groovemap-music/automation/.github/workflows/reusable-ci.yml@{SHA}}} # v0.1.0",
        f"x: &pin groovemap-music/automation/.github/workflows/reusable-ci.yml@{SHA}",
        "uses: >-",  # folded continuation hides the value on the next line
        "uses:",
        "'uses': groovemap-music/automation/.github/workflows/reusable-ci.yml@" + SHA,
        '"uses": x',
        "{uses: actions/checkout@v7}",
        "uses: *pin",
        "uses: &a actions/checkout@v7",
        "uses: !!str actions/checkout@v7",
        "uses: actions/checkout@v7 | cat",
    ],
)
def test_malformed_or_hidden_references_fail_closed(line: str) -> None:
    with pytest.raises(PinError):
        V["parse_workflow"]("w.yml", _workflow(line))


@pytest.mark.parametrize(
    "text",
    [
        _workflow(GOOD, 'run: echo "\\u0067roovemap"'),  # YAML escape spelling a name
        _workflow(GOOD, "run: |", "  echo a \\"),  # a backslash in a block body
        _workflow(GOOD).replace("\n", "\r\n"),
        _workflow(GOOD) + "\rx",  # bare CR
        _workflow(GOOD, "run: echo \u00e9"),
        _workflow(GOOD, "run: echo a\0b"),
        # Block-scalar tricks: indentation indicators, chomping, tab indentation, a dedented uses: right after a block.
        _workflow("run: |2", "    groovemap-music/automation/x@" + SHA),
        _workflow("run: >-", "  uses: groovemap-music/automation/.github/workflows/reusable-ci.yml@" + SHA),
        _workflow("run: >+", "\tuses: groovemap-music/automation/.github/workflows/reusable-ci.yml@" + SHA),
        _workflow("run: |", "  echo hi", "uses: groovemap-music/automation/.github/workflows/reusable-ci.yml@" + SHA),
    ],
)
def test_escapes_carriage_returns_and_block_scalar_tricks_are_rejected(text: str) -> None:
    with pytest.raises(PinError):
        V["parse_workflow"]("w.yml", text)


def test_uses_split_across_lines_is_rejected() -> None:
    with pytest.raises(PinError):
        V["parse_workflow"]("w.yml", _workflow("uses: groovemap-music/auto", "  mation/.github/workflows/reusable-ci.yml@" + SHA))


def test_both_yml_and_yaml_workflows_are_read(tmp_path: Path) -> None:
    (tmp_path / "a.yml").write_text(_workflow(GOOD))
    (tmp_path / "b.yaml").write_text(_workflow(GOOD.replace(SHA, FORK)))
    assert {sha for _, sha, _ in V["collect_pins"](tmp_path)} == {SHA, FORK}


@pytest.mark.parametrize("recorded", [ANNOTATED, LIGHTWEIGHT])
def test_a_pin_equal_to_the_peeled_commit_passes(recorded: str) -> None:
    V["verify_pin"](SHA, "v0.1.0", recorded)


def test_an_annotated_tag_is_compared_by_its_peeled_commit_not_the_tag_object() -> None:
    assert V["peeled_commit"]("v0.1.0", ANNOTATED) == SHA
    with pytest.raises(PinError, match="peels to"):
        V["verify_pin"](TAG_OBJECT, "v0.1.0", ANNOTATED)


@pytest.mark.parametrize("recorded", [ANNOTATED, LIGHTWEIGHT])
def test_a_mismatched_sha_fails(recorded: str) -> None:
    with pytest.raises(PinError, match="peels to"):
        V["verify_pin"](FORK, "v0.1.0", recorded)


def test_a_missing_tag_fails() -> None:
    with pytest.raises(PinError, match="does not exist"):
        V["verify_pin"](SHA, "v0.1.0", "")


@pytest.mark.parametrize(
    "recorded",
    [
        f"{SHA}\trefs/heads/v0.1.0\n",
        f"{SHA}\trefs/tags/v0.1.1\n",
        f"{SHA}\trefs/tags/x/refs/tags/v0.1.0\n",
        f"{SHA} refs/tags/v0.1.0\n",
        "garbage\n",
        f"{SHA.upper()}\trefs/tags/v0.1.0\n",
    ],
)
def test_unexpected_ls_remote_output_fails_closed(recorded: str) -> None:
    with pytest.raises(PinError):
        V["verify_pin"](SHA, "v0.1.0", recorded)


def test_a_bare_carriage_return_in_a_file_is_not_normalised_away_when_read(tmp_path: Path) -> None:
    (tmp_path / "a.yml").write_bytes(_workflow(GOOD).replace("\n", "\r").encode())
    with pytest.raises(PinError, match="carriage return"):
        V["collect_pins"](tmp_path)
