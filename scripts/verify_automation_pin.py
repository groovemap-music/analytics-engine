"""Verify that every groovemap-music/automation pin is the release its tag names.

A pin is written ``<owner>/automation/.github/workflows/<file>.yml@<40 lowercase hex> # vX.Y.Z``. The
SHA is what GitHub runs, the comment is what a human reads, and nothing ties them together except this
check: a reference can name a fork commit or a different release than its comment claims. ``--verify``
asks that repository's own refs what the tag peels to (never resolving the SHA, which would also resolve
fork commits) and fails unless it equals the pin.

Parsing fails closed. A line that names the repository in any way other than the exact form, and anything
that could hide a reference from line matching, is an error. Standard library only, no network unless
``--verify``, and portable (macOS and Linux CI).

    verify_automation_pin.py            offline: parse every pin and print the reusable-ci.yml pin's SHA
    verify_automation_pin.py --verify   also check each tag against the repository's refs before printing it
                                        (the SHA ``just hygiene --fetch`` fetches)
"""

import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_URL = "https://github.com/groovemap-music/automation.git"
CI_WORKFLOW = "reusable-ci.yml"

# Match whitespace with [ \t] only: \s also matches CR, FF and VT, which would let a line hide behind them.
PIN_LINE = re.compile(
    r"^[ \t]*(?:-[ \t]+)?uses:[ \t]+groovemap-music/automation/\.github/workflows/(?P<workflow>[A-Za-z0-9_.-]+\.yml)"
    r"@(?P<sha>[0-9a-f]{40})[ \t]+#[ \t]+(?P<tag>v[0-9]+\.[0-9]+\.[0-9]+)$"
)
# Any other `uses:` must be a plain `owner/name@ref`, `./local/path` or `docker://image` scalar, so quoted keys,
# flow mappings, anchors, aliases, tags and multi-line scalars cannot carry a reference past PIN_LINE.
PLAIN_USES = re.compile(
    r"^[ \t]*(?:-[ \t]+)?uses:[ \t]+(?:\./[A-Za-z0-9_./-]*|docker://[A-Za-z0-9_./:@-]+|[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[A-Za-z0-9_.-]+)(?:[ \t]+#.*)?$"
)
LS_REMOTE_LINE = re.compile(r"^(?P<sha>[0-9a-f]{40})\t(?P<ref>refs/tags/[A-Za-z0-9_.-]+)(?P<peeled>\^\{\})?$")


class PinError(Exception):
    """A pin is malformed, ambiguous, or does not match the release it names."""


def parse_workflow(name: str, text: str) -> list[tuple[str, str, str]]:
    """Return ``(workflow, sha, tag)`` for each automation pin in one workflow file, or raise PinError."""
    if "\\" in text:
        raise PinError(f"{name}: a backslash can spell a reference past line matching; remove it")
    if "\r" in text:
        raise PinError(f"{name}: a carriage return can hide a reference from line matching; use LF line endings")
    if not text.isascii() or "\0" in text:
        raise PinError(f"{name}: workflow files must be plain ASCII")
    pins = []
    for number, line in enumerate(text.split("\n"), 1):
        where = f"{name}:{number}"
        if "groovemap-music/automation" in line.lower():
            match = PIN_LINE.match(line)
            if match is None:
                raise PinError(
                    f"{where}: an automation reference must be exactly 'uses: groovemap-music/automation/.github/workflows/<file>.yml@<40 lowercase hex> # vX.Y.Z'"
                )
            pins.append((match["workflow"], match["sha"], match["tag"]))
        elif re.search(r"\buses\b", line) and not PLAIN_USES.match(line):
            raise PinError(f"{where}: 'uses' must be a plain 'uses: owner/name@ref' line (no quotes, flow mappings, anchors or continuations)")
    return pins


def collect_pins(workflows: Path) -> list[tuple[str, str, str]]:
    """Return every automation pin under a workflows directory as ``(workflow, sha, tag)``."""
    pins = []
    for path in sorted([*workflows.glob("*.yml"), *workflows.glob("*.yaml")]):
        # Raw bytes, not read_text(): universal newlines would turn a bare CR into LF and hide it from the CR check.
        pins.extend(parse_workflow(path.name, path.read_bytes().decode("utf-8")))
    return pins


def peeled_commit(tag: str, ls_remote_output: str) -> str:
    """Return the commit ``refs/tags/<tag>`` peels to from recorded ``git ls-remote`` output, or raise PinError.

    An annotated tag lists the tag object on its own line and the commit on the ``^{}`` line, so the peeled
    line wins; a lightweight tag lists the commit directly. No output means the tag does not exist.
    """
    direct = peeled = None
    for line in ls_remote_output.splitlines():
        match = LS_REMOTE_LINE.match(line)
        if match is None:
            raise PinError(f"unexpected ls-remote line: {line!r}")
        if match["ref"] != f"refs/tags/{tag}":
            raise PinError(f"ls-remote returned a ref other than {tag}: {line!r}")
        if match["peeled"]:
            peeled = match["sha"]
        else:
            direct = match["sha"]
    commit = peeled or direct
    if commit is None:
        raise PinError(f"tag {tag} does not exist in {REPOSITORY_URL}")
    return commit


def verify_pin(sha: str, tag: str, ls_remote_output: str) -> None:
    """Raise PinError unless ``sha`` is the commit that ``tag`` peels to."""
    commit = peeled_commit(tag, ls_remote_output)
    if commit != sha:
        raise PinError(f"pin {sha} is not release {tag}: that tag peels to {commit}")


def ls_remote(tag: str) -> str:
    """Ask the automation repository's own refs for a tag and its peeled commit."""
    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["git", "ls-remote", REPOSITORY_URL, f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if result.returncode != 0:
        raise PinError(f"git ls-remote failed ({result.returncode}): {result.stderr.strip()}")
    return result.stdout


def main(argv: list[str]) -> int:
    if set(argv) - {"--verify"}:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        pins = collect_pins(ROOT / ".github" / "workflows")
        if not pins:
            raise PinError("no groovemap-music/automation pin found under .github/workflows")
        for workflow, sha, tag in sorted(set(pins)):
            if "--verify" in argv:
                verify_pin(sha, tag, ls_remote(tag))
                print(f"verified {workflow}: {sha} # {tag}", file=sys.stderr)
        ci = {sha for workflow, sha, _ in pins if workflow == CI_WORKFLOW}
        if len(ci) != 1:
            raise PinError(f"{CI_WORKFLOW} must be pinned to exactly one commit, found {len(ci)}")
    except PinError as error:
        print(f"ERROR {error}", file=sys.stderr)
        return 1
    print(next(iter(ci)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
