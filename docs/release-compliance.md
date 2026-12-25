# Release compliance

No migration or validation command publishes a package, image, tag, or release. Publication requires an approved annotated version tag and the separately controlled hosted release workflow.

## Validation surfaces

`just check` verifies formatting, linting, promoted contracts, repository policy, secret scans, types, tests and coverage, wheel installation, legal metadata, dependency policy, release artifacts, and the version preview. `just image` verifies the local OCI image. `just audit` performs the network-backed dependency vulnerability scan.

The wheel carries the AGPL license expression and every repository legal file. The image carries the repository URL, exact source revision, version, creation time, and `AGPL-3.0-only` annotation. The release dry-run emits checksums, an SBOM, a complete runtime dependency notice inventory, and provenance containing the exact commit without uploading any artifact.

## Automation

The thin CI and release callers pin the public organization reusable workflows by full commit, written `@<40 lowercase hex> # vX.Y.Z`. The SHA is what runs and the comment names the release; Dependabot bumps both together, and repository checks validate only that shape, never a fixed SHA. CI runs for pushes to `main`, all pull requests, manual dispatches, and the two retained weekly schedules. There is one required CI job graph for all pull requests and no actor-specific skip.

### Automation pin verification

`scripts/verify_automation_pin.py` ties each pin to the release it names. With `--verify` it asks `git ls-remote https://github.com/groovemap-music/automation.git refs/tags/vX.Y.Z refs/tags/vX.Y.Z^{}` (that repository's own refs, never the SHA, which would also resolve fork commits) and fails unless the commit the tag peels to (the `^{}` line for an annotated tag, the direct line for a lightweight one) equals the pin. A missing tag fails. Parsing fails closed: any line naming `groovemap-music/automation` (any case) that is not exactly the pin form is an error, as are any backslash or carriage return in a workflow file, non-ASCII text, and any `uses:` that is quoted, a flow mapping, anchored, aliased, tagged or continued onto another line.

- `just hygiene --fetch` (run by `just setup`) verifies the pin first and fetches only the verified SHA. `just check` stays offline: it runs the cached, already verified script.
- The `Automation pin` job in `ci.yml` runs the verifier on every pin in `.github/workflows/` on each CI run. It is a plain `ubuntu-24.04` job next to the reusable `required` job, with `permissions: contents: read`, no secrets, only `actions/checkout` (`persist-credentials: false`) and the runner's own `python3`, and nothing routed through `check-command` or `setup-command`. `just repository-check` fails if the job is renamed, widened or removed.
- **Operator step:** add `Automation pin` as a required status check in the repository ruleset. Until then the job runs but does not block a merge.
- `.github/CODEOWNERS` names `.github/workflows/` and the verifier explicitly, so a change to either needs the owner's review.

Full validation fetches the public `python-libraries` repository at the immutable revision recorded in `pyproject.toml`. The CI caller passes no first-party repository credential and uses only an explicit `CODECOV_TOKEN`; the release caller passes no inherited secrets. Repository policy rejects the retired GitHub App credential markers and `secrets: inherit`.

## Historical publication note

Before this repository became public, historical implementation plans were preserved in the private `planning-archive` and `.planning/**`, `docs/superpowers/plans/**`, and `docs/superpowers/specs/**` were removed from every published ref. The retained `scripts/rehearse-history-sanitization.sh` documents and tests that one-time boundary against a separate clone; it is not part of ordinary runtime or release operation.

No validation or release recipe rewrites repository history or changes remote visibility.
