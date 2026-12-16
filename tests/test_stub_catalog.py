"""The local development stack (``just dev-up``): its stub catalog keeps to the promoted contract,
and ``.env.example`` configures the engine for exactly the stack it starts (gm-analytics-engine-srbo).
"""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import jsonschema
import pytest

from insights.computations import _get_json, _sum_rarity_quality_counts
from insights.config import InsightsConfig
from scripts import stub_catalog


if TYPE_CHECKING:
    from collections.abc import Iterator
    from http.server import ThreadingHTTPServer


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = stub_catalog.load_contract()
SECRET = "local-dev-only"

# A request each operation accepts: the contract's required parameters, and the request body.
REQUESTS: dict[str, tuple[dict[str, list[str]], Any]] = {
    "anniversaries": ({"year": ["2026"], "month": ["12"], "milestones": ["25,50"]}, None),
    "rarity_page": ({"after": [""], "limit": ["20000"]}, {"artist": [], "label": [], "genre": []}),
}


def _operations() -> list[tuple[str, str, str, dict[str, Any]]]:
    return [
        (path, method.upper(), operation["operationId"], operation) for path, item in CONTRACT["paths"].items() for method, operation in item.items()
    ]


def _response_schema(operation: dict[str, Any]) -> dict[str, Any]:
    """The 200 response's JSON schema, resolvable against the whole contract (OpenAPI 3.1 is JSON Schema 2020-12)."""
    ref = operation["responses"]["200"]["$ref"]  # every operation's 200 is a shared response
    return {**CONTRACT, "$ref": f"{ref}/content/application~1json/schema"}


@pytest.mark.parametrize(("path", "method", "operation_id", "operation"), _operations(), ids=lambda value: value if isinstance(value, str) else "")
def test_every_contract_operation_answers_with_a_response_the_contract_allows(
    path: str, method: str, operation_id: str, operation: dict[str, Any]
) -> None:
    del path, method
    query, body = REQUESTS.get(operation_id, ({}, None))
    payload = stub_catalog.HANDLERS[operation_id](query, body)

    jsonschema.Draft202012Validator(_response_schema(operation)).validate(json.loads(json.dumps(payload)))
    rows = next((value for value in payload.values() if isinstance(value, list)), None)
    if operation_id != "community_enrichment":
        assert rows, f"{operation_id} returned no rows, so its computation would store nothing"


def test_routes_refuse_a_contract_operation_the_stub_does_not_serve() -> None:
    grown = json.loads(json.dumps(CONTRACT))
    grown["paths"]["/api/internal/insights/new-thing"] = {"get": {"operationId": "new_thing", "responses": {}}}

    with pytest.raises(SystemExit, match="does not serve: new_thing"):
        stub_catalog.routes(grown)


def test_label_longevity_ranks_real_labels_and_adds_placeholders_only_on_request() -> None:
    plain = stub_catalog.label_longevity({"limit": ["2"]}, None)["items"]
    with_placeholders = stub_catalog.label_longevity({"limit": ["2"], "include_placeholders": ["true"]}, None)["items"]

    assert [row["is_placeholder"] for row in plain] == [False, False]
    assert [row for row in with_placeholders if not row["is_placeholder"]] == plain
    assert [row["label_name"] for row in with_placeholders if row["is_placeholder"]] == ["Not On Label"]


def test_anniversaries_fall_on_the_requested_milestones() -> None:
    items = stub_catalog.anniversaries({"year": ["2026"], "month": ["12"], "milestones": ["25,100"]}, None)["items"]

    assert sorted({2026 - row["release_year"] for row in items}) == [25, 100]


def test_the_rarity_walk_pages_by_after_and_ends_with_a_null_next_after() -> None:
    seen: list[str] = []
    after: str | None = ""
    while after is not None:
        page = stub_catalog.rarity_page({"after": [after], "limit": ["15"]}, None)
        seen.extend(row["release_id"] for row in page["items"])
        after = page["next_after"]

    assert seen == sorted(seen)
    assert len(seen) == len(set(seen)) == stub_catalog.RELEASES


def test_style_cotags_pair_both_ways_with_the_same_count_and_never_a_style_with_itself() -> None:
    pairs = {(row["style"], row["other"]): row["release_count"] for row in stub_catalog.style_cotags({}, None)["cotags"]}

    assert pairs
    assert all(style != other for style, other in pairs)
    assert all(pairs[(other, style)] == count for (style, other), count in pairs.items())


@pytest.fixture
def stub_server() -> Iterator[ThreadingHTTPServer]:
    server = stub_catalog.make_server("127.0.0.1", 0, secret=SECRET)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _status(url: str, headers: dict[str, str]) -> int:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=5) as response:  # noqa: S310  # loopback test server
            return int(response.status)
    except urllib.error.HTTPError as error:
        return error.code


def test_the_server_checks_the_internal_secret_and_knows_only_contract_paths(stub_server: ThreadingHTTPServer) -> None:
    base = f"http://127.0.0.1:{stub_server.server_port}"
    path = "/api/internal/insights/data-completeness"

    assert _status(base + path, {"X-Internal-Secret": SECRET}) == 200
    assert _status(base + path, {}) == 403
    assert _status(base + path, {"X-Internal-Secret": "wrong"}) == 403
    assert _status(base + "/api/internal/insights/unknown", {"X-Internal-Secret": SECRET}) == 404


@pytest.mark.asyncio
async def test_the_engines_own_readers_accept_what_the_server_sends(stub_server: ThreadingHTTPServer) -> None:
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{stub_server.server_port}", headers={"X-Internal-Secret": SECRET}) as client:
        style = await _get_json(client, "/api/internal/insights/style-year-counts")
        distributions, release_total = await _sum_rarity_quality_counts(client)

    assert style["style_years"] and style["style_parents"] and style["genre_years"]
    assert release_total == stub_catalog.RELEASES
    assert sum(count for _value, count in distributions["artist"]) == stub_catalog.RELEASES


def _env_example() -> dict[str, str]:
    values: dict[str, str] = {}
    for line in (ROOT / ".env.example").read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name, _, value = line.partition("=")
            values[name.strip()] = value.strip()
    return values


def test_env_example_is_tracked_and_starts_the_engine_against_the_dev_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("POSTGRES_HOST", "POSTGRES_USERNAME", "POSTGRES_PASSWORD", "POSTGRES_DATABASE", "VALKEY_PASSWORD_FILE", "POSTGRES_PASSWORD_FILE"):
        monkeypatch.delenv(name, raising=False)
    values = _env_example()
    for name, value in values.items():
        monkeypatch.setenv(name, value)

    config = InsightsConfig.from_env()

    assert config.postgres_host == "127.0.0.1:15432"
    assert config.api_base_url == f"http://127.0.0.1:{stub_catalog.DEFAULT_PORT}"
    assert config.valkey_url.startswith("valkey://127.0.0.1:16379/")
    assert config.internal_secret == values["INSIGHTS_INTERNAL_SECRET"]


def test_dev_up_uses_the_pinned_images_and_the_real_schema() -> None:
    justfile = (ROOT / "Justfile").read_text()
    recipe = re.search(r"(?m)^dev-up:\n((?:    .*\n)+)", justfile)

    assert recipe is not None
    assert "{{pg18_image}}" in recipe.group(1)
    assert "{{valkey_image}}" in recipe.group(1)
    assert re.search(r'(?m)^valkey_image := "valkey/valkey:[^"@]+@sha256:[0-9a-f]{64}"$', justfile)
    assert "create_postgres_schema" in (ROOT / "scripts/dev_schema.py").read_text()
