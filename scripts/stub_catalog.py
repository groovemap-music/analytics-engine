"""A stand-in for catalog-api's internal insights interface, for local development only.

``just dev-up`` runs it so ``uv run analytics-engine`` has something to compute from without a
catalog-api, a Neo4j and a loaded Discogs dump. It serves every operation in the promoted contract,
``contracts/catalog-api/internal-insights/v1/openapi.yaml``, with a small synthetic catalog: invented
artists, labels and masters, and release counts shaped like a few real styles' rise and fall. It
refuses to start when the contract has an operation it does not serve, so a re-promoted contract
cannot leave it silently behind; ``tests/test_stub_catalog.py`` checks every response against the
contract's own schemas.

Run it directly with ``uv run python scripts/stub_catalog.py [--host H] [--port P]``. When
``INSIGHTS_INTERNAL_SECRET`` is set, a request without that ``X-Internal-Secret`` gets a 403, as
catalog-api answers.
"""

from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import sys
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import parse_qs, urlsplit

import yaml  # type: ignore[import-untyped]  # PyYAML ships no stubs; only this dev script reads YAML


if TYPE_CHECKING:
    from collections.abc import Callable


CONTRACT = Path(__file__).resolve().parents[1] / "contracts/catalog-api/internal-insights/v1/openapi.yaml"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18004

Query = dict[str, list[str]]

# (style, ((parent genre, share of the style's releases), ...), first year, peak year, releases in the peak year)
STYLES: tuple[tuple[str, tuple[tuple[str, float], ...], int, int, int], ...] = (
    ("Hard Bop", (("Jazz", 0.99),), 1954, 1960, 300),
    ("Soul", (("Funk / Soul", 0.98),), 1958, 1968, 650),
    ("Krautrock", (("Rock", 0.95), ("Electronic", 0.30)), 1969, 1974, 120),
    ("Disco", (("Funk / Soul", 0.62), ("Electronic", 0.55)), 1973, 1979, 700),
    ("Punk", (("Rock", 0.99),), 1975, 1978, 500),
    ("Synth-pop", (("Electronic", 0.90), ("Pop", 0.45)), 1978, 1984, 450),
    ("House", (("Electronic", 0.97),), 1985, 1998, 900),
    ("Boom Bap", (("Hip Hop", 0.99),), 1986, 1994, 400),
    ("Techno", (("Electronic", 0.99),), 1987, 2000, 800),
    ("Acid Jazz", (("Jazz", 0.60), ("Funk / Soul", 0.50), ("Electronic", 0.40)), 1987, 1994, 200),
    ("Deep House", (("Electronic", 0.98),), 1988, 2008, 600),
)
# Years after the peak over which a style's yearly releases fall to about a third of the peak.
DECLINE_YEARS = 14
LANDMARKS_PER_STYLE = 3
ARTISTS = 12
RELEASES = 40

# (label_id, label_name, first_year, last_year, total_releases, peak_decade, is_placeholder)
LABELS: tuple[tuple[str, str, int, int, int, int, bool], ...] = (
    ("194", "Not On Label", 1950, 2026, 90000, 2000, True),
    ("1", "Stub Blue Note Records", 1952, 2025, 4200, 1960, False),
    ("2", "Stub Motown Records", 1959, 2024, 3100, 1970, False),
    ("3", "Stub Trax Records", 1984, 2023, 900, 1980, False),
    ("4", "Stub Warp Records", 1989, 2026, 1100, 2000, False),
    ("5", "Stub Tresor", 1991, 2025, 800, 1990, False),
    ("6", "Stub Brain", 1972, 1989, 300, 1970, False),
)


def _current_year() -> int:
    return datetime.now(UTC).year


def _style_year_releases(first: int, peak: int, peak_releases: int, year: int) -> int:
    """Releases tagged with a style in ``year``: a rise to the peak, then a slow decline."""
    if year < first:
        return 0
    if year <= peak:
        return max(1, round(peak_releases * ((year - first + 1) / (peak - first + 1)) ** 2))
    return max(1, round(peak_releases * math.exp(-(year - peak) / DECLINE_YEARS)))


def _style_years() -> list[dict[str, Any]]:
    rows = []
    for style, _parents, first, peak, peak_releases in STYLES:
        for year in range(first, _current_year()):
            releases = _style_year_releases(first, peak, peak_releases, year)
            rows.append({"style": style, "year": year, "release_count": releases, "master_count": releases // 3})
    return rows


def _style_totals() -> dict[str, int]:
    totals: dict[str, int] = {}
    for row in _style_years():
        totals[row["style"]] = totals.get(row["style"], 0) + row["release_count"]
    return totals


def _genre_years() -> dict[tuple[str, int], int]:
    counts: dict[tuple[str, int], int] = {}
    for row in _style_years():
        parents = next(parents for style, parents, *_ in STYLES if style == row["style"])
        for genre, share in parents:
            key = (genre, row["year"])
            counts[key] = counts.get(key, 0) + max(1, round(row["release_count"] * share))
    return counts


def style_year_counts(_query: Query, _body: Any) -> dict[str, Any]:
    """``style_year_counts``: per-style and per-genre yearly counts and each style's genre shares."""
    totals = _style_totals()
    parents = [
        {"style": style, "genre": genre, "release_count": max(1, round(totals[style] * share)), "style_release_count": totals[style], "share": share}
        for style, shares, *_ in STYLES
        for genre, share in shares
    ]
    genre_years = [{"genre": genre, "year": year, "release_count": count} for (genre, year), count in sorted(_genre_years().items())]
    return {"style_years": _style_years(), "style_parents": parents, "genre_years": genre_years}


def genre_trends(_query: Query, _body: Any) -> dict[str, Any]:
    """``genre_trends``: releases per genre and decade."""
    decades: dict[tuple[str, int], int] = {}
    for (genre, year), count in _genre_years().items():
        key = (genre, year // 10 * 10)
        decades[key] = decades.get(key, 0) + count
    return {"items": [{"genre": genre, "decade": decade, "release_count": count} for (genre, decade), count in sorted(decades.items())]}


def style_landmarks(_query: Query, _body: Any) -> dict[str, Any]:
    """``style_landmarks``: a few masters per style, most releases first."""
    landmarks = []
    for index, (style, _parents, _first, peak, peak_releases) in enumerate(STYLES):
        for rank in range(LANDMARKS_PER_STYLE):
            landmarks.append(
                {
                    "style": style,
                    "master_id": str(1000 + index * 10 + rank),
                    "title": f"{style} Landmark {rank + 1}",
                    "year": peak - 2 + rank,
                    "release_count": max(1, peak_releases // 10 // (rank + 1)),
                }
            )
    return {"landmarks": landmarks}


def style_cotags(_query: Query, _body: Any) -> dict[str, Any]:
    """``style_cotags``: styles sharing a parent genre, under both styles with the same count."""
    totals = _style_totals()
    genres = {style: {genre for genre, _share in parents} for style, parents, *_ in STYLES}
    cotags = []
    for style, *_ in STYLES:
        others: list[dict[str, Any]] = [
            {"style": style, "other": other, "release_count": max(1, min(totals[style], totals[other]) // 20)}
            for other, *_ in STYLES
            if other != style and genres[style] & genres[other]
        ]
        cotags.extend(sorted(others, key=lambda row: (-row["release_count"], row["other"]))[:25])
    return {"cotags": cotags}


def artist_centrality(query: Query, _body: Any) -> dict[str, Any]:
    """``artist_centrality``: the best-connected artists, at most ``limit``."""
    limit = int(query.get("limit", ["100"])[0])
    items = [{"artist_id": str(n), "artist_name": f"Stub Artist {n}", "edge_count": 5000 - 350 * n} for n in range(1, ARTISTS + 1)]
    return {"items": items[:limit]}


def label_longevity(query: Query, _body: Any) -> dict[str, Any]:
    """``label_longevity``: the longest-running labels, placeholders only when asked for."""
    limit = int(query.get("limit", ["50"])[0])
    include_placeholders = query.get("include_placeholders", ["false"])[0].lower() == "true"
    rows: list[dict[str, Any]] = [
        {
            "label_id": label_id,
            "label_name": name,
            "first_year": first,
            "last_year": last,
            "years_active": last - first + 1,
            "total_releases": total,
            "peak_decade": peak_decade,
            "is_placeholder": placeholder,
        }
        for label_id, name, first, last, total, peak_decade, placeholder in LABELS
    ]
    rows.sort(key=lambda row: (-row["years_active"], -row["total_releases"], int(row["label_id"])))
    items: list[dict[str, Any]] = []
    real = 0
    for row in rows:
        if real == limit:
            break
        if not row["is_placeholder"]:
            real += 1
            items.append(row)
        elif include_placeholders:
            items.append(row)
    return {"items": items}


def anniversaries(query: Query, _body: Any) -> dict[str, Any]:
    """``anniversaries``: two masters released each requested milestone of years before ``year``."""
    year = int(query["year"][0])
    milestones = [int(m) for m in query.get("milestones", ["25,30,40,50,75,100"])[0].split(",") if m.strip()]
    items = [
        {
            "master_id": str(5000 + milestone * 10 + n),
            "title": f"{milestone}th Anniversary Record {n + 1}",
            "artist_name": f"Stub Artist {(milestone + n) % ARTISTS + 1}",
            "release_year": year - milestone,
        }
        for milestone in milestones
        for n in range(2)
    ]
    return {"items": items}


def data_completeness(_query: Query, _body: Any) -> dict[str, Any]:
    """``data_completeness``: how much of each entity type has an image, a year, a country and a genre."""
    items = []
    for entity_type, total, image, year, country, genre in (
        ("artists", 9000, 6100, 0, 0, 0),
        ("labels", 2500, 1400, 0, 0, 0),
        ("masters", 4000, 3500, 3900, 0, 4000),
        ("releases", 18000, 15200, 16800, 17100, 18000),
    ):
        filled = [value for value in (image, year, country, genre) if value]
        items.append(
            {
                "entity_type": entity_type,
                "total_count": total,
                "with_image": image,
                "with_year": year,
                "with_country": country,
                "with_genre": genre,
                "completeness_pct": round(100 * sum(filled) / (total * len(filled)), 1),
            }
        )
    return {"items": items}


def community_enrichment(_query: Query, _body: Any) -> dict[str, Any]:
    """``community_enrichment``: the stub has nothing to enrich."""
    return {"enriched": 0, "skipped": 0, "errors": 0, "remaining": 0}


def _rarity_release(n: int) -> dict[str, Any]:
    grooved = n % 3 != 0
    score = round(100 * ((n * 37) % RELEASES) / RELEASES, 1)
    tier = "ultra-rare" if score >= 90 else "rare" if score >= 70 else "uncommon" if score >= 40 else "common"
    return {
        "release_id": f"{n:04d}",
        "title": f"Stub Release {n}",
        "artist_name": f"Stub Artist {n % ARTISTS + 1}",
        "year": 1960 + n,
        "rarity_score": score,
        "tier": tier,
        "hidden_gem_score": round(score * 0.8, 1),
        "pressing_scarcity": round(score / 100, 2) if grooved else None,
        "label_catalog": 0.5,
        "format_rarity": 0.0,
        "temporal_scarcity": round(n / RELEASES, 2),
        "graph_isolation": 0.3,
        "collection_prevalence": round(1 - score / 100, 2),
        "medium_rarity": 0.4 if grooved else None,
        "media_families": ["vinyl"] if grooved else ["cd"],
        "family_signals": {"grooved": {"pressing_scarcity": round(score / 100, 2)}} if grooved else {},
        "label_ids": [n % (len(LABELS) - 1) + 1],
        "artist_ids": [n % ARTISTS + 1],
    }


def _rarity_page(query: Query) -> tuple[list[dict[str, Any]], str | None]:
    """The releases after ``after``, at most ``limit``, and the ``after`` of the next page."""
    after = query.get("after", [""])[0]
    limit = int(query.get("limit", ["20000"])[0])
    releases = [release for release in map(_rarity_release, range(1, RELEASES + 1)) if release["release_id"] > after]
    page = releases[:limit]
    return page, (page[-1]["release_id"] if len(releases) > limit else None)


def rarity_quality_counts(query: Query, _body: Any) -> dict[str, Any]:
    """``rarity_quality_counts``: one keyset page of quality-signal value counts."""
    page, next_after = _rarity_page(query)
    counts: dict[str, dict[float, int]] = {"artist": {}, "label": {}, "genre": {}}
    for release in page:
        n = int(release["release_id"])
        for signal, value in (("artist", float(n % 4)), ("label", float(n % 3)), ("genre", float(n % 2))):
            counts[signal][value] = counts[signal].get(value, 0) + 1
    return {
        **{signal: [[value, count] for value, count in sorted(values.items())] for signal, values in counts.items()},
        "releases": len(page),
        "release_total": RELEASES,
        "next_after": next_after,
    }


def rarity_page(query: Query, _body: Any) -> dict[str, Any]:
    """``rarity_page``: one keyset page of scored releases."""
    page, next_after = _rarity_page(query)
    return {"items": page, "next_after": next_after}


def rarity_scores(query: Query, _body: Any) -> dict[str, Any]:
    """``rarity_scores`` (deprecated): every release at once."""
    return {"items": _rarity_page({**query, "after": [""], "limit": [str(RELEASES)]})[0]}


HANDLERS: dict[str, Callable[[Query, Any], dict[str, Any]]] = {
    "anniversaries": anniversaries,
    "artist_centrality": artist_centrality,
    "community_enrichment": community_enrichment,
    "data_completeness": data_completeness,
    "genre_trends": genre_trends,
    "label_longevity": label_longevity,
    "rarity_page": rarity_page,
    "rarity_quality_counts": rarity_quality_counts,
    "rarity_scores": rarity_scores,
    "style_cotags": style_cotags,
    "style_landmarks": style_landmarks,
    "style_year_counts": style_year_counts,
}


def load_contract(path: Path = CONTRACT) -> dict[str, Any]:
    """The promoted contract, parsed."""
    return cast("dict[str, Any]", yaml.safe_load(path.read_text()))


def routes(contract: dict[str, Any]) -> dict[tuple[str, str], str]:
    """``(METHOD, path) -> operationId`` for every operation in the contract.

    Raises ``SystemExit`` naming any operation this stub does not serve.
    """
    table = {(method.upper(), path): operation["operationId"] for path, item in contract["paths"].items() for method, operation in item.items()}
    unserved = sorted(set(table.values()) - set(HANDLERS))
    if unserved:
        raise SystemExit(f"stub_catalog: the contract has operations this stub does not serve: {', '.join(unserved)}")
    return table


def make_server(host: str, port: int, *, secret: str | None = None, contract: dict[str, Any] | None = None) -> ThreadingHTTPServer:
    """A server for the contract's routes, bound but not yet serving. Port 0 picks a free port."""
    table = routes(contract or load_contract())

    class StubCatalogHandler(BaseHTTPRequestHandler):
        server_version = "groovemap-stub-catalog"

        def _answer(self, method: str) -> None:
            url = urlsplit(self.path)
            operation = table.get((method, url.path))
            if operation is None:
                self._send(HTTPStatus.NOT_FOUND, {"detail": "Not Found"})
                return
            if secret and not hmac.compare_digest(self.headers.get("X-Internal-Secret", ""), secret):
                self._send(HTTPStatus.FORBIDDEN, {"detail": "Forbidden"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length)) if length else None
            self._send(HTTPStatus.OK, HANDLERS[operation](parse_qs(url.query), body))

        def _send(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._answer("GET")

        def do_POST(self) -> None:
            self._answer("POST")

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"stub_catalog: {format % args}\n")

    return ThreadingHTTPServer((host, port), StubCatalogHandler)


def main(argv: list[str] | None = None) -> None:
    """Serve the stub until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    server = make_server(args.host, args.port, secret=os.environ.get("INSIGHTS_INTERNAL_SECRET") or None)
    sys.stderr.write(f"stub_catalog: serving the internal insights contract on http://{args.host}:{server.server_port}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
