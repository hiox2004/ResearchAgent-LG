"""Tests for research_agent.research.sources.

What this checks: the URL guard refuses every unsafe address form (loopback, private, link-local
metadata, IPv4-mapped IPv6, credentials, plain http, odd ports, names that resolve to a mix of
public and private addresses); redirects are checked hop by hop and capped; oversize bodies and
wrong content types are refused; HTML and PDF text is extracted correctly and the snapshot id is
stable; and arXiv ids are found in the right manifest or refused.
Why it matters: the server fetches URLs the model chose. A missed case here is an internal
network request on the model's behalf, so each refusal path has a test.
How: httpx.MockTransport replaces the network and a fake resolver replaces DNS, so nothing here
touches the internet or a name server. tmp_path gives each test its own data folder.
"""

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pymupdf
import pytest

from research_agent.ingestion.seeds import SNAPSHOT_VERSION
from research_agent.live.feed import LIVE_SNAPSHOT_VERSION, live_manifest_path, live_metadata_dir
from research_agent.provenance.corpus_manifest import CorpusManifest, ManifestEntry, save_manifest
from research_agent.research.models import Source
from research_agent.research.sources import (
    MAX_BYTES,
    SourceError,
    check_public_url,
    register_paper,
    register_web,
)

PUBLIC_IP = "93.184.216.34"
PAGE_TEXT = "The retrieval step returns passages that the generator then reads. " * 5  # > 200


class FakeResolver:
    """Stands in for DNS. Unknown names resolve to one public address, and every call is kept."""

    def __init__(self, table: dict[str, list[str]] | None = None) -> None:
        self.table = table or {}
        self.calls: list[str] = []

    def __call__(self, host: str) -> list[str]:
        self.calls.append(host)
        return self.table.get(host, [PUBLIC_IP])


def read_snapshot(data_dir: Path, source: Source) -> str:
    """The saved text of a web source. Asserts the path is set, which a web source always has."""
    assert source.snapshot_path is not None
    return (data_dir / source.snapshot_path).read_text(encoding="utf-8")


def read_snapshot_bytes(data_dir: Path, source: Source) -> bytes:
    """The saved bytes of a web source. Asserts the path is set."""
    assert source.snapshot_path is not None
    return (data_dir / source.snapshot_path).read_bytes()


def html_page(body: str, title: str = "A Test Page") -> bytes:
    return (
        f"<html><head><title>{title}</title><style>p {{color: red}}</style></head>"
        f"<body>{body}</body></html>"
    ).encode()


def make_pdf(lines: list[str], title: str | None = None) -> bytes:
    """Build a tiny real PDF in memory with pymupdf: one page, one line of text per entry."""
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 18
    if title is not None:
        doc.set_metadata({"title": title})
    data = doc.tobytes()
    doc.close()
    return data


def serve(routes: dict[str, httpx.Response], seen: list[str] | None = None) -> httpx.MockTransport:
    """A transport that answers each URL from a table. Unknown URLs get a 404."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if seen is not None:
            seen.append(url)
        return routes.get(url, httpx.Response(404))

    return httpx.MockTransport(handler)


def html_response(body: bytes) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=body)


# ---------------------------------------------------------------- check_public_url


@pytest.mark.parametrize(
    "url",
    [
        "https://localhost/x",
        "https://api.localhost/x",
        "https://127.0.0.1/x",
        "https://10.0.0.5/x",
        "https://169.254.169.254/latest/meta-data/",
        "https://[::1]/x",
        "https://[::ffff:10.0.0.1]/x",
        "https://[::ffff:127.0.0.1]/x",
        "https://0.0.0.0/x",
        "https://224.0.0.1/x",
        "https://100.64.0.1/x",
    ],
)
def test_unsafe_literal_addresses_are_refused(url: str) -> None:
    # Literal IPs are checked directly, so the resolver must not even be needed.
    resolver = FakeResolver()
    with pytest.raises(SourceError):
        check_public_url(url, resolver)
    assert resolver.calls == []


def test_name_resolving_to_loopback_is_refused() -> None:
    resolver = FakeResolver({"internal.example": ["127.0.0.1"]})
    with pytest.raises(SourceError):
        check_public_url("https://internal.example/x", resolver)


def test_http_scheme_is_refused() -> None:
    with pytest.raises(SourceError):
        check_public_url("http://93.184.216.34/x", FakeResolver())


def test_url_with_credentials_is_refused() -> None:
    with pytest.raises(SourceError):
        check_public_url("https://user:pass@example.com/x", FakeResolver())


def test_non_default_port_is_refused() -> None:
    with pytest.raises(SourceError):
        check_public_url("https://93.184.216.34:8443/x", FakeResolver())


def test_host_with_one_public_and_one_private_address_is_refused() -> None:
    # Checking only the first address would pass here. Every address must be public.
    resolver = FakeResolver({"mixed.example": [PUBLIC_IP, "10.0.0.7"]})
    with pytest.raises(SourceError):
        check_public_url("https://mixed.example/x", resolver)


def test_public_name_and_public_literal_pass() -> None:
    check_public_url("https://example.com/page", FakeResolver())
    check_public_url("https://93.184.216.34/page", FakeResolver())


def test_resolver_failure_is_a_source_error() -> None:
    def broken(host: str) -> list[str]:
        raise OSError("no name server")

    with pytest.raises(SourceError):
        check_public_url("https://example.com/", broken)


# ---------------------------------------------------------------- register_web: fetching


def test_redirect_to_private_host_is_refused_before_it_is_requested(tmp_path: Path) -> None:
    seen: list[str] = []
    transport = serve(
        {
            "https://example.com/start": httpx.Response(
                302, headers={"location": "https://internal.example/secret"}
            ),
        },
        seen,
    )
    resolver = FakeResolver({"internal.example": ["10.1.2.3"]})
    with pytest.raises(SourceError):
        register_web("https://example.com/start", tmp_path, transport=transport, resolver=resolver)
    # The private host must never have been requested at all.
    assert "https://internal.example/secret" not in seen


def test_redirect_to_http_is_refused(tmp_path: Path) -> None:
    transport = serve(
        {
            "https://example.com/start": httpx.Response(
                301, headers={"location": "http://example.com/x"}
            )
        }
    )
    with pytest.raises(SourceError):
        register_web(
            "https://example.com/start", tmp_path, transport=transport, resolver=FakeResolver()
        )


def test_redirect_loop_stops_after_five_redirects(tmp_path: Path) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(302, headers={"location": "https://example.com/loop"})

    transport = httpx.MockTransport(handler)
    with pytest.raises(SourceError):
        register_web(
            "https://example.com/loop", tmp_path, transport=transport, resolver=FakeResolver()
        )
    # One first request plus five redirects followed: six requests in total, then it stops.
    assert len(seen) == 6


def test_redirect_chain_within_limit_is_followed(tmp_path: Path) -> None:
    body = html_page(PAGE_TEXT)
    routes = {
        "https://example.com/a": httpx.Response(301, headers={"location": "/b"}),
        "https://example.com/b": httpx.Response(302, headers={"location": "https://example.com/c"}),
        "https://example.com/c": html_response(body),
    }
    source = register_web(
        "https://example.com/a", tmp_path, transport=serve(routes), resolver=FakeResolver()
    )
    # The Source records the final URL, not the first one.
    assert source.url == "https://example.com/c"


def test_redirect_without_location_is_refused(tmp_path: Path) -> None:
    transport = serve({"https://example.com/a": httpx.Response(302)})
    with pytest.raises(SourceError):
        register_web(
            "https://example.com/a", tmp_path, transport=transport, resolver=FakeResolver()
        )


def test_oversize_body_is_refused_and_nothing_is_written(tmp_path: Path) -> None:
    big = b"x" * (MAX_BYTES + 1)
    transport = serve(
        {
            "https://example.com/big": httpx.Response(
                200, headers={"content-type": "text/plain"}, content=big
            )
        }
    )
    with pytest.raises(SourceError):
        register_web(
            "https://example.com/big", tmp_path, transport=transport, resolver=FakeResolver()
        )
    assert not (tmp_path / "web").exists()


def test_bad_content_type_is_refused(tmp_path: Path) -> None:
    transport = serve(
        {
            "https://example.com/img": httpx.Response(
                200, headers={"content-type": "image/png"}, content=PAGE_TEXT.encode()
            )
        }
    )
    with pytest.raises(SourceError):
        register_web(
            "https://example.com/img", tmp_path, transport=transport, resolver=FakeResolver()
        )


def test_http_error_status_is_refused(tmp_path: Path) -> None:
    transport = serve(
        {
            "https://example.com/gone": httpx.Response(
                404, headers={"content-type": "text/html"}, content=html_page(PAGE_TEXT)
            )
        }
    )
    with pytest.raises(SourceError):
        register_web(
            "https://example.com/gone", tmp_path, transport=transport, resolver=FakeResolver()
        )


def test_too_short_page_is_refused(tmp_path: Path) -> None:
    transport = serve(
        {"https://example.com/short": html_response(html_page("Only a little text."))}
    )
    with pytest.raises(SourceError):
        register_web(
            "https://example.com/short", tmp_path, transport=transport, resolver=FakeResolver()
        )
    assert not (tmp_path / "web").exists()


# ---------------------------------------------------------------- register_web: text extraction


def test_html_title_and_visible_text_are_extracted_and_script_is_excluded(tmp_path: Path) -> None:
    body = html_page(
        "<script>var secret = 'SCRIPTTOKEN';</script>"
        "<noscript>NOSCRIPTTOKEN</noscript>"
        f"<p>{PAGE_TEXT}</p><p>Entity &amp; check.</p>",
        title="Retrieval Notes",
    )
    source = register_web(
        "https://example.com/notes",
        tmp_path,
        transport=serve({"https://example.com/notes": html_response(body)}),
        resolver=FakeResolver(),
    )
    assert source.title == "Retrieval Notes"
    snapshot = read_snapshot(tmp_path, source)
    assert "retrieval step returns passages" in snapshot
    assert "Entity & check." in snapshot
    assert "SCRIPTTOKEN" not in snapshot
    assert "NOSCRIPTTOKEN" not in snapshot
    assert "color: red" not in snapshot
    # The title is metadata, not body text.
    assert "Retrieval Notes" not in snapshot


def test_pdf_text_is_extracted_with_metadata_title(tmp_path: Path) -> None:
    lines = [
        "The reader keeps a ledger of every claim it makes about a source.",
        "A claim counts only when its quote appears in the registered text.",
        "The quote marker for this test is PDFMARKER-42 and nothing else.",
        "Snapshots are plain UTF-8 text so a later check can read them back.",
    ]
    pdf = make_pdf(lines, title="Tiny Test Paper")
    source = register_web(
        "https://example.com/paper.pdf",
        tmp_path,
        transport=serve(
            {
                "https://example.com/paper.pdf": httpx.Response(
                    200, headers={"content-type": "application/pdf"}, content=pdf
                )
            }
        ),
        resolver=FakeResolver(),
    )
    assert source.title == "Tiny Test Paper"
    snapshot = read_snapshot(tmp_path, source)
    assert "PDFMARKER-42" in snapshot


# ---------------------------------------------------------------- register_web: snapshot identity


def test_snapshot_id_is_the_hash_of_the_text_and_is_idempotent(tmp_path: Path) -> None:
    import hashlib

    body = html_page(f"<p>{PAGE_TEXT}</p>")
    transport = serve({"https://example.com/p": html_response(body)})
    first = register_web(
        "https://example.com/p", tmp_path, transport=transport, resolver=FakeResolver()
    )
    second = register_web(
        "https://example.com/p", tmp_path, transport=transport, resolver=FakeResolver()
    )

    assert first.id == second.id
    assert first.sha256 == second.sha256
    assert first.sha256 is not None
    assert first.id == f"web:{first.sha256[:12]}"
    assert first.snapshot_path == f"web/{first.sha256[:12]}.txt"
    stored = read_snapshot_bytes(tmp_path, first)
    assert hashlib.sha256(stored).hexdigest() == first.sha256
    # Only one snapshot file exists after two identical fetches.
    assert len(list((tmp_path / "web").glob("*.txt"))) == 1


def test_returned_source_never_contains_the_page_body(tmp_path: Path) -> None:
    body = html_page(f"<p>{PAGE_TEXT}</p>")
    source = register_web(
        "https://example.com/p",
        tmp_path,
        transport=serve({"https://example.com/p": html_response(body)}),
        resolver=FakeResolver(),
    )
    dumped = source.model_dump_json()
    assert "retrieval step returns passages" not in dumped


# ---------------------------------------------------------------- register_paper


def _entry(arxiv_id: str, version: int, sha: str) -> ManifestEntry:
    return ManifestEntry(
        arxiv_id=arxiv_id,
        arxiv_version=version,
        published=datetime(2020, 5, 1, tzinfo=UTC),
        pdf_sha256=sha,
        pdf_path=f"pdfs/{arxiv_id}v{version}.pdf",
        fetched_at=datetime(2026, 1, 1, tzinfo=UTC),
        query="seed:rag",
    )


def test_register_paper_finds_frozen_paper_with_metadata_title(tmp_path: Path) -> None:
    manifest = CorpusManifest(snapshot_version=SNAPSHOT_VERSION)
    manifest.add(_entry("2005.11401", 1, "a" * 64))
    manifest.add(_entry("2005.11401", 4, "b" * 64))
    save_manifest(manifest, tmp_path / "corpus_manifest.json")
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "2005.11401v4.json").write_text(
        '{"title": "Retrieval-Augmented Generation"}', encoding="utf-8"
    )

    source = register_paper("2005.11401", tmp_path)
    assert source.id == "paper:2005.11401"
    assert source.kind == "paper"
    assert source.title == "Retrieval-Augmented Generation"
    assert source.url == "https://arxiv.org/abs/2005.11401"
    assert source.arxiv_id == "2005.11401"


def test_register_paper_falls_back_to_the_id_title_without_metadata(tmp_path: Path) -> None:
    manifest = CorpusManifest(snapshot_version=SNAPSHOT_VERSION)
    manifest.add(_entry("2005.11401", 1, "a" * 64))
    save_manifest(manifest, tmp_path / "corpus_manifest.json")
    assert register_paper("2005.11401", tmp_path).title == "2005.11401"


def test_register_paper_finds_live_paper(tmp_path: Path) -> None:
    live = CorpusManifest(snapshot_version=LIVE_SNAPSHOT_VERSION)
    live.add(_entry("2601.00001", 1, "c" * 64))
    save_manifest(live, live_manifest_path(tmp_path))
    (live_metadata_dir(tmp_path)).mkdir(parents=True)
    (live_metadata_dir(tmp_path) / "2601.00001v1.json").write_text(
        '{"title": "A Live Paper"}', encoding="utf-8"
    )
    source = register_paper("2601.00001", tmp_path)
    assert source.title == "A Live Paper"


def test_register_paper_unknown_id_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SourceError):
        register_paper("2099.99999", tmp_path)


@pytest.mark.parametrize("bad", ["2005.11401v4", "not-an-id", "2005", "", "../../etc/passwd"])
def test_register_paper_bad_id_is_refused(tmp_path: Path, bad: str) -> None:
    with pytest.raises(SourceError):
        register_paper(bad, tmp_path)


def test_register_paper_accepts_old_style_id(tmp_path: Path) -> None:
    manifest = CorpusManifest(snapshot_version=SNAPSHOT_VERSION)
    manifest.add(_entry("hep-th/9901001", 1, "d" * 64))
    save_manifest(manifest, tmp_path / "corpus_manifest.json")
    assert register_paper("hep-th/9901001", tmp_path).id == "paper:hep-th/9901001"


def test_source_error_is_a_value_error() -> None:
    assert issubclass(SourceError, ValueError)
