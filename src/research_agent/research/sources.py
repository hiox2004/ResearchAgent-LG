"""Source registration: turn an arXiv id or a web URL into a Source the ledger can cite.

What: three public functions. `register_paper` looks an arXiv id up in the frozen and live
manifests and returns a paper Source. `check_public_url` decides whether a URL is safe for
the server to fetch (https only, no credentials, every resolved address public). `register_web`
fetches a page or PDF itself, extracts its visible text, saves that text as a snapshot and
returns a web Source. Why: a verified quote is only worth something if the server, not the
model, supplied the text it is checked against. This module is that supplier, and it is also
the only place the server makes a network request on the model's behalf, so the guards live
here. How it fits: tools.py calls register_paper and register_web; verify.py later reads the
snapshot files written under data_dir/"web" to check quotes. The page body is never part of
what is returned: the Source carries only an id, a hash, a title and a path.

Concept: why we check the address and not only the name. A URL names a host, and a host name
can point anywhere. A model that is steered by a web page could ask us to fetch
http://169.254.169.254/ (cloud metadata) or http://localhost:8000/ (our own admin API). So
every address the name resolves to must be a public one, and redirects are re-checked hop by
hop, because a public page can redirect to a private one.

Residual risk, stated plainly: DNS rebinding. We resolve the host once to check it, and httpx
resolves it again to connect. An attacker's DNS server can answer a public address the first
time and 127.0.0.1 the second time, and the check is bypassed. This module does not close that
gap. A stronger fix would connect to the exact address we checked: a custom httpx transport
that dials the validated IP while keeping the Host header and TLS server name, or an egress
proxy that enforces the public-address rule for every connection. Running the server with no
route to private networks at the OS or container level is the backstop. Until one of those is
in place, the guard is a strong filter, not a proof.

Ports: only the default https port (443) is allowed. A research page has no reason to use
another port, and refusing them removes a whole class of internal-service probing.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import socket
from collections.abc import Callable
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx
import pymupdf

from research_agent.ingestion.seeds import SNAPSHOT_VERSION
from research_agent.live.feed import LIVE_SNAPSHOT_VERSION, live_manifest_path, live_metadata_dir
from research_agent.observability.logs import get_logger
from research_agent.provenance.corpus_manifest import (
    CorpusManifest,
    ManifestEntry,
    load_manifest,
)
from research_agent.research.models import Source

log = get_logger(__name__)


# Concept: one error type for "this source is refused". Callers catch SourceError and show the
# message to the model. It subclasses ValueError because a bad input is a value problem. No
# message ever contains page text, so an error cannot leak the body of a page.
class SourceError(ValueError):
    """A source was refused: bad id, unsafe URL, wrong content, or too little text."""


# Concept: limits as named constants. Each one is a deliberate budget, not a tuning knob
# hidden in a function body. 2 MB caps memory and disk per source. 10 s caps time. 5 redirects
# caps how far a chain of hops can wander. 200 characters is the floor below which a page is
# usually a login wall, an error page or a cookie banner, not something a quote can come from.
MAX_BYTES = 2 * 1024 * 1024
TIMEOUT_SECONDS = 10.0
MAX_REDIRECTS = 5
MIN_TEXT_CHARS = 200
MAX_URL_CHARS = 2048
MAX_TITLE_CHARS = 200
USER_AGENT = "research-harness/0.1"
ACCEPTED_TYPES = frozenset({"text/html", "text/plain", "application/pdf"})
REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})
DEFAULT_PORT = 443

# Concept: the shape of a resolver. Given a host name, return every address it resolves to as
# text. The real one asks the operating system. Tests pass a fake, so no test touches DNS.
Resolver = Callable[[str], list[str]]

# Concept: two arXiv id shapes. The new style is 4 digits, a dot, then 4 or 5 digits
# (2005.11401). The old style is an archive, optionally a dot and a subject, a slash, then 7
# digits (hep-th/9901001). Versions are not accepted here: the Source names the paper, and the
# edition is looked up from the manifest.
_NEW_ID = re.compile(r"^\d{4}\.\d{4,5}$")
_OLD_ID = re.compile(r"^[a-z-]+(\.[A-Za-z]{2})?/\d{7}$")

# Concept: names that mean "this machine" and must never be fetched, whatever DNS says. Checked
# before any lookup, so they are refused even on a machine where the name resolves oddly.
_LOCAL_NAMES = ("localhost",)


def register_paper(arxiv_id: str, data_dir: Path) -> Source:
    """Return a paper Source for an arXiv id already stored in the frozen or live manifest."""
    if not (_NEW_ID.match(arxiv_id) or _OLD_ID.match(arxiv_id)):
        raise SourceError(f"not an arXiv id: {arxiv_id!r} (expected e.g. 2005.11401)")

    # Concept: frozen first, then live. The frozen manifest is the evaluated corpus, so an id in
    # both places is reported as the frozen one. Each manifest is read with its own snapshot
    # name, so a mix-up between the two is refused by load_manifest.
    # Concept: the frozen snapshot name comes from ingestion/seeds.py, next to the frozen builder.
    frozen = load_manifest(data_dir / "corpus_manifest.json", SNAPSHOT_VERSION)
    entry = _latest_entry(frozen, arxiv_id)
    meta_dirs = [data_dir / "metadata"]
    if entry is None:
        live = load_manifest(live_manifest_path(data_dir), LIVE_SNAPSHOT_VERSION)
        entry = _latest_entry(live, arxiv_id)
        meta_dirs = [live_metadata_dir(data_dir)]
    if entry is None:
        raise SourceError(f"paper {arxiv_id} is not in the frozen or live corpus")

    title = _title_from_metadata(meta_dirs, entry.key, fallback=arxiv_id)
    return Source(
        id=f"paper:{arxiv_id}",
        kind="paper",
        title=title,
        url=f"https://arxiv.org/abs/{arxiv_id}",
        arxiv_id=arxiv_id,
        fetched_at=_now(),
    )


def check_public_url(url: str, resolver: Resolver | None = None) -> None:
    """Raise SourceError unless this URL is https, has no credentials, and points only to public
    addresses. Returns None when the URL is safe to fetch."""
    if len(url) > MAX_URL_CHARS:
        raise SourceError("URL is too long")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise SourceError("URL is malformed") from exc

    # Concept: scheme first. https means the bytes are encrypted and the name is checked against a
    # certificate. An http URL would let anything on the path read or change the page.
    if parts.scheme.lower() != "https":
        raise SourceError("only https URLs are allowed")
    # Concept: credentials in a URL are refused. user:pass@host sends a secret to a server the
    # model chose, and it can also hide the real host from a human reading the link.
    if parts.username is not None or parts.password is not None:
        raise SourceError("URLs with credentials are not allowed")
    if port not in (None, DEFAULT_PORT):
        raise SourceError("only the default https port is allowed")

    host = parts.hostname
    if not host:
        raise SourceError("URL has no host")
    host = host.lower()
    if host in _LOCAL_NAMES or host.endswith(".localhost"):
        raise SourceError("local host names are not allowed")

    # Concept: a literal IP in the URL needs no DNS. Check it directly. A name needs a lookup,
    # and every address the lookup returns is checked, not just the first one.
    addresses = _literal_ip(host)
    if addresses is None:
        addresses = _resolve(host, resolver or _system_resolver)
    for address in addresses:
        _require_public(address)


def register_web(
    url: str,
    data_dir: Path,
    *,
    transport: httpx.BaseTransport | None = None,
    resolver: Resolver | None = None,
) -> Source:
    """Fetch a public https page or PDF, snapshot its text, and return a web Source.

    The text is written to data_dir/web/<first 12 hex of sha256>.txt. The same text always gets
    the same id, so fetching an unchanged page again does not create a second source.
    """
    resolve = resolver or _system_resolver
    # Concept: one client, timeout and no automatic redirects. follow_redirects=False is the
    # important part: httpx would otherwise follow a redirect without asking our check, and
    # the first hop would be the only one ever validated.
    with httpx.Client(
        transport=transport,
        follow_redirects=False,
        timeout=TIMEOUT_SECONDS,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        final_url, media_type, charset, body = _fetch(client, url, resolve)

    title, text = _extract(media_type, charset, body, final_url)
    # Concept: the title is the page's own claim, so it is capped. The body is not a field of
    # anything we return; only the text digest and the path to the saved snapshot are kept.
    text = " ".join(text.split())
    if len(text) < MIN_TEXT_CHARS:
        raise SourceError(
            f"page has only {len(text)} characters of text; at least {MIN_TEXT_CHARS} are needed"
        )

    short, digest, rel_path = _write_snapshot(data_dir, text)
    log.info("web_snapshot_saved", id=f"web:{short}", chars=len(text))
    return Source(
        id=f"web:{short}",
        kind="web",
        title=title[:MAX_TITLE_CHARS] or _fallback_title(final_url),
        url=final_url,
        sha256=digest,
        snapshot_path=rel_path,
        fetched_at=_now(),
    )


# ---------------------------------------------------------------- fetching


def _fetch(client: httpx.Client, url: str, resolve: Resolver) -> tuple[str, str, str | None, bytes]:
    """Follow redirects by hand, checking every hop. Returns (final_url, type, charset, body)."""
    current = url
    # Concept: a bounded loop. Range is MAX_REDIRECTS + 1 requests: the first request plus up to
    # five redirects. A redirect loop therefore ends with an error instead of running forever.
    for hop in range(MAX_REDIRECTS + 1):
        check_public_url(current, resolve)
        try:
            with client.stream("GET", current) as response:
                if response.status_code in REDIRECT_CODES:
                    location = response.headers.get("location")
                    if not location:
                        raise SourceError("redirect without a Location header")
                    if hop == MAX_REDIRECTS:
                        raise SourceError(f"more than {MAX_REDIRECTS} redirects")
                    # Concept: urljoin resolves a relative Location against the current URL.
                    # The new target is then checked at the top of the loop, like any other URL.
                    current = urljoin(current, location)
                    continue
                if not 200 <= response.status_code < 300:
                    raise SourceError(f"server answered HTTP {response.status_code}")
                media_type, charset = _parse_content_type(response.headers.get("content-type"))
                if media_type not in ACCEPTED_TYPES:
                    raise SourceError(f"content type {media_type or 'missing'} is not accepted")
                body = _read_capped(response)
                return current, media_type, charset, body
        except httpx.HTTPError as exc:
            # Concept: network errors are re-raised as SourceError, so callers handle one type.
            # The original message is dropped on purpose: it can contain request details.
            raise SourceError(f"fetch failed: {type(exc).__name__}") from exc
    # Not reached: the loop always returns or raises. This line keeps the type checker satisfied.
    raise SourceError(f"more than {MAX_REDIRECTS} redirects")


def _read_capped(response: httpx.Response) -> bytes:
    """Read the body, stopping as soon as it passes MAX_BYTES."""
    declared = response.headers.get("content-length")
    # Concept: trust the header only to refuse early. A server can lie about its length, so the
    # real check is the running total below, which counts the bytes actually received.
    if declared and declared.isdigit() and int(declared) > MAX_BYTES:
        raise SourceError("page is larger than 2 MB")
    chunks: list[bytes] = []
    total = 0
    # Concept: streaming. iter_bytes yields the decoded body piece by piece, so a huge or
    # compressed-bomb response is cut off after at most one extra chunk, not read whole.
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > MAX_BYTES:
            raise SourceError("page is larger than 2 MB")
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_content_type(header: str | None) -> tuple[str, str | None]:
    """Split 'text/html; charset=utf-8' into ('text/html', 'utf-8')."""
    if not header:
        return "", None
    parts = [p.strip() for p in header.split(";")]
    media = parts[0].lower()
    charset = None
    for param in parts[1:]:
        if param.lower().startswith("charset="):
            charset = param.split("=", 1)[1].strip().strip('"') or None
    return media, charset


# ---------------------------------------------------------------- extracting text


def _extract(media_type: str, charset: str | None, body: bytes, url: str) -> tuple[str, str]:
    """Return (title, visible text) for the accepted media types."""
    if media_type == "application/pdf":
        return _pdf_text(body, url)
    decoded = _decode(body, charset)
    if media_type == "text/html":
        return _html_text(decoded)
    # Plain text has no title; the URL names it instead.
    return "", decoded


def _decode(body: bytes, charset: str | None) -> str:
    # Concept: a wrong charset label must not kill the fetch. errors="replace" puts a placeholder
    # where a byte cannot be read, and an unknown label falls back to utf-8.
    try:
        return body.decode(charset or "utf-8", errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def _html_text(markup: str) -> tuple[str, str]:
    parser = _VisibleText()
    parser.feed(markup)
    parser.close()
    title = " ".join("".join(parser.title_parts).split())
    return title, "".join(parser.text_parts)


class _VisibleText(HTMLParser):
    """Collect the <title> and the visible text, leaving out script, style and noscript."""

    # Concept: an event parser. HTMLParser calls our methods as it meets each tag and each run of
    # text, and never builds a tree. That is enough here and it is cheap on a 2 MB page.
    _SKIP = frozenset({"script", "style", "noscript"})

    def __init__(self) -> None:
        # convert_charrefs=True turns entities like &amp; into characters before handle_data.
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            # Concept: a depth counter, not a flag. Nested or repeated skipped tags stay skipped
            # until every one of them has closed.
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif self._skip_depth == 0:
            self.text_parts.append(data)


def _pdf_text(body: bytes, url: str) -> tuple[str, str]:
    """Extract the text of every page in reading order. The title comes from PDF metadata only,
    never from the first line of the body, so no page text is ever used as a title."""
    try:
        # Concept: stream=, not a file. The bytes are already in memory and were checked to be at
        # most 2 MB, so nothing is written to disk to be parsed.
        with pymupdf.open(stream=body, filetype="pdf") as doc:
            meta_title = str((doc.metadata or {}).get("title") or "").strip()
            pages = [str(page.get_text("text", sort=True)) for page in doc]
    except Exception as exc:  # noqa: BLE001 - a malformed PDF can raise several error types
        raise SourceError("could not read the PDF") from exc
    return meta_title or _fallback_title(url), "\n".join(pages)


# ---------------------------------------------------------------- addresses


def _literal_ip(host: str) -> list[str] | None:
    """If the host is an IP literal, return it as a one-item list; otherwise None."""
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return None
    return [host]


def _resolve(host: str, resolve: Resolver) -> list[str]:
    try:
        addresses = resolve(host)
    except SourceError:
        raise
    except Exception as exc:  # noqa: BLE001 - any resolver failure means "cannot prove public"
        raise SourceError(f"cannot resolve host {host!r}") from exc
    if not addresses:
        raise SourceError(f"host {host!r} resolves to no address")
    return addresses


def _system_resolver(host: str) -> list[str]:
    """Ask the operating system for every address of a host name."""
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SourceError(f"cannot resolve host {host!r}") from exc
    # Concept: getaddrinfo returns one entry per address per socket type. A set removes the
    # repeats, and the sorted list keeps the order stable for tests and logs.
    return sorted({str(info[4][0]) for info in infos})


def _require_public(address: str) -> None:
    """Raise SourceError unless this one address is a public, globally routable address."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError as exc:
        raise SourceError("resolver returned something that is not an address") from exc

    # Concept: IPv4-mapped IPv6. ::ffff:10.0.0.1 is the IPv4 address 10.0.0.1 written in IPv6
    # form. A socket can use it to reach that IPv4 host, so the check must look at the IPv4
    # part. Without this unwrap, the IPv6 form would slip past the IPv4 rules.
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    # Concept: "public" is checked two ways. The named flags say what is wrong, for the error
    # message. is_global is the catch-all: it also refuses ranges the named flags miss, such as
    # carrier-grade NAT (100.64.0.0/10) and documentation ranges.
    if (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        raise SourceError("host resolves to a non-public address")


# ---------------------------------------------------------------- snapshots and ids


def _write_snapshot(data_dir: Path, text: str) -> tuple[str, str, str]:
    """Save the text under its hash. Returns (12-char id part, full sha256, path under data_dir)."""
    raw = text.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    short = digest[:12]
    rel_path = f"web/{short}.txt"
    dest = data_dir / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Concept: atomic write, as in the downloader. Write a .part file and rename it, so a crash
    # never leaves a half-written snapshot under its final name. Rewriting the same text is
    # harmless, so a repeat fetch simply replaces the file with identical bytes.
    part = dest.parent / (dest.name + ".part")
    try:
        part.write_bytes(raw)
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return short, digest, rel_path


def _latest_entry(manifest: CorpusManifest, arxiv_id: str) -> ManifestEntry | None:
    """The newest stored edition of an arXiv id, or None if it has none."""
    matches = [e for e in manifest.entries.values() if e.arxiv_id == arxiv_id]
    if not matches:
        return None
    # Concept: editions are numbered. The highest version is the one a reader means by "the paper".
    return max(matches, key=lambda e: e.arxiv_version)


def _title_from_metadata(meta_dirs: list[Path], key: str, fallback: str) -> str:
    """Read the title from a stored metadata file, or return the fallback if there is none."""
    for meta_dir in meta_dirs:
        path = meta_dir / f"{key}.json"
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return fallback
        title = data.get("title") if isinstance(data, dict) else None
        if isinstance(title, str) and title.strip():
            return title.strip()[:MAX_TITLE_CHARS]
    return fallback


def _fallback_title(url: str) -> str:
    """A readable stand-in title when the page has none: host plus path."""
    parts = urlsplit(url)
    return f"{parts.netloc}{parts.path}"[:MAX_TITLE_CHARS] or url[:MAX_TITLE_CHARS]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
