"""Citation verifier: re-checks every piece of evidence against the chunk it claims to come from.

What: for one Evidence record, look up the chunk it names, then check the identity fields,
the quote, and both hashes against the chunk and the corpus manifest. It returns a
CitationCheck that lists every failure by short code. Why: this is the guard that makes
"every citation is checkable" true. An answer step can be wrong or can invent a quote, so
a citation is only trusted when a machine can re-derive it from the stored chunk text and
the stored PDF fingerprint. How it fits: the loop builds an EvidencePack; this module
verifies each Evidence in it, and load_chunks_by_id() supplies the chunk lookup table
from the frozen corpus on disk.

Why hashes and not just text: a quote that matches the text is not enough. Chunk text
can be edited on disk (by a re-parse or by hand), and a PDF can be swapped for another
edition with the same arXiv id. The chunk_content_hash proves the quote came from the
exact chunk text we stored; the pdf_sha256 proves that chunk came from the exact PDF bytes
recorded in the manifest (ADR 001). Checking both the evidence and the chunk means a
mismatch on either side is caught, even when the text looks right.
"""

import hashlib
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from research_agent.evals.quote_check import _contains, normalize
from research_agent.ingestion.build_chunks import load_chunks
from research_agent.provenance.corpus_manifest import CorpusManifest
from research_agent.schemas import Chunk, Evidence, EvidencePack


# Concept: a frozen result. A check is a record of what was verified at one moment, so
# like Paper and ManifestEntry it must not be changed after it is made.
class CitationCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    valid: bool
    # Short, stable codes (not free text) so reports and tests can count them exactly.
    # Empty when valid. A check collects every failure rather than stopping at the first.
    failures: list[str]


def _sha256_text(text: str) -> str:
    # Concept: content hash. SHA-256 of the UTF-8 bytes of the text. The same function
    # build_chunks uses to write Chunk.content_hash, so the two can be compared directly.
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_evidence(
    evidence: Evidence,
    chunks_by_id: dict[str, Chunk],
    manifest: CorpusManifest,
) -> CitationCheck:
    """Check one Evidence record against its chunk and the manifest. Collects all failures."""
    chunk = chunks_by_id.get(evidence.chunk_id)
    # Concept: fail fast only where later checks are impossible. Without the chunk there
    # is nothing to compare the quote or hashes with, so we stop here.
    if chunk is None:
        return CitationCheck(chunk_id=evidence.chunk_id, valid=False, failures=["chunk_missing"])

    failures: list[str] = []

    # Identity: the evidence must name the same paper edition and page as the chunk.
    # A page mismatch would send a reader to the wrong place in the PDF.
    if (
        evidence.arxiv_id != chunk.arxiv_id
        or evidence.arxiv_version != chunk.arxiv_version
        or evidence.page != chunk.page
    ):
        failures.append("identity_mismatch")

    # Quote: the quote must be a span of the chunk text. We use the same normalization as
    # the gold-set checker (NFKC, lowercase, curly quotes, line-break hyphens, whitespace),
    # so a correct quote copied from a PDF still matches, and _contains also forgives
    # hyphen differences. An empty quote is never evidence: "" is a substring of everything.
    normalized_quote = normalize(evidence.quote)
    if not normalized_quote or not _contains(normalize(chunk.text), normalized_quote):
        failures.append("quote_not_in_chunk")

    # Chunk hash: two independent comparisons. The evidence must agree with the text we
    # hash now (catches edited chunk text), and with the hash stored on the chunk (catches
    # a chunk whose stored hash no longer describes its text). Either one failing is a fault.
    text_hash = _sha256_text(chunk.text)
    cited = evidence.chunk_content_hash
    if cited != text_hash or cited != chunk.content_hash:
        failures.append("chunk_hash_mismatch")

    # PDF hash: the chunk and the evidence must both name the PDF the manifest records for
    # this edition. Concept: the manifest is the receipt; comparing against it is what ties
    # the citation to the frozen corpus, not just to whatever file the chunk file says.
    manifest_key = f"{evidence.arxiv_id}v{evidence.arxiv_version}"
    entry = manifest.get(manifest_key)
    if entry is None:
        # A citation to a paper outside the frozen snapshot cannot be defended.
        failures.append("pdf_not_in_manifest")
        pdf_mismatch = evidence.pdf_sha256 != chunk.pdf_sha256
    else:
        pdf_mismatch = (
            evidence.pdf_sha256 != chunk.pdf_sha256 or evidence.pdf_sha256 != entry.pdf_sha256
        )
    if pdf_mismatch:
        failures.append("pdf_hash_mismatch")

    return CitationCheck(
        chunk_id=evidence.chunk_id,
        valid=not failures,
        failures=failures,
    )


def verify_pack(
    pack: EvidencePack,
    chunks_by_id: dict[str, Chunk],
    manifest: CorpusManifest,
) -> list[CitationCheck]:
    """Verify every Evidence in a pack, in the same order as the pack."""
    return [verify_evidence(e, chunks_by_id, manifest) for e in pack.evidence]


def load_chunks_by_id(data_dir: Path, manifest: CorpusManifest) -> dict[str, Chunk]:
    """Read every manifest paper's chunks and index them by chunk_id."""
    # Concept: a lookup table. Verification asks "which chunk has this id?" many times,
    # so one dict built up front is cheaper than scanning lists for each citation.
    # Papers are read in sorted key order, so the result does not depend on dict order.
    by_id: dict[str, Chunk] = {}
    for key in sorted(manifest.entries):
        for chunk in load_chunks(data_dir, key):
            by_id[chunk.chunk_id] = chunk
    return by_id
