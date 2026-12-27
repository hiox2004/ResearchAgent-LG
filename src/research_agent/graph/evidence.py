"""Turn the graph's kept passages into an EvidencePack of checkable claims.

What: `build_evidence_pack` takes the passages the grader kept, looks up each one's full
chunk, and writes one `Evidence` record per passage. Each record holds a short quote, the
ids and hashes that tie the quote to a chunk text and a PDF file, and the paper's date and
URL from the corpus manifest. Why: an answer is only as trustworthy as its evidence. If the
evidence is a checkable claim (this exact text, from this chunk, from this PDF), anyone can
re-verify it later without trusting the model that wrote the answer. How it fits: the loop
(build.py / nodes.py) returns `kept`, the chunk store supplies `chunks_by_id`, the manifest
supplies paper facts, and the citation verifier re-checks every record this module makes.

Concept: an evidence record is a CLAIM. "Chunk X on page 3 says '...'" can be checked by
looking up chunk X, comparing its hash, and searching for the quote. A paraphrase cannot be
checked that way, so the quote is never written by a model. It is always an exact slice of
the chunk text, chosen by rules: no LLM is involved, so the result is the same on every run.
"""

import re
from collections.abc import Callable

from research_agent.evals.retriever import RetrievedItem
from research_agent.provenance.corpus_manifest import CorpusManifest
from research_agent.schemas import Chunk, Evidence, EvidencePack

# Concept: stopwords are words so common they say nothing about what a passage is about
# ("the", "is", "of"). Ignoring them stops a sentence from scoring high just because it
# contains "the". This list is deliberately small; it is not a full linguistic resource.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
        "for", "from", "how", "in", "into", "is", "it", "its", "of", "on", "or", "that",
        "the", "their", "this", "to", "was", "what", "when", "where", "which", "who",
        "why", "with", "without",
    }
)  # fmt: skip

# Concept: a sentence is a span of text that starts at a non-space character and runs to
# a ".", "!" or "?" followed by whitespace or the end of the text (or to the end itself).
# Using re.finditer returns exact positions in the original string, so every sentence is
# a real slice of the chunk, never a reconstructed copy.
_SENTENCE = re.compile(r"\S.*?(?:[.!?]+(?=\s|\Z)|\Z)", re.DOTALL)
_WORD = re.compile(r"[a-z0-9]+")


def _question_terms(question: str) -> set[str]:
    """Lowercase words of the question, with stopwords removed."""
    return {w for w in _WORD.findall(question.lower()) if w not in STOPWORDS}


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) offsets of each sentence, so text[start:end] is the sentence."""
    return [(m.start(), m.end()) for m in _SENTENCE.finditer(text)]


def select_quote(
    text: str,
    question: str,
    max_quote_chars: int = 300,
    accept: Callable[[str], bool] | None = None,
) -> str:
    """Pick the run of consecutive sentences, at most max_quote_chars long, that best matches.

    Why: a passage can be long, but the reader needs the part that answers the question.
    Rule: score every run of consecutive whole sentences by how many distinct question words
    it contains, keep the best (earliest wins ties). If no run shares a word with the
    question, fall back to the chunk start, which is the natural reading order.
    The result is always text[start:end] for some offsets, so it can be found verbatim.

    `accept` (optional) is a page check: it takes a candidate quote and says whether the quote is
    really on the paper's PDF page. When given, the best-scoring candidate that passes is
    returned, so the server does not hand out a quote that its own gate would later reject. If
    no candidate passes, the unchecked best pick is returned as before (the gate will still
    reject it later, honestly).
    """
    spans = _sentence_spans(text)
    if not spans:
        return ""
    terms = _question_terms(question)
    if accept is not None:
        checked = _first_accepted(text, spans, terms, max_quote_chars, accept)
        if checked is not None:
            return checked

    best_start, best_end = spans[0][0], spans[0][1]
    best_score = 0
    # Concept: a sliding search. For each first sentence i we grow the run to the right for
    # as long as the slice stays within the length limit, so every run is considered.
    for i, (start, _) in enumerate(spans):
        for _, sent_end in spans[i:]:
            if sent_end - start > max_quote_chars:
                break
            window = text[start:sent_end]
            # Score = number of distinct question words present in this window.
            score = len(terms & set(_WORD.findall(window.lower())))
            # Ties go to the shorter run, so the quote does not pad a good sentence with
            # unrelated neighbours. Among equal shorter runs the earliest one wins.
            better = score > best_score or (
                score == best_score and score > 0 and (sent_end - start) < (best_end - best_start)
            )
            if better:
                best_score, best_start, best_end = score, start, sent_end
    if best_score == 0:
        # Fallback: no sentence overlaps the question. Take the chunk start, cut to the limit
        # if the first sentence alone is too long. Cutting is still an exact slice of text.
        first_start = spans[0][0]
        last_end = first_start
        for _, sent_end in spans:
            if sent_end - first_start > max_quote_chars:
                break
            last_end = sent_end
        if last_end == first_start:
            last_end = min(len(text), first_start + max_quote_chars)
        return text[first_start:last_end]
    return text[best_start:best_end]


def _first_accepted(
    text: str,
    spans: list[tuple[int, int]],
    terms: set[str],
    max_quote_chars: int,
    accept: Callable[[str], bool],
) -> str | None:
    """Best run (question-word score, then shorter, then earlier) that passes `accept`."""
    # Concept: rank every run of whole sentences, then walk down the ranking until the page check
    # says yes. With no question words (score 0) the ranking prefers longer runs from the chunk
    # start, which matches the old fallback, then falls back to later text.
    candidates: list[tuple[int, int, int, int]] = []  # (-score, length_key, start, end)
    for i, (start, _) in enumerate(spans):
        for _, sent_end in spans[i:]:
            if sent_end - start > max_quote_chars:
                break
            window = text[start:sent_end]
            score = len(terms & set(_WORD.findall(window.lower())))
            length_key = (sent_end - start) if score > 0 else -(sent_end - start)
            candidates.append((-score, length_key, start, sent_end))
    candidates.sort()
    for _, _, start, end in candidates:
        quote = text[start:end]
        if accept(quote):
            return quote
    return None


def build_evidence_pack(
    request_id: str,
    question: str,
    kept: list[RetrievedItem],
    chunks_by_id: dict[str, Chunk],
    manifest: CorpusManifest,
    max_quote_chars: int = 300,
    quote_ok: Callable[[str, int, str], bool] | None = None,
) -> EvidencePack:
    """Build one Evidence per kept item whose chunk is known, in the same order as `kept`.

    Items with no chunk_id, or a chunk_id missing from chunks_by_id, are skipped silently:
    they cannot be verified, so they must not become evidence. Paper facts (published date,
    URL) come from the manifest entry for the chunk's edition; if that entry is missing they
    stay empty, and the record is still valid because those fields are informational.
    """
    evidence: list[Evidence] = []
    for item in kept:
        if not item.chunk_id:
            continue
        chunk = chunks_by_id.get(item.chunk_id)
        if chunk is None:
            continue

        # Concept: the manifest is keyed by edition ("2005.11401v4"), built from the chunk's own
        # fields, so the paper facts always describe the same PDF the quote came from.
        key = f"{chunk.arxiv_id}v{chunk.arxiv_version}"
        entry = manifest.get(key)
        published = entry.published.date().isoformat() if entry is not None else ""
        url = f"https://arxiv.org/abs/{key}" if entry is not None else ""

        evidence.append(
            Evidence(
                chunk_id=chunk.chunk_id,
                arxiv_id=chunk.arxiv_id,
                arxiv_version=chunk.arxiv_version,
                page=chunk.page,
                section=chunk.section,
                # The quote is copied from chunk.text, never generated. See select_quote().
                quote=select_quote(
                    chunk.text,
                    question,
                    max_quote_chars,
                    accept=(
                        None
                        if quote_ok is None
                        else lambda q, c=chunk: quote_ok(c.arxiv_id, c.page, q)
                    ),
                ),
                chunk_content_hash=chunk.content_hash,
                pdf_sha256=chunk.pdf_sha256,
                source_type=chunk.source_type,
                url=url,
                published=published,
            )
        )
    return EvidencePack(request_id=request_id, question=question, evidence=evidence)
