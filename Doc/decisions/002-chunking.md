# ADR 002: Parsing and chunking choices

## Status

Accepted, 2026-12-19. Parser `parse-1`, chunker `chunk-1`.

## Context

Retrieval quality is capped by what parsing and chunking keep. A retriever cannot find an
answer that was lost or smeared across unrelated text before indexing. The gold answers
are `(paper, page, quote)`, so a chunk's page must be exact.

## Decision

**Parser (`parse-1`, PyMuPDF).** Read text blocks with `sort=True` so two-column pages come
out in reading order. Take the document's body font size as the size carrying the most
characters. Drop blocks under 0.8x body size (figure labels). A block is a heading when it
is at most 2 lines and 100 characters, does not end in a period, and is bold, at least 1.15x
body size, or short all-caps. A lone section number merges into the heading that follows.

**Chunker (`chunk-1`).**
- A chunk never spans two pages, so `page` is exact.
- A heading is stored as the chunk's `section`, not inside its text.
- Whole blocks are packed up to 1500 characters; a longer block is split at sentence ends,
  then at the last space before the limit.
- Pieces within one page and section overlap by about 200 characters, starting on a word
  boundary, so an answer that straddles a cut is whole in at least one chunk.
- Reference lists are dropped until an appendix heading, because bibliographies match many
  queries and answer none.
- Chunks under 40 characters are dropped.
- Every chunk records `content_hash`, `pdf_sha256`, `parser_version` and `chunker_version`.
  Rebuilds are skipped only when all three still match.

## What we measured (eval-snapshot-v1, 100 papers)

- 4,663 chunks. Median 1,000 characters, 10th percentile 304, 90th percentile 1,480,
  longest 1,700 (limit plus overlap). Median 40 chunks per paper, range 16 to 243.
- 278 chunks (6%) are under 200 characters. They are the tails of sections and short lists.
- **Gold coverage: 34 of 34 gold quotes (100%) are contained in a chunk on their exact page.**
  This is the check that parsing and chunking did not destroy any known answer.
- Re-running the build skips all 100 papers and changes nothing.
- Parse inspection flagged 11 of 100 papers: 8 with empty pages (mostly figure-only pages),
  3 with few headings, 1 heading flood. No scans, no low-text papers.

## Known limits (accepted, not fixed)

- Some papers lack real section structure in the font data. ReAct (2210.03629) yields 2
  headings in 33 pages, so its `section` field is coarse.
- Bold author lines, the rotated arXiv stamp and a few figure labels are treated as
  headings. They add noise to `section` but not to retrieval text.
- The short all-caps rule was added because Self-RAG (2310.11511) sets its titles in
  regular-weight caps at 9.6 pt; strict rules found 7 headings, the extra rule finds 39.
- Tables and equations are read as ordinary text, so numbers in tables can be split from
  their labels. The gold set has few table questions, so this is not yet measured.

## Consequences

Changing the parser or chunker means bumping its version, which forces a clean rebuild and,
in Phase 4, a new vector collection (its name includes the chunker version). Gold coverage
must be re-run after any such change.

## Known weakness found by the gold-v2 audit (not yet fixed)

Everything after a "References" heading is dropped until a heading that starts with the word
"Appendix". Most papers label appendices "A ...", "B ..." and so on, so their appendix text
is missing from the index. A section placed after the references (one paper's Limitations
section) is lost too. Effect: questions about appendix content cannot be answered by this
index, and gold-v2 deliberately contains none. Fix when it matters: end the references state
at the next heading that looks like a lettered or numbered section, then bump
`CHUNKER_VERSION` (forces a rebuild and a new vector collection) and re-run gold coverage.
Not done now, because changing the chunker changes every number in the results ledger.

## Alternatives considered

- **Fixed-size windows with no structure:** simpler, but mixes sections and loses exact
  headings for citations.
- **Docling or Unstructured:** better tables, much heavier, and a harder test to set up.
  Worth comparing in a later ablation if table questions turn out to matter.
- **Chunks spanning pages:** fewer fragments, but the cited page would be ambiguous.
