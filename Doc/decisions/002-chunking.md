# ADR 002: Parsing and chunking choices

## Status

Accepted, 2026-12-19 (parser `parse-1`, chunker `chunk-1`). Amended 2026-12: chunker
`chunk-2` fixes the appendix-loss weakness; see "Appendix loss, fixed in chunk-2" below.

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
- Reference lists are dropped after a "References" or "Bibliography" heading, because
  bibliographies match many queries and answer none. The drop ends at a heading that
  resumes content (chunk-2): a heading starting "Appendix", a lettered section ("A.1
  Details", "A Additional results", "B. Prompt templates"), or "Limitations", "Ethics",
  "Broader Impact", "Supplementary". Any heading containing a comma never resumes, so
  bibliography lines such as "A. Vaswani, N. Shazeer" stay dropped.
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

## Appendix loss, fixed in chunk-2 (2026-12)

Weakness found by the gold-v2 audit: under `chunk-1`, everything after a "References" heading
was dropped until a heading starting with "Appendix". Most papers label appendices "A ...",
"B ..." and so on, and some place Limitations after the bibliography, so that text was
missing from the index.

`chunk-2` ends the reference state at a resuming heading (see the rule bullet above). An audit
over the 100 papers of eval-snapshot-v1 found:

- 53 papers regained content, about 770,000 of the 1,852,085 characters that `chunk-1` dropped.
- 1,078,412 characters are still dropped. They are genuine reference lists.
- Every resumed heading was a real appendix or limitations heading. Examples:
  `2005.11401v4 A Implementation Details`, `2608.11788v1 Limitations`,
  `2201.11903v6 A Frequently Asked Questions`.

**Consequence for measurement.** Because chunk text changed, every retrieval number changes.
Results are re-measured under `chunk-2` and recorded as a new row in the results ledger. The
`chunk-1` numbers stay in the ledger as historical, and they are not comparable to `chunk-2`
rows. `CHUNKER_VERSION` is `chunk-2`, which forces a rebuild and a new vector collection.

**Remaining risk.** A bibliography line that the parser marks as a bold heading and that looks
like an appendix heading would end the reference state early, so noise after it would enter
the index. The comma rule covers most reference-entry shapes, but not every one. If retrieval
shows bibliography text in a chunk, check that chunk's section name first.

## Alternatives considered

- **Fixed-size windows with no structure:** simpler, but mixes sections and loses exact
  headings for citations.
- **Docling or Unstructured:** better tables, much heavier, and a harder test to set up.
  Worth comparing in a later ablation if table questions turn out to matter.
- **Chunks spanning pages:** fewer fragments, but the cited page would be ambiguous.
