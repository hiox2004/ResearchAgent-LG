# ADR 001: Frozen eval corpus and live corpus

## Status

Accepted, 2026-12-19.

## Context

AI and ML move fast, so any corpus of papers goes stale. Staleness comes in three kinds:

1. **Missing papers.** New work appears every week and the corpus does not have it.
2. **Superseded claims.** An old paper was correct when written, but later work showed a better method or a corrected result.
3. **Changed PDFs.** The same arXiv ID gets new versions (v1, v2, ...) that can change text, figures and numbers.

The project needs two things that pull in opposite directions. Evals need a stable corpus, because a metric is only meaningful if the input stays the same. Usefulness needs a growing corpus, because a question about last month's paper should be answerable.

If the corpus changes under the eval set, we cannot tell whether a metric change came from a code change or from a data change. Every results table would be unreliable.

## Decision

Split the corpus into two parts.

**Frozen eval corpus**

- About 100 papers, chosen once.
- Identified by a manifest hash and a version string (for example `eval-snapshot-v1`).
- Used only for gold questions and the results table.
- Never modified. A change to its contents requires a new snapshot version, with its own manifest and its own results table.

**Live corpus**

- Holds Phase 12 additions (scheduled arXiv, Hugging Face daily papers, lab blogs) and papers ingested on demand.
- Stored in a separate collection, or tagged as "added after snapshot v1".
- Never used to score the frozen gold set.

**Provenance fields on every paper**

- Every `Paper` record stores `published` (date), `arxiv_version` and `pdf_sha256` (the PDF content hash).
- The corpus manifest records the same fields.
- A paper that gets a new arXiv version becomes a **new manifest entry**. It is never silently overwritten.

**Recency at answer time**

- Evidence packs pass `published` to the client, so the answering model and the user can judge how recent a source is.
- The system surfaces dates. It does not claim to detect contradictions between papers.

## Consequences

- **Honest results.** Every metric is tied to a named snapshot, so runs stay comparable over time.
- **More bookkeeping.** Two collections, manifests with versions, and a rule for new arXiv versions. This is cheap if done now and costly to retrofit.
- **The frozen set favors landmark papers.** Well-understood, older papers are easier to write verifiable gold questions for. The eval will say less about the very latest work.
- **Freshness is handled elsewhere.** Phase 12 ingestion and the external-search fallback cover new papers. Their quality is measured separately, not through the frozen set.

## Alternatives considered

- **A single living corpus.** Rejected. Metrics would drift with the data, and we could not separate code effects from data effects.
- **Re-snapshot every month.** Rejected for now. Each snapshot breaks run comparability with the previous one. We may revisit this if the frozen set becomes clearly out of date, and a new snapshot would then be a deliberate, versioned step.
- **Only fetch fresh papers.** Rejected. Gold questions need a fixed, hand-verified source passage. Papers that change or are still being digested make that hard to write and check.
