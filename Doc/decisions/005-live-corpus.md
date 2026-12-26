# ADR 005: Live corpus for recent papers

## Status

Accepted, 2026-12-23.

## Context

ADR 001 splits the corpus in two. The frozen eval corpus (`eval-snapshot-v1`) never changes,
so metrics stay comparable. The live corpus holds papers added after the snapshot. This ADR
records how the live corpus is built, and what it means for eval validity.

## Decision

**Separate storage.** The live corpus lives under `data/live/`:

- `data/live/corpus_manifest.json` with `snapshot_version` set to `live`.
- `data/live/pdfs/` for the PDFs, named by edition key (for example `2612.00001v1.pdf`).
- `data/live/metadata/` for one JSON file per paper, so titles can be read without arXiv.

The code never reads or writes `data/corpus_manifest.json` from the live path. `load_manifest()`
also refuses a file whose snapshot name differs from the one requested, so a mix-up fails loudly.

**Feed.** `research_agent.live.feed` asks arXiv for papers in the given categories (default
`cs.CL cs.IR cs.LG`) and keeps those whose latest version was updated within the look-back
window (default 7 days). It skips any edition already in the live manifest. A new arXiv version
of a stored paper has a new key, so it becomes a new entry, as ADR 001 requires. Each new paper
is downloaded through the existing downloader. A failure is recorded and the run continues. The
manifest is saved after each paper, and the run pauses between downloads (3 s, the arXiv rule).
Re-running adds nothing when nothing is new.

**Digest.** `research_agent.live.digest.weekly_digest` returns entries published or fetched since
a date, optionally filtered by a keyword in the title or query. It returns plain dicts and calls
no LLM.

**`source_type`.** Every live entry and every `Paper` carries `source_type`, set to `"paper"` for
now. The field is already in `ManifestEntry` and `Paper` (ADR 002 and the Phase 12 plan), so the
future source types need no migration.

## What "frozen" and "live" mean for eval validity

- Gold questions and the results table use the frozen corpus only. Live papers are never a
  retrieval target for those scores.
- A live paper can be cited in an answer, but the eval does not count it. If a live paper is ever
  used in a metric, that metric must name the live snapshot (its `content_hash`) and must not be
  compared with frozen results.
- The live corpus has no fixed contents. Its `content_hash` changes with every addition, so a
  live-based number is only reproducible if the hash is recorded with it.

## Known limits

- The first version sorted arXiv results by relevance and applied the date window afterwards, so a
  7-day window over 10 results found 0 recent papers (seen in the first dry run on 2026-12-26). Fixed:
  `ArxivClient.search(..., sort_by="updated")` sorts by last-updated date, newest first, and the feed
  uses it. A window can still miss papers if more than `--max-results` were updated in it.
- Live papers are indexed by `scripts/index_live.py` into their own collection
  (`live__<embedder>__<chunker>`) and searched through `search_live` / `POST /search/live`, never
  through `search_papers`. A server that already built the live service must be restarted to see
  papers indexed later. There is no eval for retrieval quality on live papers.
- The digest reads the metadata files written by the feed. Papers stored without metadata show an
  empty title.

## Future work (not built)

- Hugging Face daily papers as a source (`source_type` `"hf-daily"`).
- Lab and company blogs (`"blog"`).
- GitHub issues and release notes (`"github-issue"`, `"release-note"`).

None of these are implemented. This ADR only leaves room for them.

## Alternatives considered

- **Put live papers in the frozen manifest with a flag.** Rejected. A flag is easy to forget, and a
  metric could pick up a live paper by accident. A separate file makes the separation structural.
- **Store live papers in the same Qdrant collection, tagged.** Deferred. Retrieval over the live
  corpus is a later step, and the tag can be added then without changing this storage.
