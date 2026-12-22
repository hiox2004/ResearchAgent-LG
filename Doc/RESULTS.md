# Results ledger

Every number here comes from a run folder or report committed in this repo, so any row can be re-checked. Where a result is weak or unproven, it says so. Read the "What this does not show" notes before quoting anything.

**Setup common to every row:** frozen corpus `eval-snapshot-v1` (100 papers, manifest hash `ea9fecb2...`), gold set `gold-v1` (33 questions, 34 expected passages), k=5, passage level (right paper + right page + chunk covers >= 50% of the quote). 95% intervals are seeded bootstraps over questions.

## 1. How far to trust the ruler (gold set and metrics)

| Check | Result | Where |
|---|---|---|
| Oracle retriever (cheats from gold) | 1.0 on every metric and level | Phase 2 checkpoint |
| Empty retriever | 0.0 on every metric | Phase 2 checkpoint |
| Random retriever floor | 0.061 paper level, 0.0 page level | Phase 2 checkpoint |
| Gold quotes found verbatim on the cited PDF page | 100% of kept questions (mechanical check, hyphen/ligature tolerant) | `evals/quote_check.py` |
| Independent blind review (second agent saw only question + passage) | 36 drafts reviewed: 33 yes, 3 partly (qd06, qd08, qf08, dropped); 33 kept | `evals/gold/review_g.jsonl` |
| Gold quotes land inside a chunk on their own page | 34 of 34 | `scripts/check_chunk_coverage.py` |
| Graph plumbing control (loop wrapper, grader off) vs plain hybrid + rerank | identical: 0.894 / 0.663 / 0.717 | section 3 |

Limits: the gold set was agent-drafted and not human-reviewed (recorded as `review_status` in every run manifest). 33 questions is small: intervals are wide, so compare rows against each other and do not trust absolute values. Paper-level scores (~0.95) are inflated because many questions name the paper; passage level is the honest number.

## 2. Retrieval ablation (Phase 4-5)

| Retriever | recall@5 [95% CI] | MRR | nDCG |
|---|---|---|---|
| Vector (bge-small-en-v1.5) | 0.621 [0.45, 0.79] | 0.431 | 0.471 |
| Vector + BGE query instruction | 0.682 [0.53, 0.85] | 0.466 | 0.512 |
| BM25 | 0.773 [0.62, 0.91] | 0.519 | 0.579 |
| Hybrid (BM25 + vector, RRF) | 0.773 [0.62, 0.91] | 0.596 | 0.638 |
| Vector + rerank | 0.833 [0.70, 0.94] | 0.657 | 0.698 |
| **Hybrid + rerank** | **0.894 [0.79, 0.99]** | 0.663 | 0.717 |

Paired comparisons (same questions, bootstrap of per-question differences):

| Change | recall@5 diff [95% CI] | Verdict |
|---|---|---|
| Vector to BM25 | +0.15 [0.00, +0.30] | not significant |
| Vector to hybrid | +0.15 [+0.06, +0.27] | significant (recall, MRR, nDCG) |
| BM25 to hybrid | +0.00 [-0.15, +0.15] | not significant: fusion adds nothing provable over BM25 alone here |
| Hybrid to hybrid + rerank | +0.12 [+0.03, +0.24] | significant for recall only |
| Vector to hybrid + rerank | +0.27 [+0.12, +0.42] | significant on all three metrics |

Observations that make this defensible:
- The unpaired intervals overlap, so the claim rests on the paired test, and it says so.
- Lexical search (BM25) beat dense search on this corpus. Papers are full of exact terms and names, so keyword matching is strong. This is a measured finding, not an assumption.
- Reranking is the largest single gain. Fusion helped over vector but was not shown to help over BM25.
- The BGE query-instruction experiment was inconclusive (+0.06 recall, interval includes 0), so it stays off by default.
- A Haiku agent's claim that the embedding library applies the instruction automatically was wrong: measured `query_embed == passage_embed`. Caught by measuring, and fixed with an explicit option.

## 3. Retrieve-and-verify loop (Phase 6)

Graph: retrieve -> grade each candidate with a local LLM -> if fewer than 2 pass, rewrite the query and retry (max 2 rewrites) -> return up to 5 kept; if everything is rejected after the last round, fall back to plain top-5. Wrapped around the best retriever (hybrid + rerank).

### 3a. Grader component eval (102 auto-labeled pairs: 34 positive, 34 hard negative, 34 easy negative)

Positive = the chunk holding the gold quote. Hard negative = a chunk from the same paper on another page. Easy negative = a random chunk from another paper.

| Model | accuracy | precision | recall | hard-negative rejection | s/call | failures |
|---|---|---|---|---|---|---|
| Llama 3.2 3B | 0.706 | 0.532 | 0.971 | 0.500 | 1.75 | 0 |
| Phi-4-mini 3.8B | 0.824 | 0.654 | 1.000 | 0.647 | 3.23 | 0 |
| **Qwen2.5 3B** | **0.922** | **0.882** | 0.882 | **0.912** | 1.77 | 0 |

Observation: Llama and Phi-4-mini say "relevant" to nearly everything (high recall, weak precision). Qwen2.5 3B is balanced and about as fast as Llama (1.77 vs 1.75 s/call). Chosen grader: `qwen2.5:3b`. Reports: `evals/grader/`.

Limits: labels are automatic; a hard negative could occasionally be relevant. Pairs come from the same gold set the loop is evaluated on, so this tests the grader and not the whole system.

### 3b. End-to-end: does the loop help? (Qwen2.5 3B grader)

| Run | recall@5 [95% CI] | MRR | nDCG |
|---|---|---|---|
| Hybrid + rerank, grader off (control) | 0.894 [0.79, 0.99] | 0.663 | 0.717 |
| Hybrid + rerank + verify loop | 0.894 [0.77, 0.99] | 0.693 | 0.742 |

Paired difference (loop minus control): recall +0.000 [-0.121, +0.121]; MRR +0.030 [-0.046, +0.121]; nDCG +0.025 [-0.052, +0.117]. **Not significant on any metric.**

Honest reading: on this gold set the verify loop is not shown to improve retrieval. The rewrite step fired on 3 of 33 questions, so there was little for it to do; ranking moved by a small, unproven amount. Its value is elsewhere (a per-chunk relevance signal and an auditable trace) and costs about 20 grader calls (~35 s) per question. We report this as a null result rather than tuning until it looks good.

What this does not show: nothing here tests answer quality, since no answer is generated yet. The loop is also untested on questions where first-pass retrieval fails more often (a harder or larger gold set might separate the arms).

## 4. Grounding and citation verification (Phase 7)

Every evidence record carries a verbatim quote copied from the chunk (never model-written), the chunk's content hash and the PDF's SHA-256. The verifier re-checks, per citation: the chunk exists, identity (paper, version, page) matches, the quote is in the chunk text (tolerant of whitespace, hyphen and ligature differences), the chunk hash matches, and the PDF hash matches both the chunk and the corpus manifest.

| Check | Result |
|---|---|
| Citation validity, hybrid + rerank, 33 questions, 165 evidence records | 1.000 (165 of 165) |
| Negative control: 66 deliberately corrupted records (altered quote, wrong chunk hash, wrong PDF hash) | 0 slipped through; all 66 flagged |
| Prompt-injection suite (12 adversarial chunks: instruction override, fake system lines, tool-call lookalike JSON, tag breakout, other languages, very long text) | passes: chunk text only appears inside the data fence; tag breakouts are neutralized; request payload has no `tools`; a hostile rewritten query is treated as plain text |
| Static scan of the package for `exec`, `eval`, `__import__`, `os.system`, `subprocess` | clean, with one reviewed exception (`provenance/manifest.py` runs `git` with fixed arguments to record the commit) |

Read this honestly: validity of 1.000 is expected, because evidence is built from the chunk text itself. The number matters as a regression guard and for the day an LLM writes the quotes. The tamper control is what shows the verifier can actually fail. The injection suite tests the prompt framing and the absence of tool paths; it does not prove a real 3B model resists every attack (fullwidth-bracket lookalikes are a documented, unneutralized limit). The verifier checks recorded hashes and text, not a fresh re-hash of the PDF file on disk.

## 5. Engineering facts worth citing

- Reproducibility: re-running corpus fetch and chunking changes nothing (0 downloaded, 100 skipped; 0 built, 100 skipped; byte-identical manifest). Every eval run records git commit, dirty flag, corpus hash, gold version and (for loop runs) the LLM model.
- Chunking: chunks never span a page, so page citations are exact. 100 papers produce 4,663 chunks; parse inspection flagged 11 of 100 papers (8 with empty pages, 3 with few headings, 1 with a heading flood), documented in ADR 002.
- Tests: 299 pass offline (no network, no GPU); ruff and pyright clean.
- Runs behind the numbers are in `evals/published/` (23 folders); grader reports in `evals/grader/`; per-node traces linked by request id are written under `data/traces/` (git-ignored).

## 6. Known weaknesses (stated up front)

00. The chunker drops appendices and any section after the references (ADR 002, found by the gold-v2 audit), so appendix questions are untestable. Three corpus papers also contradict their own numbers (Transformer 41.8 vs 41.0 BLEU, ColBERT 14,000x vs 13,900x FLOPs, RAG BART-large 400M vs 406M parameters); gold-v2 questions avoid those values.
0. The two loop runs in section 3b were made before the loop code was committed, so their manifests record `git_dirty: true`. The code has since been committed unchanged; a clean re-run is the way to remove this caveat. All earlier runs have `git_dirty: false`.
1. Gold set is agent-drafted, not human-reviewed, and small (33).
2. Same gold set drives both model selection and evaluation; no held-out split yet.
3. Docker/Qdrant server mode untested (embedded mode used throughout).
4. The loop's fallback can return fewer than 5 chunks when exactly one passes the grader.
5. No generated answers yet; citation validity is measured on retrieved evidence only.
