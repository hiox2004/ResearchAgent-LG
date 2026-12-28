# Results ledger

Every number here comes from a run folder or report committed in this repo, so any row can be re-checked. Where a result is weak or unproven, it says so. Read the "What this does not show" notes before quoting anything.

**Setup common to sections 1 to 6 unless stated:** frozen corpus `eval-snapshot-v1` (100 papers, manifest hash `ea9fecb2...`), gold set `gold-v1` (33 questions, 34 expected passages), k=5, passage level (right paper + right page + chunk covers >= 50% of the quote). 95% intervals are seeded bootstraps over questions.

## 1. How far to trust the ruler (gold set and metrics)

| Check | Result | Where |
|---|---|---|
| Oracle retriever (cheats from gold) | 1.0 on every metric and level | Phase 2 checkpoint |
| Empty retriever | 0.0 on every metric | Phase 2 checkpoint |
| Random retriever floor | 0.061 paper level, 0.0 page level | Phase 2 checkpoint |
| Gold quotes found verbatim on the cited PDF page | 100% of kept questions (mechanical check, hyphen/ligature tolerant) | `src/research_agent/evals/quote_check.py` |
| Independent blind review (second agent saw only question + passage) | 36 drafts reviewed: 33 yes, 3 partly (qd06, qd08, qf08, dropped); 33 kept | `evals/gold/review_g.jsonl` |
| Gold quotes land inside a chunk on their own page | 34 of 34 | `scripts/check_chunk_coverage.py` |
| Graph plumbing control (loop wrapper, grader off) vs plain hybrid + rerank | identical: 0.894 / 0.663 / 0.717 | section 3 |

Limits: the gold set was agent-drafted and not human-reviewed (recorded as `review_status` in every run manifest). 33 questions is small: intervals are wide, so compare rows against each other and do not trust absolute values. Paper-level scores (~0.95) are inflated because many questions name the paper; passage level is the honest number.

## 2. Retrieval ablation on gold-v1 (Phase 4-5, historical)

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

## 2b. Current headline: gold-v2 (harder, held-out split)

Gold-v2 has 90 questions (dev 58, test 32), 53 of which do not name their paper, built after an audit of v1 (see `evals/gold/AUDIT_v2.md`). Rule: tune on dev, report final claims on test; **nothing in this project was tuned on either split**, and each row was run once from a clean tree (`git_dirty: false`). Same corpus, k=5, passage level. Not human-reviewed (spot-check list: `evals/gold/HUMAN_SPOT_CHECK.md`).

| Retriever | test recall@5 [95% CI] | test MRR | test nDCG | dev recall@5 [95% CI] | dev MRR | dev nDCG |
|---|---|---|---|---|---|---|
| Vector (bge-small) | 0.688 [0.52, 0.84] | 0.425 | 0.478 | 0.509 [0.39, 0.64] | 0.337 | 0.375 |
| BM25 | 0.766 [0.62, 0.91] | 0.601 | 0.640 | 0.690 [0.58, 0.81] | 0.476 | 0.523 |
| Hybrid (BM25 + vector, RRF) | 0.797 [0.66, 0.92] | 0.594 | 0.642 | 0.647 [0.53, 0.76] | 0.452 | 0.497 |
| Vector + rerank | 0.781 [0.64, 0.91] | 0.652 | 0.676 | 0.612 [0.48, 0.73] | 0.462 | 0.498 |
| Hybrid + rerank | 0.812 [0.67, 0.92] | 0.630 | 0.666 | 0.741 [0.62, 0.84] | 0.546 | 0.588 |
| Hybrid + rerank, grader off (control) | 0.812 [0.67, 0.92] | 0.630 | 0.666 | 0.741 [0.62, 0.84] | 0.546 | 0.588 |
| Hybrid + rerank + verify loop (Qwen2.5 3B), chunk-1 | 0.812 [0.67, 0.92] | 0.672 | 0.696 | not run (re-run on chunk-2, both splits: section 2d) |

Paired differences (same questions; bootstrap of per-question differences; "sig" means the 95% interval excludes 0):

| Change | test (n=32) recall | test MRR | dev (n=58) recall | dev MRR |
|---|---|---|---|---|
| Vector to BM25 | +0.078 [-0.078, +0.250] | +0.176 [-0.005, +0.364] | +0.181 [+0.034, +0.319] sig | +0.139 [+0.007, +0.267] sig |
| Vector to hybrid | +0.109 [0.000, +0.234] | +0.169 [+0.059, +0.288] sig | +0.138 [+0.060, +0.224] sig | +0.115 [+0.034, +0.208] sig |
| BM25 to hybrid | +0.031 [-0.062, +0.125] | -0.007 [-0.133, +0.122] | -0.043 [-0.164, +0.069] | -0.024 [-0.109, +0.055] |
| Hybrid to hybrid + rerank | +0.016 [-0.062, +0.109] | +0.036 [-0.123, +0.193] | +0.095 [-0.026, +0.224] | +0.094 [-0.002, +0.192] |
| BM25 to hybrid + rerank | +0.047 [-0.062, +0.156] | +0.029 [-0.122, +0.174] | +0.052 [-0.086, +0.172] | +0.070 [-0.032, +0.169] |
| Vector to hybrid + rerank | +0.125 [0.000, +0.281] | +0.205 [+0.057, +0.363] sig | +0.233 [+0.086, +0.379] sig | +0.208 [+0.096, +0.331] sig |
| Hybrid + rerank to verify loop | +0.000 [0.000, 0.000] | +0.042 [+0.008, +0.084] sig | not run | not run |

What holds up on the harder set:
- Everything beats plain vector search, and the gap is clearest on dev (n=58): vector to hybrid + rerank is +0.233 recall [+0.086, +0.379].
- **Fusion adds nothing provable over BM25 alone, again** (dev: -0.043, test: +0.031, both intervals include 0).
- **Reranking's gain is no longer proven.** On v1 it was significant for recall; on v2 hybrid to hybrid + rerank is +0.095 on dev and +0.016 on test, with intervals that include 0. It is still the best-scoring row on both splits, but "best score" is not "proven better than BM25 alone" (+0.052 and +0.047, not significant). The v1 headline of 0.894 was on an easier set and should not be quoted as the system's strength.
- **Verify loop (clean run, Qwen2.5 3B grader, 10 s rests and a GPU-temperature guard that do not change answers):** recall is unchanged (+0.000), but ranking improves slightly and significantly on the held-out test split: MRR +0.042 [+0.008, +0.084], nDCG +0.030 [+0.006, +0.060]. Read it cautiously: the lower bounds are close to 0; about 21 paired comparisons were looked at, so one or two borderline hits can happen by chance; the effect is small; the loop only helps by dropping chunks the grader rejects, and it costs about 20 grader calls (roughly 35 s) per question. On v1 the same loop was not significant. Not run on dev.

Limits: the test split has 32 questions, so its intervals are about plus or minus 0.12 and a higher test than dev score means nothing; the gold set is agent-audited, not human-reviewed; one run per row (retrieval is deterministic; the loop uses temperature 0 but GPU arithmetic could still vary slightly).

## 2c. Chunker fix (chunk-2): appendices kept, effect on gold-v2

`chunk-1` dropped everything after a References heading unless the next heading began with "Appendix" (section 6, former item on appendix loss). `chunk-2` also resumes at lettered appendix headings ("A.1 Details", "B Prompt templates") and late sections (Limitations, Ethics). Audit over the 100 frozen papers: 53 papers regain content, about 770,000 of 1,852,085 previously dropped characters, and every resumed heading was a genuine appendix or limitations heading (listed in ADR 002). Chunks went from 4,663 to 5,708. The PDFs, corpus hash and gold set are unchanged; only the chunker version moved, so the vector collection is a new one (`chunks__BAAI_bge-small-en-v1_5__chunk-2`). All ten runs are clean-tree (`git_dirty: false`).

Recall@5, passage level, k=5, chunk-1 -> chunk-2:

| Retriever | test (n=32) | dev (n=58) |
|---|---|---|
| Vector | 0.688 -> 0.625 | 0.509 -> 0.509 |
| BM25 | 0.766 -> 0.734 | 0.690 -> 0.690 |
| Hybrid | 0.797 -> 0.797 | 0.647 -> 0.664 |
| Vector + rerank | 0.781 -> 0.781 | 0.612 -> 0.595 |
| Hybrid + rerank | 0.812 -> 0.812 | 0.741 -> 0.724 |

Paired bootstrap, chunk-2 minus chunk-1 (every interval includes zero):

| Retriever, split | recall | MRR | nDCG |
|---|---|---|---|
| Hybrid + rerank, test | +0.000 [0.000, 0.000] | -0.025 [-0.065, 0.000] | -0.019 [-0.049, 0.000] |
| Hybrid + rerank, dev | -0.017 [-0.052, 0.000] | -0.011 [-0.037, +0.006] | -0.013 [-0.036, +0.003] |
| Vector, test | -0.062 [-0.156, 0.000] | -0.020 [-0.045, 0.000] | -0.030 [-0.067, 0.000] |
| BM25, test | -0.031 [-0.094, 0.000] | -0.016 [-0.037, 0.000] | -0.020 [-0.049, 0.000] |

Reading: no change is distinguishable from zero, but nearly all point slightly down. That fits more distractor chunks (1,045 added) competing for the top 5. **gold-v2 contains no appendix questions on purpose, so it cannot show the benefit of the fix**; it only shows the cost, which is small. The fix widens what the index can answer; it does not raise these scores. A claim that it helps would need appendix questions in the gold set (not built). The ranking of retrievers and the section 2b conclusions are unchanged. The verify-loop numbers in 2b and 3 were measured on chunk-1 and were not re-run; the service now serves chunk-2.

## 2d. Verify loop re-run on chunk-2, both splits (clean tree)

The loop (Qwen2.5 3B grader, retrieve, grade, rewrite at most twice) was re-run on the chunk-2 index on **both** splits, from a clean tree (`git_dirty: false`), with the thermal guard (10 s rest per question, pause at 76 C). The control is the chunk-2 hybrid + rerank run from section 2c, so the only difference is the loop.

| Split | Control recall / MRR / nDCG | Loop recall / MRR / nDCG |
|---|---|---|
| test (n=32) | 0.812 / 0.605 / 0.647 | 0.812 / 0.667 / 0.692 |
| dev (n=58) | 0.724 / 0.534 / 0.575 | 0.741 / 0.556 / 0.598 |

Paired bootstrap, loop minus control:

| Split | recall | MRR | nDCG |
|---|---|---|---|
| test | +0.000 [0.000, 0.000] | **+0.062 [+0.022, +0.114]** | **+0.045 [+0.016, +0.085]** |
| dev | +0.017 [-0.103, +0.155] | +0.022 [-0.069, +0.112] | +0.022 [-0.072, +0.115] |

Reading: recall does not move on either split. The ranking gain that section 2b flagged as weak evidence is significant on test again, but **it does not replicate on dev**, where every interval includes zero. A gain that is significant on one split and absent on the other is consistent with chance plus a small real effect; we cannot tell which. We therefore report the loop as **no proven benefit**: no recall gain, an unreplicated ranking gain, and about 20 grader calls (about 35 s) per question. It stays in the project as a measured option, not as a default. (The earlier chunk-1 test result in 2b, +0.042 MRR, is superseded by this one; the dev split had never been run before.)

## 2e. What chunk-2 gained: the appendix gold set

Section 2c showed chunk-2 does not change the main gold-v2 scores and left the benefit unmeasured, because gold-v2 has no appendix questions. `evals/gold/appendix_v1.json` fills that gap: 14 questions, one per paper, each answered only by text in an appendix or after the reference list (agent-drafted, quotes verified mechanically against the PDFs, not human-reviewed; all in one `test` split; four candidate papers were dropped because they are distractor papers, four seed papers were substituted). Clean-tree runs on the chunk-2 index, passage level, k=5:

| Retriever | recall@5 [95% CI] | MRR | nDCG |
|---|---|---|---|
| Vector | 0.500 [0.29, 0.79] | 0.464 | 0.474 |
| BM25 | 0.643 [0.43, 0.93] | 0.560 | 0.581 |
| Hybrid | 0.714 [0.50, 0.93] | 0.600 | 0.627 |
| Vector + rerank | 0.643 [0.43, 0.93] | 0.589 | 0.602 |
| Hybrid + rerank | 0.643 [0.43, 0.93] | 0.607 | 0.616 |

The chunk-1 comparison is a **derived counterfactual, not a re-run**: re-parsing the PDFs with the old rule shows the answer page's content was dropped for 13 of the 14 questions (the 14th sits under a heading literally named "Appendix"). A retriever cannot return text that was never indexed, so chunk-1 scores at most 1/14 = 0.07 here by construction. Reading: the fix turns appendix questions from unanswerable (at most 0.07) into mostly answerable (0.64 to 0.71 for the hybrid variants), at a cost on the main set that is small and not significant (section 2c). Limits: 14 questions with wide intervals; one per paper; agent-drafted; on this small set fusion and reranking are again not distinguishable from BM25 or from each other (hybrid is nominally best on recall, hybrid + rerank on MRR).

## 2f. Research harness vs plain search, 8 multi-step questions (first experiment)

> **Correction (review found a matcher bug).** The table below is as first published. One baseline finding (r05) was counted unverified because the quote matcher rejected a genuine quote (a PDF line break inside "Lucene-" + "BM25"). With the matcher fixed (`provenance/quote_match.py`), rescoring gives baseline coverage **0.33** [0.12, 0.58], harness **0.27** [0.10, 0.44], unverified **0 and 0** (`experiment-v0/score_rescored.json`). The conclusion (no benefit) is unchanged; the baseline is, if anything, slightly ahead.

**Question:** does the session ledger (ADR 007, Doc/RESEARCH.md) help cheap subagents do multi-step research better or cheaper than plain `search_papers`?

**Setup.** 8 of the 18 questions in `evals/research/questions.json` (research-v0, agent-drafted, not human-reviewed): r01 to r06, r11, r12 (compare, two-hop and aggregate kinds). Each question ran twice with a Haiku subagent, same 20-call cap, same server, same corpus: **baseline** (only `search_papers`) and **harness** (`search_papers` plus the session tools and the protocol text). 16 runs in total. Files: `evals/research/experiment-v0/` (`runs.jsonl`, `score.json`, `subagent_tokens.txt`). Scored by `scripts/score_research.py`: every returned quote is re-verified against the PDF page, then matched to the gold facts.

| Arm | Fact coverage [95% CI] | Unverified findings | Shim tool calls | Output size (chars/4) | Real subagent tokens (sum of 8) |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0.29 [0.12, 0.54] (rescored: 0.33) | 1 (rescored: 0) | 35 | 21,334 | 391,413 |
| Harness | 0.27 [0.10, 0.44] | 0 | 92 | 16,864 | 400,021 (+2.2%) |

**Result: no measurable difference.** Coverage is a tie (0.29 vs 0.27; as published, per question the arms differ on only 2 of 8, one up and one down; after the rescoring in the correction above they differ on 3 of 8). The harness did not save tokens: the real cost per run was about 48k to 52k tokens in both arms, because the fixed prompt and tool overhead dominate; the harness cost 2.2% more. The harness made 92 calls to the baseline's 35 because the session bookkeeping calls count. Its tool outputs were smaller in characters (16.9k vs 21.3k tokens by the chars/4 estimate), which is real but tiny next to the fixed overhead.

**What this does and does not show.**
- **Coverage undercounts both arms.** The metric asks for the gold passage (same paper, overlapping quote). Agents often found a different, equally valid passage (r06: both arms found the lost-in-the-middle "U-shaped curve" quote, the gold fact was a different sentence). Reading the answers by hand, quality looks similar across arms. I did not change the metric after seeing this.
- **The gate did not matter here.** The baseline's quotes came straight from search hits, which are already verified, so only 1 of its findings failed verification. A fabricated quote would be caught by the gate (tested in `tests/test_research_tools.py`), but these agents did not fabricate.
- **The experiment does not test the main claim.** Each question was one short session, so "build on previous output across turns" and "do not redo work" had little to act on. A fair test needs a multi-turn research thread (follow-up questions that depend on earlier findings), which is not built.
- **Protocol compliance was partial.** Harness agents used `check_known` in 7 of 8 runs and `add_open_question` in 6 of 8; `resolve_question` in 5 calls total; none called `session_brief`. The harness directs; it does not force.
- **Small n:** 8 questions, one run per arm per question, one model (Haiku), agent-drafted questions. Intervals are wide. A difference smaller than about 0.3 coverage could not have been seen.
- **Two real data points from the runs:** r05 baseline never found DPR's absolute top-20 number while the harness run did (it kept searching after a failed record), and r12 baseline stopped without the Self-RAG 95% figure that the harness run found. Both are single runs, not a pattern.

**Conclusion.** The harness works as built (verification gate, ledger, bounded outputs, SSRF-guarded web snapshots) but this first experiment found **no proven benefit in coverage or tokens** for single-question research. Next test: multi-turn threads.

## 2g. Multi-turn research threads: does memory help a follow-up turn? (second experiment)

**Question:** when a follow-up question arrives, does a fresh Haiku worker that resumes the session ledger do the follow-up cheaper or better than one that is simply given the earlier answers as text? This is the claim the first experiment could not test.

**Setup (written down before any run, in `evals/research/THREADS.md`).** 5 threads, 13 turns, 31 facts, built from papers the 18 research-v0 questions already share, so facts and quotes are the same ones checked against the PDFs; only the follow-up wording is new. A fresh Haiku subagent per turn, same 20-call cap. **Baseline:** `search_papers` only, plus the earlier turns' answers pasted in as text (so it is not starved of context). **Harness:** all tools; turn 2 and later called `open_session(goal, resume_session_id=...)`, which returns the verified-findings brief in the same call (added for this experiment, because in the first experiment no agent ever called `session_brief`). 26 runs. Coverage at turn n counts every verified finding from turns 1 to n in both arms. Metric rules and the decision rule were fixed first. Files: `evals/research/experiment-v1/` (results, shim logs, `subagent_tokens.txt`, `score.json`), scored by `scripts/score_threads.py`.

| Turns 2+ (8 turns per arm) | Real subagent tokens | Mean strict coverage | `search_papers` calls | All tool calls | Unverified findings |
| --- | --- | --- | --- | --- | --- |
| Baseline | 373,029 | 0.250 | 24 | 24 | 3 (as published; rescored: 0) |
| Harness | 403,512 (+8.2%) | 0.333 | 35 | 79 | 0 |

All 13 turns: baseline 600,715 tokens, coverage 0.231 as published (rescored: 0.295, pooled 0.323); harness 648,985 tokens (+8.0%), coverage 0.333 (pooled 0.323). The rescored figures are in `evals/research/experiment-v1/score.json`.

**Result by the rule fixed in advance: the memory claim is NOT supported.** The harness did not use fewer real tokens on follow-up turns (it used more), and it did not search less (35 searches against 24). Its coverage was nominally higher (0.333 against 0.250), but that is 2 more facts out of 18 and is inside the noise of 8 turns; I do not read it as a benefit.

**Why, as far as the data shows.**
- **The protocol costs more than the reuse saves.** A harness run makes about 10 tool calls (open or resume the session, `check_known`, `record_finding` per fact) against about 3 for the baseline. Each call's output and each reasoning step add tokens; the harness run averaged 50.4k tokens against 46.6k.
- **Reuse happened but was small.** At least three harness follow-ups said in their answers that they reused the brief instead of searching again (B2 reused the ReAct 71% against 45% result and ran 1 search against the baseline's 2; D2 reused DPR as RAG's retriever; C3 reused the BM25 and DPR findings). But most follow-ups needed mostly new facts from new papers, so there was little to reuse. The thread set was designed to overlap and the overlap was still modest.
- **The fixed per-run overhead still dominates.** About 44k to 49k tokens of every run is prompt and tool schema, so a saved search (about 1.5k tokens) cannot show up.

**Correction: the "0 against 5 unverified findings" claim in the first version of this section was wrong.** The scorer counted unverified findings over each thread's cumulative list, so one bad finding was counted again on every later turn (5 reported, really 2), and both were the same genuine quote from the DPR paper that the matcher wrongly rejected: the PDF has "Lucene-" then a line break then "BM25", the search hit shows "Lucene- BM25", and the old matcher turned them into different strings. With the matcher fixed and unverified findings counted per turn, **both arms have 0 unverified findings**. So this experiment gives **no evidence that the gate improves worker output**, and the explanation first given ("quotes trimmed or reworded") was wrong. Rescored all-turn coverage: baseline 0.295 (pooled 0.323), harness 0.333 (pooled 0.323); turns 2+ unchanged (0.250 against 0.333). The verdict on memory is unchanged. What still holds about the gate is the tamper test and its unit tests (section 4), not this experiment.

**Limits.**
- The result files in `evals/research/experiment-v1/results/` keep each worker's findings (quotes, pages) but I shortened the answers and claims to placeholders when saving them, and the worker prompts and transcripts were not kept, so statements about what a worker said (for example that it reused the brief) cannot be re-checked from the repo.
- n is 8 follow-up turns, one run per arm, one model (Haiku), agent-drafted threads. Only a large difference could count, and none appeared in the harness's favour.
- Strict coverage undercounts both arms (agents often found valid but different passages than the gold ones); it was not changed.
- The baseline was given the earlier answers as text, as a real orchestrator would. A baseline that had to start cold would look worse; that comparison is not what was run.
- Real tokens come from each worker's completion notice and include reasoning; they are one sample per run, and Haiku runs vary by a few thousand tokens.
- The questions are about the 100-paper frozen corpus; this does not test web research, and the thread overlap favours the harness, so the result is an upper bound on the benefit.

**Conclusion.** On this test the session memory does not make follow-up research cheaper, and the experiment shows no gate benefit either (see the correction above). Nothing in the harness has been shown to beat plain search; what is shown elsewhere is the verified retrieval itself (section 2b, 4).

## 2h. Do the search quotes pass the research gate? (found in review, fixed)

**Problem.** Search picked each quote from the stored chunk text and checked it only against that chunk (section 4). The research gate checks a quote against the PDF page. The two texts differ (line-break hyphens, table and figure text, maths), so search could return a quote that the gate then rejected. A review also found the matcher itself rejected a genuine quote ("Lucene-" line break "BM25"); that was fixed first (`provenance/quote_match.py`).

**Measured on real data** (`scripts/check_returned_quotes.py`: the real service on all 90 gold-v2 questions, k=5, 450 quotes, each tested with the gate's PDF-page check):

| Quote selection | Quotes passing the gate's check |
| --- | --- |
| Before the fix (chunk text only) | 440 / 450 (97.8%); the 10 failures are mostly table and figure text, plus one 8-character fragment ("context.") |
| After the fix (candidates tested against the PDF page, best passing one returned) | **450 / 450 (100%)** |

A second check on chunk-start quotes (`scripts/check_quote_rejections.py`, 1,500 random chunks, seed 0): 83 rejected (5.5%) before, 5 (0.3%) after; the 5 left have no passing candidate in the chunk at all.

**How it works.** `select_quote(..., accept=)` ranks the same candidate sentence runs as before and returns the best one that passes the page check; if none passes it returns the old pick, so the gate still rejects it honestly. The service passes the check in (`service/factory.py`, `research.verify.make_quote_checker`). Retrieval and ranking are unchanged, so no retrieval number moves.

**Limits.** The check is the same function the gate uses, so this shows the two agree, not that the quote is a good answer. The gate still does not check that a quote supports the claim written next to it. 90 questions, one corpus.

## 2i. Our server vs "LLM alone" vs "LLM + web search": citation quality (first baseline run)

**Question:** when asked a question about the paper corpus, whose citations are real, on the right page, and on the passage that answers it? PLAN section 1 asked for these baselines; this is a small first version. Protocol written before the run: `evals/baselines/README.md`. 12 test-split gold-v2 questions (chosen by rule, `question_ids.json`), one Haiku worker per question per model arm, workers saw only the question. Scored by `scripts/score_baselines.py` with the real PDF-page check. Runs, scores and worker token counts: `evals/baselines/`.

| Arm | Citations | Page-valid | Quote on some page of that paper | Questions answered (95% CI) | Real worker tokens |
| --- | --- | --- | --- | --- | --- |
| Our server (top-5, no model) | 60 | **1.00** | 1.00 | 5/12 = 0.42 (0.17 to 0.67) | none (no model) |
| LLM alone (no tools) | 16 | 0.38 | 0.50 | 3/12 = 0.25 (0.00 to 0.50) | 433,403 |
| LLM + web search | 27 | 0.56 | 0.96 | 4/12 = 0.33 (0.08 to 0.58) | 550,621 |

Paired against the server on the same questions: it answered 3 that LLM alone missed and missed 1 that LLM alone got; it answered 1 that web search missed and missed none that web search got.

**What this shows.**
- **Page-precise citations are where the gap is.** The web-search workers quoted real text (96% of their quotes are on some page of the cited paper) but gave the right page only 56% of the time; the no-tools workers got a valid page 38% of the time and half their quotes were not in the cited paper at all. Every arXiv id they cited was a real corpus paper.
- **On answering the gold questions the three arms are not separable.** 5, 4 and 3 of 12 are inside each other's intervals; the server is nominally ahead.

**Read the server's 1.00 with care.** The server now chooses quotes using the same PDF-page check that this scorer uses (section 2h), so its page-valid rate is 1.00 by construction. It shows the server never hands out an unverifiable quote; it is not an independent measurement of quote quality. The comparison that carries information is the two model arms' page-valid rates.

**Limits.** n = 12 questions, one run per arm, Haiku only, agent-drafted gold that no human has reviewed. "Answered" is strict: every gold target must be matched by a page-valid citation whose quote contains or overlaps (60 percent of words) the gold quote, so a correct answer that cites a different valid sentence scores zero, and the server's 300-character quote may pick a different sentence in the right chunk than the gold one. This answered rate is not comparable to passage-level recall@5 (section 2b). Answer correctness was not scored. The LLM-alone workers could have the papers memorised, which is allowed. Web workers sometimes read an HTML rendering of the paper, so their page numbers are estimates by design.

**Conclusion.** Against what Claude can do on its own, the measured advantage of this server is checkable, page-precise citations, not a better chance of finding the gold passage. That matches how the README now describes the project.

## 3. Retrieve-and-verify loop on gold-v1 (Phase 6, historical)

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
- Tests: 803 pass offline (no network, no GPU); ruff and pyright clean (the count at the time of the last change; see README).
- Runs behind the numbers are in `evals/published/` (53 folders); grader reports in `evals/grader/`; per-node traces linked by request id are written under `data/traces/` (git-ignored).

## 6. Known weaknesses (stated up front)

1. Gold sets are agent-drafted and audited, not human-reviewed. Gold-v2 is larger (90) but its held-out test split has only 32 questions (intervals about plus or minus 0.12). The same holds for the other question sets in this file: the research questions (`evals/research/questions.json`, section 2f), the research threads (`evals/research/THREADS.md`, section 2g), the appendix set (section 2e) and the baseline questions (section 2i) are agent-drafted and not human-reviewed. The human review pack for 30 gold-v2 questions (`evals/gold/REVIEW_30.md`) is ready but unfilled, so no human has yet checked any gold set.
2. Small n in the new experiments: 8 questions (2f), 8 follow-up turns (2g), 12 questions (2i), one run per arm. Only large differences can be seen at these sizes, and every interval in those sections is wide.
3. Haiku only: every worker in the research and baseline experiments (sections 2f, 2g, 2i) is a Haiku model. Results for other models are not measured.
4. Baselines (section 2i) are n = 12, one run per arm. The server's 1.00 page-valid rate is partly true by construction: search chooses quotes with the same PDF-page check the scorer uses (section 2h). Only the two model arms' page-valid rates (0.38 and 0.56) are an independent comparison. Answer correctness was not scored.
5. The research gate checks that a quote appears on the cited PDF page or web snapshot. It does not check that the quote supports the claim written next to it. The claim-support hint (the `support` field of `record_finding`, sections 2f and 8 of Doc/RESEARCH.md) had one tuning pass made on the same 59 findings whose flag rate was then reported (Doc/RESEARCH.md, section 8), with no human labels, so its precision and recall are unknown.
6. Five of 1,500 sampled chunk-start quotes still have no passing candidate in their chunk after the section 2h fix (0.3%, `scripts/check_quote_rejections.py`). The gate rejects those quotes; the search does not return a passing one for them.
2. The grader model was chosen on pairs built from the gold-v1 questions, and 32 of those 33 questions survive into gold-v2, so the v2 test split is not fully independent of that choice. The effect is probably small (model choice, not tuning of the loop), but it is not zero.
3. About 21 paired comparisons were examined in section 2b. The loop's borderline test-split MRR/nDCG gain did not replicate on dev (section 2d), which supports reading it as chance or a very small effect.
4. The chunker used to drop appendices and post-references sections; chunk-2 fixes that (section 2c). The benefit is measured only on a small agent-drafted appendix set of 14 questions (section 2e: 0.64 to 0.71 recall for hybrid variants vs at most 0.07 before, a derived counterfactual); the main gold-v2 set has no appendix questions. Three corpus papers also contradict their own numbers (Transformer 41.8 vs 41.0 BLEU, ColBERT 14,000x vs 13,900x FLOPs, RAG BART-large 400M vs 406M parameters); gold-v2 questions avoid those values.
5. The two gold-v1 loop runs (section 3b) were made before the loop code was committed (`git_dirty: true`). The gold-v2 loop run in section 2b is clean and supersedes them as the headline.
6. Docker/Qdrant server mode is untested (embedded mode used throughout).
7. The loop's fallback can return fewer than 5 chunks when exactly one passes the grader.
8. No generated answers yet; citation validity is measured on retrieved evidence only, and the verifier checks recorded hashes, not a fresh re-hash of the PDF on disk.
