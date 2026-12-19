# Gold-set audit: gold-v1 to gold-v2

**What this is:** the decision record for every gold-v1 question and every gold-v2 draft. gold-v1 (`gold_v1.json`) is left unchanged so old runs stay reproducible. gold-v2 is `gold_v2.json`, built from `v2/draft_v2.jsonl` and `v2/review_v2.jsonl` by `scripts/build_gold.py --version gold-v2 --subdir v2 --assign-splits`.

**Who did it:** agents only. An Opus pass audited each v1 question against the PDF page text (`scripts/show_pages.py`, block order for two-column papers) and drafted the new questions. It also searched the whole 100-paper corpus for every answer phrase, so answers stated on more than one page could be found. Then three separate Sonnet reviewers, none of them the drafter, judged each (question, passage) pair blind. They saw no PDF and no paper title. Every "partly" was rewritten and re-reviewed by a fourth fresh reviewer. **No human has reviewed this set.** `HUMAN_SPOT_CHECK.md` lists the 15 questions most worth a human look.

## 1. Summary

| | count |
|---|---|
| gold-v1 questions | 33 |
| kept unchanged (question and passages) | 11 |
| question unchanged, alternative passages added or quote completed | 7 |
| revised (question reworded: title leak removed, scope or ambiguity fixed; some also got alternatives) | 11 |
| rewritten (same id, new question, because the old one was flawed) | 3 (qe09, qf04, qf11) |
| dropped | 1 (qf05) |
| new questions added | 58 |
| **gold-v2 total** | **90** |
| new drafts dropped before review | 3 (n011, n024, n061) |
| drafts dropped after review to stay near 90 | 3 (n022, n053, n064) |

gold-v2 by type: single-fact 26, numeric 19, definition 17, limitation 15, comparison 13. 7 are cross-paper. All 27 seed papers are covered; no question comes from a noise or distractor paper. 53 of 90 (59%) do not name the paper or its method acronym (`names_source: false`). Split: dev 58, test 32 (seeded and stratified; see `README.md`).

Blind review, round 1: 80 yes, 14 partly, 0 no. All 14 partly verdicts were fixed (quote extended, weak alternative removed, question narrowed) or the question was dropped (n061). Round 2: 13 of 13 yes.

## 2. What was wrong with gold-v1 (systemic findings)

1. **Almost every question named its paper.** 32 of 33 contained the paper's name, acronym or title words ("In the ReAct paper...", "the Lost in the Middle paper", "the CRAG paper (corrective retrieval-augmented generation)"). For keyword search this hands over the paper for free, which is why paper-level scores were about 0.95. Some even put the answer in the title: qf04 asked which matching paradigm ColBERT proposes, and the answer, "late interaction", is in ColBERT's title.
2. **Answers stated on several pages were scored on only one.** Searching the corpus for each answer phrase showed that many v1 answers appear on two to five pages: the abstract, the introduction, a figure caption and the results. v1 accepted only one page, so a retriever that found a correct restatement was scored as a miss. Worst cases:
   - qf07: the "150 annotated datapoints" requirement is on pages 2 (twice), 3 and 4 of ARES. Only page 4 counted.
   - qf10: the lost-in-the-middle finding is on pages 1, 2 and 5. Only page 1 counted.
   - qe02: the 34% and 10% margins are on pages 1 and 3.
   - qf09, qe03, qd04, qd07, qf06: same problem.

   The old schema could not express "any one of these pages", because listing several passages meant all of them were required. gold-v2 adds an any-of `group` (section 4).
3. **Near-duplicates.**
   - qf05 and qf06 have the same answer ("BM25 is a robust/strong baseline"), and each one's quote answers the other.
   - qe04 and qe09 both ask what Reflexion's verbal self-reflection does.
   - qd03 and qd04 sit on the same Self-RAG page-3 passage.
4. **A question whose "answer" was a figure illustration.** qf11 asked how many documents the first BM25 stage retrieves, with the gold answer "k0 = 5 in the figure". That is a toy value in a diagram. The experiments use k0 = 1000, so a careful reader would answer wrongly according to the key.
5. **Ambiguous scope.** qd05 asked for the number of attention heads without saying which model. Transformer-base uses 8 and Transformer-big uses 16.
6. **Truncated quotes.** qe11's Toolformer quote stopped mid-sentence ("...which APIs to call, when to"), and qe10's quote starts mid-sentence.
7. **The quote verifier was biased toward single-column papers (tooling bug, now fixed).** `verify_quote` read pages in PyMuPDF line order. On a two-column page that puts the left-column and right-column lines at the same height next to each other, so any sentence that wraps inside one column could never match. As a result, v1 drew its quotes for CRAG, HyDE, ColBERT, ARES and other two-column papers from single lines, captions and tables, and some two-column papers got no questions at all (DPR, REALM, ColBERTv2, BGE-M3, RAGAS). The verifier now also accepts a quote found in block (paragraph) order (`pdf_text.page_block_texts`). That is how the chunker reads pages too. A quote stitched across two columns is still rejected (see the test in `tests/test_quote_check.py`).
8. **Same set used to choose models and to report them.** Phase 6 chose the grader and the reported loop numbers on the same 33 questions. gold-v2 has a held-out test split.
9. **Coverage gaps.** 9 of the 27 seed papers had no v1 question of their own: DPR, REALM, RAGAS, ColBERTv2, BGE-M3, the agents survey, Toolformer (only half of one comparison), plus thin coverage of CRAG, HyDE and multi-stage BERT. There were also only 3 limitation questions and 1 comparison.

Found while building v2, outside the gold set itself. Reported here and not fixed, because fixing it changes the chunker version and every published run:

- **The chunker drops everything after a "References" heading until a heading that starts with "Appendix".** Most papers label appendices "A ...", so all appendix content is missing from the index. So is Toolformer's Limitations section, which follows its references. Gold quotes on those pages (Reflexion p14, Toolformer p11) had 0 chunk coverage and were removed. Consequence: gold-v2 cannot test appendix content, and the retriever cannot find it. See `src/research_agent/ingestion/chunking.py` (`_REFERENCE_HEADINGS`, `in_references`).
- **Two papers contradict themselves on numbers.**
  - Transformer: 41.8 BLEU (EN-FR) in the abstract, 41.0 in section 6.1.
  - ColBERT: "14,000× fewer FLOPs" on p2, "13,900×" on p7.
  - RAG: BART-large is 400M parameters on p3, 406M in the appendix.

  Questions avoid these numbers or accept both statements.

## 3. Decisions for every gold-v1 question

| id | verdict | reason |
|---|---|---|
| qd01 | revised | Removed the title paraphrase ("retrieval-augmented generation for knowledge-intensive NLP"). The model is now identified by its components (DPR retriever + seq2seq generator). Round 1 said partly (the passage does not mention DPR). After rewording, round 2 said yes. |
| qd02 | kept | 100-word chunks is unique within the paper (a noise paper mentions 100-word passages, but the question names RAG). |
| qd03 | revised + alternative | Narrowed to "how does it deal with several passages at inference". Added the p4 inference overview as an alternative to the p3 related-work sentence, since p4 is where the mechanism is actually described. |
| qd04 | kept + alternative | The answer is also stated in the p1 introduction ("categorized into retrieval and critique tokens"). Added as an alternative. |
| qd05 | revised | Now specifies the base configuration. "How many heads" alone is ambiguous (base 8, big 16). |
| qd07 | revised + alternative | Removed "CRAG paper (corrective retrieval-augmented generation)", which repeats the title. Added the p2 introduction statement as an alternative. In round 1 it was too short (partly), so it was extended. |
| qd09 | kept | Unique (p7). Table 1 shows O(n/r) but has no sentence. |
| qd10 | revised | Removed "RETRO (retrieval-enhanced Transformer)" and described the method instead. |
| qd11 | kept | Names the survey. Generic chunk-encode-store wording would match many noise papers, so naming is needed for a unique answer. |
| qd12 | kept | Table 1 caption, unique. |
| qe01 | kept (scope clarified) | Added "on the knowledge-intensive tasks", because ReAct+CoT is best on HotpotQA/FEVER and not on ALFWorld/WebShop. |
| qe02 | kept + alternative | The same numbers appear on p1 (abstract) and p3 (intro). Round 1 flagged the p3 fragment as too short, so it was extended to name the benchmarks and the baselines. |
| qe03 | kept + alternative | p4 restates the single set of eight exemplars. Added as an alternative. |
| qe04 | kept | Unique sentence (p2). Now the only Reflexion "how feedback becomes text" question. |
| qe05 | kept | Unique (assembly-line paradigm). |
| qe06 | kept | Unique (request heartbeat). |
| qe07 | kept | Unique (human proxy). |
| qe08 | revised | Removed "ReAct paper's", so the question does not name the paper. |
| qe09 | rewritten | Near-duplicate of qe04. It now asks for the three components (actor, evaluator, self-reflection model, p3), which is a distinct fact. |
| qe10 | revised | Round 1: partly (no real definition, and the quote starts mid-sentence). The question now asks exactly what the passage supports: does a thought affect the environment or return an observation. |
| qe11 | kept, quote completed | The Toolformer quote was cut mid-sentence. It now ends with the full sentence (block-order verification made this possible). |
| qe12 | kept | Appendix p14 restates the limitation, but appendix pages are not chunked (section 2), so it cannot be an alternative. |
| qf01 | kept | Unique (p4). |
| qf02 | revised (minor) | Dropped the redundant "introduced in the LLM-as-a-judge paper". MT-Bench is still named. |
| qf03 | revised | No longer names the paper. The definition sentence is unique to p4. |
| qf04 | rewritten | The old answer ("late interaction") was in ColBERT's title. It now asks what late interaction means. Alternatives: the ColBERT p2 definition, or the ColBERTv2 p1 definition (a cross-paper any-of group). |
| qf05 | **dropped** | Near-duplicate of qf06 (same answer, and qf06's quote answers it). Its answer is also on BEIR p1, p2 and p6. |
| qf06 | kept + alternative | Added the p2 statement of the same trade-off. |
| qf07 | kept + alternatives | The 150-datapoint requirement is stated on p2 (twice), p3 and p4. p2 and p3 added as alternatives. |
| qf09 | kept + alternative | p3 restates the definition. Added. |
| qf10 | revised + alternatives | Title words removed ("Lost in the Middle"). The finding is stated on p1, p2 and p5, so all three are accepted. |
| qf11 | rewritten | The old gold answer was an illustrative figure value (k0 = 5, while the real experiments use 1000). It now asks how the pointwise (monoBERT) and pairwise (duoBERT) stages frame ranking (p1). The p3 caption alternative was removed after round 1 (it does not mention pairwise). |
| qf12 | kept | Unique (p4). |

## 4. Schema and tooling changes (all backward compatible; gold-v1 loads and scores exactly as before)

- `ExpectedPassage.group` (any-of alternatives) and `answer_targets()` in `src/research_agent/evals/gold.py`. `matching.relevance_flags` treats a group as one target, found by any member. The oracle returns one item per target, so it still scores 1.0.
- `GoldQuestion.split` ("dev"/"test") and `GoldQuestion.names_source`. `select_split()`.
- `gold_build.assign_splits()`: a seeded greedy-deficit stratified assignment, balanced on type, paper, cross-paper and names-paper.
- `scripts/build_gold.py`: `--subdir`, `--review-status`, `--assign-splits`, `--split-seed`.
- `scripts/run_eval.py --split {dev,test,all}`: the manifest records `gold_split`, and the gold version becomes `gold-v2:dev` or `gold-v2:test`.
- `quote_check` reads pages in both line order and block order. `scripts/show_pages.py --order blocks`.
- Regression check: hybrid-rerank on gold-v1 gives the same numbers as before these changes: 0.894 / 0.663 / 0.717.

## 5. New questions (58)

"names paper" = whether the question names the paper or its method. "review" = the blind verdicts.

| id | type | expected passage(s) | names paper | split | review |
|---|---|---|---|---|---|
| n001 | comparison | 2005.11401 p3 | yes | dev | yes |
| n002 | numeric | 2005.11401 p8 | no | test | yes |
| n003 | comparison | 2005.11401 p7 | no | dev | yes |
| n004 | single-fact | 2310.11511 p2 | no | test | yes |
| n005 | definition | 2310.11511 p3 | no | dev | yes |
| n006 | numeric | 1706.03762 p7 | no | test | yes |
| n007 | limitation | 1706.03762 p8 | no | dev | yes |
| n008 | comparison | 1706.03762 p9 | no | test | yes |
| n009 | single-fact | 2401.15884 p5 | no | test | partly -> rewritten -> yes |
| n010 | limitation | 2112.04426 p3 | no | test | yes |
| n012 | comparison | 2005.11401 p4, 2112.04426 p2 | no | test | yes |
| n013 | numeric | 2004.04906 p6, p5 (alternatives) | no | test | yes |
| n014 | limitation | 2004.04906 p5 | no | dev | partly -> rewritten -> yes |
| n015 | single-fact | 2004.04906 p6 | no | dev | yes |
| n016 | single-fact | 2002.08909 p4 | no | dev | yes |
| n017 | definition | 2002.08909 p5 | no | dev | yes |
| n018 | single-fact | 2002.08909 p5 | yes | test | yes |
| n019 | comparison | 2210.03629 p6 | no | dev | yes |
| n020 | limitation | 2210.03629 p6 | no | dev | yes |
| n021 | single-fact | 2302.04761 p1 | no | test | yes |
| n023 | definition | 2302.04761 p3 | no | dev | yes |
| n025 | numeric | 2303.11366 p1 | no | dev | yes |
| n027 | definition | 2308.11432 p4 | yes | test | yes |
| n028 | limitation | 2308.11432 p6 | no | dev | yes |
| n029 | limitation | 2201.11903 p4 | no | test | yes |
| n030 | numeric | 2201.11903 p1 | no | dev | yes |
| n031 | definition | 2309.15217 p3 | no | dev | partly -> rewritten -> yes |
| n032 | definition | 2309.15217 p3 | yes | test | yes |
| n034 | numeric | 2309.15217 p4 | yes | dev | partly -> rewritten -> yes |
| n035 | single-fact | 2311.09476 p2, p1 (alternatives) | no | dev | yes |
| n036 | single-fact | 2311.09476 p5 | yes | dev | yes |
| n037 | comparison | 2309.15217 p3, 2311.09476 p2 | no | dev | yes |
| n038 | numeric | 2306.05685 p1, p10 (alternatives) | no | test | yes |
| n039 | definition | 2306.05685 p5 | no | dev | yes |
| n040 | limitation | 2306.05685 p6 | yes | test | yes |
| n041 | limitation | 2104.08663 p2, p8 (alternatives) | no | test | yes |
| n042 | comparison | 2104.08663 p6 | no | dev | yes |
| n043 | numeric | 2004.12832 p2, p7 (alternatives) | no | dev | yes |
| n044 | numeric | 2112.01488 p1, p2 (alternatives) | no | test | yes |
| n045 | limitation | 2112.01488 p1 | no | dev | yes |
| n047 | limitation | 2112.01488 p10 | no | dev | yes |
| n048 | single-fact | 2402.03216 p1 | no | dev | yes |
| n049 | numeric | 2402.03216 p1 | yes | test | partly -> rewritten -> yes |
| n050 | definition | 2402.03216 p1 | no | dev | yes |
| n051 | single-fact | 2304.03442 p2 | no | dev | partly -> rewritten -> yes |
| n052 | definition | 2304.03442 p9 | no | dev | yes |
| n054 | definition | 2310.08560 p1 | no | dev | yes |
| n055 | limitation | 2310.08560 p7 | no | test | yes |
| n056 | comparison | 2307.03172 p2 | no | dev | yes |
| n057 | numeric | 2307.03172 p5 | no | dev | partly -> rewritten -> yes |
| n058 | definition | 2308.08155 p2 | no | dev | yes |
| n059 | single-fact | 2308.00352 p4 | no | dev | yes |
| n060 | numeric | 2308.00352 p2 | yes | test | partly -> rewritten -> yes |
| n062 | single-fact | 2312.10997 p2 | yes | dev | yes |
| n063 | limitation | 2312.10997 p3 | yes | dev | yes |
| n065 | comparison | 2310.11511 p3, 2401.15884 p4 | yes | dev | yes |
| n066 | comparison | 2004.04906 p5, 2104.08663 p2 | yes | test | yes |
| n067 | comparison | 2309.15217 p3, 2307.03172 p1 | yes | test | yes |

Where a split in this table disagrees with `gold_v2.json`, the file is authoritative.

### Drafts that did not make it

| id | reason |
|---|---|
| n011 | RETRO chunk length (m = 64). The quote is maths-italic text; 0 chunk coverage (the parser mangles the math glyphs). |
| n024 | Toolformer's "cannot chain tools" limitation. Its page (p11, after References) is not chunked, so it cannot be retrieved. It also copied a 6-word run from its quote. |
| n061 | MetaGPT executable feedback. The only verifiable passage is a vague one-line definition (round-1 partly); the mechanism is described elsewhere. |
| n022 | Toolformer's base model size: a trivial lookup. Cut to keep the set near 90. |
| n053 | The agent count in a figure caption: a trivial lookup. Cut to keep the set near 90. |
| n064 | Survey chunk-size trade-off. The quote starts mid-sentence, and the same generic claim appears in a noise paper about chunk size, so it only works when anchored. Cut. |

Questions deliberately not written, because the evidence is a table cell or ambiguous:

- Transformer EN-FR BLEU (the paper states two values).
- HyDE's method description was not mined in this pass (only qd12 covers HyDE). The block-order verifier now makes its two-column sentences quotable ("dense bottleneck to serve a lossy compressor" is contiguous in block order), so HyDE is the first place to add questions in v3.
- Anything only in an appendix.
