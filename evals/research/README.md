# Multi-step research set (research-v0)

**Purpose.** `questions.json` tests whether a research run can gather several facts, from more
than one step or paper, that a single search would not find together. It is the measure for
ADR 007 ("How we will know it helps"): a plain `search_papers` run (baseline arm) against a run
that uses the harness (harness arm), scored on fact coverage per token.

**How it differs from gold-v2.** `evals/gold/gold_v2.json` asks one fact per question, and a
retriever passes by finding the right passage. Here each question needs 2 to 4 facts:
- `compare`: how two papers differ on one point ("how do X and Y differ on Z").
- `two_hop`: a fact that depends on a second paper, for example the retriever a method uses and
  what that retriever's own paper reports.
- `aggregate`: the numbers for three papers, collected in one answer.

A run that finds only one of the facts gets partial credit, so the score shows how far a run got,
not only whether it got there.

**Contents.** 18 questions (`r01` to `r18`), 2 to 4 facts each, 42 facts in all. Every fact has an
`arxiv_id`, a 1-based `page` and a `quote` copied from the PDF. Each quote is at least 40
characters and was checked with `verify_quote` against the frozen corpus PDF on its stated page.
The question text does not repeat any fact's quote. Only papers in the seed list
(`src/research_agent/ingestion/seeds.py`) are used; topic-search papers are never sources.

**Limits, stated plainly.**
- Agent-drafted and checked mechanically (the quotes are on their pages). No human has reviewed
  the questions or judged whether the facts answer them.
- 18 questions is a small set. A single question can move the mean coverage by 3 to 6 points.
  The bootstrap interval in the report shows how much a result can wobble.
- Coverage is measured by a word-overlap rule, not by a judge. A finding that paraphrases a fact
  without copying most of its words does not count.
- The numbers are indicative only. They do not show that the harness is better, only that a
  paired run can be compared on this set.

**Run file (JSONL).** One line per (question, arm):

```
{"question_id": "r05", "arm": "harness",
 "findings": [{"arxiv_id": "2005.11401", "page": 2, "quote": "...", "claim": "..."}],
 "tool_calls": 4, "out_chars": 2400}
```

- `arm` is `baseline` or `harness`. A repeated (question, arm) pair is an error.
- `out_chars` is the number of characters the run returned to the model. The report shows
  `out_chars / 4` as approximate tokens. These are output sizes, not billing tokens.

**Scoring rules.**
1. Each finding's quote is checked with `verify_quote` on the stated page of the paper's PDF
   (`pdf_for_arxiv_id`). A finding that fails, or whose PDF is missing, is counted as unverified
   and cannot cover any fact.
2. A verified finding covers a fact when it has the same `arxiv_id` and either its normalized
   quote contains the fact quote (or is inside it), or it shares at least 60 percent of the
   shorter quote's words on the same page.
3. Per question, coverage is covered facts over total facts. The arm's mean is the average over
   the questions it has a run for. Questions with no run are listed and left out of that mean.
4. Tokens per covered fact is the arm's approximate tokens divided by its covered facts.

**How to run.**

```
uv run python scripts/score_research.py --runs path/to/runs.jsonl --out path/to/scores.json
```

Tests: `uv run pytest tests/test_research_score.py tests/test_research_questions.py -q`. The
question-file test checks the quotes against the PDFs and is skipped when `data/pdfs` is absent.
