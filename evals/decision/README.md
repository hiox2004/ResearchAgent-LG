# Decision-support evals (pilot)

**Status: pilot. No scores are reported yet.** This is a small set of ten agent-drafted questions. The checklists were written from general engineering knowledge, not reviewed by a human, and are not evidence about any system. Before any number from this set is quoted, the checklists need human authoring or review.

## What it measures

Retrieval metrics (recall, MRR, nDCG) say whether the right passage was found. They say nothing about whether an answer helps someone make a decision. This layer asks a different question, in the style of "I need X under constraint Y; what are the options and what goes wrong?"

Each question has a checklist of 3 to 5 known pitfalls. For an answer, the score is:

- **coverage**: the share of checklist items the answer mentions (a hit), where an item counts as hit when any of its keywords appears in the answer.
- **supported coverage**: the share of items that are hit AND whose keyword also appears in one of the chunks the answer cites. This checks that the claim has some evidence behind it. It does not check that the chunk says what the answer claims.

Results are reported as their own layer, next to the LLM-alone and LLM-plus-web-search baselines. They are never mixed with retrieval metrics.

## Files

- `questions.json`: the question set (`version` `decision-v0`, `review_status` "agent-drafted, not human-reviewed").
- `src/research_agent/evals/decision.py`: models, validating loader, scorer and aggregate.
- `scripts/score_decision.py`: reads answers, writes a report, prints a table.
- `tests/test_decision.py`: loader validation, matching, scoring, aggregation, and validation of the shipped set.

## How to use it

Write an empty answers file to fill in:

    uv run python scripts/score_decision.py --template evals/decision/answers_empty.jsonl

Each line of an answers file is one answer:

    {"question_id": "dq01", "answer": "...", "cited_chunks": ["chunk text", "..."]}

Score it:

    uv run python scripts/score_decision.py --answers my_answers.jsonl --out report.json

The report repeats the set's `version` and `review_status` and includes a caveat. Scores come with the review status, so they cannot be read without it.

## Limits

- **Keyword matching is a crude proxy.** A keyword in the answer does not prove the answer explains the pitfall. A correct explanation written with other words scores zero. Keywords match case-insensitively at the start of a word.
- **Supported is weak.** It only checks that a cited chunk contains a keyword from the same item.
- **Checklists are not authoritative.** They are a starting list of pitfalls, not a gold standard. Items can be wrong, missing, or too easy to hit.
- **Ten questions is too few** for intervals to mean much, and the questions were written by one agent.
- **`source_hint`** names a corpus paper only where the drafter recognised it. These ids were not checked against the paper titles, because the corpus manifest has no titles. Verify each one before relying on it. An empty hint means no claim.

## Before any claim

1. A human reviews every checklist item: is the pitfall real, is the keyword list fair, and is the item too easy or too hard to hit?
2. Answers are generated under fixed settings for each condition (LLM alone, LLM plus web search, and the corpus-grounded system), and the run manifest records them.
3. Scores are reported with the review status and the caveats above, and the number of questions is stated next to every result.
