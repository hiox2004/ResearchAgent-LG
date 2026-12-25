# Appendix gold set (appendix-v1)

**Purpose.** `appendix_v1.json` is a small supplementary answer key. Every answer sits in an appendix or in the pages after the reference list. The old chunker (chunk-1) dropped those pages, and chunk-2 keeps them. The main gold set (`gold_v2.json`) has no appendix questions, so it cannot show whether keeping appendices helps. This set measures that gain: compare hybrid + rerank on this file against chunk-1 and chunk-2 runs.

**Limits, stated plainly.**
- 14 questions, one per paper, all in the `test` split. That is far too few for a confident average. A single question changes the score by about 7 points.
- The questions were drafted by an agent and checked mechanically (every quote is on its stated page of the PDF). No human has reviewed them.
- Each question avoids its paper's name and title words, so it is a fair test of keyword-free retrieval. Scores on this set are not comparable to `gold_v2.json` scores.
- Only seed papers (the frozen corpus's landmark list) are used. Papers picked by topic search are treated as distractors and are never used for gold questions.
- Each answer appears on exactly one page of its paper, so the page-level check is unambiguous.

**How to run it.** This is a command to run when you choose to. It is not run as part of building the set:

```
uv run python scripts/run_eval.py --retriever hybrid-rerank --gold evals/gold/appendix_v1.json --split all --level passage
```

Compare the result with a chunk-1 run on the same file. Report it as a paired comparison, not a single number.

**Checks.** `uv run pytest tests/test_gold_appendix.py -q` confirms the file loads, ids are unique, each question covers a different paper, no question contains its arXiv id, quote lengths are 8 to 40 words, and (when `data/pdfs` exists) every quote appears on its page.
