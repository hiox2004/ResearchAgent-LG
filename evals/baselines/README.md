# Baseline comparison (baselines-v0): our server vs "LLM alone" vs "LLM + web search"

**Written before any run.** PLAN section 1 asks for these baselines; they were never built. This is
a small first version. The question it answers is narrow: **when asked a question about the paper
corpus, whose citations are real, on the right page, and on the passage that answers it?** It does
not score whether the written answer is correct.

**Questions.** 12 test-split questions from `evals/gold/gold_v2.json`, chosen deterministically
(round-robin over question types, sorted by id): ids in `question_ids.json`. Gold is agent-drafted,
not human-reviewed (see `evals/gold/REVIEW_30.md`, not yet filled in). The workers saw only the
question text, never the gold passages.

**Arms.**
| Arm | What answers | Tools |
|---|---|---|
| `service` | our search server (hybrid + rerank), top 5 results, each result's quote is a citation | none (no model) |
| `llm_alone` | a Haiku worker from memory | none |
| `llm_web` | a Haiku worker | web search and page fetch only |

Workers must return citations as `{arxiv_id, page, quote}` (their best attempt at a verbatim
quote and the page it is on) plus a short answer. The `service` arm returns its own results.

**Metrics (fixed now), computed by `scripts/score_baselines.py` with the real PDF checks:**
1. **page_valid rate:** share of an arm's citations whose quote is really on the cited page of that
   paper's PDF (the same check as the research gate).
2. **answered rate:** share of questions where a page-valid citation matches a gold passage
   (same paper and the quote contains it or overlaps it by at least 60 percent of words), with
   the existing group-alternative rule. 95 percent bootstrap interval over questions.
3. **in-corpus rate** and **quote-in-paper rate** (the quote is on some page of the cited paper;
   a softer check) are reported as secondary.
4. Paired counts against `service` on the same questions.

**What would count as a win for the server:** a clearly higher page_valid rate and answered rate
than both baselines. **What would count as no win:** a tie or a loss on answered rate (then the
server's value is only that its citations are checkable, and the README says so).

**Limits (stated up front).** n = 12 questions, one run per arm, Haiku only, agent-drafted gold. An
answer can be correct and still score zero here if it cites a different valid passage than the
gold one. `llm_web` rarely knows page numbers, which hurts it on page_valid by design: the claim
being tested is that page-precise citations are hard without this server. Real tokens are not
compared. The model could have the papers memorised; that is allowed.
