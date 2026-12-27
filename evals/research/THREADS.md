# Multi-turn research threads (threads-v0)

**Written before any run.** The rules below were fixed before the experiment, so they cannot be
bent after seeing results. The first experiment (`experiment-v0`, `Doc/RESULTS.md` 2f) tested
single questions and found no benefit. It could not test the ledger's main claim: that a
follow-up turn starts from earlier verified findings instead of from scratch. This set does.

**What a thread is.** 5 threads, 13 turns, 31 facts. Each follow-up turn is worded as a
follow-up ("Staying with the corrective-RAG paper from your last answer ..."), and its papers
overlap with earlier turns of the same thread. Facts and quotes are copied unchanged from
`questions.json` (already checked against the PDFs); only the wording is new. Agent-drafted,
not human-reviewed. The overlap is by design: it is the situation memory is for, so this set
favours the harness more than a random mix of questions would. A result here is an upper bound
on the benefit, not an average.

**Two arms, run turn by turn with a fresh Haiku subagent per turn** (a worker has no memory of
earlier turns, as in a real orchestrator-and-workers setup):

| | Baseline | Harness |
|---|---|---|
| Tools | `search_papers` only | all tools |
| Turn 1 | the question | the question, plus: open a session, record verified findings |
| Turn 2+ | the question **plus the earlier turns' final answers as text** (the orchestrator's own memory, so the baseline is not starved) | the question plus the session id, and `open_session(goal, resume_session_id=...)` |
| Cap | 20 tool calls per turn | 20 tool calls per turn |

**Primary metrics (fixed now):**
1. Real subagent tokens summed over **turns 2 and later** (from each completion notice).
2. Strict fact coverage on turns 2 and later (the unchanged rule in `research_score.py`:
   verified quote, same paper, containment or 60 percent word overlap). **Coverage at turn n
   counts every verified finding from turns 1 to n of that thread, in both arms**, because a fact
   found earlier and reused is still a fact the user has. (Decided before any run: a per-turn
   list would score reuse as zero and punish the very behaviour being tested.)
3. `search_papers` calls on turns 2 and later (redundant re-searching is what memory should cut).

**Secondary:** all-turns totals, output size, unverified findings, whether the harness arm used
the resume call, and coverage on turn 1 alone. The strict metric undercounts valid but different passages; it is not changed.
A paper-level count (did the run verify any quote from each needed paper) is reported as a
secondary, labelled as such.

**Decision rule, fixed now.** The memory claim is supported only if the harness arm has fewer
real tokens on turns 2+ AND coverage on turns 2+ is not lower by more than 0.10. Any other
outcome is reported as "not supported". n is 8 follow-up turns; with so few, only a large
difference counts.

**Known limits.** Small n. Haiku runs vary by run. Real tokens include about 50k of fixed
per-agent overhead that no harness can remove. The experiment has no LLM-alone or web-search
arm. The questions are about papers in the frozen corpus, so this does not test web research.

## Result (added after the run)

By the decision rule above the memory claim is **not supported**: on turns 2 and later the
harness used 403,512 real tokens against 373,029 (+8.2%) and made 35 `search_papers` calls
against 24. Strict coverage was 0.333 against 0.250 (2 facts in 18; inside the noise). Unverified
findings: first reported 0 against 3 (5 in all), corrected after review to 0 against 0 (a
matcher bug and cumulative counting). Full table and
limits: `Doc/RESULTS.md` section 2g. Raw data: `experiment-v1/`.
