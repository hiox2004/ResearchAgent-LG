"""Turning agent-drafted questions into the final gold set, with every filter explained.

What: reads draft question files, drops the ones that fail mechanical checks, applies a
second reviewer's verdicts, and merges the survivors into one versioned gold file.
Why: the gold set is the answer key for every later score, and no human reads each
question (a deliberate trade-off recorded in the plan). So the checks must be strict and
every rejection must be counted and explained, never silent. How it fits:
scripts/build_gold.py is the thin command-line edge; the result feeds the eval runner.

Filters, in order:
1. schema: the line must parse as a GoldQuestion.
2. quote: every expected quote must really appear on its page of the PDF.
3. copied: the question must not repeat a long run of words from its own quote, because a
   question that is a copy of the answer makes retrieval trivially easy for keyword search.
4. duplicate: the same question text, or the same answer passage, is kept only once.
5. review: an independent reviewer must have judged the quote as answering the question.

After filtering, gold-v2 also assigns a held-out split (`assign_splits`): about two
thirds "dev" (look at it, tune on it) and one third "test" (report final claims on it,
never tune on it). See evals/gold/README.md for the rule.
"""

import json
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from research_agent.evals.gold import GoldQuestion, GoldSet
from research_agent.evals.quote_check import normalize, verify_quote
from research_agent.ingestion.pdf_text import pdf_for_arxiv_id

# Concept: copy detection by longest shared word run. Two sentences about the same topic
# share many single words, but sharing six words in a row means one was copied from the
# other. Six is long enough to ignore ordinary phrases like "in the context of the".
MAX_SHARED_RUN = 6

REVIEW_STATUS = (
    "agent-drafted, mechanically verified (quotes exist on their pages), "
    "independently cross-checked by a second agent; not human-reviewed"
)


def longest_shared_run(a: str, b: str) -> int:
    """Length, in words, of the longest run of consecutive words that appears in both."""
    wa, wb = normalize(a).split(), normalize(b).split()
    best = 0
    # Classic dynamic programming for the longest common substring, over words.
    # prev[j] is the length of the common run ending at wa[i-1] and wb[j-1].
    prev = [0] * (len(wb) + 1)
    for i in range(1, len(wa) + 1):
        cur = [0] * (len(wb) + 1)
        for j in range(1, len(wb) + 1):
            if wa[i - 1] == wb[j - 1]:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


@dataclass
class BuildReport:
    drafted: int = 0
    kept: list[GoldQuestion] = field(default_factory=list)
    rejected: Counter = field(default_factory=Counter)  # reason -> count
    rejected_ids: dict[str, str] = field(default_factory=dict)  # question id -> reason

    def reject(self, qid: str, reason: str) -> None:
        self.rejected[reason] += 1
        self.rejected_ids[qid] = reason


def _default_verifier(arxiv_id: str, page: int, quote: str) -> bool:
    return verify_quote(pdf_for_arxiv_id(arxiv_id), page, quote)


def build_gold(
    draft_paths: list[Path],
    verdicts: dict[str, str] | None,
    # `verify(arxiv_id, page, quote) -> bool` is injectable so tests need no real PDFs.
    verify: Callable[[str, int, str], bool] = _default_verifier,
    max_shared_run: int = MAX_SHARED_RUN,
) -> BuildReport:
    """Apply every filter and return the report. `verdicts` maps question id to yes/partly/no.

    verdicts=None means no review was done, and every question is rejected at the review
    step rather than silently trusted.
    """
    report = BuildReport()
    seen_texts: set[str] = set()
    seen_passages: set[tuple] = set()

    for path in draft_paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            report.drafted += 1
            try:
                question = GoldQuestion.model_validate(json.loads(line))
            except (ValidationError, json.JSONDecodeError):
                report.reject(f"{path.name}:line{report.drafted}", "invalid schema")
                continue

            if not all(verify(p.arxiv_id, p.page, p.quote) for p in question.expected):
                report.reject(question.id, "quote not found on page")
                continue

            if any(
                longest_shared_run(question.question, p.quote) >= max_shared_run
                for p in question.expected
            ):
                report.reject(question.id, "question copies its quote")
                continue

            text_key = normalize(question.question)
            passage_key = tuple(
                sorted((p.arxiv_id, p.page, normalize(p.quote)) for p in question.expected)
            )
            if text_key in seen_texts or passage_key in seen_passages:
                report.reject(question.id, "duplicate")
                continue
            seen_texts.add(text_key)
            seen_passages.add(passage_key)

            if verdicts is None or verdicts.get(question.id) != "yes":
                report.reject(question.id, "review did not confirm")
                continue

            report.kept.append(question)

    report.kept.sort(key=lambda q: q.id)
    return report


# Concept: a fixed seed. The split must be the same every time the set is rebuilt, or a
# question could silently move from test to dev and leak into tuning.
SPLIT_SEED = 20261220
TEST_EVERY = 3  # one question in three goes to test


def _strata(q: GoldQuestion) -> list[tuple[str, object]]:
    """The attributes a split must stay balanced on, each as a (kind, value) pair."""
    return [
        ("qtype", q.qtype),
        ("paper", q.expected[0].arxiv_id),
        ("cross_paper", len({p.arxiv_id for p in q.expected}) > 1),
        ("names_source", q.names_source),
    ]


def assign_splits(
    questions: list[GoldQuestion], seed: int = SPLIT_SEED, every: int = TEST_EVERY
) -> list[GoldQuestion]:
    """Return copies of the questions with `split` set to "dev" or "test" (1 in `every`).

    Concept: balanced (stratified) assignment by greedy deficit. Questions are visited in
    a seeded random order. For each one we ask, for every stratum it belongs to (its type,
    its paper, cross-paper or not, names-its-paper or not): how far is that stratum's test
    count behind its fair share (1/every of the questions seen so far)? If the deficits
    add up to more than zero, the question goes to test. A plain random draw can by chance
    put most of one paper or one question type on one side; this keeps every stratum close
    to the target ratio at once, and the fixed seed makes it reproducible.
    """
    rng = random.Random(seed)
    order = sorted(questions, key=lambda q: q.id)
    rng.shuffle(order)
    target = 1 / every
    seen: Counter = Counter()
    in_test: Counter = Counter()
    split_of: dict[str, str] = {}
    for q in order:
        strata = _strata(q)
        deficit = sum(target * (seen[s] + 1) - in_test[s] for s in strata)
        is_test = deficit > 0
        for s in strata:
            seen[s] += 1
            in_test[s] += is_test
        split_of[q.id] = "test" if is_test else "dev"
    return sorted(
        (q.model_copy(update={"split": split_of[q.id]}) for q in questions), key=lambda q: q.id
    )


def to_gold_set(
    report: BuildReport,
    version: str,
    snapshot_version: str,
    review_status: str = REVIEW_STATUS,
    questions: list[GoldQuestion] | None = None,
) -> GoldSet:
    """Wrap the kept questions (or `questions`, e.g. after assign_splits) in a GoldSet."""
    return GoldSet(
        version=version,
        snapshot_version=snapshot_version,
        review_status=review_status,
        questions=report.kept if questions is None else questions,
    )
