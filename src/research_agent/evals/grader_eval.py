"""Component eval for the grader: how well does a small model judge single chunks?

What: `build_grader_pairs()` turns the gold set and the chunk files into labelled
(question, chunk, label) pairs; `evaluate_grader()` runs `grade_chunk` on each pair and
scores its yes/no answers; `write_grader_report()` saves the scores as one JSON file.
Why: there are two ways to evaluate a RAG system. An END-TO-END eval scores the final
answer (did the whole graph produce the right result?). A COMPONENT eval scores one
part on its own (did the grader say "relevant" for the right chunks?). End-to-end
numbers mix every part together, so a bad score cannot be pinned on one step. A
component eval isolates the grader, so we know whether it is fit to be trusted inside
the retrieve-and-verify loop before that loop is measured.

How it fits: scripts/eval_grader.py is the thin command-line edge. It reads the gold
set and the chunk files, builds the pairs, calls evaluate_grader and writes the report.
The grader itself lives in graph/grading.py and is not changed here.

Concept: three kinds of pair.
- pos: the chunk holds the gold quote. The grader should say relevant=True.
- hard_neg: a chunk from the SAME paper, on a DIFFERENT page, that does not hold the
  quote. It shares the paper's vocabulary, so a grader that only matches topic words
  will say yes. This kind shows whether the grader really reads the question.
- easy_neg: a random chunk from a DIFFERENT paper. Almost always off-topic, so it is a
  sanity check: a grader that fails here is broken, not merely strict.

Concept: precision vs recall. Recall asks "of the chunks that really help, how many did
the grader keep?" A grader that says yes to everything has recall 1.0. Precision asks
"of the chunks the grader kept, how many really help?" A grader that says yes to
everything has low precision. Accuracy alone can hide this: with one positive for
every negative, a lazy "no" scores 50%, so we report precision and recall too.

Concept: auto-labelled data and its limits. Labels here come from a rule (the quote
overlaps the chunk), not from a human reading each pair. That is cheap and repeatable,
but it is not the truth. A HARD NEGATIVE COULD ACTUALLY BE RELEVANT: a paper often
restates the same fact on several pages (abstract, introduction, conclusion), so a
"wrong" answer on a hard negative may be the grader being right. Hard-negative scores
are therefore a lower bound on quality, and they should be read next to a sample of
pairs checked by hand. Easy negatives are safer to trust, but they test less.

Concept: failures count as wrong. If the model cannot produce a valid answer
(LLMError), we do not drop the pair and we do not crash the run. The answer is scored
as the opposite of the label: a missed positive is a false negative, and a failed
negative is a false positive. Dropping failures would make a model that often fails
look better than it is.
"""

import json
import random
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from research_agent.evals.gold import GoldSet
from research_agent.evals.matching import PASSAGE_OVERLAP_THRESHOLD, quote_overlap
from research_agent.graph.grading import grade_chunk
from research_agent.models.llm import LLM, LLMError
from research_agent.schemas import Chunk

PairKind = Literal["pos", "hard_neg", "easy_neg"]

# Concept: the positive rule. A chunk must hold at least half of the gold quote to be
# called the answer. Below that, the gold passage is not really in the chunk set (for
# example the parser split it badly), so we skip that passage rather than label a chunk
# that does not contain it as relevant.
MIN_POSITIVE_OVERLAP = 0.5


class GraderPair(BaseModel):
    """One labelled example: is this chunk relevant to this question?"""

    question_id: str
    question: str
    chunk_id: str
    chunk_text: str
    label: bool  # True means the chunk really helps answer the question
    kind: PairKind


class GraderReport(BaseModel):
    """The scores of one grader on one pair set. Every rate is in 0..1."""

    model: str
    n_pairs: int
    n_by_kind: dict[str, int]
    n_failures: int  # LLMError cases; each one was counted as a wrong answer
    accuracy: float
    precision: float  # of the chunks the grader called relevant, the share truly relevant
    recall: float  # of the truly relevant chunks, the share the grader called relevant
    # Share of hard negatives the grader correctly rejected (answered relevant=False).
    # This is the "recall on hard_neg" of the spec: specificity, computed on that kind.
    hard_neg_recall: float
    correct_by_kind: dict[str, float]  # share correct, per kind
    mean_seconds_per_call: float


def _chunks_by_paper(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    # Concept: sorted order. Sorting by chunk_id before anything else means the same
    # chunk list always gives the same candidate lists, so the seed alone decides picks.
    grouped: dict[str, list[Chunk]] = {}
    for chunk in sorted(chunks, key=lambda c: c.chunk_id):
        grouped.setdefault(chunk.arxiv_id, []).append(chunk)
    return grouped


def _pair(question_id: str, question: str, chunk: Chunk, label: bool, kind: PairKind) -> GraderPair:
    return GraderPair(
        question_id=question_id,
        question=question,
        chunk_id=chunk.chunk_id,
        chunk_text=chunk.text,
        label=label,
        kind=kind,
    )


def build_grader_pairs(gold: GoldSet, chunks: list[Chunk], seed: int) -> list[GraderPair]:
    """Build labelled pairs from the gold set and the chunks. Same inputs, same output.

    For each expected passage, we make up to three pairs: the positive chunk, one hard
    negative and one easy negative. A passage whose positive cannot be found is skipped
    entirely (no negatives either), so every passage that is kept contributes a full set.
    """
    # Concept: one seeded random generator. Every random choice comes from this object in a
    # fixed order, so a rerun with the same seed makes the same picks.
    rng = random.Random(seed)
    by_paper = _chunks_by_paper(chunks)
    papers = sorted(by_paper)
    pairs: list[GraderPair] = []

    for question in gold.questions:
        for passage in question.expected:
            same_paper = by_paper.get(passage.arxiv_id, [])

            # POSITIVE: on the gold page, the chunk that shares the most of the quote.
            # max() returns the first best item, and the chunks are already sorted, so ties
            # are broken the same way every time.
            on_page = [
                (quote_overlap(c.text, passage.quote), c)
                for c in same_paper
                if c.page == passage.page
            ]
            if not on_page:
                continue
            best_overlap, positive = max(on_page, key=lambda item: item[0])
            if best_overlap < MIN_POSITIVE_OVERLAP:
                continue
            pairs.append(_pair(question.id, question.question, positive, True, "pos"))

            # HARD NEGATIVE: same paper, other page, and not holding the quote. The overlap
            # test stops a repeated quote on another page from being used as a negative.
            hard = [
                c
                for c in same_paper
                if c.page != passage.page
                and quote_overlap(c.text, passage.quote) < PASSAGE_OVERLAP_THRESHOLD
            ]
            if hard:
                pairs.append(
                    _pair(question.id, question.question, rng.choice(hard), False, "hard_neg")
                )

            # EASY NEGATIVE: a random chunk from any other paper.
            others = [c for p in papers if p != passage.arxiv_id for c in by_paper[p]]
            if others:
                pairs.append(
                    _pair(question.id, question.question, rng.choice(others), False, "easy_neg")
                )
    return pairs


def _rate(part: int, whole: int) -> float:
    # Concept: an empty group has no rate. We return 0.0 instead of dividing by zero, and
    # the n_by_kind field shows the reader that the group was empty.
    return part / whole if whole else 0.0


def evaluate_grader(llm: LLM, pairs: list[GraderPair]) -> GraderReport:
    """Run grade_chunk on every pair and score the answers against the labels."""
    if not pairs:
        raise ValueError("no grader pairs to score")

    tp = fp = fn = 0  # true positives, false positives, false negatives
    failures = 0
    seconds = 0.0
    n_by_kind: dict[str, int] = {}
    correct_by_kind: dict[str, int] = {}

    for pair in pairs:
        started = time.perf_counter()
        try:
            predicted = grade_chunk(llm, pair.question, pair.chunk_text).relevant
        except LLMError:
            # Concept: a failure is a wrong answer. Answering the opposite of the label
            # makes it a miss for a positive and a false alarm for a negative.
            failures += 1
            predicted = not pair.label
        seconds += time.perf_counter() - started

        n_by_kind[pair.kind] = n_by_kind.get(pair.kind, 0) + 1
        if predicted == pair.label:
            correct_by_kind[pair.kind] = correct_by_kind.get(pair.kind, 0) + 1
        if pair.label and predicted:
            tp += 1
        elif pair.label:
            fn += 1
        elif predicted:
            fp += 1

    n = len(pairs)
    total_correct = sum(correct_by_kind.values())
    return GraderReport(
        model=llm.model,
        n_pairs=n,
        n_by_kind=n_by_kind,
        n_failures=failures,
        accuracy=_rate(total_correct, n),
        precision=_rate(tp, tp + fp),
        recall=_rate(tp, tp + fn),
        hard_neg_recall=_rate(correct_by_kind.get("hard_neg", 0), n_by_kind.get("hard_neg", 0)),
        correct_by_kind={
            kind: _rate(correct_by_kind.get(kind, 0), count) for kind, count in n_by_kind.items()
        },
        mean_seconds_per_call=seconds / n,
    )


def _safe_name(model: str) -> str:
    # Model names such as "llama3.2:3b" contain a colon, which Windows does not allow in
    # file names. Anything outside a small safe set becomes an underscore.
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def write_grader_report(
    report: GraderReport,
    out_dir: Path,
    extra: dict[str, Any],
    now: datetime | None = None,
) -> Path:
    """Save the report as JSON under out_dir and return the file path.

    `extra` carries what the report itself does not know: the seed, the gold version and
    the corpus hash. Like run_eval's extra, it is copied into the file so a score can be
    traced back to the exact inputs that produced it.
    """
    stamp = (now or datetime.now(UTC)).astimezone(UTC)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = f"{stamp:%Y%m%dT%H%M%SZ}-{_safe_name(report.model)}"
    path = out_dir / f"{base}.json"
    # Concept: never overwrite. A second run in the same second gets a -2 suffix, the same
    # rule the eval runner uses for run folders.
    n = 2
    while path.exists():
        path = out_dir / f"{base}-{n}.json"
        n += 1
    body = {"timestamp": stamp.isoformat(), **extra, **report.model_dump()}
    path.write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
