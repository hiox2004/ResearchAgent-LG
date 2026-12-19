"""Tests for the grader component eval: pair building and scoring, with no network.

The fake LLM answers from the chunk text it is shown, so every expected score can be
worked out by hand from the tiny gold set and chunk list below.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

import pytest
from pydantic import BaseModel

from research_agent.evals.gold import ExpectedPassage, GoldQuestion, GoldSet
from research_agent.evals.grader_eval import (
    GraderPair,
    PairKind,
    build_grader_pairs,
    evaluate_grader,
    write_grader_report,
)
from research_agent.models.llm import LLMError
from research_agent.schemas import Chunk

T = TypeVar("T", bound=BaseModel)

QUOTE_A = "the retriever returns dense vectors for each passage"
QUOTE_B = "the reranker scores pairs with a cross encoder"


def make_chunk(chunk_id: str, arxiv_id: str, page: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"{arxiv_id}v1",
        arxiv_id=arxiv_id,
        arxiv_version=1,
        chunk_index=0,
        page=page,
        section="Method",
        text=text,
        content_hash="x",
        pdf_sha256="x",
        parser_version="p1",
        chunker_version="c1",
    )


def make_gold() -> GoldSet:
    question = GoldQuestion(
        id="q1",
        question="How does the retriever work?",
        qtype="single-fact",
        expected=[ExpectedPassage(arxiv_id="A", page=2, quote=QUOTE_A)],
    )
    return GoldSet(
        version="gold-test",
        snapshot_version="snap-test",
        review_status="test only",
        questions=[question],
    )


def make_chunks() -> list[Chunk]:
    return [
        # Paper A, page 2: the chunk that holds the quote (the positive).
        make_chunk("A:0", "A", 2, f"intro text. {QUOTE_A}. more text"),
        # Paper A, page 2: a weaker chunk with no quote words at all.
        make_chunk("A:1", "A", 2, "unrelated words about training schedules only"),
        # Paper A, page 5: a different page of the same paper (hard negative candidate).
        make_chunk("A:2", "A", 5, "limitations of the approach are discussed here"),
        # Paper B: a different paper (easy negative candidates).
        make_chunk("B:0", "B", 1, "a cross encoder is used elsewhere in paper B"),
        make_chunk("B:1", "B", 3, "appendix tables with hyperparameters"),
    ]


class FakeLLM:
    """Says relevant=True when the chunk (shown in the user message) contains `needle`."""

    def __init__(self, needle: str, fail_on: str | None = None) -> None:
        self.model = "fake:3b"
        self._needle = needle
        self._fail_on = fail_on

    def generate_json(self, system: str, user: str, schema: type[T]) -> T:
        if self._fail_on is not None and self._fail_on in user:
            raise LLMError("fake model gave no valid answer")
        relevant = self._needle in user
        return schema.model_validate({"reason": "fake", "relevant": relevant})


def test_positive_is_the_chunk_with_the_most_quote_overlap():
    pairs = build_grader_pairs(make_gold(), make_chunks(), seed=0)
    positives = [p for p in pairs if p.kind == "pos"]
    assert len(positives) == 1
    assert positives[0].chunk_id == "A:0"
    assert positives[0].label is True


def test_passage_is_skipped_when_no_chunk_holds_enough_of_the_quote():
    chunks = [make_chunk("A:1", "A", 2, "unrelated words about training schedules only")]
    assert build_grader_pairs(make_gold(), chunks, seed=0) == []


def test_hard_negative_is_same_paper_other_page_without_the_quote():
    pairs = build_grader_pairs(make_gold(), make_chunks(), seed=0)
    hard = [p for p in pairs if p.kind == "hard_neg"]
    assert [p.chunk_id for p in hard] == ["A:2"]
    assert hard[0].label is False


def test_easy_negative_is_from_a_different_paper():
    pairs = build_grader_pairs(make_gold(), make_chunks(), seed=0)
    easy = [p for p in pairs if p.kind == "easy_neg"]
    assert len(easy) == 1
    assert easy[0].chunk_id.startswith("B:")
    assert easy[0].label is False


def test_pairs_are_deterministic_for_a_seed():
    first = build_grader_pairs(make_gold(), make_chunks(), seed=7)
    second = build_grader_pairs(make_gold(), make_chunks(), seed=7)
    assert first == second


def test_hard_negative_skipped_when_the_paper_has_one_page():
    chunks = [c for c in make_chunks() if c.chunk_id != "A:2"]
    kinds = [p.kind for p in build_grader_pairs(make_gold(), chunks, seed=0)]
    assert kinds == ["pos", "easy_neg"]


def test_evaluate_scores_a_perfect_grader_as_perfect():
    pairs = build_grader_pairs(make_gold(), make_chunks(), seed=0)
    # Oracle: relevant exactly when the chunk holds the gold quote.
    report = evaluate_grader(FakeLLM(needle=QUOTE_A), pairs)
    assert report.accuracy == 1.0
    assert report.precision == 1.0
    assert report.recall == 1.0
    assert report.hard_neg_recall == 1.0
    assert report.n_failures == 0
    assert report.n_by_kind == {"pos": 1, "hard_neg": 1, "easy_neg": 1}


def hand_pair(chunk_id: str, text: str, label: bool, kind: PairKind) -> GraderPair:
    return GraderPair(
        question_id="q",
        question="?",
        chunk_id=chunk_id,
        chunk_text=text,
        label=label,
        kind=kind,
    )


def test_evaluate_separates_precision_from_recall():
    pairs = [
        hand_pair("1", "yes", True, "pos"),
        hand_pair("2", "yes", False, "hard_neg"),
        hand_pair("3", "no", True, "pos"),
        hand_pair("4", "no", False, "easy_neg"),
    ]
    # The grader says relevant only for "yes" chunks: 1 true positive, 1 false positive
    # (the hard negative), 1 false negative (the "no" positive), 1 true negative.
    report = evaluate_grader(FakeLLM(needle="yes"), pairs)
    assert report.accuracy == 0.5
    assert report.precision == 0.5
    assert report.recall == 0.5
    assert report.hard_neg_recall == 0.0
    assert report.correct_by_kind == {"pos": 0.5, "hard_neg": 0.0, "easy_neg": 1.0}


def test_failures_count_as_wrong_answers_and_do_not_crash():
    pairs = build_grader_pairs(make_gold(), make_chunks(), seed=0)
    # The model fails on the positive chunk only. That is one missed positive (a false
    # negative), so recall falls to 0 while the two negatives are still scored normally.
    report = evaluate_grader(FakeLLM(needle=QUOTE_A, fail_on="intro text"), pairs)
    assert report.n_failures == 1
    assert report.recall == 0.0
    # Nothing was predicted relevant, so precision has no denominator and we report 0.0.
    assert report.precision == 0.0
    assert report.accuracy == pytest.approx(2 / 3)
    assert report.mean_seconds_per_call >= 0.0


def test_failure_on_a_negative_counts_as_a_false_positive():
    pairs = [hand_pair("2", "bad", False, "hard_neg")]
    report = evaluate_grader(FakeLLM(needle="never", fail_on="bad"), pairs)
    assert report.n_failures == 1
    assert report.accuracy == 0.0
    assert report.hard_neg_recall == 0.0


def test_empty_pair_list_is_refused():
    with pytest.raises(ValueError):
        evaluate_grader(FakeLLM(needle="x"), [])


def test_report_is_written_as_json_with_provenance(tmp_path: Path):
    pairs = build_grader_pairs(make_gold(), make_chunks(), seed=0)
    report = evaluate_grader(FakeLLM(needle=QUOTE_A), pairs)
    now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    path = write_grader_report(
        report,
        tmp_path,
        extra={"seed": 0, "gold_version": "gold-test", "corpus_hash": "abc"},
        now=now,
    )
    body = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "20260102T030405Z-fake_3b.json"  # the colon in the model name is gone
    assert body["model"] == "fake:3b"
    assert body["seed"] == 0
    assert body["gold_version"] == "gold-test"
    assert body["corpus_hash"] == "abc"
    assert body["n_pairs"] == 3
    assert body["n_by_kind"] == {"pos": 1, "hard_neg": 1, "easy_neg": 1}


def test_second_report_in_the_same_second_does_not_overwrite(tmp_path: Path):
    pairs = build_grader_pairs(make_gold(), make_chunks(), seed=0)
    report = evaluate_grader(FakeLLM(needle=QUOTE_A), pairs)
    now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    first = write_grader_report(report, tmp_path, extra={}, now=now)
    second = write_grader_report(report, tmp_path, extra={}, now=now)
    assert first != second
    assert second.name.endswith("-2.json")


def test_quote_b_is_not_used_by_quote_a_question():
    # Guard against a passage picking up another passage's quote: QUOTE_B appears in no chunk.
    chunks = [make_chunk("A:0", "A", 2, f"{QUOTE_A}")]
    gold = make_gold()
    gold.questions[0].expected.append(ExpectedPassage(arxiv_id="A", page=2, quote=QUOTE_B))
    pairs = build_grader_pairs(gold, chunks, seed=0)
    assert [p.kind for p in pairs] == ["pos"]
    assert isinstance(pairs[0], GraderPair)
    assert QUOTE_B not in pairs[0].chunk_text
