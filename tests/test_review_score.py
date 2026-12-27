"""Tests for the human-review scorer: parsing ticked boxes, counts, Wilson intervals, reports.

What: offline checks on a small fake filled review. It has one ok, one fix, one drop, one
question with no verdict and one with two verdicts (both unreviewed). Why: the review
numbers go into a decision about the gold set, so the counting rules are pinned: a question
counts only with exactly one verdict box, and the interval matches the known Wilson value.
How it fits: research_agent.evals.review_score holds the logic; nothing here reads the real
REVIEW_30.md or the corpus, so the tests run anywhere.
"""

import pytest

from research_agent.evals.review_score import (
    format_report,
    parse_review,
    summarize,
    wilson_interval,
)

FAKE_REVIEW = """# Gold-v2 human review

Instructions that must not be parsed as a question.

## 1. a01 (single-fact, split: test)

**Question:** Something?

- [x] Q1 The question is clear and answerable from one paper.
- [x] Q2 The quoted passage really answers the question.
- [x] Q3 The passage is the best/only place.
- [x] Q4 The question does not give away the answer.

Verdict: [x] ok  [ ] fix  [ ] drop

Notes:

## 2. a02 (numeric, split: dev)

- [x] Q1 The question is clear and answerable from one paper.
- [x] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place.
- [x] Q4 The question does not give away the answer.

Verdict: [ ] ok  [x] fix  [ ] drop

Notes: The quote stops before the year.
Add the year from the footnote on p4.

## 3. a03 (comparison, split: test)

- [ ] Q1 The question is clear and answerable from one paper.
- [x] Q2 The quoted passage really answers the question.
- [x] Q3 The passage is the best/only place.
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [x] drop

Notes: Needs two papers, so it cannot be answered from one.

## 4. a04 (definition, split: dev)

- [x] Q1 The question is clear and answerable from one paper.
- [x] Q2 The quoted passage really answers the question.
- [x] Q3 The passage is the best/only place.
- [x] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:

## 5. a05 (limitation, split: test)

- [x] Q1 The question is clear and answerable from one paper.
- [x] Q2 The quoted passage really answers the question.
- [x] Q3 The passage is the best/only place.
- [x] Q4 The question does not give away the answer.

Verdict: [x] ok  [x] fix  [ ] drop

Notes:

## 6. Not a question heading

- [x] Q1 This text must not leak into a question.
"""

UNFILLED_REVIEW = """# Gold-v2 human review

## 1. b01 (single-fact, split: test)

- [ ] Q1 The question is clear and answerable from one paper.
- [ ] Q2 The quoted passage really answers the question.
- [ ] Q3 The passage is the best/only place.
- [ ] Q4 The question does not give away the answer.

Verdict: [ ] ok  [ ] fix  [ ] drop

Notes:
"""


def test_parse_reads_ids_checks_and_verdicts_in_order() -> None:
    questions = parse_review(FAKE_REVIEW)
    assert [q.id for q in questions] == ["a01", "a02", "a03", "a04", "a05"]
    first = questions[0]
    assert first.verdict == "ok"
    assert first.checks == {"Q1": True, "Q2": True, "Q3": True, "Q4": True}


def test_multi_line_notes_and_missing_verdicts() -> None:
    questions = {q.id: q for q in parse_review(FAKE_REVIEW)}
    assert questions["a02"].notes == (
        "The quote stops before the year.\nAdd the year from the footnote on p4."
    )
    assert questions["a02"].checks["Q3"] is False
    # No verdict box ticked: not reviewed, even though the checks were answered.
    assert questions["a04"].verdict is None
    assert questions["a04"].reviewed is False
    # Two verdict boxes ticked: also not reviewed, because the decision is ambiguous.
    assert questions["a05"].verdict is None
    assert questions["a05"].reviewed is False


def test_summary_counts_only_exactly_one_verdict() -> None:
    summary = summarize(parse_review(FAKE_REVIEW))
    assert summary.total == 5
    assert summary.reviewed == 3
    assert (summary.ok, summary.fix, summary.drop) == (1, 1, 1)
    assert summary.acceptance == pytest.approx(1 / 3)
    assert summary.unreviewed_ids == ["a04", "a05"]
    assert [q.id for q in summary.flagged] == ["a02", "a03"]
    # Q1 ticked on a01 only (of 3 reviewed): a03 has it unticked, a02 ticked.
    assert summary.check_rates["Q1"] == pytest.approx(2 / 3)
    assert summary.check_rates["Q3"] == pytest.approx(2 / 3)


def test_wilson_interval_for_27_of_30() -> None:
    low, high = wilson_interval(27, 30)
    assert low == pytest.approx(0.744, abs=0.002)
    assert high == pytest.approx(0.966, abs=0.002)


def test_wilson_interval_stays_inside_zero_and_one() -> None:
    low, high = wilson_interval(30, 30)
    assert 0.0 < low < 1.0
    assert high == pytest.approx(1.0)
    low, high = wilson_interval(0, 30)
    assert low == pytest.approx(0.0)
    assert 0.0 < high < 0.2


def test_wilson_interval_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
    with pytest.raises(ValueError):
        wilson_interval(31, 30)


def test_unfilled_review_reports_zero_reviewed_with_message() -> None:
    summary = summarize(parse_review(UNFILLED_REVIEW))
    assert summary.reviewed == 0
    assert summary.acceptance is None
    assert summary.interval is None
    report = format_report(summary, "REVIEW_30.md")
    assert "No reviewed questions" in report
    assert "tick exactly one verdict box" in report


def test_report_lists_flagged_ids_with_notes() -> None:
    report = format_report(summarize(parse_review(FAKE_REVIEW)), "fake.md")
    assert "a02 [fix]: The quote stops before the year." in report
    assert "a03 [drop]: Needs two papers" in report
    assert "Not yet reviewed: a04, a05" in report
