"""Tests for the decision-support evals: loader validation, scoring, aggregation, the shipped set.

What: checks that (1) malformed question files are rejected with a clear error, (2) an
answer scores hits and supported hits correctly, (3) an empty answer scores zero, (4)
aggregation averages per answer and per question, and (5) every question shipped in
evals/decision/questions.json passes validation.
Why: a checklist that silently fails to match would make every score wrong without any
visible sign. How it fits: pure functions only, no models, no network; invalid files are
written into tmp_path.
"""

import copy
import json
from pathlib import Path

import pytest

from research_agent.config import ROOT
from research_agent.evals.decision import (
    DecisionQuestion,
    DecisionSetError,
    aggregate,
    load_decision_set,
    normalize,
    score_answer,
)

SHIPPED = ROOT / "evals" / "decision" / "questions.json"


def _item(item_id: str, keywords: list[str]) -> dict[str, object]:
    return {"id": item_id, "pitfall": f"pitfall {item_id}", "keywords": keywords, "source_hint": ""}


def _question(qid: str, n_items: int = 3) -> dict[str, object]:
    return {
        "id": qid,
        "question": "What are the options?",
        "constraint": "small team",
        "checklist": [_item(f"{qid}-{i}", [f"term{i}", f"alt{i}"]) for i in range(n_items)],
    }


def _set(questions: list[dict[str, object]]) -> dict[str, object]:
    return {
        "version": "decision-test",
        "review_status": "agent-drafted, not human-reviewed",
        "questions": questions,
    }


def _write(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _question_model(n_items: int = 3) -> DecisionQuestion:
    return DecisionQuestion.model_validate(_question("dq-test", n_items))


# ---- loader validation ---------------------------------------------------------------


def test_valid_file_loads(tmp_path: Path):
    dset = load_decision_set(_write(tmp_path, _set([_question("dq1"), _question("dq2")])))
    assert [q.id for q in dset.questions] == ["dq1", "dq2"]
    assert dset.version == "decision-test"


def test_duplicate_question_ids_rejected(tmp_path: Path):
    path = _write(tmp_path, _set([_question("dq1"), _question("dq1")]))
    with pytest.raises(DecisionSetError, match="duplicate question id 'dq1'"):
        load_decision_set(path)


def test_duplicate_item_ids_rejected(tmp_path: Path):
    question = _question("dq1")
    question["checklist"][1]["id"] = question["checklist"][0]["id"]  # type: ignore[index]
    with pytest.raises(DecisionSetError, match="duplicate checklist item id"):
        load_decision_set(_write(tmp_path, _set([question])))


@pytest.mark.parametrize("n_items", [2, 6])
def test_checklist_size_outside_3_to_5_rejected(tmp_path: Path, n_items: int):
    with pytest.raises(DecisionSetError, match="checklist has"):
        load_decision_set(_write(tmp_path, _set([_question("dq1", n_items)])))


def test_empty_keywords_rejected(tmp_path: Path):
    question = _question("dq1")
    question["checklist"][0]["keywords"] = []  # type: ignore[index]
    with pytest.raises(DecisionSetError, match="keywords"):
        load_decision_set(_write(tmp_path, _set([question])))


def test_blank_keyword_rejected(tmp_path: Path):
    question = _question("dq1")
    question["checklist"][0]["keywords"] = ["   "]  # type: ignore[index]
    with pytest.raises(DecisionSetError, match="empty keyword"):
        load_decision_set(_write(tmp_path, _set([question])))


def test_uppercase_keyword_rejected(tmp_path: Path):
    question = _question("dq1")
    question["checklist"][0]["keywords"] = ["Stale"]  # type: ignore[index]
    with pytest.raises(DecisionSetError, match="must be lowercase"):
        load_decision_set(_write(tmp_path, _set([question])))


def test_missing_field_reported_with_location(tmp_path: Path):
    question = _question("dq1")
    del question["constraint"]
    with pytest.raises(DecisionSetError, match="constraint"):
        load_decision_set(_write(tmp_path, _set([question])))


def test_not_json_and_wrong_top_level_rejected(tmp_path: Path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(DecisionSetError, match="not valid JSON"):
        load_decision_set(bad_json)
    with pytest.raises(DecisionSetError, match="top level must be a JSON object"):
        load_decision_set(_write(tmp_path, [1, 2]))


def test_empty_question_list_rejected(tmp_path: Path):
    with pytest.raises(DecisionSetError, match="no questions"):
        load_decision_set(_write(tmp_path, _set([])))


# ---- normalization and matching ----------------------------------------------------


def test_normalize_folds_case_hyphens_and_curly_apostrophes():
    assert normalize("Re-Index\u2019s  NOW") == "re index's now"
    assert normalize("re index") == normalize("RE-INDEX")


def test_keyword_matches_whole_word_start_only():
    keyword_question = DecisionQuestion.model_validate(
        {
            "id": "q",
            "question": "q",
            "constraint": "c",
            "checklist": [
                _item("q-a", ["rag"]),  # must not match inside "drag"
                _item("q-b", ["truncat"]),  # a stem: matches "truncated"
                _item("q-c", ["stale"]),
            ],
        }
    )
    score = score_answer(keyword_question, "The drag stack; inputs were truncated.", [])
    hits = {i.item_id: i.hit for i in score.items}
    assert hits == {"q-a": False, "q-b": True, "q-c": False}


# ---- scoring -----------------------------------------------------------------------


def test_hit_without_citation_is_not_supported():
    question = _question_model()
    score = score_answer(question, "We saw term0 in the docs.", [])
    assert score.items[0].hit is True
    assert score.items[0].supported is False
    assert score.coverage == pytest.approx(1 / 3)
    assert score.supported_coverage == 0.0


def test_hit_with_cited_keyword_is_supported():
    question = _question_model()
    score = score_answer(
        question,
        "Watch for term0 and alt1.",
        ["The chunk discusses alt1 in detail."],
    )
    by_id = {i.item_id: i for i in score.items}
    assert by_id["dq-test-0"].hit and not by_id["dq-test-0"].supported
    assert by_id["dq-test-1"].hit and by_id["dq-test-1"].supported
    assert not by_id["dq-test-2"].hit and not by_id["dq-test-2"].supported
    assert score.coverage == pytest.approx(2 / 3)
    assert score.supported_coverage == pytest.approx(1 / 3)


def test_citation_alone_never_creates_a_hit():
    question = _question_model()
    score = score_answer(question, "A generic answer.", ["term0 term1 term2 alt0"])
    assert score.coverage == 0.0
    assert score.supported_coverage == 0.0


def test_empty_answer_scores_zero_even_with_citations():
    question = _question_model()
    for answer in ["", "   \n\t  "]:
        score = score_answer(question, answer, ["term0 term1 term2"])
        assert score.coverage == 0.0
        assert score.supported_coverage == 0.0
        assert not any(i.hit or i.supported for i in score.items)


def test_all_items_hit_and_supported_gives_full_score():
    question = _question_model()
    answer = "term0 term1 term2"
    score = score_answer(question, answer, [answer])
    assert score.coverage == 1.0
    assert score.supported_coverage == 1.0


# ---- aggregation -------------------------------------------------------------------


def test_aggregate_averages_per_answer_and_per_question():
    question = _question_model()
    full = score_answer(question, "term0 term1 term2", ["term0 term1 term2"])
    none = score_answer(question, "", [])
    # Two answers to the same question, one to another question with the same shape.
    other = score_answer(DecisionQuestion.model_validate(_question("dq-other")), "term0", ["term0"])
    summary = aggregate([full, none, other])
    assert summary.n_answers == 3
    assert summary.mean_coverage == pytest.approx((1.0 + 0.0 + 1 / 3) / 3)
    assert summary.mean_supported_coverage == pytest.approx((1.0 + 0.0 + 1 / 3) / 3)
    assert summary.by_question["dq-test"].n_answers == 2
    assert summary.by_question["dq-test"].mean_coverage == pytest.approx(0.5)
    assert summary.by_question["dq-other"].mean_coverage == pytest.approx(1 / 3)


def test_aggregate_of_nothing_is_zero():
    summary = aggregate([])
    assert summary.n_answers == 0
    assert summary.mean_coverage == 0.0
    assert summary.by_question == {}


# ---- shipped question set ------------------------------------------------------------


def test_every_shipped_question_passes_validation():
    dset = load_decision_set(SHIPPED)
    assert dset.version == "decision-v0"
    assert dset.review_status == "agent-drafted, not human-reviewed"
    assert len(dset.questions) == 10
    for question in dset.questions:
        assert 3 <= len(question.checklist) <= 5, question.id
        for item in question.checklist:
            assert item.keywords, (question.id, item.id)
            assert all(k == k.lower() and k.strip() for k in item.keywords), item.id


def test_shipped_checklists_are_not_trivially_hit_by_an_empty_answer():
    dset = load_decision_set(SHIPPED)
    for question in dset.questions:
        score = score_answer(question, "", [])
        assert score.coverage == 0.0


def test_validation_does_not_mutate_input(tmp_path: Path):
    data = _set([_question("dq1")])
    snapshot = copy.deepcopy(data)
    load_decision_set(_write(tmp_path, data))
    assert data == snapshot
