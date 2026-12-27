"""Tests for multi-step research scoring (research_agent.evals.research_score).

What: checks fact coverage rules, the verification gate (unverified findings never cover a
fact), the per-arm totals (tool calls, approximate tokens, tokens per covered fact), the run
file loader, and the markdown and JSON output shape. Why: the harness comparison is only
believable if a quote that is not on the page can never raise a score. How it fits: every
test uses a fake verifier over tiny in-memory "pages", so nothing reads the real corpus.
The real question file is checked in tests/test_research_questions.py.
"""

import json

import pytest

from research_agent.evals.quote_check import normalize
from research_agent.evals.research_score import (
    Fact,
    Finding,
    Question,
    finding_covers,
    load_questions,
    load_runs,
    render_markdown,
    report_to_dict,
    score_runs,
    word_overlap,
)

PAGE_TEXT = {
    ("1111.00001", 1): "The retriever returns passages. RAG-Sequence uses one document per answer.",
    ("1111.00001", 2): "A second paper page discusses the token model and its retrieval budget.",
    ("2222.00002", 3): "BM25 remains a strong baseline for zero-shot text retrieval in this study.",
}


def fake_verify(arxiv_id: str, page: int, quote: str) -> bool:
    """A verifier over the in-memory pages above, using the same normalization as the real one."""
    text = PAGE_TEXT.get((arxiv_id, page))
    if text is None:
        return False
    return normalize(quote) in normalize(text)


def _fact(fid: str, arxiv_id: str, page: int, quote: str) -> Fact:
    return Fact(id=fid, arxiv_id=arxiv_id, page=page, quote=quote)


QUESTIONS = {
    "q1": Question(
        id="q1",
        question="made-up question",
        kind="compare",
        facts=(
            _fact("q1f1", "1111.00001", 1, "RAG-Sequence uses one document per answer"),
            _fact("q1f2", "2222.00002", 3, "BM25 remains a strong baseline for zero-shot text"),
        ),
    ),
    "q2": Question(
        id="q2",
        question="another made-up question",
        kind="aggregate",
        facts=(_fact("q2f1", "1111.00001", 2, "the token model and its retrieval budget"),),
    ),
}


def _finding(arxiv_id: str, page: int, quote: str, claim: str = "c") -> Finding:
    return Finding(arxiv_id=arxiv_id, page=page, quote=quote, claim=claim)


def test_word_overlap_uses_the_shorter_side():
    # Concept: the denominator is the shorter quote, so a long quote that contains a short
    # fact in full scores 1.0 on the fact's side.
    assert word_overlap("a b c d", "a b c d e f g h") == 1.0
    assert word_overlap("a b c d", "a b x y") == pytest.approx(0.5)
    assert word_overlap("", "a b") == 0.0


def test_containment_covers_without_a_page_match():
    fact = _fact("f", "1111.00001", 1, "RAG-Sequence uses one document per answer")
    finding = _finding("1111.00001", 9, "RAG-Sequence uses one document per answer exactly")
    assert finding_covers(finding, fact)


def test_different_paper_never_covers():
    fact = _fact("f", "1111.00001", 1, "RAG-Sequence uses one document per answer")
    finding = _finding("2222.00002", 1, "RAG-Sequence uses one document per answer")
    assert not finding_covers(finding, fact)


def test_overlap_needs_the_same_page():
    fact = _fact("f", "1111.00001", 1, "alpha beta gamma delta epsilon zeta")
    near = "alpha beta gamma delta epsilon omega"
    assert finding_covers(_finding("1111.00001", 1, near), fact)  # 5 of 6 words, same page
    assert not finding_covers(_finding("1111.00001", 2, near), fact)  # other page


def test_verified_findings_cover_and_unverified_never_do():
    runs = [
        {
            "question_id": "q1",
            "arm": "harness",
            "findings": [
                {
                    "arxiv_id": "1111.00001",
                    "page": 1,
                    "quote": "RAG-Sequence uses one document per answer",
                    "claim": "ok",
                },
                # Fake quote: not on the page, so it must not cover f2.
                {
                    "arxiv_id": "2222.00002",
                    "page": 3,
                    "quote": "BM25 remains a strong baseline for zero-shot text retrieval "
                    "and beats every dense model",
                    "claim": "invented",
                },
            ],
            "tool_calls": 3,
            "out_chars": 400,
        }
    ]
    records = [load_runs_from_dicts(runs)[0]]
    report = score_runs(QUESTIONS, records, fake_verify, arms=("harness",), n_resamples=50)
    s = report.arms["harness"]
    # Concept: the invented finding is not on page 3 in full, so it is counted as unverified.
    # f2's real quote is contained in neither finding, so f2 stays uncovered.
    assert s.unverified_findings == 1
    assert s.per_question["q1"][0] == 1
    assert s.per_question["q1"][1] == 2
    assert s.per_question["q1"][2] == pytest.approx(0.5)


def test_unverified_quote_cannot_cover_even_if_it_matches_the_fact():
    records = load_runs_from_dicts(
        [
            {
                "question_id": "q2",
                "arm": "baseline",
                "findings": [
                    {
                        "arxiv_id": "1111.00001",
                        "page": 2,
                        "quote": "the token model and its retrieval budget",
                        "claim": "",
                    }
                ],
                "tool_calls": 1,
                "out_chars": 40,
            }
        ]
    )
    # Verifier that rejects everything: the matching quote is not evidence.
    report = score_runs(QUESTIONS, records, lambda *_: False, arms=("baseline",), n_resamples=20)
    s = report.arms["baseline"]
    assert s.covered_facts == 0
    assert s.unverified_findings == 1
    assert s.tokens_per_covered_fact is None


def test_totals_tokens_and_missing_questions():
    records = load_runs_from_dicts(
        [
            {
                "question_id": "q1",
                "arm": "baseline",
                "findings": [],
                "tool_calls": 5,
                "out_chars": 1000,
            },
            {
                "question_id": "q2",
                "arm": "baseline",
                "findings": [
                    {
                        "arxiv_id": "1111.00001",
                        "page": 2,
                        "quote": "the token model and its retrieval budget",
                        "claim": "",
                    }
                ],
                "tool_calls": 2,
                "out_chars": 600,
            },
        ]
    )
    report = score_runs(
        QUESTIONS, records, fake_verify, arms=("baseline", "harness"), n_resamples=20
    )
    base = report.arms["baseline"]
    assert base.total_tool_calls == 7
    assert base.approx_tokens == (1000 + 600) // 4
    assert base.covered_facts == 1
    assert base.tokens_per_covered_fact == pytest.approx(400.0)
    assert base.questions_scored == 2
    assert report.questions_without_run["harness"] == ["q1", "q2"]
    assert report.arms["harness"].questions_scored == 0
    assert report.arms["harness"].tokens_per_covered_fact is None


def test_markdown_and_json_shape():
    records = load_runs_from_dicts(
        [
            {
                "question_id": "q2",
                "arm": "harness",
                "findings": [
                    {
                        "arxiv_id": "1111.00001",
                        "page": 2,
                        "quote": "the token model and its retrieval budget",
                        "claim": "",
                    }
                ],
                "tool_calls": 2,
                "out_chars": 80,
            },
        ]
    )
    report = score_runs(QUESTIONS, records, fake_verify, arms=("harness",), n_resamples=20)
    markdown = render_markdown(report, QUESTIONS)
    assert "| harness |" in markdown
    assert "| q1 | compare |" in markdown
    assert "No run for arm `harness` on: q1" in markdown
    data = report_to_dict(report)
    assert data["arms"]["harness"]["per_question"]["q2"]["covered"] == 1
    assert len(data["arms"]["harness"]["ci95"]) == 2
    json.dumps(data)  # must be serialisable


def test_loader_rejects_unknown_arm_and_repeated_runs(tmp_path):
    bad_arm = tmp_path / "bad_arm.jsonl"
    bad_arm.write_text(
        json.dumps({"question_id": "q1", "arm": "other", "findings": []}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unknown arm"):
        load_runs(bad_arm)

    repeated = tmp_path / "repeat.jsonl"
    line = json.dumps({"question_id": "q1", "arm": "baseline", "findings": []})
    repeated.write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="repeated run"):
        load_runs(repeated)


def test_question_loader_reads_facts(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": "x1",
                        "question": "?",
                        "kind": "compare",
                        "facts": [
                            {
                                "id": "x1f1",
                                "arxiv_id": "1111.00001",
                                "page": 1,
                                "quote": "abc def ghi",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = load_questions(path)
    assert loaded["x1"].facts[0].page == 1


def load_runs_from_dicts(rows):
    """Helper: write the rows as a JSONL file and load them with the real loader."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "runs.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return load_runs(path)
