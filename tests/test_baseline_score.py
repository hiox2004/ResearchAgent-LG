"""Tests for baseline citation scoring (research_agent.evals.baseline_score).

What: checks the page-valid rule against the any-page rule, the group-alternative rule for
"answered", the paired counts against the service arm, a baseline arm with zero citations,
the in-corpus rate, and the run-file loader. Why: the comparison of service and the two
baselines is only believable if a citation off its page never counts as valid, and if
alternatives and paired questions are counted the same way the gold set means them. How it
fits: every test uses fake pages and fake corpus ids, so nothing reads the real corpus.
"""

import json
from pathlib import Path

import pytest

from research_agent.evals.baseline_score import (
    BaselineRun,
    Citation,
    load_baseline_runs,
    render_markdown,
    report_to_dict,
    score_baselines,
)
from research_agent.evals.gold import ExpectedPassage, GoldQuestion
from research_agent.provenance.quote_match import normalize

PAGES: dict[tuple[str, int], str] = {
    ("1111.00001", 1): "RAG-Sequence uses the same document to predict each target token.",
    ("1111.00001", 2): "A second page discusses the token model and its retrieval budget.",
    ("2222.00002", 3): "BM25 remains a strong baseline for zero-shot text retrieval here.",
}
CORPUS = {"1111.00001", "2222.00002"}


def fake_verify(arxiv_id: str, page: int, quote: str) -> bool:
    """Page check: the quote must be inside the text of that exact page."""
    text = PAGES.get((arxiv_id, page))
    return text is not None and normalize(quote) in normalize(text)


def fake_verify_anywhere(arxiv_id: str, quote: str) -> bool:
    """Any-page check: the quote must be inside some page of that paper."""
    return any(
        normalize(quote) in normalize(text) for (aid, _), text in PAGES.items() if aid == arxiv_id
    )


def fake_in_corpus(arxiv_id: str) -> bool:
    return arxiv_id in CORPUS


def passage(arxiv_id: str, page: int, quote: str, group: str = "") -> ExpectedPassage:
    return ExpectedPassage(arxiv_id=arxiv_id, page=page, quote=quote, group=group)


def question(qid: str, expected: list[ExpectedPassage]) -> GoldQuestion:
    return GoldQuestion(id=qid, question=f"question {qid}?", qtype="single-fact", expected=expected)


SEQ_QUOTE = "RAG-Sequence uses the same document to predict each target token."
TOKEN_QUOTE = "A second page discusses the token model and its retrieval budget."
BM25_QUOTE = "BM25 remains a strong baseline for zero-shot text retrieval here."


def cite(arxiv_id: str, page: int, quote: str) -> Citation:
    return Citation(arxiv_id=arxiv_id, page=page, quote=quote)


def run(qid: str, arm: str, *citations: Citation) -> BaselineRun:
    return BaselineRun(question_id=qid, arm=arm, citations=tuple(citations))


def score(questions: list[GoldQuestion], runs: list[BaselineRun]):
    return score_baselines(
        {q.id: q for q in questions},
        runs,
        fake_verify,
        fake_verify_anywhere,
        fake_in_corpus,
        n_resamples=50,
    )


def test_page_valid_is_stricter_than_quote_in_paper() -> None:
    # The quote is on page 1, but the citation says page 2: on the paper, not on the page.
    q = question("q1", [passage("1111.00001", 1, SEQ_QUOTE)])
    report = score([q], [run("q1", "llm_alone", cite("1111.00001", 2, SEQ_QUOTE))])
    arm = report.arms["llm_alone"]
    assert arm.citations == 1
    assert arm.page_valid_rate == 0.0
    assert arm.quote_in_paper_rate == 1.0
    assert arm.answered == 0


def test_citation_on_the_right_page_is_valid_and_answers() -> None:
    q = question("q1", [passage("1111.00001", 1, SEQ_QUOTE)])
    report = score([q], [run("q1", "service", cite("1111.00001", 1, SEQ_QUOTE))])
    arm = report.arms["service"]
    assert arm.page_valid_rate == 1.0
    assert arm.answered == 1
    assert arm.answered_by_question == {"q1": True}


def test_quote_not_in_paper_is_neither_valid_nor_in_paper() -> None:
    q = question("q1", [passage("1111.00001", 1, SEQ_QUOTE)])
    invented = "The model was trained on a trillion tokens of web text."
    report = score([q], [run("q1", "llm_web", cite("1111.00001", 1, invented))])
    arm = report.arms["llm_web"]
    assert arm.page_valid_rate == 0.0
    assert arm.quote_in_paper_rate == 0.0
    assert arm.answered == 0


def test_group_alternatives_need_only_one_member() -> None:
    # Two passages in one group are alternatives: finding either answers the question.
    q = question(
        "q1",
        [
            passage("1111.00001", 1, SEQ_QUOTE, group="g"),
            passage("1111.00001", 2, TOKEN_QUOTE, group="g"),
        ],
    )
    report = score([q], [run("q1", "llm_alone", cite("1111.00001", 2, TOKEN_QUOTE))])
    assert report.arms["llm_alone"].answered == 1


def test_ungrouped_passages_each_need_a_citation() -> None:
    # Two ungrouped passages are two targets (a comparison question): one citation is not enough.
    q = question(
        "q1",
        [passage("1111.00001", 1, SEQ_QUOTE), passage("2222.00002", 3, BM25_QUOTE)],
    )
    one = score([q], [run("q1", "service", cite("1111.00001", 1, SEQ_QUOTE))])
    both = score(
        [q],
        [
            run(
                "q1",
                "service",
                cite("1111.00001", 1, SEQ_QUOTE),
                cite("2222.00002", 3, BM25_QUOTE),
            )
        ],
    )
    assert one.arms["service"].answered == 0
    assert both.arms["service"].answered == 1


def test_paired_counts_against_service() -> None:
    qs = [
        question("both", [passage("1111.00001", 1, SEQ_QUOTE)]),
        question("svc_only", [passage("1111.00001", 2, TOKEN_QUOTE)]),
        question("arm_only", [passage("2222.00002", 3, BM25_QUOTE)]),
        question("neither", [passage("2222.00002", 3, BM25_QUOTE)]),
    ]
    runs = [
        run("both", "service", cite("1111.00001", 1, SEQ_QUOTE)),
        run("both", "llm_alone", cite("1111.00001", 1, SEQ_QUOTE)),
        run("svc_only", "service", cite("1111.00001", 2, TOKEN_QUOTE)),
        run("svc_only", "llm_alone", cite("1111.00001", 1, SEQ_QUOTE)),
        run("arm_only", "service", cite("1111.00001", 1, SEQ_QUOTE)),
        run("arm_only", "llm_alone", cite("2222.00002", 3, BM25_QUOTE)),
        run("neither", "service", cite("1111.00001", 1, SEQ_QUOTE)),
        run("neither", "llm_alone", cite("2222.00002", 1, BM25_QUOTE)),
    ]
    report = score(qs, runs)
    p = report.paired["llm_alone"]
    assert p.questions == 4
    assert p.both == 1
    assert p.service_only == 1
    assert p.arm_only == 1
    assert p.neither == 1


def test_paired_uses_only_questions_both_arms_ran() -> None:
    qs = [question("q1", [passage("1111.00001", 1, SEQ_QUOTE)])]
    runs = [
        run("q1", "service", cite("1111.00001", 1, SEQ_QUOTE)),
        run("q1", "llm_web", cite("1111.00001", 1, SEQ_QUOTE)),
    ]
    report = score(qs, runs)
    assert report.paired["llm_web"].questions == 1
    # llm_alone has no run at all, so no pair exists for it.
    assert report.paired["llm_alone"].questions == 0
    assert report.questions_without_run["llm_alone"] == ["q1"]


def test_arm_with_zero_citations_scores_without_dividing_by_zero() -> None:
    qs = [question("q1", [passage("1111.00001", 1, SEQ_QUOTE)])]
    report = score(qs, [run("q1", "llm_web")])
    arm = report.arms["llm_web"]
    assert arm.questions == 1
    assert arm.citations == 0
    assert arm.citations_per_question == 0.0
    assert arm.page_valid_rate is None
    assert arm.quote_in_paper_rate is None
    assert arm.in_corpus_rate is None
    assert arm.answered == 0
    text = render_markdown(report)
    assert "n/a" in text
    assert report_to_dict(report)["arms"]["llm_web"]["page_valid_rate"] is None


def test_in_corpus_rate_counts_citations_not_questions() -> None:
    qs = [question("q1", [passage("1111.00001", 1, SEQ_QUOTE)])]
    outside = cite("9999.99999", 1, SEQ_QUOTE)
    report = score(
        qs,
        [run("q1", "llm_alone", cite("1111.00001", 1, SEQ_QUOTE), outside)],
    )
    arm = report.arms["llm_alone"]
    assert arm.citations == 2
    assert arm.in_corpus_rate == 0.5
    assert arm.answered == 1


def test_unknown_arm_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    path.write_text(
        json.dumps({"question_id": "q1", "arm": "gpt_alone", "citations": []}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown arm"):
        load_baseline_runs(path)


def test_run_file_loads_citations_and_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    line = {
        "question_id": "q1",
        "arm": "service",
        "citations": [{"arxiv_id": "1111.00001", "page": 1, "quote": SEQ_QUOTE}],
    }
    path.write_text(json.dumps(line) + "\n\n", encoding="utf-8")
    runs = load_baseline_runs(path)
    assert runs == [run("q1", "service", cite("1111.00001", 1, SEQ_QUOTE))]


def test_repeated_run_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    line = json.dumps({"question_id": "q1", "arm": "service", "citations": []})
    path.write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="repeated run"):
        load_baseline_runs(path)


def test_run_for_unknown_question_is_an_error() -> None:
    with pytest.raises(ValueError, match="unknown question"):
        score([question("q1", [passage("1111.00001", 1, SEQ_QUOTE)])], [run("zz", "service")])
