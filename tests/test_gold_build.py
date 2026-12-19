"""Tests for the gold-set filters. Quote verification is injected, so no PDFs are needed."""

import json

from research_agent.evals.gold_build import build_gold, longest_shared_run


def line(qid, question, quote="the quoted passage is long enough to count here", page=1, arxiv="A"):
    return json.dumps(
        {
            "id": qid,
            "question": question,
            "qtype": "single-fact",
            "expected": [{"arxiv_id": arxiv, "page": page, "quote": quote}],
        }
    )


def write(tmp_path, *lines):
    path = tmp_path / "draft_x.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


ALWAYS = lambda a, p, q: True  # noqa: E731
YES = {"q1": "yes", "q2": "yes", "q3": "yes"}


def test_longest_shared_run():
    assert longest_shared_run("a b c d e", "x b c d y") == 3
    assert longest_shared_run("alpha beta", "gamma delta") == 0


def test_good_question_is_kept(tmp_path):
    report = build_gold([write(tmp_path, line("q1", "Why does it work?"))], YES, ALWAYS)
    assert [q.id for q in report.kept] == ["q1"]


def test_failed_quote_is_rejected(tmp_path):
    report = build_gold([write(tmp_path, line("q1", "Why?"))], YES, lambda a, p, q: False)
    assert not report.kept and report.rejected["quote not found on page"] == 1


def test_question_that_copies_its_quote_is_rejected(tmp_path):
    quote = "we trained the model for ten epochs on the full dataset"
    copied = "Did they say we trained the model for ten epochs on the full dataset?"
    report = build_gold([write(tmp_path, line("q1", copied, quote))], YES, ALWAYS)
    assert report.rejected["question copies its quote"] == 1


def test_duplicate_question_text_and_passage_are_dropped(tmp_path):
    lines = [line("q1", "Why?"), line("q2", "why?  "), line("q3", "Different words", page=1)]
    report = build_gold([write(tmp_path, *lines)], YES, ALWAYS)
    assert [q.id for q in report.kept] == ["q1"]
    assert report.rejected["duplicate"] == 2


def test_unreviewed_or_unconfirmed_questions_are_never_kept(tmp_path):
    path = write(tmp_path, line("q1", "Why?"))
    assert not build_gold([path], None, ALWAYS).kept
    assert not build_gold([path], {"q1": "partly"}, ALWAYS).kept


def test_bad_json_and_schema_are_counted_not_crashed(tmp_path):
    report = build_gold([write(tmp_path, "not json", '{"id": "q1"}')], YES, ALWAYS)
    assert report.rejected["invalid schema"] == 2
