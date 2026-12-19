"""Tests for the eval runner and its dummy retrievers. No network, no real corpus.

What: builds a tiny 3-question gold set in the test and runs the oracle, empty and random
retrievers through run_eval(). Why: the oracle must score exactly 1.0 and the empty
retriever exactly 0.0, so these tests prove the metrics wiring is right before any real
retriever is measured. How it fits: each test writes into pytest's tmp_path, and a fixed
`now` makes folder names predictable.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from research_agent.evals.dummies import EmptyRetriever, OracleRetriever, RandomRetriever
from research_agent.evals.gold import ExpectedPassage, GoldQuestion, GoldSet
from research_agent.evals.runner import run_eval

# Concept: a fixed clock. run_eval takes `now` as a parameter, so the test controls the
# timestamp and the folder name is the same on every run.
FIXED_NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def _gold() -> GoldSet:
    # Three questions. q2 is a comparison with two expected passages from two papers, so
    # the test exercises the "every target must be found" case, not just one-hit questions.
    return GoldSet(
        version="gold-test",
        snapshot_version="snap-test",
        review_status="draft",
        questions=[
            GoldQuestion(
                id="q1",
                question="What is RAG?",
                qtype="definition",
                expected=[ExpectedPassage(arxiv_id="2005.11401", page=1, quote="RAG combines")],
            ),
            GoldQuestion(
                id="q2",
                question="How does A compare with B?",
                qtype="comparison",
                expected=[
                    ExpectedPassage(arxiv_id="2005.11401", page=2, quote="A uses"),
                    ExpectedPassage(arxiv_id="2009.00001", page=5, quote="B uses"),
                ],
            ),
            GoldQuestion(
                id="q3",
                question="How many tokens?",
                qtype="numeric",
                expected=[ExpectedPassage(arxiv_id="2010.00002", page=3, quote="512 tokens")],
            ),
        ],
    )


CANDIDATES = [(f"2001.{i:05d}", page) for i in range(1, 4) for page in range(1, 11)]


def _read_metrics(run_dir: Path) -> dict:
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("level", ["paper", "page"])
def test_oracle_scores_perfect_at_both_levels(tmp_path, level):
    gold = _gold()
    run_dir = run_eval(
        gold, OracleRetriever(gold), k=5, level=level, runs_dir=tmp_path, now=lambda: FIXED_NOW
    )
    overall = _read_metrics(run_dir)["overall"]
    assert overall["recall"]["mean"] == pytest.approx(1.0)
    assert overall["mrr"]["mean"] == pytest.approx(1.0)
    assert overall["ndcg"]["mean"] == pytest.approx(1.0)


def test_empty_scores_zero(tmp_path):
    run_dir = run_eval(
        _gold(), EmptyRetriever(), k=5, level="page", runs_dir=tmp_path, now=lambda: FIXED_NOW
    )
    overall = _read_metrics(run_dir)["overall"]
    assert overall["recall"]["mean"] == 0.0
    assert overall["mrr"]["mean"] == 0.0
    assert overall["ndcg"]["mean"] == 0.0


def test_random_is_deterministic_with_fixed_seed(tmp_path):
    gold = _gold()
    first = run_eval(
        gold,
        RandomRetriever(CANDIDATES, seed=7),
        k=3,
        level="page",
        runs_dir=tmp_path,
        now=lambda: FIXED_NOW,
    )
    second = run_eval(
        gold,
        RandomRetriever(CANDIDATES, seed=7),
        k=3,
        level="page",
        runs_dir=tmp_path,
        now=lambda: FIXED_NOW,
    )
    # Same seed, same picks: the per-question file must be byte-identical.
    assert (first / "results.jsonl").read_text(encoding="utf-8") == (
        second / "results.jsonl"
    ).read_text(encoding="utf-8")


def test_run_folder_has_three_files(tmp_path):
    gold = _gold()
    run_dir = run_eval(
        gold, OracleRetriever(gold), k=5, level="page", runs_dir=tmp_path, now=lambda: FIXED_NOW
    )
    assert run_dir.name == "20260102T030405Z-oracle"
    for name in ("manifest.json", "metrics.json", "results.jsonl"):
        assert (run_dir / name).is_file()


def test_results_has_one_line_per_question(tmp_path):
    gold = _gold()
    run_dir = run_eval(
        gold, OracleRetriever(gold), k=5, level="page", runs_dir=tmp_path, now=lambda: FIXED_NOW
    )
    lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(gold.questions)
    assert [json.loads(line)["id"] for line in lines] == ["q1", "q2", "q3"]


def test_manifest_records_gold_version_and_corpus_hash(tmp_path):
    gold = _gold()
    run_dir = run_eval(
        gold,
        OracleRetriever(gold),
        k=5,
        level="page",
        runs_dir=tmp_path,
        extra={"corpus_hash": "abc123"},
        now=lambda: FIXED_NOW,
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"]["gold_version"] == "gold-test"
    assert manifest["extra"]["corpus_hash"] == "abc123"
    assert manifest["config"] == {"retriever": "oracle", "k": 5, "level": "page"}


def test_per_qtype_breakdown_is_present(tmp_path):
    gold = _gold()
    run_dir = run_eval(
        gold, EmptyRetriever(), k=5, level="page", runs_dir=tmp_path, now=lambda: FIXED_NOW
    )
    by_qtype = _read_metrics(run_dir)["by_qtype"]
    assert set(by_qtype) == {"definition", "comparison", "numeric"}
    assert set(by_qtype["comparison"]) == {"recall", "mrr", "ndcg"}


def test_same_timestamp_gets_a_suffixed_folder(tmp_path):
    gold = _gold()
    first = run_eval(
        gold, OracleRetriever(gold), k=5, level="page", runs_dir=tmp_path, now=lambda: FIXED_NOW
    )
    second = run_eval(
        gold, OracleRetriever(gold), k=5, level="page", runs_dir=tmp_path, now=lambda: FIXED_NOW
    )
    assert first != second
    assert second.name == "20260102T030405Z-oracle-2"
    assert (second / "metrics.json").is_file()


def test_oracle_rejects_unknown_question(tmp_path):
    # An unknown question must fail loudly, not score as a silent zero.
    with pytest.raises(KeyError):
        OracleRetriever(_gold()).retrieve("a question that is not in the set", k=5)


def test_random_returns_distinct_items_up_to_k():
    items = RandomRetriever(CANDIDATES, seed=1).retrieve("anything", k=5)
    keys = [(i.arxiv_id, i.page) for i in items]
    assert len(items) == 5
    assert len(set(keys)) == 5
