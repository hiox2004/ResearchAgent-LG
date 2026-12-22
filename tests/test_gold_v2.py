"""Tests for the gold-v2 additions: any-of answer groups, the dev/test split, and the build.

What: checks that (1) passages sharing a `group` are alternatives (any one counts) while
ungrouped passages are all required, (2) the oracle still scores exactly 1.0 when a
question has alternatives, (3) gold-v1 style files load unchanged, (4) `select_split`
filters questions and tags the version, (5) `assign_splits` is deterministic and keeps
question types and papers balanced, and (6) the build accepts the new fields.
Why: gold-v2 changed what "the right answer" means for some questions. If the hit rule
or the oracle were wrong, every v2 score would be silently wrong. How it fits: pure
functions only, no PDFs and no corpus; the runner test writes into tmp_path.
"""

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest

from research_agent.evals.dummies import OracleRetriever
from research_agent.evals.gold import (
    ExpectedPassage,
    GoldQuestion,
    GoldSet,
    answer_targets,
    load_gold,
    select_split,
)
from research_agent.evals.gold_build import assign_splits, build_gold
from research_agent.evals.matching import relevance_flags
from research_agent.evals.retriever import RetrievedItem
from research_agent.evals.runner import run_eval


def item(arxiv_id: str, page: int, text: str = "") -> RetrievedItem:
    return RetrievedItem(arxiv_id=arxiv_id, page=page, text=text)


def test_grouped_passages_are_one_target_found_by_any_member():
    # The same fact on page 1 (abstract) and page 5 (results): finding either is a hit.
    expected = [
        ExpectedPassage(arxiv_id="A", page=1, quote="x", group="a"),
        ExpectedPassage(arxiv_id="A", page=5, quote="y", group="a"),
    ]
    flags, n = relevance_flags([item("A", 5)], expected, "page")
    assert (flags, n) == ([1], 1)
    # Finding both members still counts once: they are alternatives, not two answers.
    flags, n = relevance_flags([item("A", 1), item("A", 5)], expected, "page")
    assert (flags, n) == ([1, 0], 1)


def test_ungrouped_passages_are_all_required_next_to_a_group():
    # A comparison: paper B is required, paper A may be found on page 1 or page 5.
    expected = [
        ExpectedPassage(arxiv_id="A", page=1, quote="x", group="a"),
        ExpectedPassage(arxiv_id="A", page=5, quote="y", group="a"),
        ExpectedPassage(arxiv_id="B", page=2, quote="z"),
    ]
    assert len(answer_targets(expected)) == 2
    flags, n = relevance_flags([item("A", 5)], expected, "page")
    assert n == 2 and sum(flags) == 1  # recall 0.5: B is still missing


def test_oracle_is_perfect_with_alternatives(tmp_path: Path):
    quote_a = "the same fact is stated in the abstract of the paper"
    quote_b = "the same fact is stated again in the results section"
    gold = GoldSet(
        version="g",
        snapshot_version="s",
        review_status="test",
        questions=[
            GoldQuestion(
                id="q1",
                question="What fact?",
                qtype="single-fact",
                expected=[
                    ExpectedPassage(arxiv_id="A", page=1, quote=quote_a, group="a"),
                    ExpectedPassage(arxiv_id="A", page=5, quote=quote_b, group="a"),
                    ExpectedPassage(arxiv_id="B", page=2, quote="another required passage"),
                ],
            )
        ],
    )
    # Concept: the oracle returns one item per target. If it returned all three passages,
    # the second alternative would sit (unscored) above paper B and nDCG would drop.
    items = OracleRetriever(gold).retrieve("What fact?", 5)
    assert [(i.arxiv_id, i.page) for i in items] == [("A", 1), ("B", 2)]
    run_dir = run_eval(
        gold,
        OracleRetriever(gold),
        k=5,
        level="passage",
        runs_dir=tmp_path,
        now=lambda: datetime(2026, 1, 1, tzinfo=UTC),
    )
    overall = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["overall"]
    assert overall["recall"]["mean"] == overall["ndcg"]["mean"] == overall["mrr"]["mean"] == 1.0


def test_gold_v1_file_still_loads_with_defaults():
    gold = load_gold(Path(__file__).parents[1] / "evals" / "gold" / "gold_v1.json")
    assert gold.version == "gold-v1"
    assert all(q.split == "" and q.names_source is None for q in gold.questions)
    assert all(p.group == "" for q in gold.questions for p in q.expected)


def _questions(n: int) -> list[GoldQuestion]:
    qtypes = ["single-fact", "numeric", "definition", "comparison", "limitation"]
    return [
        GoldQuestion(
            id=f"q{i:03d}",
            question=f"question {i}?",
            qtype=qtypes[i % len(qtypes)],  # type: ignore[arg-type]
            expected=[ExpectedPassage(arxiv_id=f"P{i % 6}", page=1, quote="x")],
            names_source=i % 2 == 0,
        )
        for i in range(n)
    ]


def test_assign_splits_is_deterministic_and_balanced():
    qs = _questions(90)
    first = assign_splits(qs, seed=1)
    assert [q.split for q in first] == [q.split for q in assign_splits(qs, seed=1)]
    counts = Counter(q.split for q in first)
    assert set(counts) == {"dev", "test"}
    assert 25 <= counts["test"] <= 35  # about one third
    # Every question type and every paper gets some test questions, but not most of them.
    for key in (lambda q: q.qtype, lambda q: q.expected[0].arxiv_id):
        groups: dict[str, Counter] = {}
        for q in first:
            groups.setdefault(key(q), Counter())[q.split] += 1
        for c in groups.values():
            assert 0 < c["test"] < c["dev"] + 1


def test_select_split_filters_and_tags_the_version():
    gold = GoldSet(
        version="gold-v2",
        snapshot_version="s",
        review_status="r",
        questions=assign_splits(_questions(30), seed=3),
    )
    dev = select_split(gold, "dev")
    test = select_split(gold, "test")
    assert dev.version == "gold-v2:dev" and test.version == "gold-v2:test"
    assert len(dev.questions) + len(test.questions) == 30
    assert {q.id for q in dev.questions}.isdisjoint({q.id for q in test.questions})
    assert select_split(gold, "all") is gold
    with pytest.raises(ValueError):
        select_split(gold, "train")


def test_split_run_records_split_in_manifest(tmp_path: Path):
    gold = GoldSet(
        version="gold-v2",
        snapshot_version="s",
        review_status="r",
        questions=assign_splits(_questions(12), seed=3),
    )
    dev = select_split(gold, "dev")
    run_dir = run_eval(
        dev,
        OracleRetriever(dev),
        k=5,
        level="page",
        runs_dir=tmp_path,
        extra={"gold_split": "dev"},
        now=lambda: datetime(2026, 1, 1, tzinfo=UTC),
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"]["gold_split"] == "dev"
    assert manifest["extra"]["gold_version"] == "gold-v2:dev"


def test_build_accepts_v2_fields(tmp_path: Path):
    row = {
        "id": "n1",
        "question": "Which fact?",
        "qtype": "numeric",
        "expected": [
            {"arxiv_id": "A", "page": 1, "quote": "a quote that is long enough", "group": "a"},
            {"arxiv_id": "A", "page": 4, "quote": "another long enough quote", "group": "a"},
        ],
        "names_source": False,
        "origin": "new",  # provenance note: extra keys are ignored, not an error
    }
    path = tmp_path / "draft_v2.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    report = build_gold([path], {"n1": "yes"}, lambda a, p, q: True)
    assert [q.id for q in report.kept] == ["n1"]
    assert [p.group for p in report.kept[0].expected] == ["a", "a"]
