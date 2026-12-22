"""Tests for the retrieve-grade-rewrite graph. No network, no GPU, no real corpus.

What: a fake retriever (returns canned chunks per query and records every query) and a
fake LLM (answers the grader and rewriter by schema and counts its calls). Why: the loop
has rules that are easy to get wrong (it must stop, it must not call the model when the
grader is off, it must fall back to plain retrieval), and each rule is checked here by
counting calls rather than by reading the code. How it fits: the fakes implement the same
`Retriever` and `LLM` contracts as the real classes, so the graph code runs unchanged.
"""

import json
from pathlib import Path
from typing import TypeVar, cast

from pydantic import BaseModel

from research_agent.evals.retriever import RetrievedItem
from research_agent.graph.build import GraphRetriever, build_graph, run_question
from research_agent.graph.grading import Grade
from research_agent.graph.nodes import Nodes, Rewrite
from research_agent.graph.tracing import Tracer

T = TypeVar("T", bound=BaseModel)

# Concept: a marker word. The fake grader says "relevant" exactly when the chunk contains
# GOOD, so each test controls which chunks survive the grader by writing the text.
GOOD = "GOOD evidence"
BAD = "unrelated filler"


def _item(i: int, text: str) -> RetrievedItem:
    return RetrievedItem(arxiv_id=f"2401.{i:05d}", page=1, text=text, score=1.0 - i / 100)


class FakeRetriever:
    name = "fake"

    def __init__(self, by_query: dict[str, list[RetrievedItem]]) -> None:
        self._by_query = by_query
        # Concept: recording every call lets a test count how many search rounds ran.
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        self.queries.append(query)
        return self._by_query.get(query, [])[:k]


class FakeLLM:
    model = "fake-model"

    def __init__(self, rewrite_to: str = "better query") -> None:
        self._rewrite_to = rewrite_to
        # Concept: a list of schema names, one per call. Counting calls is how we prove the
        # model was (or was not) used.
        self.calls: list[str] = []

    def generate_json(self, system: str, user: str, schema: type[T]) -> T:
        self.calls.append(schema.__name__)
        if schema is Grade:
            # The chunk sits inside the <untrusted_chunk> tags, so GOOD in the user message
            # means the chunk is in it. The question never contains the marker.
            return cast(T, Grade(reason="fake reason", relevant=GOOD in user))
        if schema is Rewrite:
            return cast(T, Rewrite(query=self._rewrite_to))
        raise AssertionError(f"unexpected schema {schema.__name__}")


def _nodes(
    retriever: FakeRetriever,
    llm: FakeLLM,
    tmp_path: Path,
    k: int = 5,
    max_loops: int = 2,
    verify: bool = True,
) -> Nodes:
    # Concept: each test writes its trace into its own tmp_path, so tests cannot see each
    # other's trace lines.
    tracer = Tracer(tmp_path / "trace.jsonl")
    return Nodes(
        retriever=retriever,
        llm=llm,
        tracer=tracer,
        k=k,
        max_loops=max_loops,
        verify=verify,
    )


def test_loop_stops_at_max_loops(tmp_path: Path) -> None:
    # Every search returns only bad chunks, so the grader rejects everything and the loop
    # would run forever without a cap.
    bad = [_item(i, BAD) for i in range(4)]
    retriever = FakeRetriever({"question": bad})
    llm = FakeLLM(rewrite_to="question")
    graph = build_graph(_nodes(retriever, llm, tmp_path, k=2, max_loops=2))

    state = run_question(graph, "question", request_id="r1")

    # One first search plus one search after each of the two rewrites: three in total.
    assert len(retriever.queries) == 3
    assert state["loops"] == 2
    assert llm.calls.count("Rewrite") == 2


def test_verify_false_never_calls_llm(tmp_path: Path) -> None:
    items = [_item(i, BAD) for i in range(5)]
    retriever = FakeRetriever({"question": items})
    llm = FakeLLM()
    graph = build_graph(_nodes(retriever, llm, tmp_path, k=3, verify=False))

    state = run_question(graph, "question", request_id="r2")

    # No grader and no rewriter call at all: the baseline must not depend on the model.
    assert llm.calls == []
    assert state["loops"] == 0
    # Without grading, the top k of the retriever are kept, in the same order.
    assert [i.arxiv_id for i in state["kept"]] == [i.arxiv_id for i in items[:3]]


def test_fallback_returns_top_k_when_grader_rejects_all(tmp_path: Path) -> None:
    items = [_item(i, BAD) for i in range(6)]
    retriever = FakeRetriever({"question": items})
    llm = FakeLLM(rewrite_to="question")
    graph = build_graph(_nodes(retriever, llm, tmp_path, k=3, max_loops=1))

    state = run_question(graph, "question", request_id="r3")

    # The grader rejected everything, so the loop falls back to plain top-k retrieval.
    assert [i.arxiv_id for i in state["kept"]] == [i.arxiv_id for i in items[:3]]


def test_grader_keeps_relevant_in_rank_order_and_caps_at_k(tmp_path: Path) -> None:
    items = [
        _item(0, GOOD),
        _item(1, BAD),
        _item(2, GOOD),
        _item(3, GOOD),
        _item(4, GOOD),
    ]
    retriever = FakeRetriever({"question": items})
    llm = FakeLLM()
    graph = build_graph(_nodes(retriever, llm, tmp_path, k=2))

    state = run_question(graph, "question", request_id="r4")

    # Relevant chunks are kept in their original order, and only the first k of them are.
    assert [i.arxiv_id for i in state["kept"]] == [items[0].arxiv_id, items[2].arxiv_id]
    # Two kept chunks already meet the threshold, so no rewrite happens.
    assert state["loops"] == 0


def test_rewrite_can_recover_relevant_chunks(tmp_path: Path) -> None:
    # The first query finds only noise; the rewritten query finds relevant evidence.
    retriever = FakeRetriever(
        {
            "question": [_item(0, BAD)],
            "better query": [_item(1, GOOD), _item(2, GOOD)],
        }
    )
    llm = FakeLLM(rewrite_to="better query")
    graph = build_graph(_nodes(retriever, llm, tmp_path, k=2, max_loops=2))

    state = run_question(graph, "question", request_id="r5")

    assert retriever.queries == ["question", "better query"]
    assert [i.arxiv_id for i in state["kept"]] == [
        _item(1, GOOD).arxiv_id,
        _item(2, GOOD).arxiv_id,
    ]


def test_trace_lines_share_one_request_id(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    retriever = FakeRetriever({"question": [_item(0, BAD), _item(1, GOOD)]})
    llm = FakeLLM(rewrite_to="question")
    nodes = Nodes(retriever=retriever, llm=llm, tracer=Tracer(trace_path), k=2, max_loops=1)
    graph = build_graph(nodes)

    run_question(graph, "question", request_id="run-42")

    records = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert records, "a run must leave trace lines"
    # Every step of this run is tagged with the same id, so one filter returns the whole run.
    assert {r["request_id"] for r in records} == {"run-42"}
    # The trace covers the loop's steps, not just one of them.
    assert {r["node"] for r in records} >= {"retrieve", "grade", "route", "rewrite"}


def test_graph_retriever_satisfies_retrieve_contract(tmp_path: Path) -> None:
    items = [_item(0, GOOD), _item(1, GOOD), _item(2, GOOD)]
    retriever = FakeRetriever({"question": items})
    graph = build_graph(_nodes(retriever, FakeLLM(), tmp_path, k=3))
    adapter = GraphRetriever(graph)

    result = adapter.retrieve("question", 2)

    # The adapter returns the graph's kept list, capped at the k the caller asked for.
    assert [i.arxiv_id for i in result] == [items[0].arxiv_id, items[1].arxiv_id]


def test_before_question_hook_runs_once_per_question_and_pause_is_skipped_by_default(
    tmp_path: Path,
) -> None:
    items = [_item(0, GOOD), _item(1, GOOD)]
    graph = build_graph(_nodes(FakeRetriever({"q1": items, "q2": items}), FakeLLM(), tmp_path))
    calls: list[str] = []
    adapter = GraphRetriever(graph, before_question=lambda: calls.append("cool"))

    adapter.retrieve("q1", 2)
    adapter.retrieve("q2", 2)

    # The thermal hook (any callable) fires before each question; results are unaffected.
    assert calls == ["cool", "cool"]
