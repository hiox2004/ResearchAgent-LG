"""Assemble the nodes into a LangGraph state machine, and expose it as a Retriever.

What: `build_graph` wires the steps from nodes.py into a compiled graph, `run_question`
starts one run, and `GraphRetriever` wraps a run so the eval runner can score it. Why: the
loop is only useful if it is measured with the same runner as every other retriever (the
Retriever contract from Phase 4). How it fits: nodes.py supplies the steps, state.py the
shared data, and scripts/run_eval.py can now pass a GraphRetriever like any other retriever.

The wiring, as a picture:

    START -> retrieve -> grade -> (should_rewrite) -> rewrite -> retrieve   (loop)
                                                   -> END                   (finish)

Concepts worth knowing:
- StateGraph(GraphState): LangGraph uses the TypedDict to know which keys exist and how
  they are merged. Each node returns a partial dict; LangGraph merges it.
- compile(): turns the editable graph description into a runnable object. Nothing runs
  until invoke() is called, so building the graph is cheap and easy to test.
- add_conditional_edges: the routing function picks the next node by name. path_map maps
  each name it can return to a node (END is LangGraph's built-in "stop" marker).
"""

import time
from collections.abc import Callable
from typing import cast
from uuid import uuid4

from langgraph.constants import END, START
from langgraph.graph.state import CompiledStateGraph, StateGraph

from research_agent.evals.retriever import RetrievedItem
from research_agent.graph.nodes import Nodes
from research_agent.graph.state import GraphState


def build_graph(nodes: Nodes) -> CompiledStateGraph:
    """Return the compiled retrieve-grade-rewrite loop, ready to invoke."""
    graph = StateGraph(GraphState)
    # Concept: add_node(name, function). The name is how edges refer to the step.
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade", nodes.grade)
    graph.add_node("rewrite", nodes.rewrite)

    # Concept: a plain edge always runs the next step. START and END are LangGraph's
    # entry and exit markers, so the graph has no special first node to name.
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    # Concept: a conditional edge asks the routing function where to go next. The return
    # value ("rewrite" or "finish") is looked up in path_map to find the node.
    graph.add_conditional_edges(
        "grade", nodes.should_rewrite, {"rewrite": "rewrite", "finish": END}
    )
    # Concept: this edge closes the loop. A cycle is allowed in a LangGraph graph; the
    # loops counter and max_loops are what make sure it terminates.
    graph.add_edge("rewrite", "retrieve")
    return graph.compile()


def run_question(
    graph: CompiledStateGraph, question: str, request_id: str | None = None
) -> GraphState:
    """Run the loop once for `question` and return the final state."""
    # Concept: the initial state is a plain dict. query starts as the question itself;
    # only the rewrite node ever changes it, so `question` stays as the user wrote it.
    initial: GraphState = {
        "request_id": request_id or uuid4().hex,
        "question": question,
        "query": question,
        "loops": 0,
    }
    # Concept: invoke runs the graph from START until END and returns the merged state.
    # LangGraph returns a plain dict, so cast tells the type checker its shape.
    return cast(GraphState, graph.invoke(initial))


class GraphRetriever:
    """Adapter: the whole loop, seen through the Retriever protocol (retrieve(query, k))."""

    # Concept: the eval runner writes this name into the run folder, so the loop's runs
    # are easy to tell apart from the plain vector, BM25 and hybrid runs.
    name = "graph-loop"

    def __init__(
        self,
        graph: CompiledStateGraph,
        name: str = "graph-loop",
        pause_seconds: float = 0.0,
        before_question: Callable[[], None] | None = None,
    ) -> None:
        self._graph = graph
        self.name = name
        # Concept: duty cycle. A long LLM run keeps a laptop GPU at 100%. Sleeping a little
        # after each question lets it cool, at the cost of a longer wall-clock time. It never
        # changes any answer, so results are identical with or without it.
        self._pause_seconds = pause_seconds
        # Concept: a hook. The caller can pass any function to run before each question, for
        # example "wait until the GPU is cool". The library stays hardware-agnostic; the script
        # that knows about nvidia-smi supplies the function.
        self._before_question = before_question

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        # Concept: the adapter runs a full loop per question. The eval hands it the question
        # text as `query`, which becomes the first search query inside the graph.
        if self._before_question is not None:
            self._before_question()
        state = run_question(self._graph, query)
        if self._pause_seconds > 0:
            time.sleep(self._pause_seconds)
        # Concept: kept is already capped at the graph's k. Slicing here keeps the
        # Retriever promise "up to k items, best first" even if a caller asks for fewer.
        return state.get("kept", [])[:k]
