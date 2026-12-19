"""The shared state that flows through the graph.

What: `GraphState`, a TypedDict. Why: LangGraph passes one state object between nodes; each
node returns only the keys it changes and LangGraph merges them. A TypedDict keeps it
plain data (easy to log, checkpoint and replay). How it fits: nodes.py reads and writes
these keys; build.py wires the nodes together.
"""

from typing import TypedDict

from research_agent.evals.retriever import RetrievedItem


class GraphState(TypedDict, total=False):
    request_id: str  # links every trace line of one run
    question: str  # the user's original question, never modified
    query: str  # the current search query (the rewrite node changes this)
    retrieved: list[RetrievedItem]  # latest candidates from the retriever
    kept: list[RetrievedItem]  # candidates the grader judged relevant
    loops: int  # how many rewrite rounds have happened (loop cap)
    done: bool
