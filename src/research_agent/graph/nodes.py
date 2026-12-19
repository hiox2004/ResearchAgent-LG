"""The graph's steps: retrieve, grade, rewrite, and the routing rule between them.

What: the `Nodes` class. Each public method takes the shared `GraphState`, does one step,
and returns ONLY the keys it changed. Why: this is the retrieve-and-verify loop of
Phase 6. A retriever finds candidates, a small model grades each one, and when too few
survive the query is rewritten and the search runs again, up to `max_loops` times. How it
fits: graph/build.py wires these methods into a LangGraph StateGraph; graph/grading.py
supplies the relevance judgement; graph/tracing.py records what each step did.

Concepts worth knowing:
- Partial state updates: LangGraph merges the dict a node returns into the state. So a
  node that returns {"query": ...} does not have to repeat the question or the candidates.
- Routing: `should_rewrite` does not change the state. It only reads it and returns the
  name of the next step, the same way a conditional edge works in LangGraph.
- Fallback: a loop that keeps rejecting everything must not return less than plain
  retrieval would have. When the loop is out of rewrites and nothing passed the grader,
  the top-k raw candidates are kept instead of an empty list.
"""

from typing import Any, Literal

from pydantic import BaseModel

from research_agent.evals.retriever import RetrievedItem, Retriever
from research_agent.graph.grading import grade_chunk
from research_agent.graph.state import GraphState
from research_agent.graph.tracing import Tracer
from research_agent.models.llm import LLM

# A node's return value: only the state keys it changed. Plain dict keeps LangGraph's merge
# rule visible: keys not returned keep their old value.
Update = dict[str, Any]

# Concept: below this many kept chunks, the loop tries a new query. Two is the smallest
# number where a single lucky or unlucky grader call cannot decide the answer.
MIN_KEPT_BEFORE_FINISH = 2

REWRITE_SYSTEM = (
    "You write search queries for a database of machine learning research papers. "
    "Given a question and a search query that found too little relevant text, write one "
    "better query: use the technical terms a paper would use, keep it short, and keep the "
    "meaning of the question. Reply only with the query."
)


# Concept: a schema is the output shape we demand from the model. The LLM client turns it
# into a JSON schema for constrained decoding and validates the answer with pydantic.
class Rewrite(BaseModel):
    query: str


def build_rewrite_user_prompt(question: str, previous_query: str) -> str:
    return f"Question: {question}\nPrevious search query: {previous_query}"


def _require(state: GraphState, key: Literal["query", "question"]) -> str:
    # Concept: GraphState marks keys as optional (total=False), so the type checker will not
    # let us read them directly. We check here and fail loudly, instead of passing None on.
    value = state.get(key)
    if value is None:
        raise KeyError(f"graph state is missing {key!r}")
    return value


class Nodes:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLM,
        tracer: Tracer,
        k: int = 5,
        fetch_k: int = 20,
        max_loops: int = 2,
        verify: bool = True,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._tracer = tracer
        self._k = k
        # Concept: fetch_k > k. We pull more candidates than we finally show, because the
        # grader can reject some of them. Fetching exactly k would leave nothing to filter.
        self._fetch_k = fetch_k
        self._max_loops = max_loops
        # Concept: verify=False turns the grader off. That gives a baseline that runs the
        # same graph code but never calls the LLM, so the loop's gain can be measured.
        self._verify = verify

    def retrieve(self, state: GraphState) -> Update:
        """Search with the current query and keep the best `fetch_k` candidates."""
        request_id = state.get("request_id", "")
        query = _require(state, "query")
        items = self._retriever.retrieve(query, self._fetch_k)
        # Concept: slicing guards the contract. A retriever may return more than asked; we
        # never let the graph carry more candidates than fetch_k.
        retrieved = items[: self._fetch_k]
        self._tracer.emit(request_id, "retrieve", query=query, n_retrieved=len(retrieved))
        return {"retrieved": retrieved}

    def grade(self, state: GraphState) -> Update:
        """Keep the candidates the grader calls relevant, in their original rank order."""
        request_id = state.get("request_id", "")
        question = _require(state, "question")
        retrieved: list[RetrievedItem] = state.get("retrieved", [])
        loops = state.get("loops", 0)

        if not self._verify:
            # Concept: the grader is skipped entirely. No LLM call, so no GPU time and no
            # chance of the model changing the result. The top k of the retriever are kept.
            kept = retrieved[: self._k]
            self._tracer.emit(request_id, "grade", verify=False, n_kept=len(kept))
            return {"kept": kept}

        # Concept: a list comprehension over a generator of grader calls. Order is preserved,
        # so the best-ranked relevant chunk stays first.
        kept = [item for item in retrieved if grade_chunk(self._llm, question, item.text).relevant]
        # Concept: cap at k after filtering. The grader decides which candidates qualify,
        # and k only limits how many of those reach the answer.
        kept = kept[: self._k]
        rejected = len(retrieved) - len(kept)

        fallback = False
        # Concept: the fallback applies only when no rewrite round is left. If another loop
        # is allowed, an empty `kept` is the signal that tells the router to try again.
        if not kept and not self._rewrite_allowed(0, loops):
            kept = retrieved[: self._k]
            fallback = True

        self._tracer.emit(
            request_id,
            "grade",
            verify=True,
            n_graded=len(retrieved),
            n_kept=len(kept),
            n_rejected=rejected,
            fallback=fallback,
        )
        return {"kept": kept}

    def rewrite(self, state: GraphState) -> Update:
        """Ask the LLM for a better search query, then count the loop round."""
        request_id = state.get("request_id", "")
        question = _require(state, "question")
        previous = state.get("query", question)
        # Concept: structured output. The model must answer with a Rewrite object, so we
        # never parse free text by hand.
        answer = self._llm.generate_json(
            REWRITE_SYSTEM, build_rewrite_user_prompt(question, previous), Rewrite
        )
        # Concept: an empty rewrite would search for nothing. Keep the old query instead.
        new_query = answer.query.strip() or previous
        loops = state.get("loops", 0) + 1
        self._tracer.emit(
            request_id, "rewrite", loops=loops, previous_query=previous, query=new_query
        )
        return {"query": new_query, "loops": loops}

    def should_rewrite(self, state: GraphState) -> Literal["rewrite", "finish"]:
        """Routing function: choose the next step. Reads the state, never changes it."""
        kept = state.get("kept", [])
        loops = state.get("loops", 0)
        decision: Literal["rewrite", "finish"] = (
            "rewrite" if self._rewrite_allowed(len(kept), loops) else "finish"
        )
        self._tracer.emit(
            state.get("request_id", ""),
            "route",
            decision=decision,
            n_kept=len(kept),
            loops=loops,
        )
        return decision

    def _rewrite_allowed(self, n_kept: int, loops: int) -> bool:
        # Concept: one rule, used by both the router and the grade node's fallback. Keeping
        # it in one place means the two can never disagree about when the loop stops.
        return self._verify and n_kept < MIN_KEPT_BEFORE_FINISH and loops < self._max_loops
