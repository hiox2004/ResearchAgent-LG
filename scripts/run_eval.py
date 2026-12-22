"""Command-line entry point: score one retriever on the gold set and save a run.

Usage:  uv run python scripts/run_eval.py --retriever oracle
        uv run python scripts/run_eval.py --retriever random --k 5 --level paper
        uv run python scripts/run_eval.py --retriever hybrid-rerank \
            --gold evals/gold/gold_v2.json --level passage --split dev

Concept: dev/test split. Tune and compare variants with --split dev. Report final claims
with --split test, and never change anything because of a test number (see
evals/gold/README.md). The default "all" scores every question, as before.

Concept: a thin edge, the same pattern as fetch_papers.py. This script only reads
arguments, loads the files, picks a retriever and prints the result. The scoring logic
lives in research_agent.evals, where it is tested. Each run is written to its own
folder under evals/runs, so earlier results are never overwritten.
"""

import argparse
import json
import sys
from pathlib import Path

from research_agent.config import ROOT, settings
from research_agent.evals.dummies import EmptyRetriever, OracleRetriever, RandomRetriever
from research_agent.evals.gold import load_gold, select_split
from research_agent.evals.runner import run_eval
from research_agent.graph.build import GraphRetriever, build_graph
from research_agent.graph.nodes import Nodes
from research_agent.graph.tracing import Tracer
from research_agent.ingestion.chunking import CHUNKER_VERSION
from research_agent.models.embeddings import BGE_QUERY_INSTRUCTION, FastEmbedder
from research_agent.models.llm import OllamaLLM
from research_agent.observability.logs import bind_request_id, setup_logging
from research_agent.provenance.corpus_manifest import load_manifest
from research_agent.retrieval.bm25 import Bm25Retriever, load_corpus_chunks
from research_agent.retrieval.fusion import HybridRetriever
from research_agent.retrieval.rerank import CrossEncoderReranker, RerankRetriever
from research_agent.retrieval.vector import (
    VectorRetriever,
    VectorStore,
    collection_name,
    make_client,
)
from thermal import make_cooler  # sibling script; scripts/ is on sys.path when run directly

# The random baseline guesses pages 1..10. Real papers can be longer, but the eval
# questions only ever point at early pages, so this keeps the guessing fair and cheap.
RANDOM_MAX_PAGE = 10


RETRIEVERS = [
    "oracle",
    "empty",
    "random",
    "vector",
    "vector-instruct",
    "bm25",
    "hybrid",
    "vector-rerank",
    "hybrid-rerank",
    # Phase 6: the retrieve-grade-rewrite loop wrapped around hybrid-rerank. "-noverify" runs
    # the same graph with the grader off (control: must equal plain hybrid-rerank).
    "loop-hybrid-rerank",
    "loop-hybrid-rerank-noverify",
]

# Concept: how many candidates the first stage hands to fusion or the reranker. Larger than
# the final k because later stages can only rescue what they are given (see fusion.py).
FETCH_K = 20


def build_retriever(
    name: str,
    gold,
    corpus,
    llm_model: str | None = None,
    k: int = 5,
    cooldown: float = 0.0,
    max_gpu_temp: int = 0,
):
    """Construct the retriever called `name`. Dummies first, then the real ones."""
    if name == "oracle":
        return OracleRetriever(gold)
    if name == "empty":
        return EmptyRetriever()
    if name == "random":
        # Concept: a random baseline needs a list of everything it may pick. sorted() and
        # the set comprehension make that list the same on every run, so the seed alone
        # decides the picks.
        arxiv_ids = sorted({entry.arxiv_id for entry in corpus.entries.values()})
        candidates = [
            (arxiv_id, page) for arxiv_id in arxiv_ids for page in range(1, RANDOM_MAX_PAGE + 1)
        ]
        return RandomRetriever(candidates, seed=0)

    # Real retrievers are built from the same pieces, so each ablation differs from the
    # next by exactly one component (this is what makes the comparison meaningful).
    instruct = name == "vector-instruct"
    embedder = FastEmbedder(query_instruction=BGE_QUERY_INSTRUCTION if instruct else "")
    store = VectorStore(
        make_client(), collection_name(embedder.name, CHUNKER_VERSION), embedder.dim
    )
    vector = VectorRetriever(embedder, store, name="vector")
    if name in ("vector", "vector-instruct"):
        return VectorRetriever(embedder, store, name=name)

    bm25 = Bm25Retriever(load_corpus_chunks(settings.data_dir, corpus), name="bm25")
    if name == "bm25":
        return bm25
    hybrid = HybridRetriever([bm25, vector], fetch_k=FETCH_K, name="hybrid")
    if name == "hybrid":
        return hybrid
    reranker = CrossEncoderReranker()
    if name == "vector-rerank":
        return RerankRetriever(vector, reranker, fetch_k=FETCH_K, name=name)
    if name == "hybrid-rerank":
        return RerankRetriever(hybrid, reranker, fetch_k=FETCH_K, name=name)
    if name.startswith("loop-"):
        # The graph wraps the best retriever so the only difference is the verify loop.
        inner = RerankRetriever(hybrid, reranker, fetch_k=FETCH_K, name="hybrid-rerank")
        verify = not name.endswith("-noverify")
        traces = settings.data_dir / "traces" / f"{name}.jsonl"
        nodes = Nodes(
            inner, OllamaLLM(llm_model), Tracer(traces), k=k, fetch_k=FETCH_K, verify=verify
        )
        return GraphRetriever(
            build_graph(nodes),
            name=name,
            pause_seconds=cooldown,
            before_question=make_cooler(max_gpu_temp) if max_gpu_temp else None,
        )
    raise ValueError(f"unknown retriever {name!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retriever",
        required=True,
        choices=RETRIEVERS,
    )
    parser.add_argument("--k", type=int, default=5, help="how many items to retrieve per question")
    # "page" is the stricter default: the right paper is not enough, the right page is needed.
    parser.add_argument("--level", choices=["paper", "page", "passage"], default="page")
    parser.add_argument(
        "--gold", type=Path, default=ROOT / "evals" / "gold" / "gold_v1.json", help="gold set file"
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=ROOT / "evals" / "runs", help="where run folders go"
    )
    parser.add_argument("--llm-model", default=None, help="Ollama model for loop-* retrievers")
    parser.add_argument(
        "--split",
        choices=["dev", "test", "all"],
        default="all",
        help="score only one held-out split of the gold set (default: all questions)",
    )
    parser.add_argument(
        "--cooldown", type=float, default=0.0, help="seconds to pause after each loop question"
    )
    parser.add_argument(
        "--max-gpu-temp",
        type=int,
        default=0,
        help="wait for the GPU to cool below this Celsius limit before each loop question",
    )
    args = parser.parse_args()

    setup_logging()
    # One request id for the whole run, so every log line can be filtered together.
    bind_request_id()

    # select_split filters the questions and tags the version ("gold-v2:dev"), so the run
    # manifest records exactly which questions were scored.
    gold = select_split(load_gold(args.gold), args.split)

    # The corpus manifest is the receipt of the frozen PDFs. Loading it with the gold set's
    # snapshot name refuses to score a corpus that is not the one the questions were written
    # against.
    manifest_path = settings.data_dir / "corpus_manifest.json"
    if not manifest_path.exists():
        # Concept: without a manifest there is no corpus hash to record, so the run would
        # not say what it was scored on. Stop with a clear message instead.
        sys.exit(f"no corpus manifest at {manifest_path}; run scripts/fetch_papers.py first")
    corpus = load_manifest(manifest_path, snapshot_version=gold.snapshot_version)

    retriever = build_retriever(
        args.retriever, gold, corpus, args.llm_model, args.k, args.cooldown, args.max_gpu_temp
    )

    run_dir = run_eval(
        gold,
        retriever,
        k=args.k,
        level=args.level,
        runs_dir=args.runs_dir,
        extra={
            "corpus_hash": corpus.content_hash(),
            "gold_split": args.split,
            "llm_model": (args.llm_model or settings.llm_model)
            if args.retriever.startswith("loop-")
            else None,
        },
    )

    # Read the saved metrics back, so the printed line matches the file exactly.
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    recall = metrics["overall"]["recall"]
    mrr = metrics["overall"]["mrr"]
    ndcg = metrics["overall"]["ndcg"]
    print(run_dir)
    print(
        f"{args.retriever} k={args.k} level={args.level} n={metrics['n_questions']}  "
        f"recall={recall['mean']:.3f} [{recall['ci_low']:.3f}, {recall['ci_high']:.3f}]  "
        f"mrr={mrr['mean']:.3f}  ndcg={ndcg['mean']:.3f}"
    )


if __name__ == "__main__":
    main()
