"""The eval runner: score one retriever on the gold set and save a self-describing run.

What: `run_eval()` asks the retriever every gold question, scores each answer (recall@k,
reciprocal rank, nDCG@k), summarises the scores with bootstrap confidence intervals,
and writes three files into a new run folder. Why: a score is only useful if you can
later see which retriever, k, level, gold set and corpus produced it. How it fits:
matching.py decides hits, metrics.py does the arithmetic, provenance/manifest.py
records the environment, and scripts/run_eval.py is the thin command-line edge.
"""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from research_agent.evals.gold import GoldSet
from research_agent.evals.matching import Level, relevance_flags
from research_agent.evals.metrics import bootstrap_ci, ndcg_at_k, recall_at_k, reciprocal_rank
from research_agent.evals.retriever import RetrievedItem, Retriever
from research_agent.observability.logs import get_logger
from research_agent.provenance.manifest import build_run_manifest, write_manifest

log = get_logger(__name__)

# Concept: a table of (report name, per-question field) pairs. Keeping the mapping in
# one place means the summary and the per-question file cannot disagree about names.
# "mrr" is the mean of the reciprocal ranks, so its per-question field is "rr".
METRICS: tuple[tuple[str, str], ...] = (("recall", "recall"), ("mrr", "rr"), ("ndcg", "ndcg"))


def _score_question(
    question_id: str, qtype: str, items: list[RetrievedItem], flags: list[int], n_rel: int, k: int
) -> dict[str, Any]:
    """Compute the three metrics for one question and keep everything needed to audit it."""
    return {
        "id": question_id,
        "qtype": qtype,
        # Only the fields a reader needs to see what was returned. The text is left out
        # so results.jsonl stays small and readable.
        "retrieved": [{"arxiv_id": i.arxiv_id, "page": i.page, "score": i.score} for i in items],
        "flags": flags,
        "recall": recall_at_k(flags, n_rel, k),
        # Concept: reciprocal rank is 1/(rank of the first hit). Passing k means a hit
        # past rank k counts as a miss, so MRR is measured at the same cut-off as recall.
        "rr": reciprocal_rank(flags, k),
        "ndcg": ndcg_at_k(flags, n_rel, k),
    }


def _summarise(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Mean and 95% bootstrap confidence interval for each metric over these rows."""
    summary: dict[str, dict[str, float]] = {}
    for label, field in METRICS:
        # Concept: a confidence interval says how much the mean could move if the
        # questions were different. With 30 questions, a 0.03 gap between two
        # retrievers is usually noise; the interval makes that visible.
        mean, low, high = bootstrap_ci([row[field] for row in rows])
        summary[label] = {"mean": mean, "ci_low": low, "ci_high": high}
    return summary


def _claim_run_dir(runs_dir: Path, base: str) -> Path:
    """Create a new folder named `base`, or `base-2`, `base-3`... if it already exists."""
    n = 1
    while True:
        name = base if n == 1 else f"{base}-{n}"
        path = runs_dir / name
        try:
            # Concept: exist_ok=False makes mkdir fail if the folder is there. Trying the
            # create and handling the failure is safer than checking first and creating
            # second, because two runs cannot claim the same folder in between.
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            n += 1


def run_eval(
    gold: GoldSet,
    retriever: Retriever,
    k: int,
    level: Level,
    runs_dir: Path,
    extra: dict[str, Any] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Path:
    """Score `retriever` on every question in `gold` and return the run folder.

    `now` is injected so tests can fix the timestamp; production uses the real clock.
    """
    # Concept: an empty set has no mean and no interval. Stopping here gives a clear
    # message instead of a confusing error from deep inside the statistics code.
    if not gold.questions:
        raise ValueError(f"gold set {gold.version!r} has no questions to score")

    rows: list[dict[str, Any]] = []
    for question in gold.questions:
        # The retriever is asked the question text and returns up to k items. The runner
        # never looks inside the retriever: that separation is what makes runs comparable.
        items = retriever.retrieve(question.question, k)
        # The hit rule lives in matching.py. It returns one 0/1 flag per rank, plus the
        # number of distinct targets that the metrics divide by.
        flags, n_rel = relevance_flags(items, question.expected, level)
        rows.append(_score_question(question.id, question.qtype, items, flags, n_rel, k))

    # Overall summary, then the same summary for each question type. The per-type view
    # shows where a retriever is weak (for example good at lookups, bad at comparisons).
    by_qtype_rows: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_qtype_rows.setdefault(row["qtype"], []).append(row)

    stamp = now().astimezone(UTC)
    # Concept: the folder name carries the time and the retriever, so a directory listing
    # already tells the runs apart. The Z marks the time as UTC.
    base = f"{stamp:%Y%m%dT%H%M%SZ}-{retriever.name}"
    run_dir = _claim_run_dir(runs_dir, base)

    # Concept: the manifest records the facts the caller cannot see from the scores. The
    # gold-set fields say which question set produced them and how far it was reviewed.
    manifest = build_run_manifest(
        config={"retriever": retriever.name, "k": k, "level": level},
        extra={
            **(extra or {}),
            "gold_version": gold.version,
            "gold_snapshot": gold.snapshot_version,
            "gold_review_status": gold.review_status,
        },
    )
    write_manifest(manifest, run_dir)

    metrics = {
        "n_questions": len(rows),
        "k": k,
        "level": level,
        "overall": _summarise(rows),
        "by_qtype": {qtype: _summarise(group) for qtype, group in by_qtype_rows.items()},
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Concept: JSON Lines. One complete JSON object per line, so a single question can be
    # read, grepped or diffed without parsing the whole file.
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    log.info(
        "eval_run_written",
        retriever=retriever.name,
        k=k,
        level=level,
        n_questions=len(rows),
        recall=metrics["overall"]["recall"]["mean"],
        run_dir=str(run_dir),
    )
    return run_dir
