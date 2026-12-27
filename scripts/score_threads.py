"""Score the multi-turn research-thread experiment (threads-v0) with its pre-registered rules.

What: reads `evals/research/threads.json` (13 turns in 5 threads), the per-run results
(`results/<turn>_<arm>.json`: the findings each worker returned), the real subagent token
counts (`subagent_tokens.txt`) and the shim logs (`logs/<turn>_<arm>.log.jsonl`: one line per
tool call, size only). It prints, for each arm, the metrics fixed in `evals/research/THREADS.md`
before any run: real tokens on turns 2 and later, strict fact coverage on turns 2 and later,
and `search_papers` calls on turns 2 and later, then applies the written decision rule.

Why: the first experiment tested single questions and could not show whether memory helps a
follow-up turn. This one can, and the rules were written first so they cannot be bent after
the numbers are seen.

How it fits: it reuses the unchanged strict coverage rule of `research_score.py` and the real
quote verifier (the PDF page check). The only thing added here is the cumulative rule:
coverage at turn n counts every verified finding from turns 1 to n of the same thread, in both
arms, because a fact found earlier and reused is still a fact the user has.

Run: uv run python scripts/score_threads.py --dir evals/research/experiment-v1
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from research_agent.config import ROOT
from research_agent.evals.quote_check import verify_quote
from research_agent.evals.research_score import Finding, RunRecord, covered_fact_ids, load_questions
from research_agent.ingestion.pdf_text import pdf_for_arxiv_id

ARMS = ("baseline", "harness")
# Concept: the decision rule, copied from THREADS.md. The harness must use fewer real tokens on
# turns 2+ AND must not lose more than this much strict coverage on turns 2+.
MAX_COVERAGE_LOSS = 0.10


def real_verifier(arxiv_id: str, page: int, quote: str) -> bool:
    """True if the quote is on that page of the paper's PDF. A missing PDF counts as unverified."""
    # Concept: fail closed. A paper outside the corpus (a third-party citing paper) has no PDF
    # here, so its findings are unverified and cannot cover a gold fact. Nothing is trusted.
    try:
        pdf = pdf_for_arxiv_id(arxiv_id)
    except FileNotFoundError:
        return False
    return verify_quote(pdf, page, quote)


@dataclass
class TurnResult:
    turn_id: str
    thread: str
    index: int  # 1-based turn number inside the thread
    arm: str
    tokens: int = 0
    tool_calls: int = 0
    search_calls: int = 0
    out_chars: int = 0
    used_resume: bool = False
    covered: int = 0
    total_facts: int = 0
    unverified: int = 0
    paper_covered: int = 0
    findings_this_turn: list[Finding] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        return self.covered / self.total_facts if self.total_facts else 0.0


def read_tokens(path: Path) -> dict[str, int]:
    """subagent_tokens.txt has lines like 'A2_baseline 45710' (real tokens from the notices)."""
    tokens: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            name, value = line.split()
            tokens[name] = int(value)
    return tokens


def read_log(path: Path) -> tuple[int, int, int, bool]:
    """(tool calls, search_papers calls, output chars, used open_session twice-or-resume)."""
    calls = searches = chars = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        calls += 1
        chars += int(row["out_chars"])
        if row["tool"] == "search_papers":
            searches += 1
    return calls, searches, chars, False


def score(directory: Path, threads_path: Path) -> list[TurnResult]:
    doc = json.loads(threads_path.read_text(encoding="utf-8"))
    questions = load_questions(threads_path)
    tokens = read_tokens(directory / "subagent_tokens.txt")
    results: list[TurnResult] = []
    for thread, turn_ids in doc["threads"].items():
        for arm in ARMS:
            cumulative: list[Finding] = []  # Concept: findings from turns 1..n of this thread
            for index, turn_id in enumerate(turn_ids, start=1):
                name = f"{turn_id}_{arm}"
                raw = json.loads((directory / "results" / f"{name}.json").read_text("utf-8"))
                this_turn = [
                    Finding(
                        arxiv_id=str(f["arxiv_id"]),
                        page=int(f["page"]),
                        quote=str(f.get("quote", "")),
                        claim=str(f.get("claim", "")),
                    )
                    for f in raw["findings"]
                ]
                cumulative.extend(this_turn)
                question = questions[turn_id]
                record = RunRecord(
                    question_id=turn_id,
                    arm=arm,
                    findings=tuple(cumulative),
                    tool_calls=0,
                    out_chars=0,
                )
                covered, _ = covered_fact_ids(record, question.facts, real_verifier)
                # Concept: count unverified findings per turn, from THIS turn's own findings only.
                # Counting over the cumulative list counted one bad finding again on every later
                # turn (found in review: 5 reported, really 2).
                unverified = sum(
                    1 for f in this_turn if not real_verifier(f.arxiv_id, f.page, f.quote)
                )
                # Secondary metric: did any verified finding come from each needed paper?
                verified_papers = {
                    f.arxiv_id for f in cumulative if real_verifier(f.arxiv_id, f.page, f.quote)
                }
                needed_papers = {fact.arxiv_id for fact in question.facts}
                calls, searches, chars, _ = read_log(directory / "logs" / f"{name}.log.jsonl")
                results.append(
                    TurnResult(
                        turn_id=turn_id,
                        thread=thread,
                        index=index,
                        arm=arm,
                        tokens=tokens[name],
                        tool_calls=calls,
                        search_calls=searches,
                        out_chars=chars,
                        covered=len(covered),
                        total_facts=len(question.facts),
                        unverified=unverified,
                        paper_covered=len(needed_papers & verified_papers),
                        findings_this_turn=this_turn,
                    )
                )
    return results


def summarize(results: list[TurnResult], arm: str, later_only: bool) -> dict[str, float]:
    rows = [r for r in results if r.arm == arm and (r.index >= 2 if later_only else True)]
    facts = sum(r.total_facts for r in rows)
    return {
        "turns": len(rows),
        "tokens": sum(r.tokens for r in rows),
        "mean_coverage": sum(r.coverage for r in rows) / len(rows) if rows else 0.0,
        "pooled_coverage": sum(r.covered for r in rows) / facts if facts else 0.0,
        "search_calls": sum(r.search_calls for r in rows),
        "tool_calls": sum(r.tool_calls for r in rows),
        "out_tokens_est": sum(r.out_chars for r in rows) // 4,
        "unverified": sum(r.unverified for r in rows),
        "paper_level": sum(r.paper_covered for r in rows),
    }


def main(argv: list[str] | None = None) -> int:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument(
        "--threads", type=Path, default=ROOT / "evals" / "research" / "threads.json"
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    results = score(args.dir, args.threads)

    print("| turn | arm | tokens | tool calls | searches | covered/facts | unverified |")
    print("|---|---|---|---|---|---|---|")
    for r in sorted(results, key=lambda x: (x.thread, x.index, x.arm)):
        print(
            f"| {r.turn_id} | {r.arm} | {r.tokens} | {r.tool_calls} | {r.search_calls} "
            f"| {r.covered}/{r.total_facts} | {r.unverified} |"
        )

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for label, later in (("turns 2+ (primary)", True), ("all turns", False)):
        print(f"\n### {label}")
        summary[label] = {}
        for arm in ARMS:
            s = summarize(results, arm, later)
            summary[label][arm] = s
            print(
                f"- {arm}: turns={s['turns']:.0f} real tokens={s['tokens']:.0f} "
                f"mean coverage={s['mean_coverage']:.3f} pooled={s['pooled_coverage']:.3f} "
                f"searches={s['search_calls']:.0f} tool calls={s['tool_calls']:.0f} "
                f"unverified={s['unverified']:.0f} "
                f"papers-with-verified-quote={s['paper_level']:.0f}"
            )

    base = summary["turns 2+ (primary)"]["baseline"]
    harn = summary["turns 2+ (primary)"]["harness"]
    fewer_tokens = harn["tokens"] < base["tokens"]
    coverage_ok = harn["mean_coverage"] >= base["mean_coverage"] - MAX_COVERAGE_LOSS
    supported = fewer_tokens and coverage_ok
    print("\n### Decision rule (fixed before the run)")
    print(
        f"- fewer real tokens on turns 2+: {fewer_tokens} "
        f"({harn['tokens']:.0f} vs {base['tokens']:.0f})"
    )
    print(
        f"- coverage not lower by more than {MAX_COVERAGE_LOSS}: {coverage_ok} "
        f"({harn['mean_coverage']:.3f} vs {base['mean_coverage']:.3f})"
    )
    print(f"- memory claim: {'SUPPORTED' if supported else 'NOT SUPPORTED'}")

    if args.out is not None:
        args.out.write_text(
            json.dumps(
                {"summary": summary, "memory_claim_supported": supported},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
