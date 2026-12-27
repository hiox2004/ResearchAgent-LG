"""Scoring multi-step research runs: how many required facts a run actually found.

What: pure functions that load the multi-step research question set and a run file (JSONL,
one line per question and arm), check each finding's quote against the paper, and compute
fact coverage, unverified-finding counts, tool calls, approximate output tokens and tokens
per covered fact. Why: the research harness is only worth its complexity if a run with it
finds more of the facts a multi-step question needs, per token spent. Each finding is
checked against the real PDF page, so a run cannot score by inventing a quote. How it
fits: scripts/score_research.py reads the files, supplies the real quote verifier, prints a
markdown table and writes JSON. Every function here takes a `verify` callable, so tests can
use fake pages and never touch the corpus.

A finding covers a fact when it is verified, has the same arxiv_id, and either its normalized
quote contains the fact quote (or is contained in it), or its words overlap the shorter of the
two by at least 60 percent on the same page.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from research_agent.evals.metrics import bootstrap_ci
from research_agent.provenance.quote_match import normalize

Arm = Literal["baseline", "harness"]
VALID_ARMS: tuple[str, ...] = ("baseline", "harness")
VALID_KINDS: tuple[str, ...] = ("compare", "two_hop", "aggregate")

# Concept: the word-overlap threshold. A finding that copies most of a fact's words on the
# same page counts even when the quote is trimmed or reworded slightly. 60 percent of the
# shorter side is strict enough that a generic sentence cannot cover a specific fact.
WORD_OVERLAP_THRESHOLD = 0.6

# Concept: a rough token estimate. The run files record output characters, and English text
# averages about four characters per token. This is an output-size proxy, not billing tokens.
CHARS_PER_TOKEN = 4

# Concept: a verifier maps (arxiv_id, page, quote) to True when the quote is on that page.
# The real one wraps verify_quote and the PDF lookup; tests pass a fake.
Verifier = Callable[[str, int, str], bool]


@dataclass(frozen=True)
class Fact:
    id: str
    arxiv_id: str
    page: int
    quote: str


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    kind: str
    facts: tuple[Fact, ...]


@dataclass(frozen=True)
class Finding:
    arxiv_id: str
    page: int
    quote: str
    claim: str


@dataclass(frozen=True)
class RunRecord:
    question_id: str
    arm: str
    findings: tuple[Finding, ...]
    tool_calls: int
    out_chars: int


@dataclass
class ArmScore:
    """Scores for one arm (baseline or harness), summed or averaged over questions."""

    arm: str
    questions_scored: int = 0
    mean_coverage: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 0.0
    unverified_findings: int = 0
    total_findings: int = 0
    total_tool_calls: int = 0
    approx_tokens: int = 0
    covered_facts: int = 0
    tokens_per_covered_fact: float | None = None
    # question id -> (covered, total, coverage)
    per_question: dict[str, tuple[int, int, float]] = field(default_factory=dict)


@dataclass
class ResearchReport:
    arms: dict[str, ArmScore]
    questions_without_run: dict[str, list[str]]


# Concept: word sets. Both quotes are normalized first (ligatures, case, curly quotes,
# whitespace), so the comparison is about words, not formatting.
def _words(text: str) -> set[str]:
    return set(normalize(text).split())


def word_overlap(quote_a: str, quote_b: str) -> float:
    """Share of the shorter quote's words that also appear in the longer one (0..1)."""
    words_a, words_b = _words(quote_a), _words(quote_b)
    shorter = min(len(words_a), len(words_b))
    if shorter == 0:
        return 0.0
    return len(words_a & words_b) / shorter


def _quote_matches(finding: Finding, fact: Fact) -> bool:
    """True if the finding's quote contains, or is contained in, the fact quote."""
    # Concept: containment in both directions. A finding may quote a whole sentence that holds
    # the fact, or only a fragment of the fact. Both are the same evidence.
    finding_norm = normalize(finding.quote)
    fact_norm = normalize(fact.quote)
    if not finding_norm or not fact_norm:
        return False
    return fact_norm in finding_norm or finding_norm in fact_norm


def finding_covers(finding: Finding, fact: Fact) -> bool:
    """True if a (verified) finding covers a fact. Verification is checked by the caller."""
    if finding.arxiv_id != fact.arxiv_id:
        return False
    if _quote_matches(finding, fact):
        return True
    # Concept: the page is required for the word-overlap rule only. Containment is already
    # strong evidence; overlap alone could match a neighbouring page of the same paper.
    return finding.page == fact.page and word_overlap(finding.quote, fact.quote) >= (
        WORD_OVERLAP_THRESHOLD
    )


def load_questions(path: Path) -> dict[str, Question]:
    """Read the research question file into a dict keyed by question id."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    questions: dict[str, Question] = {}
    for q in doc["questions"]:
        facts = tuple(
            Fact(id=f["id"], arxiv_id=f["arxiv_id"], page=int(f["page"]), quote=f["quote"])
            for f in q["facts"]
        )
        if q["id"] in questions:
            raise ValueError(f"duplicate question id {q['id']!r}")
        questions[q["id"]] = Question(
            id=q["id"], question=q["question"], kind=q["kind"], facts=facts
        )
    return questions


def parse_run_line(obj: dict[str, Any]) -> RunRecord:
    """Turn one decoded JSON line of a run file into a RunRecord, checking the fields."""
    arm = obj["arm"]
    # Concept: validate at the boundary. A typo in the arm name would otherwise create a third
    # arm that silently scores nothing, so unknown arms are rejected here.
    if arm not in VALID_ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {VALID_ARMS}")
    findings = tuple(
        Finding(
            arxiv_id=str(f["arxiv_id"]),
            page=int(f["page"]),
            quote=str(f.get("quote", "")),
            claim=str(f.get("claim", "")),
        )
        for f in obj.get("findings", [])
    )
    return RunRecord(
        question_id=str(obj["question_id"]),
        arm=arm,
        findings=findings,
        tool_calls=int(obj.get("tool_calls", 0)),
        out_chars=int(obj.get("out_chars", 0)),
    )


def load_runs(path: Path) -> list[RunRecord]:
    """Read a JSONL run file. Blank lines are skipped; a repeated (question, arm) is an error."""
    records: list[RunRecord] = []
    seen: set[tuple[str, str]] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = parse_run_line(json.loads(line))
        key = (record.question_id, record.arm)
        if key in seen:
            raise ValueError(f"line {number}: repeated run for {key}")
        seen.add(key)
        records.append(record)
    return records


def covered_fact_ids(
    record: RunRecord, facts: tuple[Fact, ...], verify: Verifier
) -> tuple[set[str], int]:
    """Return (ids of facts covered by a verified finding, number of unverified findings)."""
    covered: set[str] = set()
    unverified = 0
    verified_findings: list[Finding] = []
    for finding in record.findings:
        # Concept: the gate. An unverified finding is counted and then discarded, so it can
        # never cover a fact, whatever its claim says.
        if verify(finding.arxiv_id, finding.page, finding.quote):
            verified_findings.append(finding)
        else:
            unverified += 1
    for fact in facts:
        if any(finding_covers(f, fact) for f in verified_findings):
            covered.add(fact.id)
    return covered, unverified


def score_arm(
    arm: str,
    records: list[RunRecord],
    questions: dict[str, Question],
    verify: Verifier,
    n_resamples: int = 1000,
) -> tuple[ArmScore, list[str]]:
    """Score one arm. Returns the scores and the question ids that had no run for this arm."""
    score = ArmScore(arm=arm)
    per_question_coverage: list[float] = []
    ran = {r.question_id: r for r in records if r.arm == arm}
    for record in ran.values():
        if record.question_id not in questions:
            raise ValueError(f"run for unknown question {record.question_id!r}")
    for qid, question in questions.items():
        record = ran.get(qid)
        if record is None:
            continue
        covered, unverified = covered_fact_ids(record, question.facts, verify)
        total = len(question.facts)
        coverage = len(covered) / total if total else 0.0
        per_question_coverage.append(coverage)
        score.per_question[qid] = (len(covered), total, coverage)
        score.covered_facts += len(covered)
        score.unverified_findings += unverified
        score.total_findings += len(record.findings)
        score.total_tool_calls += record.tool_calls
        score.approx_tokens += record.out_chars // CHARS_PER_TOKEN
    score.questions_scored = len(per_question_coverage)
    # Concept: the bootstrap interval. With about 20 questions, the mean moves a lot if one
    # question changes, so the interval is reported next to the mean every time.
    mean_cov, low, high = bootstrap_ci(per_question_coverage, n_resamples=n_resamples)
    score.mean_coverage = mean_cov
    score.ci_low, score.ci_high = low, high
    if score.covered_facts:
        score.tokens_per_covered_fact = score.approx_tokens / score.covered_facts
    missing = [qid for qid in questions if qid not in ran]
    return score, missing


def score_runs(
    questions: dict[str, Question],
    records: list[RunRecord],
    verify: Verifier,
    arms: tuple[str, ...] = VALID_ARMS,
    n_resamples: int = 1000,
) -> ResearchReport:
    """Score every requested arm and list, per arm, the questions that have no run."""
    arm_scores: dict[str, ArmScore] = {}
    missing: dict[str, list[str]] = {}
    for arm in arms:
        arm_scores[arm], missing[arm] = score_arm(
            arm, records, questions, verify, n_resamples=n_resamples
        )
    return ResearchReport(arms=arm_scores, questions_without_run=missing)


def render_markdown(report: ResearchReport, questions: dict[str, Question]) -> str:
    """Return the report as markdown: one summary table, then one row per question."""
    lines: list[str] = []
    lines.append(
        "| arm | questions | mean coverage | 95% CI | unverified | tool calls | "
        "approx tokens | tokens per covered fact |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for arm, s in report.arms.items():
        per_fact = (
            "n/a" if s.tokens_per_covered_fact is None else f"{s.tokens_per_covered_fact:.0f}"
        )
        lines.append(
            f"| {arm} | {s.questions_scored} | {s.mean_coverage:.2f} | "
            f"{s.ci_low:.2f} to {s.ci_high:.2f} | {s.unverified_findings} | "
            f"{s.total_tool_calls} | {s.approx_tokens} | {per_fact} |"
        )
    lines.append("")
    lines.append(
        "| question | kind | " + " | ".join(f"{arm} covered" for arm in report.arms) + " |"
    )
    lines.append("|---|---|" + "---|" * len(report.arms))
    for qid, question in questions.items():
        cells = []
        for s in report.arms.values():
            row = s.per_question.get(qid)
            cells.append("no run" if row is None else f"{row[0]}/{row[1]}")
        lines.append(f"| {qid} | {question.kind} | " + " | ".join(cells) + " |")
    for arm, missing in report.questions_without_run.items():
        if missing:
            lines.append("")
            lines.append(
                f"No run for arm `{arm}` on: {', '.join(missing)}. "
                "These questions are left out of that arm's mean."
            )
    return "\n".join(lines) + "\n"


def report_to_dict(report: ResearchReport) -> dict[str, Any]:
    """A JSON-ready dict of the report (the --out file)."""
    return {
        "arms": {
            arm: {
                "questions_scored": s.questions_scored,
                "mean_coverage": s.mean_coverage,
                "ci95": [s.ci_low, s.ci_high],
                "unverified_findings": s.unverified_findings,
                "total_findings": s.total_findings,
                "total_tool_calls": s.total_tool_calls,
                "approx_tokens": s.approx_tokens,
                "covered_facts": s.covered_facts,
                "tokens_per_covered_fact": s.tokens_per_covered_fact,
                "per_question": {
                    qid: {"covered": c, "total": t, "coverage": cov}
                    for qid, (c, t, cov) in s.per_question.items()
                },
            }
            for arm, s in report.arms.items()
        },
        "questions_without_run": report.questions_without_run,
    }
