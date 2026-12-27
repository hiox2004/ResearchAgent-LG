"""Scoring baseline answers by their citations: service vs. an LLM alone vs. LLM with web search.

What: pure functions that read a run file (JSONL, one line per question and arm, each line
holding the citations that arm gave), check every citation against the paper, and report per
arm: how many citations, how many pass the page check, how many are on the paper at all, how
many point into our corpus, and how many questions are answered. It also compares each baseline
with the service arm question by question. Why: the claim to test is that a citation from our
service is more trustworthy than one a model writes from memory or from a web search. The
score must measure the citation, not the prose around it, so a citation only counts when its
quote is on the cited page. How it fits: scripts/score_baselines.py reads the files, supplies the
real verifiers (the PDF page check, the any-page check and the corpus manifest), and writes the
markdown and JSON. Every function here takes its checks as callables, so tests use fakes.

Run record (one JSON object per line):
    {"question_id": "n060", "arm": "llm_alone",
     "citations": [{"arxiv_id": "2308.00352", "page": 7, "quote": "..."}]}
Arms: "service" (our search server, no LLM), "llm_alone" (a model with no tools), "llm_web"
(a model with web search). A run with no citations is still a line, with an empty list.

Answered: a question is answered when every answer target of the gold question has a
page-valid citation that matches one of its passages. A target is one expected passage, or
the group of alternatives sharing a non-empty `group` (see gold.answer_targets), so any one
alternative is enough. A citation matches a passage when it has the same arxiv_id and its
normalized quote contains the gold quote or is contained in it, or the two share at least 60
percent of the shorter quote's words (the same rule as research_score).
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from research_agent.evals.gold import ExpectedPassage, GoldQuestion, answer_targets
from research_agent.evals.metrics import bootstrap_ci
from research_agent.evals.research_score import WORD_OVERLAP_THRESHOLD, Verifier, word_overlap
from research_agent.provenance.quote_match import normalize

# Concept: the three ways of answering. Anything else in a run file is an error, so a typo
# cannot create a fourth arm that silently scores nothing.
VALID_BASELINE_ARMS: tuple[str, ...] = ("service", "llm_alone", "llm_web")

# Concept: the reference arm. Each baseline is compared with the service question by question.
REFERENCE_ARM = "service"

# Concept: the two checks that are not the page check. `verify_anywhere` asks whether the quote
# is on any page of the paper (a soft metric: the right text, possibly the wrong page).
# `in_corpus` asks whether the cited paper is one of ours at all.
AnywhereVerifier = Callable[[str, str], bool]
InCorpus = Callable[[str], bool]


@dataclass(frozen=True)
class Citation:
    arxiv_id: str
    page: int
    quote: str


@dataclass(frozen=True)
class BaselineRun:
    question_id: str
    arm: str
    citations: tuple[Citation, ...]


@dataclass
class ArmReport:
    """Scores for one arm over the questions that arm has a run for."""

    arm: str
    questions: int = 0
    citations: int = 0
    # None when there are no questions or no citations, so the report shows "n/a", not 0.
    citations_per_question: float | None = None
    page_valid_rate: float | None = None
    quote_in_paper_rate: float | None = None
    in_corpus_rate: float | None = None
    answered: int = 0
    answered_rate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    # question id -> answered, so the paired comparison can use the same questions.
    answered_by_question: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class PairedComparison:
    """Questions both arms have a run for, split by whether each one answered."""

    arm: str
    questions: int
    service_only: int  # service answered, the baseline did not
    arm_only: int  # the baseline answered, service did not
    both: int
    neither: int


@dataclass
class BaselineReport:
    arms: dict[str, ArmReport]
    paired: dict[str, PairedComparison]
    questions_without_run: dict[str, list[str]]


def parse_citation(obj: dict[str, Any]) -> Citation:
    """Turn one citation object from a run line into a Citation, checking the fields."""
    return Citation(
        arxiv_id=str(obj["arxiv_id"]),
        page=int(obj["page"]),
        quote=str(obj.get("quote", "")),
    )


def parse_run_line(obj: dict[str, Any]) -> BaselineRun:
    """Turn one decoded JSON line of a run file into a BaselineRun, checking the arm."""
    arm = str(obj["arm"])
    # Concept: validate at the boundary. Unknown arms are rejected here, not scored as zero.
    if arm not in VALID_BASELINE_ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {VALID_BASELINE_ARMS}")
    citations = tuple(parse_citation(c) for c in obj.get("citations", []))
    return BaselineRun(question_id=str(obj["question_id"]), arm=arm, citations=citations)


def load_baseline_runs(path: Path) -> list[BaselineRun]:
    """Read a JSONL run file. Blank lines are skipped; a repeated (question, arm) is an error."""
    runs: list[BaselineRun] = []
    seen: set[tuple[str, str]] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        run = parse_run_line(json.loads(line))
        key = (run.question_id, run.arm)
        if key in seen:
            raise ValueError(f"line {number}: repeated run for {key}")
        seen.add(key)
        runs.append(run)
    return runs


def run_to_json_line(run: BaselineRun) -> str:
    """The run-format JSON line for one run (used when the service arm is generated)."""
    obj = {
        "question_id": run.question_id,
        "arm": run.arm,
        "citations": [
            {"arxiv_id": c.arxiv_id, "page": c.page, "quote": c.quote} for c in run.citations
        ],
    }
    return json.dumps(obj, ensure_ascii=False)


def matches_passage(citation: Citation, passage: ExpectedPassage) -> bool:
    """True if a citation has the passage's paper and quotes the passage's text."""
    # Concept: the paper must match first. A quote that happens to be the same words in another
    # paper answers nothing here.
    if citation.arxiv_id != passage.arxiv_id:
        return False
    cited = normalize(citation.quote)
    gold = normalize(passage.quote)
    if not cited or not gold:
        return False
    # Concept: containment both ways, as in research_score. A citation may quote a whole
    # sentence that holds the gold quote, or only a fragment of it.
    if gold in cited or cited in gold:
        return True
    return word_overlap(citation.quote, passage.quote) >= WORD_OVERLAP_THRESHOLD


def is_answered(page_valid: list[Citation], expected: list[ExpectedPassage]) -> bool:
    """True if every answer target has a page-valid citation matching one of its passages.

    `page_valid` must already hold only citations whose quote is on the cited page. Alternatives
    in one group count once: any member is enough, as in gold.answer_targets.
    """
    # Concept: all targets, not any. A comparison question needs every paper it compares; a
    # single-fact question has one target, so the rule is the same for both.
    return all(
        any(matches_passage(c, p) for c in page_valid for p in target)
        for target in answer_targets(expected)
    )


def _rate(part: int, whole: int) -> float | None:
    return None if whole == 0 else part / whole


def score_arm(
    arm: str,
    runs: list[BaselineRun],
    questions: dict[str, GoldQuestion],
    verify: Verifier,
    verify_anywhere: AnywhereVerifier,
    in_corpus: InCorpus,
    n_resamples: int = 1000,
) -> ArmReport:
    """Score one arm over the questions it has a run for."""
    report = ArmReport(arm=arm)
    arm_runs = [r for r in runs if r.arm == arm]
    page_valid_total = anywhere_total = corpus_total = 0
    answered_flags: list[float] = []
    for run in arm_runs:
        question = questions.get(run.question_id)
        if question is None:
            raise ValueError(f"run for unknown question {run.question_id!r}")
        valid: list[Citation] = []
        for citation in run.citations:
            report.citations += 1
            page_ok = verify(citation.arxiv_id, citation.page, citation.quote)
            # Concept: a page-valid quote is on the paper, so the any-page check is only run for
            # the rest. This saves PDF lookups without changing the answer.
            on_paper = page_ok or verify_anywhere(citation.arxiv_id, citation.quote)
            page_valid_total += page_ok
            anywhere_total += on_paper
            corpus_total += in_corpus(citation.arxiv_id)
            if page_ok:
                valid.append(citation)
        answered = is_answered(valid, question.expected)
        report.answered_by_question[run.question_id] = answered
        report.answered += answered
        answered_flags.append(1.0 if answered else 0.0)

    report.questions = len(arm_runs)
    report.citations_per_question = _rate(report.citations, report.questions)
    report.page_valid_rate = _rate(page_valid_total, report.citations)
    report.quote_in_paper_rate = _rate(anywhere_total, report.citations)
    report.in_corpus_rate = _rate(corpus_total, report.citations)
    report.answered_rate = _rate(report.answered, report.questions)
    if answered_flags:
        # Concept: the interval is over questions, not citations, because the question is the
        # unit that is answered or not. 95 percent by default (alpha 0.05 in bootstrap_ci).
        _, low, high = bootstrap_ci(answered_flags, n_resamples=n_resamples)
        report.ci_low, report.ci_high = low, high
    return report


def paired_comparison(arm: str, service: ArmReport, other: ArmReport) -> PairedComparison:
    """Count questions both arms have a run for, by who answered them."""
    common = [q for q in service.answered_by_question if q in other.answered_by_question]
    service_only = arm_only = both = neither = 0
    for qid in common:
        s = service.answered_by_question[qid]
        o = other.answered_by_question[qid]
        if s and o:
            both += 1
        elif s:
            service_only += 1
        elif o:
            arm_only += 1
        else:
            neither += 1
    return PairedComparison(
        arm=arm,
        questions=len(common),
        service_only=service_only,
        arm_only=arm_only,
        both=both,
        neither=neither,
    )


def score_baselines(
    questions: dict[str, GoldQuestion],
    runs: list[BaselineRun],
    verify: Verifier,
    verify_anywhere: AnywhereVerifier,
    in_corpus: InCorpus,
    n_resamples: int = 1000,
) -> BaselineReport:
    """Score every arm, compare each baseline with service, and list questions with no run."""
    arms: dict[str, ArmReport] = {}
    missing: dict[str, list[str]] = {}
    for arm in VALID_BASELINE_ARMS:
        arms[arm] = score_arm(
            arm, runs, questions, verify, verify_anywhere, in_corpus, n_resamples=n_resamples
        )
        ran = {r.question_id for r in runs if r.arm == arm}
        missing[arm] = [qid for qid in questions if qid not in ran]
    paired: dict[str, PairedComparison] = {}
    if REFERENCE_ARM in arms:
        for arm in VALID_BASELINE_ARMS:
            if arm != REFERENCE_ARM:
                paired[arm] = paired_comparison(arm, arms[REFERENCE_ARM], arms[arm])
    return BaselineReport(arms=arms, paired=paired, questions_without_run=missing)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def render_markdown(report: BaselineReport) -> str:
    """Return the report as markdown: one table per measure group, then the paired counts."""
    lines = [
        "| arm | questions | citations | citations per question | page valid | "
        "quote in paper (any page) | in corpus | answered | 95% CI |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, a in report.arms.items():
        ci = (
            "n/a"
            if a.ci_low is None or a.ci_high is None
            else (f"{a.ci_low:.2f} to {a.ci_high:.2f}")
        )
        cpq = "n/a" if a.citations_per_question is None else f"{a.citations_per_question:.1f}"
        lines.append(
            f"| {arm} | {a.questions} | {a.citations} | {cpq} | {_fmt(a.page_valid_rate)} | "
            f"{_fmt(a.quote_in_paper_rate)} | {_fmt(a.in_corpus_rate)} | "
            f"{_fmt(a.answered_rate)} ({a.answered}/{a.questions}) | {ci} |"
        )
    if report.paired:
        lines.append("")
        lines.append(
            "| compared with service | questions both ran | service answered only | "
            "other answered only | both answered | neither |"
        )
        lines.append("|---|---|---|---|---|---|")
        for arm, p in report.paired.items():
            lines.append(
                f"| {arm} | {p.questions} | {p.service_only} | {p.arm_only} | {p.both} | "
                f"{p.neither} |"
            )
    for arm, missing in report.questions_without_run.items():
        if missing:
            lines.append("")
            lines.append(
                f"No run for arm `{arm}` on: {', '.join(missing)}. "
                "These questions are left out of that arm's numbers."
            )
    return "\n".join(lines) + "\n"


def report_to_dict(report: BaselineReport) -> dict[str, Any]:
    """A JSON-ready dict of the report (the --out file)."""
    return {
        "arms": {
            arm: {
                "questions": a.questions,
                "citations": a.citations,
                "citations_per_question": a.citations_per_question,
                "page_valid_rate": a.page_valid_rate,
                "quote_in_paper_rate": a.quote_in_paper_rate,
                "in_corpus_rate": a.in_corpus_rate,
                "answered": a.answered,
                "answered_rate": a.answered_rate,
                "ci95": [a.ci_low, a.ci_high],
                "answered_by_question": a.answered_by_question,
            }
            for arm, a in report.arms.items()
        },
        "paired_vs_service": {
            arm: {
                "questions": p.questions,
                "service_only": p.service_only,
                "arm_only": p.arm_only,
                "both": p.both,
                "neither": p.neither,
            }
            for arm, p in report.paired.items()
        },
        "questions_without_run": report.questions_without_run,
    }
