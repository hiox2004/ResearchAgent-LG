"""Reading a filled human review of gold questions, and summarising it with honest error bars.

What: pure functions. parse_review reads the markdown review file written by
scripts/make_review_pack.py (after a person has ticked the boxes), wilson_interval gives a
95% confidence interval for a proportion, summarize counts ok / fix / drop and the
per-checkbox pass rates, and format_report turns the summary into text. Why: the gold set
is only as good as the human review behind it. A reviewer ticks boxes; this code turns the
ticks into a number that can be trusted: how many questions were really reviewed, how many
passed, and how wide the uncertainty is when the sample is small (30 questions is small, so
the Wilson interval matters more than the point estimate). How it fits: scripts/score_review.py
only reads the file and prints format_report(...). Nothing here touches the corpus or the
network, so the tests run offline.

Review format (one section per question, starting with a '## N. id (...)' heading):
    - [ ] Q1 ...          four checkboxes, Q1 to Q4
    Verdict: [ ] ok  [ ] fix  [ ] drop
    Notes: free text, possibly on several lines
A question counts as reviewed only when exactly one verdict box is ticked.
"""

import math
import re
from dataclasses import dataclass, field

# Concept: the four yes/no checks a reviewer answers for every question, in file order.
CHECKS = ("Q1", "Q2", "Q3", "Q4")
VERDICTS = ("ok", "fix", "drop")

# Concept: a heading starts one question's section. The id is the token after the number.
_HEADING = re.compile(r"^## \d+\. (\S+) \(")
_CHECK_LINE = re.compile(r"^- \[([ xX])\] (Q[1-4])\b")
_VERDICT_BOX = re.compile(r"\[([ xX])\] (ok|fix|drop)\b")

# Concept: z for a 95% two-sided interval. Wilson intervals stay inside [0, 1] and behave
# well for small n and for proportions near 0 or 1, where the simple normal interval breaks.
_Z_95 = 1.96


@dataclass
class ReviewedQuestion:
    """One question's section of the review file, as the reviewer left it."""

    id: str
    # Ticked state of Q1..Q4 (True means the reviewer ticked it).
    checks: dict[str, bool] = field(default_factory=dict)
    # 'ok', 'fix' or 'drop' when exactly one verdict box is ticked; None otherwise.
    verdict: str | None = None
    notes: str = ""

    @property
    def reviewed(self) -> bool:
        # Concept: a question with no verdict (or two verdicts) is unreviewed, not ok.
        return self.verdict is not None


@dataclass
class ReviewSummary:
    total: int
    reviewed: int
    ok: int
    fix: int
    drop: int
    # ok / reviewed, and its 95% Wilson interval. None when nothing is reviewed yet.
    acceptance: float | None
    interval: tuple[float, float] | None
    # Share of reviewed questions with each checkbox ticked. None when nothing is reviewed.
    check_rates: dict[str, float | None]
    # Reviewed questions whose verdict is fix or drop, in file order, for the report.
    flagged: list[ReviewedQuestion]
    unreviewed_ids: list[str]


def parse_review(text: str) -> list[ReviewedQuestion]:
    """Read every question section of a review file, in file order."""
    sections: list[tuple[str, list[str]]] = []
    current: list[str] | None = None
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            # Concept: sections are split on headings. Any other '## ' heading closes the
            # current section, so text after it never leaks into a question's notes.
            current = []
            sections.append((match.group(1), current))
        elif line.startswith("## "):
            current = None
        elif current is not None:
            current.append(line)
    return [_parse_section(qid, lines) for qid, lines in sections]


def _parse_section(qid: str, lines: list[str]) -> ReviewedQuestion:
    checks = {name: False for name in CHECKS}
    verdict: str | None = None
    notes = ""
    for index, line in enumerate(lines):
        stripped = line.strip()
        check = _CHECK_LINE.match(stripped)
        if check:
            checks[check.group(2)] = check.group(1).strip() != ""
        elif stripped.startswith("Verdict:"):
            # Concept: the verdict is a set of boxes. Exactly one ticked means a decision;
            # zero or several ticks mean the reviewer has not decided, so it is not counted.
            ticked = [name for mark, name in _VERDICT_BOX.findall(stripped) if mark.strip()]
            verdict = ticked[0] if len(ticked) == 1 else None
        elif stripped.startswith("Notes:"):
            # Notes run from the 'Notes:' line to the end of the section.
            first = stripped[len("Notes:") :].strip()
            rest = [text.rstrip() for text in lines[index + 1 :]]
            notes = "\n".join(part for part in [first, *rest] if part).strip()
            break
    return ReviewedQuestion(id=qid, checks=checks, verdict=verdict, notes=notes)


def wilson_interval(k: int, n: int, z: float = _Z_95) -> tuple[float, float]:
    """Wilson score interval for k successes out of n trials (default 95%).

    Concept: with 27 of 30 accepted, the raw rate is 0.90, but the true rate could be
    anywhere from about 0.74 to 0.97. The Wilson formula gives that range, and unlike the
    textbook +/- 1.96 * sqrt(p(1-p)/n) it never goes below 0 or above 1.
    """
    if n <= 0:
        raise ValueError("wilson_interval needs n > 0")
    if not 0 <= k <= n:
        raise ValueError(f"k must be between 0 and n: got k={k}, n={n}")
    p = k / n
    z2 = z * z
    denominator = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


def summarize(questions: list[ReviewedQuestion]) -> ReviewSummary:
    """Count verdicts, compute the acceptance rate with its interval, and per-check rates."""
    reviewed = [q for q in questions if q.reviewed]
    counts = {verdict: sum(1 for q in reviewed if q.verdict == verdict) for verdict in VERDICTS}
    if reviewed:
        acceptance = counts["ok"] / len(reviewed)
        interval: tuple[float, float] | None = wilson_interval(counts["ok"], len(reviewed))
        check_rates: dict[str, float | None] = {
            name: sum(1 for q in reviewed if q.checks.get(name, False)) / len(reviewed)
            for name in CHECKS
        }
    else:
        acceptance = None
        interval = None
        check_rates = {name: None for name in CHECKS}
    return ReviewSummary(
        total=len(questions),
        reviewed=len(reviewed),
        ok=counts["ok"],
        fix=counts["fix"],
        drop=counts["drop"],
        acceptance=acceptance,
        interval=interval,
        check_rates=check_rates,
        flagged=[q for q in reviewed if q.verdict in ("fix", "drop")],
        unreviewed_ids=[q.id for q in questions if not q.reviewed],
    )


def format_report(summary: ReviewSummary, source: str) -> str:
    """Render a summary as plain text. An unfilled review gets a clear message, not zeros."""
    if summary.reviewed == 0:
        return (
            f"No reviewed questions in {source} ({summary.total} questions found).\n"
            "To count a question, tick exactly one verdict box ([x] ok, [x] fix or [x] drop)."
        )
    assert summary.acceptance is not None and summary.interval is not None
    low, high = summary.interval
    lines = [
        f"Review: {source}",
        f"Questions: {summary.total} in the file, {summary.reviewed} reviewed, "
        f"{summary.total - summary.reviewed} not yet reviewed",
        f"Verdicts: ok {summary.ok}, fix {summary.fix}, drop {summary.drop}",
        f"Acceptance (ok / reviewed): {summary.acceptance:.1%}  "
        f"95% Wilson interval {low:.1%} to {high:.1%}",
        "Checkbox pass rates (share of reviewed questions with the box ticked):",
    ]
    for name in CHECKS:
        rate = summary.check_rates[name]
        shown = "n/a" if rate is None else f"{rate:.1%}"
        lines.append(f"  {name}: {shown}")
    if summary.flagged:
        lines.append("Flagged (fix or drop):")
        for question in summary.flagged:
            lines.append(f"  {question.id} [{question.verdict}]: {question.notes or '(no notes)'}")
    else:
        lines.append("Flagged (fix or drop): none")
    if summary.unreviewed_ids:
        lines.append("Not yet reviewed: " + ", ".join(summary.unreviewed_ids))
    return "\n".join(lines)
