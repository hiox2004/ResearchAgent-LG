"""Write evals/gold/REVIEW_30.md: 30 gold-v2 questions, ready for a quick human review.

What: a command-line tool. It writes one markdown file. For each of 30 questions it shows
the id, type, split, the question, every expected passage (paper, page, quote), the doubt
note from HUMAN_SPOT_CHECK.md when there is one, the command that opens the page, and a
checklist with a verdict. Why: reviewing gold questions by hand means finding each page,
copying each quote and checking each question against it. One file with everything in
order makes the review a few hours of reading, and the ticked boxes can be counted by
scripts/score_review.py. How it fits: the questions come from gold_v2.json (loaded through
research_agent.evals.gold). The 15 hardest questions are the ids listed in
HUMAN_SPOT_CHECK.md. The other 15 are taken from the test split, round-robin by question
type. The tool only reads the gold set and writes the review file; it never edits
gold_v2.json.

Usage:
    uv run python scripts/make_review_pack.py

The output is deterministic: the same inputs always give the same file, byte for byte.
"""

import re
import sys
from collections import defaultdict

from research_agent.config import ROOT
from research_agent.evals.gold import GoldQuestion, load_gold

GOLD_PATH = ROOT / "evals" / "gold" / "gold_v2.json"
SPOT_CHECK_PATH = ROOT / "evals" / "gold" / "HUMAN_SPOT_CHECK.md"
OUT_PATH = ROOT / "evals" / "gold" / "REVIEW_30.md"

# Concept: the pack is 15 hard questions (from the spot check) plus 15 more, drawn from the
# held-out test split so the review also covers questions nobody tuned against.
EXTRA_COUNT = 15
EXTRA_SPLIT = "test"

# Concept: the same heading shape the spot check uses, '## 1. n060 (numeric, split: test)'.
# The id is the token after the number, so the parser does not depend on the rest.
_SPOT_HEADING = re.compile(r"^## \d+\. (\S+) \(")
_DOUBT_PREFIX = "**Doubt:** "

# The four checks a reviewer answers for every question, with the wording shown to them.
CHECKLIST = (
    ("Q1", "The question is clear and answerable from one paper."),
    ("Q2", "The quoted passage really answers the question."),
    (
        "Q3",
        "The passage is the best/only place "
        "(no equally good passage elsewhere that is not listed).",
    ),
    ("Q4", "The question does not give away the answer."),
)

INSTRUCTIONS = """# Gold-v2 human review: 30 questions

Read this first. Allow about 3 hours (about 6 minutes per question).

For each question:
1. Read the question and the expected passage(s).
2. Open the page with the command under the question. It prints the paper's page as text.
   Check that the quote is really on that page and really answers the question.
3. Tick the four checks: change `[ ]` to `[x]` when the statement is true.
4. Tick exactly one verdict box:
   - ok: the question and passage are right as they stand.
   - fix: the question or passage needs a change. Say what in Notes.
   - drop: the question cannot be answered from one paper, or the answer is wrong.
   A question with no verdict, or with two verdicts ticked, counts as not reviewed.
5. Write anything useful in Notes.

Nothing in gold_v2.json is edited in place. Record the outcomes here. When the review is
done, run `uv run python scripts/score_review.py` to count the results. Fixes are made by
building a new gold version (see HUMAN_SPOT_CHECK.md and scripts/build_gold.py).
"""


def spot_check_entries(text: str) -> list[tuple[str, str]]:
    """Return (id, doubt note) for each question in HUMAN_SPOT_CHECK.md, in file order.

    The doubt note is the text after '**Doubt:** ' in that question's section, or '' if the
    section has none.
    """
    entries: list[tuple[str, str]] = []
    for line in text.splitlines():
        match = _SPOT_HEADING.match(line)
        if match:
            entries.append((match.group(1), ""))
        elif line.startswith(_DOUBT_PREFIX) and entries:
            qid, _ = entries[-1]
            entries[-1] = (qid, line[len(_DOUBT_PREFIX) :].strip())
    return entries


def pick_extra(questions: list[GoldQuestion], exclude: set[str]) -> list[GoldQuestion]:
    """Pick EXTRA_COUNT test questions, round-robin by question type, sorted by id.

    Concept: a fixed rule, not a random draw, so the pack is the same on every run. Types
    are visited in alphabetical order; each pass takes the lowest-id question of each type
    that still has one. Spreading picks across types keeps lookups, comparisons and the
    rest all represented in a small sample.
    """
    by_type: dict[str, list[GoldQuestion]] = defaultdict(list)
    for question in sorted(questions, key=lambda q: q.id):
        if question.split == EXTRA_SPLIT and question.id not in exclude:
            by_type[question.qtype].append(question)
    picked: list[GoldQuestion] = []
    while len(picked) < EXTRA_COUNT and any(by_type.values()):
        for qtype in sorted(by_type):
            if by_type[qtype] and len(picked) < EXTRA_COUNT:
                picked.append(by_type[qtype].pop(0))
    return picked


def open_command(arxiv_id: str, page: int) -> str:
    return f"uv run python scripts/show_pages.py {arxiv_id} --pages {page} --order blocks"


def render_question(number: int, question: GoldQuestion, doubt: str) -> list[str]:
    """Markdown lines for one question: its text, passages, doubt, page commands, checklist."""
    lines = [
        f"## {number}. {question.id} ({question.qtype}, split: {question.split})",
        "",
        f"**Question:** {question.question}",
        "",
    ]
    for index, passage in enumerate(question.expected, start=1):
        group = f", group {passage.group}" if passage.group else ""
        lines += [
            f"**Passage {index}:** `{passage.arxiv_id}` page {passage.page}{group}",
            "",
            f"> {passage.quote}",
            "",
            f"Open: `{open_command(passage.arxiv_id, passage.page)}`",
            "",
        ]
    if doubt:
        lines += [f"{_DOUBT_PREFIX}{doubt}", ""]
    for name, text in CHECKLIST:
        lines.append(f"- [ ] {name} {text}")
    lines += [
        "",
        "Verdict: [ ] ok  [ ] fix  [ ] drop",
        "",
        "Notes:",
        "",
    ]
    return lines


def build_pack(gold_questions: list[GoldQuestion], spot: list[tuple[str, str]]) -> str:
    """Assemble the whole review file from the gold questions and the spot-check entries."""
    by_id = {question.id: question for question in gold_questions}
    missing = [qid for qid, _ in spot if qid not in by_id]
    if missing:
        raise SystemExit(f"HUMAN_SPOT_CHECK.md names ids not in gold_v2.json: {missing}")
    extra = pick_extra(gold_questions, {qid for qid, _ in spot})
    chosen: list[tuple[GoldQuestion, str]] = [(by_id[qid], doubt) for qid, doubt in spot]
    chosen += [(question, "") for question in extra]

    lines = INSTRUCTIONS.splitlines() + [""]
    for number, (question, doubt) in enumerate(chosen, start=1):
        lines += render_question(number, question, doubt)
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    gold = load_gold(GOLD_PATH)
    spot = spot_check_entries(SPOT_CHECK_PATH.read_text(encoding="utf-8"))
    text = build_pack(gold.questions, spot)
    # Concept: newline="\n" keeps the file identical on every platform (no CRLF on Windows).
    with OUT_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    ids = re.findall(r"^## \d+\. (\S+) \(", text, flags=re.MULTILINE)
    print(f"Wrote {OUT_PATH} with {len(ids)} questions: {', '.join(ids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
