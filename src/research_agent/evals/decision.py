"""Decision-support evals: problem questions scored against a checklist of known pitfalls.

What: pydantic models for a decision question and its pitfall checklist, a loader that
validates the whole set, and a scorer that counts how many checklist items an answer
surfaces and how many of those are backed by a cited chunk. Why: retrieval metrics say
nothing about whether an answer helps someone make a decision. This layer asks a
narrower question: did the answer raise the pitfalls an expert would expect, and is
there evidence behind each one? It is reported as its own layer and never mixed with
the retrieval metrics. How it fits: scripts/score_decision.py reads answers as JSONL and
writes a report; tests/test_decision.py pins the rules.

Limits (read before quoting any number):
- Keyword matching is a crude proxy. A keyword in the answer does not prove the answer
  explains the pitfall, and a correct explanation written with other words scores zero.
  Matching is case-insensitive and works on whole words at the start of a word, so the
  keyword "truncat" matches "truncate" and "truncation", but "rag" does not match "drag".
- "Supported" only checks that some cited chunk contains one of the same keywords. It does
  not check that the chunk says what the answer claims.
- The checklists are agent-drafted and not reviewed by a human. No scores are reported
  from this set yet.
"""

import json
import re
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# Concept: a checklist of 3 to 5 items. Fewer items make a score too coarse to compare;
# more items make each answer too long for a reviewer to check by hand.
MIN_CHECKLIST = 3
MAX_CHECKLIST = 5


class DecisionSetError(ValueError):
    """The question file is malformed. The message lists every problem found."""


class ChecklistItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    # One sentence: the pitfall an expert would raise for this question.
    pitfall: str
    # Concept: any-of keywords. An answer hits the item when ANY keyword appears in it.
    # Keywords are stored lowercase so the file reads the same way it is matched.
    keywords: list[str] = Field(min_length=1)
    # arxiv id of a corpus paper that supports the pitfall, or "" when unsure.
    source_hint: str = ""


class DecisionQuestion(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    constraint: str
    checklist: list[ChecklistItem]


class DecisionSet(BaseModel):
    # Concept: the set states how it was reviewed. Every report copies these fields, so a
    # score always names the question set and how far it can be trusted.
    version: str
    review_status: str
    questions: list[DecisionQuestion]


class ItemScore(BaseModel):
    item_id: str
    # The answer mentions one of the item's keywords.
    hit: bool
    # Concept: supported is stricter than hit. The mention must also appear next to some
    # cited chunk that contains a keyword, so the claim has evidence behind it.
    supported: bool


class DecisionScore(BaseModel):
    question_id: str
    items: list[ItemScore]
    coverage: float  # share of checklist items hit
    supported_coverage: float  # share of checklist items hit AND supported


class QuestionAggregate(BaseModel):
    n_answers: int
    mean_coverage: float
    mean_supported_coverage: float


class AggregateScore(BaseModel):
    n_answers: int
    mean_coverage: float
    mean_supported_coverage: float
    by_question: dict[str, QuestionAggregate]


# Concept: normalization is applied to answers, cited chunks and keywords alike, so a
# keyword "re-index" matches "re-index", "re index" and "Re-Index". NFKC folds ligatures
# and full-width characters; hyphens, underscores and slashes count as spaces.
_SEPARATORS = re.compile(r"[-_/]+")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Return the canonical form of text used for keyword matching."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("\u2019", "'")
    text = _SEPARATORS.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def _matches(normalized_text: str, normalized_keyword: str) -> bool:
    # Concept: a word boundary is required at the start of the keyword only, so stems like
    # "truncat" work. There is no end boundary, so very short keywords would over-match and
    # the checklists avoid them.
    pattern = r"(?<![a-z0-9])" + re.escape(normalized_keyword)
    return re.search(pattern, normalized_text) is not None


def _problems(dset: DecisionSet) -> list[str]:
    """Semantic checks that the type system cannot express. Returns every problem found."""
    problems: list[str] = []
    seen_questions: set[str] = set()
    if not dset.questions:
        problems.append("the set has no questions")
    for question in dset.questions:
        where = f"question {question.id!r}"
        if question.id in seen_questions:
            problems.append(f"duplicate question id {question.id!r}")
        seen_questions.add(question.id)
        if not question.question.strip():
            problems.append(f"{where}: empty question text")
        n_items = len(question.checklist)
        if not MIN_CHECKLIST <= n_items <= MAX_CHECKLIST:
            problems.append(
                f"{where}: checklist has {n_items} items, expected "
                f"{MIN_CHECKLIST} to {MAX_CHECKLIST}"
            )
        seen_items: set[str] = set()
        for item in question.checklist:
            if item.id in seen_items:
                problems.append(f"{where}: duplicate checklist item id {item.id!r}")
            seen_items.add(item.id)
            if not item.pitfall.strip():
                problems.append(f"{where}, item {item.id!r}: empty pitfall")
            for keyword in item.keywords:
                if not keyword.strip():
                    problems.append(f"{where}, item {item.id!r}: empty keyword")
                elif keyword != keyword.lower():
                    problems.append(
                        f"{where}, item {item.id!r}: keyword {keyword!r} must be lowercase"
                    )
                elif not normalize(keyword):
                    problems.append(f"{where}, item {item.id!r}: keyword {keyword!r} is blank")
    return problems


def parse_decision_set(data: dict[str, object]) -> DecisionSet:
    """Validate a decoded JSON object as a DecisionSet. Raises DecisionSetError on problems."""
    try:
        dset = DecisionSet.model_validate(data)
    except ValidationError as err:
        details = "; ".join(
            f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" for e in err.errors()
        )
        raise DecisionSetError(f"invalid decision set: {details}") from err
    problems = _problems(dset)
    if problems:
        raise DecisionSetError("invalid decision set: " + "; ".join(problems))
    return dset


def load_decision_set(path: Path) -> DecisionSet:
    """Read and validate the decision question file. Raises DecisionSetError if it is bad."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise DecisionSetError(f"{path}: not valid JSON ({err})") from err
    if not isinstance(data, dict):
        raise DecisionSetError(f"{path}: top level must be a JSON object")
    return parse_decision_set(data)


def _share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def score_answer(
    question: DecisionQuestion,
    answer_text: str,
    cited_chunk_texts: Sequence[str],
) -> DecisionScore:
    """Score one answer against one question's checklist.

    An empty or whitespace-only answer hits nothing, so it scores zero. Cited chunks are
    only used for the "supported" flag; they never create a hit on their own.
    """
    answer = normalize(answer_text)
    chunks = [normalize(chunk) for chunk in cited_chunk_texts]
    items: list[ItemScore] = []
    for item in question.checklist:
        keywords = [normalize(keyword) for keyword in item.keywords]
        hit = bool(answer) and any(_matches(answer, kw) for kw in keywords)
        supported = hit and any(_matches(chunk, kw) for chunk in chunks for kw in keywords)
        items.append(ItemScore(item_id=item.id, hit=hit, supported=supported))
    n_items = len(items)
    return DecisionScore(
        question_id=question.id,
        items=items,
        coverage=_share(sum(i.hit for i in items), n_items),
        supported_coverage=_share(sum(i.supported for i in items), n_items),
    )


def aggregate(scores: Iterable[DecisionScore]) -> AggregateScore:
    """Average many answer scores, overall and per question.

    Each answer counts once. Several answers to the same question are averaged together.
    """
    rows = list(scores)
    by_question: dict[str, list[DecisionScore]] = {}
    for score in rows:
        by_question.setdefault(score.question_id, []).append(score)
    return AggregateScore(
        n_answers=len(rows),
        mean_coverage=_mean([s.coverage for s in rows]),
        mean_supported_coverage=_mean([s.supported_coverage for s in rows]),
        by_question={
            qid: QuestionAggregate(
                n_answers=len(group),
                mean_coverage=_mean([s.coverage for s in group]),
                mean_supported_coverage=_mean([s.supported_coverage for s in group]),
            )
            for qid, group in sorted(by_question.items())
        },
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
