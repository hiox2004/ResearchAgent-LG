"""Do the chunks actually contain the gold answers?

What: for every gold quote, looks for a chunk on the right paper and page whose text
covers the quote (using the same overlap rule as passage-level matching). Why: the
quote checker already proved each quote exists on its PDF page. This proves the parser
and chunker did not lose it on the way to a chunk. A retriever can never find an answer
that was destroyed before indexing, so any gap here is a Phase 3 bug, not a retrieval
bug. How it fits: scripts/check_chunk_coverage.py prints the result; the number goes
into ADR 002.
"""

from dataclasses import dataclass, field

from research_agent.evals.gold import GoldSet
from research_agent.evals.matching import PASSAGE_OVERLAP_THRESHOLD, quote_overlap
from research_agent.schemas import Chunk


@dataclass
class CoverageReport:
    total: int = 0
    covered: int = 0
    # (question id, arxiv_id, page, best overlap seen) for each quote no chunk covers
    missing: list[tuple[str, str, int, float]] = field(default_factory=list)

    @property
    def rate(self) -> float:
        return self.covered / self.total if self.total else 0.0


def check_coverage(gold: GoldSet, chunks_by_arxiv_id: dict[str, list[Chunk]]) -> CoverageReport:
    report = CoverageReport()
    for question in gold.questions:
        for passage in question.expected:
            report.total += 1
            # Concept: only chunks on the SAME page are candidates, because a chunk never
            # spans pages and the gold answer is page-exact.
            on_page = [
                c for c in chunks_by_arxiv_id.get(passage.arxiv_id, []) if c.page == passage.page
            ]
            best = max((quote_overlap(c.text, passage.quote) for c in on_page), default=0.0)
            if best >= PASSAGE_OVERLAP_THRESHOLD:
                report.covered += 1
            else:
                report.missing.append((question.id, passage.arxiv_id, passage.page, best))
    return report
