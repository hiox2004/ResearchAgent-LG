"""Tests for the arXiv client. No network: a fake client stands in for arxiv.Client.

What: checks that a raw arXiv result becomes a correct Paper, and that ArxivClient
sends the right Search object and keeps the order of results. Why: these tests run
in milliseconds and never touch arXiv, so they pass offline and never hit the rate
limit. How it fits: the fake client has the same one method the real client has
(`results(search)`), so swapping it in tests the real logic of ArxivClient.
"""

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from research_agent.ingestion.arxiv_client import ArxivClient, result_to_paper

# Concept: SimpleNamespace is a plain object whose attributes are whatever we pass in.
# result_to_paper uses duck typing (it only reads attributes), so a namespace works
# in place of a real arxiv.Result. That keeps these tests free of library internals.
PUBLISHED = datetime(2020, 5, 22, tzinfo=UTC)
UPDATED = datetime(2021, 4, 12, tzinfo=UTC)


def make_result(**overrides) -> SimpleNamespace:
    """Build a fake arXiv result. Override any field per test."""
    fields = {
        "entry_id": "http://arxiv.org/abs/2005.11401v4",
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "authors": [SimpleNamespace(name="Patrick Lewis"), SimpleNamespace(name="Ethan Perez")],
        "summary": "We combine a retriever with a generator.",
        "published": PUBLISHED,
        "updated": UPDATED,
        "primary_category": "cs.CL",
        "categories": ["cs.CL", "cs.LG"],
        "pdf_url": "http://arxiv.org/pdf/2005.11401v4",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class FakeArxivClient:
    """Stands in for arxiv.Client. Records the Search it gets and yields canned results."""

    def __init__(self, results: list[SimpleNamespace]) -> None:
        self._results = results
        self.received_search = None

    def results(self, search):
        # Concept: we record the argument so the test can check what ArxivClient asked for.
        self.received_search = search
        yield from self._results


def test_result_to_paper_happy_path():
    paper = result_to_paper(make_result())

    assert paper.arxiv_id == "2005.11401"
    assert paper.arxiv_version == 4
    assert paper.title.startswith("Retrieval-Augmented Generation")
    assert paper.authors == ["Patrick Lewis", "Ethan Perez"]
    assert paper.abstract == "We combine a retriever with a generator."
    assert paper.published == PUBLISHED
    assert paper.updated == UPDATED
    assert paper.primary_category == "cs.CL"
    assert paper.categories == ["cs.CL", "cs.LG"]
    assert paper.pdf_url == "http://arxiv.org/pdf/2005.11401v4"
    assert paper.key == "2005.11401v4"


def test_result_to_paper_splits_version_from_id():
    # A higher version number is a separate edition of the same paper.
    paper = result_to_paper(make_result(entry_id="http://arxiv.org/abs/1706.03762v7"))

    assert paper.arxiv_id == "1706.03762"
    assert paper.arxiv_version == 7


def test_result_to_paper_handles_old_style_id():
    # Old arXiv ids have a category prefix with a slash. The version must still be split off.
    paper = result_to_paper(
        make_result(
            entry_id="http://arxiv.org/abs/hep-th/9901001v2",
            pdf_url="http://arxiv.org/pdf/hep-th/9901001v2",
        )
    )

    assert paper.arxiv_id == "hep-th/9901001"
    assert paper.arxiv_version == 2


def test_result_to_paper_missing_version_raises():
    # Without a version we cannot tell which edition we have, so we refuse the record.
    with pytest.raises(ValueError, match="no version suffix"):
        result_to_paper(make_result(entry_id="http://arxiv.org/abs/2005.11401"))


def test_result_to_paper_missing_pdf_url_raises():
    with pytest.raises(ValueError, match="no pdf_url"):
        result_to_paper(make_result(pdf_url=None))


def test_fetch_by_ids_passes_id_list_and_keeps_order():
    results = [
        make_result(entry_id="http://arxiv.org/abs/2310.11511v1"),
        make_result(entry_id="http://arxiv.org/abs/2005.11401v4"),
    ]
    fake = FakeArxivClient(results)
    client = ArxivClient(client=fake)

    papers = client.fetch_by_ids(["2310.11511", "2005.11401v4"])

    # The ids go through as id_list, and max_results is at least the number of ids.
    assert fake.received_search.id_list == ["2310.11511", "2005.11401v4"]
    assert fake.received_search.max_results == 2
    # Order from arXiv is preserved, and every result is a Paper.
    assert [p.arxiv_id for p in papers] == ["2310.11511", "2005.11401"]


def test_fetch_by_ids_empty_list_makes_no_request():
    fake = FakeArxivClient([])
    client = ArxivClient(client=fake)

    assert client.fetch_by_ids([]) == []
    assert fake.received_search is None


def test_search_passes_query_max_results_and_relevance_sort():
    fake = FakeArxivClient(
        [
            make_result(entry_id="http://arxiv.org/abs/2005.11401v4"),
            make_result(entry_id="http://arxiv.org/abs/2310.11511v1"),
            make_result(entry_id="http://arxiv.org/abs/2312.10997v2"),
        ]
    )
    client = ArxivClient(client=fake)

    papers = client.search("retrieval augmented generation", max_results=3)

    search = fake.received_search
    assert search.query == "retrieval augmented generation"
    assert search.max_results == 3
    assert search.sort_by.value == "relevance"
    assert search.sort_order.value == "descending"
    # Relevance order from arXiv is kept as-is: no re-sorting, no de-duplication.
    assert [p.arxiv_id for p in papers] == ["2005.11401", "2310.11511", "2312.10997"]


def test_search_can_sort_by_last_updated_and_rejects_unknown_sort():
    fake = FakeArxivClient([make_result(entry_id="http://arxiv.org/abs/2005.11401v4")])
    client = ArxivClient(client=fake)

    client.search("cat:cs.CL", max_results=1, sort_by="updated")

    assert fake.received_search.sort_by.value == "lastUpdatedDate"
    with pytest.raises(ValueError):
        client.search("x", max_results=1, sort_by="popularity")
