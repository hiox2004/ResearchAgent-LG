"""Talking to arXiv: fetch papers by id or by search, and return our own Paper objects.

What: a thin wrapper around the `arxiv` package. It has two jobs. First,
`result_to_paper` converts one raw arXiv result into our `Paper` model. Second,
`ArxivClient` runs the two kinds of request we need (fetch by id, search by
topic) and hands back a list of `Paper`. Why: the rest of the project should
never depend on the shape of the third-party library. If arXiv or the `arxiv`
package changes a field name, only this file has to change. How it fits: the
corpus builder (scripts/fetch_papers.py) calls `ArxivClient`, and the downloader
and manifest consume the `Paper` objects it returns. Nothing in this file writes
to disk; it only reads from arXiv.
"""

import re

import arxiv

from research_agent.observability.logs import get_logger
from research_agent.schemas import Paper

log = get_logger(__name__)

# Concept: regular expression. This pattern splits an arXiv id into two parts:
# the paper name (group "id") and the version number (group "ver"). The "v" must
# be followed by digits at the very end, so "2005.11401v4" gives id="2005.11401"
# and ver="4". The id part is greedy, which is fine: the last "v<digits>" is always
# the version. Old-style ids such as "hep-th/9901001v2" also match, because the
# category prefix is just more characters before the "v".
_VERSIONED_ID = re.compile(r"^(?P<id>.+)v(?P<ver>\d+)$")


# Concept: the anti-corruption layer. This function is a translator at the border
# between two vocabularies. The `arxiv` package calls the fields `entry_id`,
# `pdf_url` and `authors[i].name`, and it returns them as objects. Our Paper uses
# `arxiv_id`, `arxiv_version` and `authors` as a flat list of strings. Keeping the
# translation in one function means the rest of our code only ever sees Paper.
def result_to_paper(result: arxiv.Result) -> Paper:
    """Convert one arxiv.Result into a Paper. Raises ValueError if arXiv data is incomplete."""
    # Concept: entry_id is a URL such as "http://arxiv.org/abs/2005.11401v4". The
    # part after "/abs/" is the id with its version. rsplit with maxsplit=1 keeps
    # the old-style ids intact: "http://arxiv.org/abs/hep-th/9901001v2" splits into
    # "hep-th/9901001v2" because we only cut at the last "/abs/".
    short_id = result.entry_id.rsplit("/abs/", 1)[-1]

    match = _VERSIONED_ID.match(short_id)
    if match is None:
        # Design choice: we refuse to guess. Without a version we cannot tell which
        # edition of the paper we have, and the identity rule for Paper needs it.
        raise ValueError(f"arXiv entry {result.entry_id!r} has no version suffix")

    # Concept: guard clause. The PDF link is needed later by the downloader. If
    # arXiv did not supply one, failing here gives a clear message instead of a
    # confusing error much later in the pipeline.
    if result.pdf_url is None:
        raise ValueError(f"arXiv entry {result.entry_id!r} has no pdf_url")

    # Concept: list comprehension. Turns the list of author objects into a plain list
    # of names, the only part of an author that Paper keeps.
    return Paper(
        arxiv_id=match.group("id"),
        arxiv_version=int(match.group("ver")),
        title=result.title,
        authors=[author.name for author in result.authors],
        abstract=result.summary,
        published=result.published,
        updated=result.updated,
        primary_category=result.primary_category,
        categories=list(result.categories),
        pdf_url=result.pdf_url,
    )


# Concept: a class groups the settings (rate limit, retries, page size) with the
# methods that use them. Callers create one ArxivClient and reuse it, so the same
# rate-limit rules apply to every request they make.
class ArxivClient:
    def __init__(
        self,
        delay_seconds: float = 3.0,
        num_retries: int = 3,
        page_size: int = 100,
        client: arxiv.Client | None = None,
    ) -> None:
        # Concept: the arXiv API terms ask for at least 3 seconds between requests.
        # We pass the value explicitly, even though 3.0 is also the library default,
        # so that anyone reading the code can see the rule and change it on purpose.
        # num_retries covers transient network errors, which are common on long runs.
        # The `client` argument lets tests inject a fake and skip the network.
        self._client = client or arxiv.Client(
            page_size=page_size,
            delay_seconds=delay_seconds,
            num_retries=num_retries,
        )

    def fetch_by_ids(self, ids: list[str]) -> list[Paper]:
        """Fetch exact papers by arXiv id. Ids may include a version or not."""
        # Guard clause: an empty id_list would make the library fall back to a
        # general query, which is not what we want. Returning early avoids a request.
        if not ids:
            log.info("arxiv_fetch_by_ids", count=0)
            return []

        # Concept: lazy generator. client.results() does not fetch everything at once.
        # It yields results page by page as we iterate. We wrap it in list() below to
        # read all of them now, while the request context is still clear.
        # max_results=len(ids) is needed so the library does not stop early.
        search = arxiv.Search(id_list=list(ids), max_results=len(ids))
        papers = [result_to_paper(r) for r in self._client.results(search)]
        log.info("arxiv_fetch_by_ids", count=len(papers))
        return papers

    def search(self, query: str, max_results: int, sort_by: str = "relevance") -> list[Paper]:
        """Return up to max_results papers matching the query.

        sort_by is "relevance" (best matches first, the default, used to build the corpus)
        or "updated" (most recently updated first, used by the live feed so that a date
        window is applied to the newest papers instead of to a relevance-ranked sample).
        """
        criteria = {
            "relevance": arxiv.SortCriterion.Relevance,
            "updated": arxiv.SortCriterion.LastUpdatedDate,
        }
        if sort_by not in criteria:
            raise ValueError(f"sort_by must be one of {sorted(criteria)}, got {sort_by!r}")
        # Concept: relevance sort. arXiv can sort by date or by relevance. We want the
        # best matches for a topic, so we sort by relevance, highest first. Descending
        # is the normal order for relevance.
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=criteria[sort_by],
            sort_order=arxiv.SortOrder.Descending,
        )
        # Design choice: we keep arXiv's order and do not remove duplicates. Ordering
        # is part of the result, and de-duplication is a decision for the corpus
        # builder, which knows what it already has.
        papers = [result_to_paper(r) for r in self._client.results(search)]
        log.info("arxiv_search", query=query, count=len(papers))
        return papers
