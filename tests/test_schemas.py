"""Tests for the Paper schema: identity key and immutability."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from research_agent.schemas import Paper


def make_paper(**overrides) -> Paper:
    # A helper so each test only states the field it cares about.
    fields = dict(
        arxiv_id="2005.11401",
        arxiv_version=4,
        title="Retrieval-Augmented Generation",
        authors=["P. Lewis"],
        abstract="...",
        published=datetime(2020, 5, 22, tzinfo=UTC),
        updated=datetime(2021, 4, 12, tzinfo=UTC),
        primary_category="cs.CL",
        categories=["cs.CL", "cs.LG"],
        pdf_url="https://arxiv.org/pdf/2005.11401v4",
    )
    return Paper(**{**fields, **overrides})


def test_key_includes_version():
    # Two editions of one paper must get different keys.
    assert make_paper().key == "2005.11401v4"
    assert make_paper(arxiv_version=5).key == "2005.11401v5"


def test_paper_is_immutable():
    with pytest.raises(ValidationError):
        make_paper().title = "changed"


def test_bad_date_is_rejected():
    with pytest.raises(ValidationError):
        make_paper(published="not a date")


def test_source_type_defaults_to_paper():
    # Records written before the field existed must still be valid.
    assert make_paper().source_type == "paper"
