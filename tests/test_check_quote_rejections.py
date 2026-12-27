"""Tests for the cause guess in scripts/check_quote_rejections.py.

What this checks: each of the four causes is returned for a made-up quote that fits it,
and the checks run in the documented order (a caption wins over symbols, for example).
Why it matters: the per-cause counts are only as useful as this guess. A wrong label
would send the next fix to the wrong place.
How: `categorize` is a pure function, so each test passes plain strings. No PDFs, no
network, and the corpus is never read.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_quote_rejections.py"


def _load_script() -> ModuleType:
    """Import the script from its file path, because scripts/ is not an installed package."""
    spec = importlib.util.spec_from_file_location("check_quote_rejections", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Concept: registering the module in sys.modules before executing it lets the script's
    # own imports and dataclass-style lookups find it by name, as a normal import would.
    sys.modules["check_quote_rejections"] = module
    spec.loader.exec_module(module)
    return module


categorize = _load_script().categorize


def test_figure_caption_is_detected() -> None:
    quote = "Figure 2: Overview of the model architecture and its three stages."
    assert categorize(quote, "anything at all") == "figure-or-table-caption"


def test_table_caption_is_detected() -> None:
    quote = "Table 1: Comparison of the methods on the benchmark suite."
    assert categorize(quote, "anything at all") == "figure-or-table-caption"


def test_math_heavy_quote_is_detected() -> None:
    # Most characters here are symbols, far above the 15 percent limit.
    quote = "∇f(x) = [a+b]·(c−d)/(e*f) ≈ ∑_i ⟨g_i, h_i⟩ → ∞"
    assert categorize(quote, "anything at all") == "math-or-symbols"


def test_spacing_or_hyphen_difference_is_detected() -> None:
    # The page has the hyphenated, line-broken form; the quote has it with a space.
    page = "We evaluate Lucene-\nBM25 on the full collection of documents."
    quote = "We evaluate Lucene- BM25 on the full collection"
    assert categorize(quote, page) == "spacing-or-hyphen"


def test_unrelated_quote_is_other() -> None:
    page = "The retrieval model ranks passages by their overlap with the question."
    quote = "Our dataset contains twelve thousand annotated dialogues collected online."
    assert categorize(quote, page) == "other"


def test_caption_check_runs_before_symbols() -> None:
    # Symbol-heavy AND contains "Table ": the caption label wins, because it is checked first.
    quote = "Table 3: ∇f ≈ ∑ ⟨g, h⟩ → ∞ ∆ ∂ ∫ ∮"
    assert categorize(quote, "") == "figure-or-table-caption"
