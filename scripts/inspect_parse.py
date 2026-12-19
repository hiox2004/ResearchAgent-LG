"""Command-line entry point: inspect how well every corpus PDF was parsed.

Usage:  uv run python scripts/inspect_parse.py

Concept: a thin edge, the same pattern as fetch_papers.py. This script reads the
corpus manifest, parses each PDF, and hands the blocks to inspect_parse, which does
the measuring and the reporting. The report goes to the terminal and to
data/parse_inspection.txt, so it can be read later without parsing everything again.
"""

import io
import sys

import pymupdf

from research_agent.config import settings
from research_agent.ingestion.inspect_parse import ParseStats, inspect_blocks, render_report
from research_agent.ingestion.parse import parse_pdf
from research_agent.ingestion.pdf_text import MANIFEST_NAME
from research_agent.ingestion.seeds import SNAPSHOT_VERSION
from research_agent.provenance.corpus_manifest import load_manifest

REPORT_NAME = "parse_inspection.txt"


def main() -> None:
    # Concept: console encoding. On Windows the terminal may default to a legacy code
    # page that cannot print some paper titles or symbols, and the script would crash
    # halfway through the report. Switching stdout to UTF-8 and replacing the few
    # characters that still fail keeps the run going. The isinstance check is there
    # because sys.stdout is only guaranteed to have reconfigure() on a real text wrapper.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    manifest = load_manifest(settings.data_dir / MANIFEST_NAME, SNAPSHOT_VERSION)

    stats: list[ParseStats] = []
    for entry in manifest.entries.values():
        # pdf_path is stored relative to the data folder, so joining it gives the real file.
        pdf = settings.data_dir / entry.pdf_path
        blocks = parse_pdf(pdf)

        # Concept: the page count comes from the PDF itself, not from the parser. If the
        # parser skipped a page, the parser's own output cannot tell us that. The
        # `with` block closes the file so it does not stay locked on Windows.
        with pymupdf.open(pdf) as doc:
            n_pages = doc.page_count

        stats.append(inspect_blocks(entry.key, blocks, n_pages))

    report = render_report(stats)
    print(report, end="")

    out = settings.data_dir / REPORT_NAME
    # Concept: explicit encoding. Passing encoding="utf-8" makes the saved file the same
    # on every machine. Without it, the default would depend on the Windows locale.
    out.write_text(report, encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
