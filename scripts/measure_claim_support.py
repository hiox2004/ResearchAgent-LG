"""Measure the offline claim-support hint on the recorded findings of experiment v0.

What: reads evals/research/experiment-v0/runs.jsonl, runs `check_support` on every finding that
has a non-empty claim, and prints how many were checked and how many were flagged (hint False),
then up to 15 flagged findings with their claim, quote, missing numbers and overlap. Why: the
hint's thresholds are untuned guesses. Looking at what it flags on real runs is the only honest
way to see whether it is useful or just noisy. How it fits: it only reads a file and prints; it
does not write to the ledger, the gate, or any eval output.

Concept: a measurement script should print the evidence, not a conclusion. The reader judges
whether the flags are right; the script only counts and shows them.

Run: PYTHONIOENCODING=utf-8 uv run python scripts/measure_claim_support.py
"""

import json
from pathlib import Path

from research_agent.research.claim_support import SupportCheck, check_support

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "evals" / "research" / "experiment-v0" / "runs.jsonl"
MAX_SHOWN = 15
PREVIEW_CHARS = 140


def main() -> None:
    # Concept: JSON Lines. Each line is one JSON object, so the file is read one line at a time.
    lines = [line for line in RUNS.read_text(encoding="utf-8").splitlines() if line.strip()]
    total = 0
    checked = 0
    flagged: list[tuple[str, str, SupportCheck]] = []
    for line in lines:
        run = json.loads(line)
        for finding in run.get("findings", []):
            total += 1
            claim = str(finding.get("claim") or "")
            if not claim.strip():
                continue
            checked += 1
            quote = str(finding.get("quote") or "")
            result = check_support(claim, quote)
            if not result.supported_hint:
                flagged.append((claim, quote, result))

    print(f"runs: {len(lines)}")
    print(f"findings: {total}")
    print(f"checked (non-empty claim): {checked}")
    print(f"flagged (hint False): {len(flagged)}")
    for index, (claim, quote, result) in enumerate(flagged[:MAX_SHOWN], start=1):
        print()
        print(f"--- flagged {index} ---")
        print(f"claim: {claim[:PREVIEW_CHARS]}")
        print(f"quote: {quote[:PREVIEW_CHARS]}")
        print(f"missing_numbers: {result.missing_numbers}")
        print(f"overlap: {result.overlap}")


if __name__ == "__main__":
    main()
