"""Measure citation validity: is every citation we would hand to a reader checkable?

What: runs a retriever over the gold questions, turns the top-k results into evidence packs
(a verbatim quote plus chunk and PDF hashes), and verifies every citation against the real
chunk files and the corpus manifest. Why: "every claim is cited" is cheap; "every citation
is verifiably real" is the property that sets this project apart, so it gets its own number.
How it fits: reuses build_retriever from run_eval.py, graph/evidence.py (build) and
provenance/citation_verifier.py (check); writes evals/citations/<ts>-<retriever>.json.

Negative control (important): we also corrupt a fixed share of the evidence on purpose
(altered quote, wrong chunk hash, wrong PDF hash) and require the verifier to flag exactly
those. A verifier that reports 100% valid on honest data proves nothing unless it also
catches known-bad data.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from research_agent.config import ROOT, settings
from research_agent.evals.citation_metrics import citation_validity
from research_agent.evals.gold import load_gold
from research_agent.graph.evidence import build_evidence_pack
from research_agent.provenance.citation_verifier import load_chunks_by_id, verify_evidence
from research_agent.provenance.corpus_manifest import load_manifest

# Running `python scripts/check_citations.py` puts scripts/ on sys.path, so the sibling
# script is importable.
from run_eval import RETRIEVERS, build_retriever  # type: ignore[import-not-found]


def _corrupt(evidence, mode: int):
    # Three kinds of tampering, one per mode. model_copy makes a changed copy of a frozen
    # pydantic object, so the original is never mutated.
    if mode == 0:
        return evidence.model_copy(update={"quote": evidence.quote + " (altered claim)"})
    if mode == 1:
        return evidence.model_copy(update={"chunk_content_hash": "0" * 64})
    return evidence.model_copy(update={"pdf_sha256": "f" * 64})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retriever", required=True, choices=RETRIEVERS)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--gold", type=Path, default=ROOT / "evals" / "gold" / "gold_v1.json")
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "evals" / "citations")
    args = parser.parse_args()

    gold = load_gold(args.gold)
    manifest = load_manifest(
        settings.data_dir / "corpus_manifest.json", snapshot_version=gold.snapshot_version
    )
    chunks_by_id = load_chunks_by_id(settings.data_dir, manifest)
    retriever = build_retriever(args.retriever, gold, manifest, args.llm_model, args.k)

    honest, tampered = [], []
    n_items = 0
    for q in gold.questions:
        items = retriever.retrieve(q.question, args.k)
        pack = build_evidence_pack(f"cite-{q.id}", q.question, items, chunks_by_id, manifest)
        for i, ev in enumerate(pack.evidence):
            n_items += 1
            honest.append(verify_evidence(ev, chunks_by_id, manifest))
            # Corrupt every 3rd item, cycling through the three tampering modes.
            if i % 3 == 0:
                tampered.append(verify_evidence(_corrupt(ev, (i // 3) % 3), chunks_by_id, manifest))

    honest_result = citation_validity(honest)
    control = citation_validity(tampered)
    report = {
        "retriever": args.retriever,
        "k": args.k,
        "gold_version": gold.version,
        "corpus_hash": manifest.content_hash(),
        "n_questions": len(gold.questions),
        "n_evidence": n_items,
        "honest": honest_result,
        # Control passes only if NOTHING tampered slips through as valid.
        "tamper_control": {**control, "all_detected": control["n_valid"] == 0},
        "limits": "verifies recorded hashes and text, not a fresh re-hash of the PDF file",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out_dir / f"{stamp}-{args.retriever}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(out)
    print(
        f"{args.retriever}: evidence={n_items} validity={honest_result['validity_rate']:.3f} "
        f"| tamper control: {control['n']} corrupted, {control['n_valid']} slipped through"
    )
    if control["n_valid"] != 0 or honest_result["validity_rate"] < 1.0:
        sys.exit(1)


if __name__ == "__main__":
    main()
