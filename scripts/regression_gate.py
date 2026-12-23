"""Eval regression gate: fail the build if a retrieval run got worse than the baseline.

Usage:
    uv run python scripts/regression_gate.py --run <run_dir> [--baseline <run_dir>]
        [--metric recall@5] [--tolerance 0.0]

Exit codes:
    0  pass: the run's metric is at least (baseline - tolerance), and the runs are comparable
    1  fail: the metric dropped too far, or the runs are not comparable (different corpus or gold)
    2  bad input: a missing file, a malformed metric name, or a k that does not match the run

Concept: a regression gate. Before merging a change to retrieval, you run the eval and compare
its headline number to a known-good run. The gate turns "did it get worse?" into an exit code,
so CI or a script can stop automatically. It only answers a fair question when both runs used
the same corpus and the same gold questions, which is why the manifests are checked first.

Concept: why the manifests matter. A score is only meaningful relative to the questions and
documents it was measured on. If the PDF corpus changed (corpus_hash) or the gold set was
revised (gold_version), a lower number may mean "different test", not "worse retriever".
The gate refuses to compare in that case instead of guessing.

Concept: tolerance. Scores are noisy on a few dozen questions. A tolerance of 0.0 means
"no drop at all"; a small positive value (for example 0.01) forgives noise you already
accept. The comparison is `run < baseline - tolerance`, so equal scores always pass.

Concept: pure functions plus a tiny main. Every decision lives in a function that takes plain
dicts, so tests can call it with temporary folders and never touch the network or a model.
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Metrics written by scripts/compare_runs.py and the eval runner: each lives under
# metrics["overall"][name]["mean"]. Anything else is rejected before we read the file.
KNOWN_METRICS = ("recall", "mrr", "ndcg")

# The default baseline: the published gold-v2 TEST run of the hybrid reranking retriever.
# It is found by reading manifests, not by a hardcoded folder name, so renaming or
# re-running the eval does not break the gate.
DEFAULT_BASELINE_RETRIEVER = "hybrid-rerank"
DEFAULT_BASELINE_GOLD = "gold-v2:test"
DEFAULT_BASELINE_LEVEL = "passage"
DEFAULT_BASELINE_K = 5

PUBLISHED_DIR = Path(__file__).resolve().parent.parent / "evals" / "published"


@dataclass
class GateResult:
    """The outcome of one gate check: passed or not, plus the lines to print."""

    passed: bool
    lines: list[str] = field(default_factory=list)


class GateInputError(Exception):
    """Raised for bad input (missing files, bad metric name). Maps to exit code 2."""


def parse_metric(spec: str) -> tuple[str, int]:
    """Split a metric spec like 'recall@5' into ('recall', 5).

    Concept: parse once, validate early. A typo such as 'recal@5' should fail with a clear
    message before any file is opened, not silently compare the wrong number.
    """
    name, sep, k_text = spec.partition("@")
    if not sep or not k_text.isdigit():
        raise GateInputError(f"metric must look like 'recall@5', got {spec!r}")
    if name not in KNOWN_METRICS:
        raise GateInputError(f"unknown metric {name!r}; choose from {', '.join(KNOWN_METRICS)}")
    return name, int(k_text)


def load_run(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read manifest.json and metrics.json from one run folder."""
    manifest_path = run_dir / "manifest.json"
    metrics_path = run_dir / "metrics.json"
    for path in (manifest_path, metrics_path):
        if not path.is_file():
            raise GateInputError(f"missing {path}; is {run_dir} a run folder?")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return manifest, metrics


def metric_mean(metrics: dict[str, Any], name: str, k: int) -> float:
    """Return the overall mean of one metric at cut-off k from a metrics.json dict."""
    # Concept: the @k in the metric name must match the k the run was scored at.
    # Comparing recall@5 against a run scored at k=10 would be a silent apples-to-oranges error.
    run_k = metrics.get("k")
    if run_k != k:
        raise GateInputError(f"requested {name}@{k} but the run was scored at k={run_k}")
    try:
        return float(metrics["overall"][name]["mean"])
    except KeyError as exc:
        raise GateInputError(f"metrics.json has no overall.{name}.mean") from exc


def comparability_problems(
    run_manifest: dict[str, Any], base_manifest: dict[str, Any]
) -> list[str]:
    """List the reasons two runs cannot be compared. An empty list means comparable.

    Concept: fields are read from manifest["extra"], where the runner records the corpus
    fingerprint and the gold-set version. A field missing on either side counts as a mismatch,
    because "unknown" is not the same as "equal".
    """
    problems: list[str] = []
    for field_name in ("corpus_hash", "gold_version"):
        run_value = run_manifest.get("extra", {}).get(field_name)
        base_value = base_manifest.get("extra", {}).get(field_name)
        if run_value is None or base_value is None:
            problems.append(f"{field_name} missing (run={run_value!r}, baseline={base_value!r})")
        elif run_value != base_value:
            problems.append(f"{field_name} differs (run={run_value!r}, baseline={base_value!r})")
    return problems


def evaluate(
    run_dir: Path,
    baseline_dir: Path,
    metric: str,
    tolerance: float,
) -> GateResult:
    """Run the full gate check on two folders and return the verdict with printable lines."""
    if tolerance < 0:
        raise GateInputError("tolerance must be zero or positive")
    name, k = parse_metric(metric)
    run_manifest, run_metrics = load_run(run_dir)
    base_manifest, base_metrics = load_run(baseline_dir)

    run_value = metric_mean(run_metrics, name, k)
    base_value = metric_mean(base_metrics, name, k)
    floor = base_value - tolerance

    lines = [
        f"Regression gate: {name}@{k}, tolerance {tolerance:g}",
        f"  run       {run_dir.name:<48} {run_value:.4f}",
        f"  baseline  {baseline_dir.name:<48} {base_value:.4f}",
        f"  floor     baseline - tolerance = {floor:.4f}",
    ]

    problems = comparability_problems(run_manifest, base_manifest)
    if problems:
        lines.append("FAIL: runs are not comparable:")
        lines.extend(f"  - {problem}" for problem in problems)
        return GateResult(passed=False, lines=lines)

    if run_value < floor:
        lines.append(f"FAIL: {name}@{k} dropped by {base_value - run_value:.4f} (over tolerance)")
        return GateResult(passed=False, lines=lines)

    lines.append(f"PASS: {name}@{k} is {run_value - base_value:+.4f} vs baseline")
    return GateResult(passed=True, lines=lines)


def find_default_baseline(published_dir: Path) -> Path:
    """Find the newest published gold-v2 test hybrid-rerank run by reading manifests.

    Concept: folder names start with a UTC timestamp, so sorting them gives run order; the
    last match is the newest. We read each manifest rather than assuming a name, so the
    search still works after runs are added or renamed.
    """
    matches: list[Path] = []
    for manifest_path in sorted(published_dir.glob("*/manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        config = manifest.get("config", {})
        extra = manifest.get("extra", {})
        if (
            config.get("retriever") == DEFAULT_BASELINE_RETRIEVER
            and config.get("level") == DEFAULT_BASELINE_LEVEL
            and config.get("k") == DEFAULT_BASELINE_K
            and extra.get("gold_version") == DEFAULT_BASELINE_GOLD
            and (manifest_path.parent / "metrics.json").is_file()
        ):
            matches.append(manifest_path.parent)
    if not matches:
        raise GateInputError(
            f"no published {DEFAULT_BASELINE_GOLD} {DEFAULT_BASELINE_RETRIEVER} run in "
            f"{published_dir}; pass --baseline explicitly"
        )
    return matches[-1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fail if an eval run regressed vs. a baseline.")
    parser.add_argument("--run", required=True, type=Path, help="folder of the new run")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="folder of the known-good run (default: newest published gold-v2 test hybrid-rerank)",
    )
    parser.add_argument("--metric", default="recall@5", help="e.g. recall@5, mrr@5, ndcg@5")
    parser.add_argument("--tolerance", type=float, default=0.0, help="allowed drop (default 0.0)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns the exit code instead of calling sys.exit itself."""
    args = build_parser().parse_args(argv)
    try:
        baseline = args.baseline or find_default_baseline(PUBLISHED_DIR)
        result = evaluate(args.run, baseline, args.metric, args.tolerance)
    except GateInputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print("\n".join(result.lines))
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
