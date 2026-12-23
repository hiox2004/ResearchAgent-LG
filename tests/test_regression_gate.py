"""Tests for scripts/regression_gate.py: the metric parser, the comparability check, the
tolerance rule, the default-baseline search, and the exit codes.

What: each test writes small manifest.json and metrics.json files into pytest's tmp_path,
then calls the gate's pure functions or main() on them.
Why: a gate that silently passes a regression, or blocks a fair comparison, is worse than no
gate. These tests pin the exact boundary (equal passes, just below fails) and the rule that
unknown corpus or gold versions never count as comparable.
How it fits: no network, no GPU, no PDF corpus. The script lives in scripts/, which is not an
installed package, so we load it from its file path with importlib.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "regression_gate.py"


def _load_gate() -> ModuleType:
    # Concept: loading a script by path. We register the module in sys.modules before running
    # it, which the dataclass decorator needs when annotations are resolved.
    spec = importlib.util.spec_from_file_location("regression_gate", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["regression_gate"] = module
    spec.loader.exec_module(module)
    return module


gate = _load_gate()


def make_run(
    root: Path,
    name: str,
    recall: float,
    *,
    corpus_hash: str | None = "abc",
    gold_version: str | None = "gold-v2:test",
    k: int = 5,
    retriever: str = "hybrid-rerank",
) -> Path:
    """Write a fake run folder with the same keys the real runner writes."""
    folder = root / name
    folder.mkdir(parents=True)
    extra: dict[str, Any] = {}
    if corpus_hash is not None:
        extra["corpus_hash"] = corpus_hash
    if gold_version is not None:
        extra["gold_version"] = gold_version
    manifest = {
        "config": {"retriever": retriever, "k": k, "level": "passage"},
        "extra": extra,
    }
    metrics = {
        "n_questions": 32,
        "k": k,
        "level": "passage",
        "overall": {
            "recall": {"mean": recall, "ci_low": 0.0, "ci_high": 1.0},
            "mrr": {"mean": recall, "ci_low": 0.0, "ci_high": 1.0},
            "ndcg": {"mean": recall, "ci_low": 0.0, "ci_high": 1.0},
        },
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return folder


# ---- parse_metric ---------------------------------------------------------------------------


def test_parse_metric_splits_name_and_k() -> None:
    assert gate.parse_metric("recall@5") == ("recall", 5)
    assert gate.parse_metric("ndcg@10") == ("ndcg", 10)


@pytest.mark.parametrize("spec", ["recall", "recall@", "recall@five", "recal@5", "@5"])
def test_parse_metric_rejects_bad_specs(spec: str) -> None:
    with pytest.raises(gate.GateInputError):
        gate.parse_metric(spec)


# ---- evaluate: the tolerance rule -----------------------------------------------------------


def test_equal_score_passes_with_zero_tolerance(tmp_path: Path) -> None:
    base = make_run(tmp_path, "base", 0.8125)
    run = make_run(tmp_path, "run", 0.8125)
    result = gate.evaluate(run, base, "recall@5", 0.0)
    assert result.passed
    assert any(line.startswith("PASS") for line in result.lines)


def test_higher_score_passes(tmp_path: Path) -> None:
    base = make_run(tmp_path, "base", 0.80)
    run = make_run(tmp_path, "run", 0.85)
    assert gate.evaluate(run, base, "recall@5", 0.0).passed


def test_any_drop_fails_with_zero_tolerance(tmp_path: Path) -> None:
    base = make_run(tmp_path, "base", 0.80)
    run = make_run(tmp_path, "run", 0.79)
    result = gate.evaluate(run, base, "recall@5", 0.0)
    assert not result.passed
    assert any("dropped" in line for line in result.lines)


def test_drop_within_tolerance_passes(tmp_path: Path) -> None:
    base = make_run(tmp_path, "base", 0.80)
    run = make_run(tmp_path, "run", 0.795)
    assert gate.evaluate(run, base, "recall@5", 0.01).passed


def test_drop_beyond_tolerance_fails(tmp_path: Path) -> None:
    base = make_run(tmp_path, "base", 0.80)
    run = make_run(tmp_path, "run", 0.78)
    assert not gate.evaluate(run, base, "recall@5", 0.01).passed


def test_negative_tolerance_is_an_input_error(tmp_path: Path) -> None:
    base = make_run(tmp_path, "base", 0.80)
    run = make_run(tmp_path, "run", 0.80)
    with pytest.raises(gate.GateInputError):
        gate.evaluate(run, base, "recall@5", -0.1)


# ---- comparability ------------------------------------------------------------------------


def test_corpus_hash_mismatch_fails_even_if_score_is_higher(tmp_path: Path) -> None:
    base = make_run(tmp_path, "base", 0.80, corpus_hash="aaa")
    run = make_run(tmp_path, "run", 0.90, corpus_hash="bbb")
    result = gate.evaluate(run, base, "recall@5", 0.0)
    assert not result.passed
    assert any("corpus_hash differs" in line for line in result.lines)


def test_gold_version_mismatch_fails(tmp_path: Path) -> None:
    base = make_run(tmp_path, "base", 0.80, gold_version="gold-v2:test")
    run = make_run(tmp_path, "run", 0.90, gold_version="gold-v2:dev")
    result = gate.evaluate(run, base, "recall@5", 0.0)
    assert not result.passed
    assert any("gold_version differs" in line for line in result.lines)


def test_missing_fingerprint_counts_as_not_comparable(tmp_path: Path) -> None:
    base = make_run(tmp_path, "base", 0.80, corpus_hash=None)
    run = make_run(tmp_path, "run", 0.90)
    result = gate.evaluate(run, base, "recall@5", 0.0)
    assert not result.passed
    assert any("corpus_hash missing" in line for line in result.lines)


def test_comparability_problems_empty_when_equal(tmp_path: Path) -> None:
    base = make_run(tmp_path, "base", 0.80)
    run = make_run(tmp_path, "run", 0.70)
    base_manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    run_manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert gate.comparability_problems(run_manifest, base_manifest) == []


# ---- input errors --------------------------------------------------------------------------


def test_k_mismatch_is_an_input_error(tmp_path: Path) -> None:
    base = make_run(tmp_path, "base", 0.80, k=5)
    run = make_run(tmp_path, "run", 0.80, k=10)
    with pytest.raises(gate.GateInputError, match="k=10"):
        gate.evaluate(run, base, "recall@5", 0.0)


def test_missing_metrics_file_is_an_input_error(tmp_path: Path) -> None:
    base = make_run(tmp_path, "base", 0.80)
    run = make_run(tmp_path, "run", 0.80)
    (run / "metrics.json").unlink()
    with pytest.raises(gate.GateInputError, match="metrics.json"):
        gate.evaluate(run, base, "recall@5", 0.0)


# ---- default baseline search ----------------------------------------------------------------


def test_find_default_baseline_picks_newest_matching_run(tmp_path: Path) -> None:
    make_run(tmp_path, "20261221T000000Z-hybrid-rerank", 0.5)  # older match
    make_run(tmp_path, "20261222T000000Z-hybrid-rerank", 0.6)  # newest match
    make_run(tmp_path, "20261223T000000Z-vector", 0.9, retriever="vector")
    make_run(tmp_path, "20261224T000000Z-hybrid-rerank", 0.9, gold_version="gold-v2:dev")
    found = gate.find_default_baseline(tmp_path)
    assert found.name == "20261222T000000Z-hybrid-rerank"


def test_find_default_baseline_errors_when_nothing_matches(tmp_path: Path) -> None:
    make_run(tmp_path, "20261223T000000Z-vector", 0.9, retriever="vector")
    with pytest.raises(gate.GateInputError, match="pass --baseline"):
        gate.find_default_baseline(tmp_path)


def test_real_published_folder_has_a_default_baseline() -> None:
    published = SCRIPT.parents[1] / "evals" / "published"
    if not published.is_dir():
        pytest.skip("no evals/published folder in this checkout")
    found = gate.find_default_baseline(published)
    manifest = json.loads((found / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"]["gold_version"] == "gold-v2:test"
    assert manifest["config"]["retriever"] == "hybrid-rerank"


# ---- main: exit codes -------------------------------------------------------------------------


def test_main_exit_0_on_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = make_run(tmp_path, "base", 0.80)
    run = make_run(tmp_path, "run", 0.85)
    code = gate.main(["--run", str(run), "--baseline", str(base)])
    assert code == 0
    assert "PASS" in capsys.readouterr().out


def test_main_exit_1_on_regression(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = make_run(tmp_path, "base", 0.80)
    run = make_run(tmp_path, "run", 0.70)
    code = gate.main(["--run", str(run), "--baseline", str(base)])
    assert code == 1
    assert "FAIL" in capsys.readouterr().out


def test_main_exit_2_on_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = make_run(tmp_path, "base", 0.80)
    code = gate.main(["--run", str(tmp_path / "nope"), "--baseline", str(base)])
    assert code == 2
    assert "ERROR" in capsys.readouterr().err
