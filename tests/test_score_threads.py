"""Tests for scripts/score_threads.py: cumulative coverage, search counting, the decision rule.

What: builds a tiny fake experiment directory (two turns, two arms) in a temp folder and
scores it with a fake quote verifier, so no PDF and no network is needed.
Why: the decision rule was written before the experiment; a bug in how turns are accumulated
or how searches are counted would change the verdict silently.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_threads.py"


@pytest.fixture
def mod():  # noqa: ANN201
    spec = importlib.util.spec_from_file_location("score_threads", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["score_threads"] = module
    spec.loader.exec_module(module)
    # Concept: replace the PDF check with a fake that accepts every quote, so only the
    # accumulation and counting logic is under test.
    module.real_verifier = lambda arxiv_id, page, quote: True
    return module


def _write_experiment(tmp: Path) -> tuple[Path, Path]:
    facts1 = [{"id": "f1", "arxiv_id": "1111.1111", "page": 1, "quote": "alpha beta gamma delta"}]
    facts2 = [{"id": "f2", "arxiv_id": "2222.2222", "page": 1, "quote": "epsilon zeta eta theta"}]
    threads = {
        "threads": {"T": ["T1", "T2"]},
        "questions": [
            {"id": "T1", "question": "q1", "kind": "compare", "facts": facts1},
            {"id": "T2", "question": "q2", "kind": "compare", "facts": facts2},
        ],
    }
    threads_path = tmp / "threads.json"
    threads_path.write_text(json.dumps(threads), encoding="utf-8")
    exp = tmp / "exp"
    (exp / "results").mkdir(parents=True)
    (exp / "logs").mkdir()
    tokens = []
    for arm in ("baseline", "harness"):
        # Turn 1 finds fact 1; turn 2 finds nothing new but fact 1 is already in the thread.
        f1 = {"arxiv_id": "1111.1111", "page": 1, "quote": "alpha beta gamma delta", "claim": "c"}
        f2 = {"arxiv_id": "2222.2222", "page": 1, "quote": "epsilon zeta eta theta", "claim": "c"}
        (exp / "results" / f"T1_{arm}.json").write_text(json.dumps({"findings": [f1]}), "utf-8")
        second = [f2] if arm == "harness" else []
        (exp / "results" / f"T2_{arm}.json").write_text(json.dumps({"findings": second}), "utf-8")
        searches = 3 if arm == "baseline" else 1
        for turn in ("T1", "T2"):
            rows = [{"tool": "search_papers", "out_chars": 400}] * searches
            if arm == "harness":
                rows = [*rows, {"tool": "check_known", "out_chars": 100}]
            (exp / "logs" / f"{turn}_{arm}.log.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
        tokens += [f"T1_{arm} 1000", f"T2_{arm} {1000 if arm == 'baseline' else 900}"]
    (exp / "subagent_tokens.txt").write_text("\n".join(tokens) + "\n", encoding="utf-8")
    return exp, threads_path


def test_cumulative_coverage_counts_earlier_turns_and_searches_are_counted(
    mod,
    tmp_path: Path,  # noqa: ANN001
) -> None:
    exp, threads_path = _write_experiment(tmp_path)
    results = mod.score(exp, threads_path)
    by = {(r.turn_id, r.arm): r for r in results}
    # Harness found fact 2 on turn 2, so turn 2 is fully covered; the baseline found none there.
    assert by[("T2", "harness")].covered == 1
    assert by[("T2", "baseline")].covered == 0
    # Searches come from the log, not from total tool calls.
    assert by[("T2", "baseline")].search_calls == 3
    assert by[("T2", "harness")].search_calls == 1
    assert by[("T2", "harness")].tool_calls == 2
    later_base = mod.summarize(results, "baseline", later_only=True)
    later_harn = mod.summarize(results, "harness", later_only=True)
    assert later_base["turns"] == 1
    assert later_base["tokens"] == 1000
    assert later_harn["tokens"] == 900
    assert later_harn["mean_coverage"] == 1.0


def test_decision_rule_needs_fewer_tokens_and_coverage_not_much_lower(
    mod,
    tmp_path: Path,
    capsys,
    monkeypatch,  # noqa: ANN001
) -> None:
    exp, threads_path = _write_experiment(tmp_path)
    out = tmp_path / "score.json"
    code = mod.main(["--dir", str(exp), "--threads", str(threads_path), "--out", str(out)])
    assert code == 0
    assert json.loads(out.read_text(encoding="utf-8"))["memory_claim_supported"] is True
    assert "SUPPORTED" in capsys.readouterr().out
