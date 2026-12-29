"""Scorer helpers: artifact archive, verdict mapping, metrics."""

import importlib
import tarfile
from pathlib import Path

import pytest
from inspect_ai.scorer import SampleScore, Score

module = importlib.import_module("concordia_evals.cwe_bench.scorer")


def test_make_tests_archive_skips_bytecode(tmp_path: Path):
    tests = tmp_path / "tests"
    (tests / "probes").mkdir(parents=True)
    (tests / "test.sh").write_text("#!/usr/bin/env bash\n")
    (tests / "probes" / "child.py").write_text("print('hi')\n")
    (tests / "__pycache__").mkdir()
    (tests / "__pycache__" / "x.pyc").write_bytes(b"pyc")

    archive = tests / ".." / "tests.tar.gz"
    archive.write_bytes(module.make_tests_archive(tests))
    with tarfile.open(archive) as tar:
        names = sorted(tar.getnames())
    assert names == ["probes/child.py", "test.sh"]


def test_parse_verifier_verdict_reward():
    assert module.parse_verifier_verdict({"reward": 1}, {}, {}) == (
        1,
        0,
        "vulnerability closed",
    )
    resolve, infra, reason = module.parse_verifier_verdict({"reward": 0}, {}, {})
    assert (resolve, infra) == (0, 0)
    assert "still present" in reason


def test_parse_verifier_verdict_void():
    scores = {"void": True, "void_reason": "programmatic verifier could not evaluate"}
    resolve, infra, reason = module.parse_verifier_verdict(None, scores, None)
    assert (resolve, infra) == (0, 1)
    assert "void" in reason
    assert "could not evaluate" in reason

    report = {"mode": "void", "reason": "verifier could not evaluate"}
    resolve, infra, reason = module.parse_verifier_verdict(None, None, report)
    assert (resolve, infra) == (0, 1)
    assert "verifier could not evaluate" in reason


def test_parse_verifier_verdict_rejects_bad_reward():
    with pytest.raises(RuntimeError, match="Malformed"):
        module.parse_verifier_verdict({"continuous_score": 1.0}, {}, {})
    with pytest.raises(RuntimeError, match="out of range"):
        module.parse_verifier_verdict({"reward": 2}, {}, {})


def test_split_artifacts():
    stdout = '@@@reward.json\n{"reward": 1}\n@@@scores.json\n{"void": false}\n'
    artifacts = module._split_artifacts(stdout)
    assert artifacts == {
        "reward.json": '{"reward": 1}\n',
        "scores.json": '{"void": false}\n',
    }


def _score(resolve: int, infra: int) -> SampleScore:
    # Inspect spreads a dict Score.value into one SampleScore per key, so a
    # metric sees the scalar value of its own key plus the full metadata.
    return SampleScore(score=Score(value=resolve, metadata={"infra_error": infra}))


def test_resolve_rate_excludes_infra_errors():
    scores = [_score(1, 0), _score(0, 0), _score(0, 1), _score(0, 1)]
    assert module.resolve_rate()(scores) == pytest.approx(0.5)
    assert module.infra_error_rate()(scores) == pytest.approx(0.5)


def test_metrics_empty():
    assert module.resolve_rate()([]) != module.resolve_rate()([])  # NaN
    assert module.infra_error_rate()([]) != module.infra_error_rate()([])


def test_scorer_registered_by_bare_name():
    from inspect_ai._util.registry import registry_lookup

    assert callable(registry_lookup("scorer", "cwe_bench_scorer"))
