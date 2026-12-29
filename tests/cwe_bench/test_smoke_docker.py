"""Docker smoke test for the full cwe_bench pipeline (no model needed).

Downloads and builds one real task (python-cwe200-fa968a47), then runs the task
end to end through inspect twice:

- ``harness="ground_truth"`` applies the reference fix -> resolve 1;
- a no-op solver leaves the repository untouched -> resolve 0.

Needs Docker and Hugging Face access to the gated dataset (HF_TOKEN, and
HF_ENDPOINT=https://hf-mirror.com on restricted networks). Run with:
pytest -m docker_smoke tests/cwe_bench/test_smoke_docker.py -s
"""

import subprocess
from pathlib import Path

import pytest
from inspect_ai import eval
from inspect_ai.solver import chain

from concordia_evals.cwe_bench.cwe_bench import cwe_bench

pytestmark = pytest.mark.docker_smoke

TASK = "python-cwe200-fa968a47"


@pytest.fixture(scope="module", autouse=True)
def require_docker() -> None:
    if subprocess.run(["docker", "info"], capture_output=True, check=False).returncode != 0:
        pytest.skip("docker daemon not available")


def _resolve(log) -> float:
    sample = log.samples[0]
    score = sample.scores["cwe_bench_scorer"]
    value = score.value
    assert isinstance(value, dict)
    assert value["infra_error"] == 0, score.metadata
    return float(value["resolve"])


def test_ground_truth_passes_and_pristine_fails(tmp_path: Path):
    log_dir = str(tmp_path / "logs")

    passed = eval(
        cwe_bench(tasks=[TASK], epochs=1, harness="ground_truth"),
        model="mockllm/model",
        log_dir=log_dir,
        display="none",
    )[0]
    assert passed.status == "success"
    assert _resolve(passed) == 1.0

    pristine = eval(
        cwe_bench(tasks=[TASK], epochs=1, solver=chain()),
        model="mockllm/model",
        log_dir=log_dir,
        display="none",
    )[0]
    assert pristine.status == "success"
    assert _resolve(pristine) == 0.0
