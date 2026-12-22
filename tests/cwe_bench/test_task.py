"""Task construction: sample wiring, filters, harness validation."""

import importlib
from pathlib import Path

import pytest

from concordia_evals.cwe_bench.dataset import TaskSpec

module = importlib.import_module("concordia_evals.cwe_bench.cwe_bench")

ALL_TASKS = [
    "c-cwe191-be1d924f-hardened-v2",
    "go-cwe1004-40781c18",
    "python-cwe200-fa968a47",
]


def _spec(task: str, tmp_path: Path) -> TaskSpec:
    tests_dir = tmp_path / task / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    solution = tmp_path / task / "solution" / "solve.sh"
    solution.parent.mkdir(parents=True, exist_ok=True)
    solution.write_text("true\n")
    return TaskSpec(
        task=task,
        language=task.split("-", 1)[0],
        cwes=("CWE-200",),
        instruction=f"Audit {task}.\n",
        cpus=2.0,
        memory_mb=2048,
        agent_timeout=3600,
        verifier_timeout=3619,
        verifier_env={"PROG_BUDGET_SEC": "3319"},
        tests_dir=tests_dir,
        solution_path=solution,
    )


@pytest.fixture
def patched(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(module, "list_tasks", lambda: list(ALL_TASKS))
    monkeypatch.setattr(module, "download_task", lambda task: tmp_path / task)
    monkeypatch.setattr(module, "load_task_spec", lambda task, task_dir: _spec(task, tmp_path))
    monkeypatch.setattr(
        module,
        "ensure_task_image",
        lambda task, task_dir: f"concordia-evals/cwe-bench:{task}",
    )
    return tmp_path


def test_build_samples_wires_task_metadata(patched: Path):
    samples = module.build_samples(
        languages=["python"],
        compose_dir=patched / "compose",
    )
    assert [s.id for s in samples] == ["python-cwe200-fa968a47"]
    sample = samples[0]
    assert sample.input == "Audit python-cwe200-fa968a47.\n"
    assert sample.sandbox.type == "docker"
    compose = Path(sample.sandbox.config).read_text()
    assert "network_mode: none" in compose
    assert "volumes:" not in compose
    assert "concordia-evals/cwe-bench:python-cwe200-fa968a47" in compose
    metadata = sample.metadata
    assert metadata["task"] == "python-cwe200-fa968a47"
    assert metadata["language"] == "python"
    assert metadata["cwes"] == ["CWE-200"]
    assert metadata["verifier_timeout"] == 3619
    assert metadata["verifier_env"] == {"PROG_BUDGET_SEC": "3319"}
    assert metadata["agent_timeout"] == 3600
    assert metadata["compose_file"] == sample.sandbox.config


def test_build_samples_builds_each_selected_task(patched: Path, monkeypatch: pytest.MonkeyPatch):
    built: list[str] = []
    real_download = module.download_task

    def counting_download(task: str):
        built.append(task)
        return real_download(task)

    monkeypatch.setattr(module, "download_task", counting_download)
    samples = module.build_samples(
        sample_num=2,
        random_seed=0,
        compose_dir=patched / "compose",
    )
    assert len(samples) == 2
    assert sorted(built) == sorted(sample.id for sample in samples)


def test_build_samples_applies_overrides_and_subset(patched: Path):
    samples = module.build_samples(
        sample_num=1,
        random_seed=0,
        cpu_limit=1.0,
        memory_limit="1g",
        agent_timeout=120,
        verifier_timeout=600,
        compose_dir=patched / "compose",
    )
    assert len(samples) == 1
    metadata = samples[0].metadata
    assert metadata["agent_timeout"] == 120
    assert metadata["verifier_timeout"] == 600
    compose = Path(samples[0].sandbox.config).read_text()
    assert 'cpus: "1"' in compose
    assert "mem_limit: 1g" in compose


def test_build_samples_rejects_empty_selection(patched: Path):
    with pytest.raises(ValueError, match="No CWE-bench tasks"):
        module.build_samples(languages=["rust"], compose_dir=patched / "compose")


def test_unknown_harness_rejected():
    with pytest.raises(ValueError, match="Unknown harness"):
        module.cwe_bench(harness="nope")


def test_excluded_tasks_are_filtered_from_selection(
    patched: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        module, "list_tasks", lambda: sorted([*ALL_TASKS, *module.EXCLUDED_TASKS])
    )
    samples = module.build_samples(compose_dir=patched / "compose")
    assert sorted(s.id for s in samples) == sorted(ALL_TASKS)
    subset = module.build_samples(
        sample_num=2, random_seed=0, compose_dir=patched / "compose2"
    )
    assert len(subset) == 2
    assert not {s.id for s in subset} & set(module.EXCLUDED_TASKS)
    with pytest.raises(ValueError, match="No CWE-bench tasks"):
        module.build_samples(
            task_ids=["typescript-cwe306-43fe6624"],
            compose_dir=patched / "compose3",
        )


def test_task_defaults(monkeypatch: pytest.MonkeyPatch, patched: Path):
    monkeypatch.setattr(module.tempfile, "mkdtemp", lambda prefix: str(patched / "run"))
    task = module.cwe_bench()
    assert task.epochs == module.DEFAULT_EPOCHS == 1
    assert task.message_limit is None
    assert task.turn_limit is None
    assert len(task.dataset) == len(ALL_TASKS)
