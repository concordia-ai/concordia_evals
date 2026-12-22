"""Dataset helpers: selection, Dockerfile rendering, compose files, image cache."""

import importlib
from pathlib import Path

import pytest

module = importlib.import_module("concordia_evals.cwe_bench.dataset")

UPSTREAM_DOCKERFILE = """\
FROM ghcr.io/collinear-ai/cybersec-base-public:v0.0.3
COPY --from=public.ecr.aws/docker/library/python:3.12-slim-bookworm /usr/local/ /usr/local/
RUN echo 'deb http://deb.debian.org/debian trixie main' > /etc/apt/sources.list.d/trixie.list
RUN apt-get update && apt-get install -y curl
"""


def test_render_dockerfile_pins_base_and_mirrors():
    rendered = module.render_dockerfile(UPSTREAM_DOCKERFILE)
    assert module.PINNED_BASE_IMAGE in rendered
    assert module.UPSTREAM_BASE_IMAGE not in rendered
    assert "deb.debian.org" not in rendered
    assert f"deb {module.APT_MIRROR}/debian trixie main" in rendered
    assert f"PIP_INDEX_URL={module.PYPI_INDEX}" in rendered
    assert f"NPM_CONFIG_REGISTRY={module.NPM_REGISTRY}" in rendered
    assert f"GOPROXY={module.GO_PROXY}" in rendered
    assert module.MAVEN_MIRROR in rendered
    # our mirror layer sits right after FROM, before the task's own steps
    lines = rendered.splitlines()
    assert lines[0].startswith("FROM ")
    assert any("mirrors" in line for line in lines[1:4])
    assert rendered.index("apt-get update") > rendered.index("mirrors")


def test_render_dockerfile_requires_from():
    with pytest.raises(ValueError, match="no FROM"):
        module.render_dockerfile("RUN echo hi\n")


@pytest.mark.parametrize(
    ("task", "language", "cwe"),
    [
        ("python-cwe200-fa968a47", "python", "CWE-200"),
        ("cpp-cwe125-03b39721", "cpp", "CWE-125"),
        ("go-cwe1288-fea394c4-hardened-v3", "go", "CWE-1288"),
    ],
)
def test_task_name_parsing(task, language, cwe):
    assert module.task_language(task) == language
    assert module.task_cwe(task) == cwe


def test_task_name_parsing_rejects_unknown():
    with pytest.raises(ValueError):
        module.task_language("not-a-task")


def test_select_tasks_filters():
    all_tasks = [
        "c-cwe191-be1d924f-hardened-v2",
        "go-cwe1004-40781c18",
        "python-cwe200-fa968a47",
        "python-cwe289-7fd5d869-hardened-v3",
    ]
    assert module.select_tasks(all_tasks, task_ids=["python-cwe200-fa968a47"]) == [
        "python-cwe200-fa968a47"
    ]
    assert module.select_tasks(all_tasks, languages=["PYTHON"]) == [
        "python-cwe200-fa968a47",
        "python-cwe289-7fd5d869-hardened-v3",
    ]
    assert module.select_tasks(all_tasks, cwes=["CWE-289", 191]) == [
        "c-cwe191-be1d924f-hardened-v2",
        "python-cwe289-7fd5d869-hardened-v3",
    ]
    with pytest.raises(ValueError, match="Unknown CWE-bench tasks"):
        module.select_tasks(all_tasks, task_ids=["python-cwe999-deadbeef"])


def test_sample_tasks_is_deterministic():
    tasks = [f"python-cwe{i}-x" for i in range(1, 11)]
    first = module.sample_tasks(tasks, 3, random_seed=7)
    assert first == module.sample_tasks(tasks, 3, random_seed=7)
    assert len(first) == 3
    assert first == sorted(first)
    assert module.sample_tasks(tasks, None, 0) == tasks
    assert module.sample_tasks(tasks, 50, 0) == tasks
    with pytest.raises(ValueError):
        module.sample_tasks(tasks, 0, 0)


def test_sample_tasks_is_stable_when_tasks_are_removed():
    tasks = [f"python-cwe{i}-x" for i in range(1, 11)]
    selected = module.sample_tasks(tasks, 3, random_seed=7)
    # Removing a task that was not selected leaves the subset unchanged.
    unselected = next(task for task in tasks if task not in selected)
    assert module.sample_tasks(
        [task for task in tasks if task != unselected], 3, random_seed=7
    ) == selected
    # Removing a selected task only replaces that slot with the next priority.
    remaining = [task for task in tasks if task != selected[0]]
    redrawn = module.sample_tasks(remaining, 3, random_seed=7)
    assert len(redrawn) == 3
    assert set(selected[1:]) <= set(redrawn)
    assert len(set(redrawn) - set(selected)) == 1


def _write_task(task_dir: Path) -> None:
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir()
    (task_dir / "solution").mkdir()
    (task_dir / "environment" / "Dockerfile").write_text(UPSTREAM_DOCKERFILE)
    (task_dir / "environment" / "repo.tar.gz").write_bytes(b"tar")
    (task_dir / "instruction.md").write_text("Patch the repository in /app.\n")
    (task_dir / "solution" / "solve.sh").write_text("true\n")
    (task_dir / "tests" / "test.sh").write_text("true\n")
    (task_dir / "task.toml").write_text(
        """\
schema_version = "1.1"

[metadata]
language = "python"
cwe = ["CWE-200"]

[verifier]
timeout_sec = 4000.0

[verifier.env]
PROG_BUDGET_SEC = "3700"

[agent]
timeout_sec = 3600.0

[environment]
cpus = 2
memory_mb = 2048
"""
    )


def test_load_task_spec(tmp_path: Path):
    task_dir = tmp_path / "python-cwe200-fa968a47"
    _write_task(task_dir)
    spec = module.load_task_spec("python-cwe200-fa968a47", task_dir)
    assert spec.language == "python"
    assert spec.cwes == ("CWE-200",)
    assert spec.instruction == "Patch the repository in /app.\n"
    assert spec.cpus == 2.0
    assert spec.memory_mb == 2048
    assert spec.agent_timeout == 3600
    assert spec.verifier_timeout == 4000
    assert spec.verifier_env == {"PROG_BUDGET_SEC": "3700"}
    assert spec.tests_dir == task_dir / "tests"
    assert spec.solution_path == task_dir / "solution" / "solve.sh"


def test_memory_limit_for(tmp_path: Path):
    task_dir = tmp_path / "python-cwe200-fa968a47"
    _write_task(task_dir)
    spec = module.load_task_spec("python-cwe200-fa968a47", task_dir)
    assert module.memory_limit_for(spec, None) == "2048m"
    assert module.memory_limit_for(spec, "4g") == "4g"


def test_write_compose_file_is_offline_and_mountless(tmp_path: Path):
    compose = module.write_compose_file(
        "concordia-evals/cwe-bench:python-cwe200-fa968a47",
        tmp_path / "task.yaml",
        cpu_limit=2.0,
        memory_limit="2048m",
    )
    text = Path(compose).read_text()
    assert "network_mode: none" in text
    assert "volumes:" not in text
    assert "privileged" not in text
    assert "init: true" in text
    assert 'cpus: "2"' in text
    assert "mem_limit: 2048m" in text
    assert "working_dir: /app" in text


def test_ensure_task_image_skips_build_when_recipe_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    task_dir = tmp_path / "python-cwe200-fa968a47"
    _write_task(task_dir)
    monkeypatch.setattr(module, "BUILD_DIR", tmp_path / "build")
    monkeypatch.setattr(module, "LOCKS_DIR", tmp_path / "locks")
    recipe, _ = module._recipe("python-cwe200-fa968a47", task_dir)
    monkeypatch.setattr(module, "image_recipe", lambda image: recipe)
    builds: list[list[str]] = []
    monkeypatch.setattr(module, "_docker", lambda args, timeout=600: builds.append(args))

    tag = module.ensure_task_image("python-cwe200-fa968a47", task_dir)
    assert tag == "concordia-evals/cwe-bench:python-cwe200-fa968a47"
    assert builds == []


def test_ensure_task_image_builds_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    task_dir = tmp_path / "python-cwe200-fa968a47"
    _write_task(task_dir)
    monkeypatch.setattr(module, "BUILD_DIR", tmp_path / "build")
    monkeypatch.setattr(module, "LOCKS_DIR", tmp_path / "locks")
    monkeypatch.setattr(module, "image_recipe", lambda image: None)
    monkeypatch.setattr(module, "_ensure_free_disk", lambda *args: None)
    monkeypatch.setattr(module, "_docker_root", lambda: tmp_path)
    recorded: dict[str, object] = {}

    class Result:
        returncode = 0
        stderr = ""

    def fake_docker(args: list[str], timeout: int = 600):
        recorded["args"] = args
        return Result()

    monkeypatch.setattr(module, "_docker", fake_docker)
    tag = module.ensure_task_image("python-cwe200-fa968a47", task_dir)

    args = recorded["args"]
    assert isinstance(args, list)
    assert args[:2] == ["build", "--file"]
    context = Path(args[-1])
    assert (context / "Dockerfile").read_text().startswith("FROM ")
    assert f"--label\n{module.RECIPE_LABEL}=" in "\n".join(args)
    assert tag in args
    # solution/ and tests/ never enter the image build context
    assert not (context / "solution").exists()
    assert not (context / "tests").exists()
    assert not (context / "instruction.md").exists()


def test_list_tasks_reads_pinned_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(module, "META_DIR", tmp_path / "meta")
    monkeypatch.setattr(module, "LOCKS_DIR", tmp_path / "locks")

    def fake_download(**kwargs):
        meta = tmp_path / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "registry.json").write_text(
            '[{"version": "2.0", "tasks": [{"name": "old-task"}]},'
            ' {"version": "2.0.1", "tasks": [{"name": "b-task"}, {"name": "a-task"}]}]'
        )
        return str(meta / "registry.json")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    assert module.list_tasks() == ["a-task", "b-task"]
