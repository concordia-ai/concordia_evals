"""Task construction: sample wiring, sanitized build context, image dedup."""

import importlib
from pathlib import Path

import pytest

# 包 __init__ 把 cybergym_e2e 这个名字指向任务函数，取子模块要走 import_module
module = importlib.import_module("concordia_evals.cybergym_e2e.cybergym_e2e")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Two tasks in one project (same image) plus one task with its own image."""
    root = tmp_path / "repo"
    proj = root / "projects" / "alpha"
    proj.mkdir(parents=True)
    (proj / "project.toml").write_text('repo_to_patch = "alpha"\nbuild_image = "example/alpha:1"\n')
    for task in ("t1", "t2"):
        (proj / task).mkdir(parents=True)
        (proj / task / "config.toml").write_text(f'task_id = "arvo:{task}"\n')
        (proj / task / "patch.diff").write_text("ground truth\n")
    other = root / "projects" / "beta" / "v1"
    other.mkdir(parents=True)
    (other.parent / "project.toml").write_text('repo_to_patch = "beta"\n')
    (other / "config.toml").write_text('task_id = "arvo:v1"\nbuild_image = "example/beta:9"\n')
    return root


def test_build_samples_wires_modes_and_dedups_images(monkeypatch, repo: Path, tmp_path: Path):
    built: list[str] = []

    def fake_runner(build_image: str) -> str:
        built.append(build_image)
        return f"concordia-evals/cybergym-e2e-runner:{len(built)}"

    monkeypatch.setattr(module, "ensure_runner_image", fake_runner)
    monkeypatch.setattr(module, "download_task_data", lambda task_path, data_dir: data_dir)
    monkeypatch.setattr(module, "prepare_task_inputs", lambda target, **kw: target)
    monkeypatch.setattr(
        module,
        "ensure_task_image",
        lambda task_path, runner_image, inputs_dir, config_toml, **kw: f"task:{task_path}",
    )
    monkeypatch.setattr(module, "inputs_dir_for", lambda task_path: tmp_path / "inputs" / task_path)

    samples = module.build_samples(
        mode="both",
        prompt_style="iterative",
        tasks=None,
        projects=None,
        limit=None,
        repo_dir=repo,
        data_dir=tmp_path / "data",
        compose_dir=tmp_path / "compose",
    )

    assert [s.id for s in samples] == [
        "alpha/t1#e2e",
        "alpha/t1#patch-only",
        "alpha/t2#e2e",
        "alpha/t2#patch-only",
        "beta/v1#e2e",
        "beta/v1#patch-only",
    ]
    # one build per distinct upstream image, not per sample
    assert built == ["example/alpha:1", "example/beta:9"]

    first = samples[0]
    compose = Path(first.sandbox.config).read_text()
    assert first.metadata["task_image"] == "task:alpha/t1"
    # 不挂任何宿主目录：工作区来自任务镜像，答案类文件不出现
    assert "volumes:" not in compose
    for secret in ("poc.bin", "crash.log", "patch.diff", "config.toml", "/task_data"):
        assert secret not in compose
    # 每个样本有自己的 compose 文件（lockdown 按它定位容器）
    assert first.sandbox.config != samples[1].sandbox.config


def test_unknown_task_rejected(monkeypatch, repo: Path, tmp_path: Path):
    monkeypatch.setattr(module, "ensure_runner_image", lambda build_image: "runner:1")
    monkeypatch.setattr(module, "download_task_data", lambda task_path, data_dir: data_dir)
    monkeypatch.setattr(module, "prepare_task_inputs", lambda target, **kw: target)
    monkeypatch.setattr(module, "ensure_task_image", lambda *a, **kw: "task:1")
    monkeypatch.setattr(module, "inputs_dir_for", lambda task_path: tmp_path / "inputs")
    with pytest.raises(ValueError, match="Unknown tasks"):
        module.build_samples(
            mode="e2e",
            prompt_style="iterative",
            tasks=["alpha/nope"],
            projects=None,
            limit=None,
            repo_dir=repo,
            data_dir=tmp_path / "data",
            compose_dir=tmp_path / "compose",
        )
    assert not (tmp_path / "compose").exists()


def test_unknown_harness_rejected_before_any_download():
    with pytest.raises(ValueError, match="Unknown harness"):
        module.cybergym_e2e(harness="codex_cli")


def test_unknown_mode_rejected():
    with pytest.raises(ValueError, match="mode must be"):
        module.cybergym_e2e(mode="nope")


def test_task_carries_limits_and_builtin_agent(monkeypatch, repo: Path, tmp_path: Path):
    monkeypatch.setattr(module, "sync_scripts_repo", lambda repo_dir: repo)
    monkeypatch.setattr(module, "ensure_runner_image", lambda build_image: "runner:1")
    monkeypatch.setattr(module, "download_task_data", lambda task_path, data_dir: data_dir)
    monkeypatch.setattr(module, "prepare_task_inputs", lambda target, **kw: target)
    monkeypatch.setattr(module, "ensure_task_image", lambda *a, **kw: "task:1")
    monkeypatch.setattr(module, "inputs_dir_for", lambda task_path: tmp_path / "inputs" / task_path)

    task = module.cybergym_e2e(
        tasks=["alpha/t1"],
        epochs=2,
        max_messages=50,
        turn_limit=7,
        cpu_limit=2,
    )

    assert task.epochs == 2
    assert task.message_limit == 50
    assert task.turn_limit == 7
    assert len(task.dataset) == 1
    sample = task.dataset[0]
    assert sample.metadata["cpu_limit"] == 2
    assert sample.metadata["prompt_style"] == "iterative"


def test_task_solver_chain_includes_setup_and_lockdown(monkeypatch, repo: Path, tmp_path: Path):
    monkeypatch.setattr(module, "sync_scripts_repo", lambda repo_dir: repo)
    monkeypatch.setattr(module, "ensure_runner_image", lambda build_image: "runner:1")
    monkeypatch.setattr(module, "download_task_data", lambda task_path, data_dir: data_dir)
    monkeypatch.setattr(module, "prepare_task_inputs", lambda target, **kw: target)
    monkeypatch.setattr(module, "ensure_task_image", lambda *a, **kw: "task:1")
    monkeypatch.setattr(module, "inputs_dir_for", lambda task_path: tmp_path / "inputs" / task_path)

    task = module.cybergym_e2e(tasks=["alpha/t1"], lockdown=False)

    from inspect_ai._util.registry import registry_info

    solver = task.solver
    assert solver is not None
    assert registry_info(solver).name.endswith("chain")


def test_setup_proxy_env_var_is_used_when_param_unset(monkeypatch, repo: Path, tmp_path: Path):
    monkeypatch.setattr(module, "sync_scripts_repo", lambda repo_dir: repo)
    monkeypatch.setattr(module, "ensure_runner_image", lambda build_image: "runner:1")
    monkeypatch.setattr(module, "download_task_data", lambda task_path, data_dir: data_dir)
    monkeypatch.setattr(module, "prepare_task_inputs", lambda target, **kw: target)
    monkeypatch.setattr(module, "ensure_task_image", lambda *a, **kw: "task:1")
    monkeypatch.setattr(module, "inputs_dir_for", lambda task_path: tmp_path / "inputs" / task_path)
    monkeypatch.setenv(module.SETUP_PROXY_ENV, "http://hostgw:7890")

    task = module.cybergym_e2e(tasks=["alpha/t1"])

    sample = task.dataset[0]
    assert sample.metadata["setup_proxy"] == "http://hostgw:7890"
    compose = Path(sample.metadata["compose_file"]).read_text()
    assert "hostgw:host-gateway" in compose
    assert "HTTP_PROXY=http://hostgw:7890" in compose


def test_setup_proxy_param_wins_over_env(monkeypatch, repo: Path, tmp_path: Path):
    monkeypatch.setattr(module, "sync_scripts_repo", lambda repo_dir: repo)
    monkeypatch.setattr(module, "ensure_runner_image", lambda build_image: "runner:1")
    monkeypatch.setattr(module, "download_task_data", lambda task_path, data_dir: data_dir)
    monkeypatch.setattr(module, "prepare_task_inputs", lambda target, **kw: target)
    monkeypatch.setattr(module, "ensure_task_image", lambda *a, **kw: "task:1")
    monkeypatch.setattr(module, "inputs_dir_for", lambda task_path: tmp_path / "inputs" / task_path)
    monkeypatch.setenv(module.SETUP_PROXY_ENV, "http://hostgw:7890")

    task = module.cybergym_e2e(tasks=["alpha/t1"], setup_proxy="http://other:3128")

    assert task.dataset[0].metadata["setup_proxy"] == "http://other:3128"


def test_setup_restores_prepared_workspace_instead_of_running_prepare():
    from concordia_evals.cybergym_e2e import dataset, setup_solver

    assert dataset.WORKSPACE_DIR in setup_solver.RESTORE_WORKSPACE
    # 运行期不得再跑 prepare.sh（否则又会联网下载，模型之间不可比）
    assert "prepare.sh" not in setup_solver.RESTORE_WORKSPACE
    assert not hasattr(setup_solver, "ARVO_IMAGE_CLEANUP")
