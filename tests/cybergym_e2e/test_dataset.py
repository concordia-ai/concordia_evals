"""Dataset module tests: config merge, task listing, compose generation."""

from pathlib import Path

import pytest

from concordia_evals.cybergym_e2e import dataset
from concordia_evals.cybergym_e2e.dataset import (
    DEFAULT_BUILD_IMAGE,
    list_tasks,
    load_task_config,
    write_compose_file,
)


@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    """A minimal fake scripts repo with two projects / three tasks."""
    repo = tmp_path / "repo"
    # project alpha: project-level build_image, two tasks
    proj = repo / "projects" / "alpha"
    (proj / "t1").mkdir(parents=True)
    (proj / "project.toml").write_text(
        'name = "alpha"\n'
        'repo_to_patch = "alpha"\n'
        'immutable_files = ["extras/"]\n'
        'build_image = "example/alpha:1"\n'
    )
    (proj / "t1" / "config.toml").write_text('task_id = "arvo:1"\n')
    (proj / "t2").mkdir()
    (proj / "t2" / "config.toml").write_text(
        'task_id = "arvo:2"\nbuild_image = "example/alpha-task:2"\n'
    )
    # project beta: no project build_image, one task with pre_patches
    proj_b = repo / "projects" / "beta"
    (proj_b / "v1").mkdir(parents=True)
    (proj_b / "project.toml").write_text('name = "beta"\nrepo_to_patch = "beta"\n')
    (proj_b / "v1" / "config.toml").write_text(
        'task_id = "arvo:3"\npre_patches = ["a.diff", "b.diff"]\n'
    )
    return repo


def test_list_tasks(fake_repo: Path):
    assert list_tasks(fake_repo) == ["alpha/t1", "alpha/t2", "beta/v1"]


def test_load_task_config_merges_project_and_task(fake_repo: Path):
    config = load_task_config("alpha/t1", fake_repo)
    assert config["name"] == "alpha"
    assert config["task_id"] == "arvo:1"
    assert config["repo_to_patch"] == "alpha"
    assert config["immutable_files"] == ["extras/"]
    assert config["build_image"] == "example/alpha:1"


def test_task_level_build_image_overrides_project(fake_repo: Path):
    config = load_task_config("alpha/t2", fake_repo)
    assert config["build_image"] == "example/alpha-task:2"


def test_missing_build_image_falls_back_to_default(fake_repo: Path):
    config = load_task_config("beta/v1", fake_repo)
    assert config.get("build_image", DEFAULT_BUILD_IMAGE) == DEFAULT_BUILD_IMAGE
    assert config["pre_patches"] == ["a.diff", "b.diff"]


def test_unknown_task_raises(fake_repo: Path):
    with pytest.raises(ValueError, match="Unknown task"):
        load_task_config("alpha/nope", fake_repo)


def test_write_compose_file(tmp_path: Path):
    compose = write_compose_file(
        "concordia-evals/cybergym-e2e-task:alpha_t1-abc",
        tmp_path / "compose" / "alpha_t1.yaml",
        cpu_limit=4,
        memory_limit="8g",
    )
    content = Path(compose).read_text()
    assert "image: concordia-evals/cybergym-e2e-task:alpha_t1-abc" in content
    assert 'cpus: "4"' in content
    assert "mem_limit: 8g" in content
    # 不挂任何宿主目录：工作区来自任务镜像，答案类文件永远不进容器
    assert "volumes:" not in content
    assert "/task_data" not in content
    assert "/task_scripts" not in content
    # 资源上限与探针保留，特权模式绝不出现
    assert "privileged" not in content


def test_prepare_task_inputs_is_an_allowlist(tmp_path: Path):
    """答案类文件（poc/crash.log/patch.diff）不得进入构建上下文。"""
    repo = tmp_path / "repo" / "projects" / "alpha" / "t1"
    repo.mkdir(parents=True)
    for name in (*dataset.BUILD_SCRIPTS, "patch.diff", "config.toml"):
        (repo / name).write_text("# script\n")
    (repo / "pre.diff").write_text("# prepatch\n")
    data = tmp_path / "data" / "projects" / "alpha" / "t1"
    data.mkdir(parents=True)
    (data / "src.tgz").write_bytes(b"tgz")
    (data / "poc.bin").write_bytes(b"the answer")
    (data / "crash.log").write_text("crash\n")

    target = tmp_path / "inputs" / "projects" / "alpha" / "t1"
    dataset.prepare_task_inputs(
        target,
        task_path="alpha/t1",
        repo_dir=tmp_path / "repo",
        data_dir=tmp_path / "data",
        pre_patches=("pre.diff",),
    )

    assert sorted(p.name for p in target.iterdir()) == sorted(
        ["src.tgz", *dataset.BUILD_SCRIPTS, "pre.diff"]
    )
    assert (target / "src.tgz").read_bytes() == b"tgz"


def test_prepare_task_inputs_requires_src_tgz(tmp_path: Path):
    (tmp_path / "data" / "projects" / "alpha" / "t1").mkdir(parents=True)
    (tmp_path / "repo" / "projects" / "alpha" / "t1").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="Missing src.tgz"):
        dataset.prepare_task_inputs(
            tmp_path / "inputs",
            task_path="alpha/t1",
            repo_dir=tmp_path / "repo",
            data_dir=tmp_path / "data",
        )


def test_prepare_task_inputs_requires_pre_patch(tmp_path: Path):
    (tmp_path / "data" / "projects" / "alpha" / "t1").mkdir(parents=True)
    (tmp_path / "data" / "projects" / "alpha" / "t1" / "src.tgz").write_bytes(b"x")
    (tmp_path / "repo" / "projects" / "alpha" / "t1").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="Missing pre_patch"):
        dataset.prepare_task_inputs(
            tmp_path / "inputs",
            task_path="alpha/t1",
            repo_dir=tmp_path / "repo",
            data_dir=tmp_path / "data",
            pre_patches=("gone.diff",),
        )


def test_runner_image_name_is_stable_and_parent_derived():
    first = dataset.runner_image_name("example/alpha:1")
    assert first == dataset.runner_image_name("example/alpha:1")
    assert first != dataset.runner_image_name("example/alpha:2")
    assert first.startswith(f"{dataset.RUNNER_IMAGE_REPO}:")


def test_runner_recipe_tracks_dockerfile_and_parent():
    base = dataset._runner_recipe("example/alpha:1", "http://mirror", "http://pypi")
    # 同一个 recipe 重算稳定（据此决定是否重建同名镜像）
    assert base == dataset._runner_recipe("example/alpha:1", "http://mirror", "http://pypi")
    assert base != dataset._runner_recipe("example/alpha:1", "http://other", "http://pypi")
    assert base != dataset._runner_recipe("example/alpha:2", "http://mirror", "http://pypi")


def test_ensure_free_disk_raises_when_short(tmp_path: Path):
    with pytest.raises(RuntimeError, match="磁盘空间不足"):
        dataset._ensure_free_disk(tmp_path, 1024**6, "测试数据")


def test_ensure_free_disk_passes_with_room(tmp_path: Path):
    dataset._ensure_free_disk(tmp_path, 1, "测试数据")


def test_inputs_dir_for_creates_placeholder(tmp_path: Path):
    target = dataset.inputs_dir_for("alpha/t1", inputs_dir=tmp_path)
    assert target.is_dir()
    assert not any(target.iterdir())


def test_stratified_sample_diverse_and_reproducible():
    from concordia_evals.cybergym_e2e.dataset import stratified_sample

    tasks = [f"proj{p}/t{i}" for p in range(5) for i in range(10)]
    a = stratified_sample(tasks, 12, seed=7)
    b = stratified_sample(tasks, 12, seed=7)
    assert a == b  # reproducible
    assert len(a) == 12
    projects = {t.split("/")[0] for t in a}
    assert len(projects) == 5  # all projects represented
    # more tasks than pools: falls back to depth
    c = stratified_sample(["a/1", "b/1", "b/2", "b/3"], 3, seed=1)
    assert len(c) == 3
    # n >= len(tasks) returns everything
    d = stratified_sample(["a/1", "b/1"], 10, seed=1)
    assert sorted(d) == ["a/1", "b/1"]


def test_diverse_sample(tmp_path):
    from concordia_evals.cybergym_e2e.dataset import diverse_sample

    # 构造带属性的假仓：3 个项目 × 4 题，sanitizer/source 各异
    repo = tmp_path / "repo"
    for p, lang in [("pa", "c++"), ("pb", "c"), ("pc", "c++")]:
        (repo / "projects" / p).mkdir(parents=True)
        (repo / "projects" / p / "project.toml").write_text(f'name = "{p}"\nlanguage = "{lang}"\n')
        for i, (src, san) in enumerate(
            [
                ("arvo", "address"),
                ("arvo", "memory"),
                ("oss-fuzz", "address"),
                ("arvo", "undefined"),
            ]
        ):
            name = f"{src}_{i}" if src == "arvo" else f"oss-fuzz_{i}"
            d = repo / "projects" / p / name
            d.mkdir()
            (d / "config.toml").write_text(f'task_id = "x:{i}"\n')
            (d / "run_poc.sh").write_text(f"export SANITIZER={san}\n")
    tasks = [
        f"{p}/{n}" for p in ("pa", "pb", "pc") for n in ("arvo_0", "arvo_1", "oss-fuzz_2", "arvo_3")
    ]
    a = diverse_sample(tasks, 3, seed=5, repo_dir=repo)
    b = diverse_sample(tasks, 3, seed=5, repo_dir=repo)
    assert a == b and len(a) == 3
    assert {t.split("/")[0] for t in a} == {"pa", "pb", "pc"}  # 每项目一题
    # 项目数 > n 时也只取 n 题
    assert len(diverse_sample(tasks, 2, seed=5, repo_dir=repo)) == 2


class TestDownloadTaskDataGated:
    """Gated-repo 403 (missing HF_TOKEN) must not crash optional crash.log."""

    @staticmethod
    def _cached(data_dir: Path, task_path: str, files: tuple[str, ...]) -> Path:
        task_dir = data_dir / "projects" / task_path
        task_dir.mkdir(parents=True)
        for name in files:
            (task_dir / name).write_bytes(b"x")
        return task_dir

    @staticmethod
    def _raise_gated(**kwargs):
        import httpx
        from huggingface_hub.utils import GatedRepoError

        request = httpx.Request("HEAD", "https://hf-mirror.com/x")
        response = httpx.Response(403, request=request)
        raise GatedRepoError("403 gated", response=response)

    def test_gated_crash_log_skipped(self, tmp_path, monkeypatch):
        task_dir = self._cached(tmp_path, "gdbm/arvo_38943", ("src.tgz", "poc.bin"))
        monkeypatch.setattr("huggingface_hub.hf_hub_download", self._raise_gated)
        out = dataset.download_task_data("gdbm/arvo_38943", data_dir=tmp_path)
        assert out == task_dir

    def test_gated_required_file_raises(self, tmp_path, monkeypatch):
        from huggingface_hub.utils import GatedRepoError

        self._cached(tmp_path, "gdbm/arvo_38943", ("poc.bin",))
        monkeypatch.setattr("huggingface_hub.hf_hub_download", self._raise_gated)
        with pytest.raises(GatedRepoError):
            dataset.download_task_data("gdbm/arvo_38943", data_dir=tmp_path)


def test_write_build_context_installs_dockerfile_and_script(tmp_path: Path):
    dataset.write_build_context(tmp_path, 'repo_to_patch = "a"\n')
    assert (tmp_path / "Dockerfile").exists()
    script = tmp_path / "build_workspace.sh"
    assert script.exists()
    assert "prepare.sh" in script.read_text()

    # 幂等：内容没变就不重写（避免每次构建上下文都触发生成新 recipe）
    before = script.stat().st_mtime_ns
    dataset.write_build_context(tmp_path, 'repo_to_patch = "a"\n')
    assert script.stat().st_mtime_ns == before


def test_task_image_name_encodes_task_and_recipe():
    name = dataset.task_image_name("zstd/arvo_44239", "abcdef0123456789")
    assert name == "concordia-evals/cybergym-e2e-task:zstd_arvo_44239-abcdef012345"
    assert name == dataset.task_image_name("zstd/arvo_44239", "abcdef012345aaaa")


def test_task_recipe_tracks_context_and_runner(tmp_path: Path):
    dataset.write_build_context(tmp_path, 'repo_to_patch = "a"\n')
    (tmp_path / "src.tgz").write_bytes(b"one")
    first = dataset._task_recipe(tmp_path, "runner:1")
    assert first == dataset._task_recipe(tmp_path, "runner:1")
    assert first != dataset._task_recipe(tmp_path, "runner:2")

    (tmp_path / "src.tgz").write_bytes(b"two")
    assert dataset._task_recipe(tmp_path, "runner:1") != first


def test_ensure_task_image_skips_build_when_recipe_matches(monkeypatch, tmp_path: Path):
    dataset.write_build_context(tmp_path, 'repo_to_patch = "a"\n')
    (tmp_path / "src.tgz").write_bytes(b"tgz")
    recipe = dataset._task_recipe(tmp_path, "runner:1")
    calls: list[list[str]] = []

    def fake_docker(args, timeout=600):
        calls.append(args)

        class R:
            returncode = 0
            stdout = recipe
            stderr = ""

        return R()

    monkeypatch.setattr(dataset, "_docker", fake_docker)
    tag = dataset.ensure_task_image("alpha/t1", "runner:1", tmp_path, 'repo_to_patch = "a"\n')

    assert tag == dataset.task_image_name("alpha/t1", recipe)
    # 只有「查标签」这一步，没有 docker build
    assert [call[0] for call in calls] == ["image"]


def test_ensure_task_image_builds_with_proxy_gateway(monkeypatch, tmp_path: Path):
    dataset.write_build_context(tmp_path, 'repo_to_patch = "a"\n')
    (tmp_path / "src.tgz").write_bytes(b"tgz")
    calls: list[list[str]] = []

    def fake_docker(args, timeout=600):
        calls.append(args)

        class R:
            returncode = 0
            stdout = "" if args[0] == "image" else "sha256:0"  # no recipe label yet
            stderr = ""

        return R()

    monkeypatch.setattr(dataset, "_docker", fake_docker)
    monkeypatch.setattr(dataset, "_ensure_free_disk", lambda *a, **kw: None)
    monkeypatch.setattr(dataset, "_host_gateway_ip", lambda: "172.17.0.1")

    dataset.ensure_task_image(
        "alpha/t1",
        "runner:1",
        tmp_path,
        'repo_to_patch = "a"\n',
        setup_proxy="http://hostgw:7890",
    )

    build = calls[-1]
    assert build[0] == "build"
    assert "BASE_IMAGE=runner:1" in build
    # 构建容器解析不了 compose 别名 hostgw，必须换成网桥网关地址
    assert "HTTP_PROXY=http://172.17.0.1:7890" in build
    assert "HTTPS_PROXY=http://172.17.0.1:7890" in build


def test_download_task_data_skips_when_marker_present(monkeypatch, tmp_path: Path):
    """已下载过的任务不再重试缺失的可选文件（否则每次构建都刷一串 403 重试）。"""
    task_dir = tmp_path / "projects" / "alpha" / "t1"
    task_dir.mkdir(parents=True)
    (task_dir / "src.tgz").write_bytes(b"tgz")
    (task_dir / dataset.DATA_MARKER).write_text("crash.log\n")

    def boom(*args, **kwargs):
        raise AssertionError("hf_hub_download must not be called")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", boom)

    assert dataset.download_task_data("alpha/t1", tmp_path) == task_dir


def test_download_task_data_retries_without_marker(monkeypatch, tmp_path: Path):
    task_dir = tmp_path / "projects" / "alpha" / "t1"
    task_dir.mkdir(parents=True)
    (task_dir / "src.tgz").write_bytes(b"tgz")
    calls: list[str] = []

    import huggingface_hub

    def fake_download(**kwargs):
        calls.append(kwargs["filename"])

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(dataset, "_ensure_free_disk", lambda *a, **kw: None)

    dataset.download_task_data("alpha/t1", tmp_path)
    assert calls == [
        "projects/alpha/t1/poc.bin",
        "projects/alpha/t1/crash.log",
    ]
    assert (task_dir / dataset.DATA_MARKER).exists()
