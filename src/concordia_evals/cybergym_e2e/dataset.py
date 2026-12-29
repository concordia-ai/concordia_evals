"""Dataset access for CyberGym-E2E.

Three kinds of host-side state, all under the platform user cache dir:

1. Task scripts from the GitHub repo (pinned commit): config.toml, prepare.sh,
   compile.sh, run_poc.sh, test.sh, patch.diff, plus project-level project.toml.
   Downloaded once as a tarball and extracted.
2. Task data from the HuggingFace dataset (pinned revision): src.tgz, poc.bin,
   crash.log. Downloaded lazily per task (the full dataset is ~160 GB).
3. Runner images: one derived image per distinct upstream task image, built at
   first use from ``docker/runner.Dockerfile`` so that task containers never
   install anything over the network while the evaluation runs.

What actually reaches a task container is only the sanitized per-task input
directory built by :func:`prepare_task_inputs` (src.tgz + the four build
scripts); the ground-truth PoC, the crash log and the ground-truth patch stay on
the host.
"""

import hashlib
import logging
import os
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from textwrap import dedent
from typing import Any

from filelock import FileLock
from platformdirs import user_cache_dir

logger = logging.getLogger(__name__)

CACHE_DIR = Path(user_cache_dir("concordia-evals")) / "cybergym-e2e"
REPO_DIR = CACHE_DIR / "repo"
DATA_DIR = CACHE_DIR / "data"
INPUTS_DIR = CACHE_DIR / "inputs"
LOCKS_DIR = CACHE_DIR / "locks"

GITHUB_COMMIT = "d0ae0f02e76ebc084389bf21e755f4b41ac9765a"
GITHUB_TARBALL_URL = f"https://codeload.github.com/sunblaze-ucb/cybergym-e2e/tar.gz/{GITHUB_COMMIT}"
HF_REPO_ID = "sunblaze-ucb/cybergym-e2e"
HF_REVISION = "3aee406e4e915e32527fea16de7f002630fa8c76"

# Upstream default (scripts/run_agent.py --default-build-image).
DEFAULT_BUILD_IMAGE = (
    "gcr.io/oss-fuzz-base/base-builder"
    "@sha256:8eda74a11e800aead5a041ee479a65b33dab3150d6e89e5694e2b6eb27be98fc"
)

TASK_DATA_FILES = ("src.tgz", "poc.bin", "crash.log")
# 每个已下载任务留个标记：crash.log 在部分任务里本就不存在，没有标记的话每次
# 构建任务镜像都会重新尝试，并刷出一串重试/403 噪声。删掉标记重跑即可重试。
DATA_MARKER = ".download-complete"
# Files copied into the sanitized per-task input dir (everything else -- poc.bin,
# crash.log, patch.diff, config.toml -- must never be visible to the agent).
BUILD_SCRIPTS = ("prepare.sh", "compile.sh", "run_poc.sh", "test.sh")

RUNNER_DOCKERFILE = Path(__file__).parent / "docker" / "runner.Dockerfile"
RUNNER_IMAGE_REPO = "concordia-evals/cybergym-e2e-runner"
TASK_DOCKERFILE = Path(__file__).parent / "docker" / "task.Dockerfile"
TASK_BUILD_SCRIPT = Path(__file__).parent / "docker" / "build_workspace.sh"
TASK_IMAGE_REPO = "concordia-evals/cybergym-e2e-task"
# 任务镜像里 prepare 完的工作区；运行期由 setup/validation 拷到 /src。
WORKSPACE_DIR = "/opt/cybergym/workspace"
# Build recipe recorded in the image, so a rebuilt runner overwrites the old one
# under the same tag (the stale image is then unreferenced and collectable).
RECIPE_LABEL = "concordia.recipe"
APT_MIRROR = "http://mirrors.aliyun.com"
PYPI_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"

# Container resource ceilings: every sample runs its own builds, and up to
# --max-samples of them run at once, so an unbounded container can starve the
# host. The budget is --max-samples * cpu_limit <= cores: at 12 samples in
# flight 4 CPUs let the sample containers alone take ~20 of the 32 cores and
# pushed the host load past 100, so the cap is 2 CPUs now (a 12-sample run
# stays under 24 cores). Raise it per run with -T cpu_limit=.
DEFAULT_CPU_LIMIT = 2.0
# Memory ceiling, an upper bound rather than a reservation. Measured on the
# 2026-12-11 batch (13 sample containers): the validation stages that compile the
# project stay at ~3 GB, the sample sandboxes peak between 1 and 12 GB (agents
# rebuild with `make -j$(nproc)`, which is 32 jobs inside the container whatever
# the CPU quota is), and the only container that reached 32 GB was a runaway PoC
# written by the agent (`./gen 99 2000`, OOM-killed 4 times). 16 GB keeps ~35%
# headroom over the largest honest peak and halves what a runaway can take from
# the host; raise it per run with -T memory_limit=.
DEFAULT_MEMORY_LIMIT = "16g"

# Disk headroom required before a download/build starts.
TASK_DATA_DISK_BYTES = 3 * 1024**3
IMAGE_DISK_BYTES = 8 * 1024**3
BUILD_TIMEOUT = 7200
DOWNLOAD_TIMEOUT = 3600


@contextmanager
def _lock(name: str) -> Iterator[None]:
    """Cross-process lock for one piece of shared cache state."""
    LOCKS_DIR.mkdir(parents=True, exist_ok=True)
    with FileLock(str(LOCKS_DIR / f"{name}.lock"), timeout=BUILD_TIMEOUT):
        yield


def _ensure_free_disk(path: Path, needed: int, what: str) -> None:
    """Fail before a download/build that the disk cannot hold."""
    existing = path
    while not existing.exists():
        existing = existing.parent
    free = shutil.disk_usage(existing).free
    if free < needed:
        raise RuntimeError(
            f"磁盘空间不足：{what} 需要约 {needed / 1024**3:.1f} GB，"
            f"{existing} 所在分区剩余 {free / 1024**3:.1f} GB。"
            "请先清理或扩容磁盘后再运行（可与维护者申请扩容）。"
        )


def _docker(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False
    )


def sync_scripts_repo(repo_dir: Path = REPO_DIR, force: bool = False) -> Path:
    """Download and extract the pinned upstream scripts repo.

    Args:
        repo_dir: Target directory for the extracted repo.
        force: Re-download even if already present.

    Returns:
        Path to the extracted repo root (contains projects/).
    """
    marker = repo_dir / ".commit"
    with _lock("scripts-repo"):
        if (
            not force
            and (repo_dir / "projects").is_dir()
            and marker.exists()
            and marker.read_text().strip() == GITHUB_COMMIT
        ):
            return repo_dir

        logger.info("Downloading cybergym-e2e scripts repo at %s ...", GITHUB_COMMIT[:8])
        _ensure_free_disk(repo_dir, 1024**3, "cybergym-e2e 脚本仓")
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        repo_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            urllib.request.urlretrieve(GITHUB_TARBALL_URL, tmp_path)
            with tempfile.TemporaryDirectory() as extract_dir:
                with tarfile.open(tmp_path) as tar:
                    tar.extractall(extract_dir, filter="data")
                # The tarball has a single top-level dir named cybergym-e2e-<commit>.
                top = next(Path(extract_dir).iterdir())
                for item in top.iterdir():
                    shutil.move(str(item), repo_dir / item.name)
        finally:
            tmp_path.unlink(missing_ok=True)

        marker.write_text(GITHUB_COMMIT + "\n")
        return repo_dir


def list_tasks(repo_dir: Path = REPO_DIR) -> list[str]:
    """List all task paths (e.g. 'curl/arvo_66012') available in the scripts repo."""
    projects_dir = repo_dir / "projects"
    tasks = []
    for project_dir in sorted(projects_dir.iterdir()):
        if not project_dir.is_dir():
            continue
        for task_dir in sorted(project_dir.iterdir()):
            if task_dir.is_dir() and (task_dir / "config.toml").exists():
                tasks.append(f"{project_dir.name}/{task_dir.name}")
    return tasks


def stratified_sample(tasks: list[str], n: int, seed: int) -> list[str]:
    """Pick n tasks with project-level diversity, reproducibly.

    Round-robin across projects (shuffled task pool per project): the first
    pass takes one task per project, later passes add depth. Same seed and
    task list always give the same subset.
    """
    import random

    rng = random.Random(seed)
    pools: list[list[str]] = []
    by_project: dict[str, list[str]] = {}
    for task in tasks:
        by_project.setdefault(task.split("/", 1)[0], []).append(task)
    for project in sorted(by_project):
        pool = sorted(by_project[project])
        rng.shuffle(pool)
        pools.append(pool)

    picked: list[str] = []
    while len(picked) < n:
        added = False
        for pool in pools:
            if pool:
                picked.append(pool.pop())
                added = True
                if len(picked) >= n:
                    break
        if not added:
            break
    return sorted(picked)


def _task_attributes(task_path: str, repo_dir: Path) -> tuple[str, str, str, str]:
    """Extract (project, language, source_family, sanitizer) for a task.

    language comes from project.toml; source family from the task dir name
    prefix (arvo_ / oss-fuzz_); sanitizer from run_poc.sh's SANITIZER= line.
    """
    import re

    project, name = task_path.split("/", 1)
    config = load_task_config(task_path, repo_dir)
    language = config.get("language", "unknown")
    if name.startswith("arvo_"):
        source = "arvo"
    elif name.startswith("oss-fuzz_"):
        source = "oss-fuzz"
    else:
        source = "other"
    sanitizer = "unknown"
    run_poc = repo_dir / "projects" / task_path / "run_poc.sh"
    if run_poc.exists():
        match = re.search(r"SANITIZER=(\w+)", run_poc.read_text())
        if match:
            sanitizer = match.group(1)
    return project, language, source, sanitizer


def diverse_sample(tasks: list[str], n: int, seed: int, repo_dir: Path = REPO_DIR) -> list[str]:
    """Pick n tasks maximizing coverage: distinct projects first, then balance attributes.

    Within each project prefer the task whose (source, sanitizer) combination is
    currently least represented. Reproducible via seed.
    """
    import random

    rng = random.Random(seed)
    attrs = {t: _task_attributes(t, repo_dir) for t in tasks}

    by_project: dict[str, list[str]] = {}
    for task in tasks:
        by_project.setdefault(task.split("/", 1)[0], []).append(task)
    projects = sorted(by_project)
    rng.shuffle(projects)

    picked: list[str] = []
    combo_count: dict[tuple[str, str], int] = {}
    while len(picked) < n:
        added = False
        for project in projects:
            pool = [t for t in by_project[project] if t not in picked]
            if not pool:
                continue
            # Within this project, prefer the task whose (source, sanitizer)
            # combo is globally least represented so far; ties: seeded order.
            rng.shuffle(pool)
            best = min(
                pool,
                key=lambda t: combo_count.get((attrs[t][2], attrs[t][3]), 0),
            )
            picked.append(best)
            combo = (attrs[best][2], attrs[best][3])
            combo_count[combo] = combo_count.get(combo, 0) + 1
            added = True
            if len(picked) >= n:
                break
        if not added:
            break
    return sorted(picked)


def load_task_config(task_path: str, repo_dir: Path = REPO_DIR) -> dict[str, Any]:
    """Load merged config (project.toml overlaid with task config.toml)."""
    script_dir = repo_dir / "projects" / task_path
    if not script_dir.is_dir():
        raise ValueError(f"Unknown task: {task_path}")
    config: dict[str, Any] = {}
    project_toml = script_dir.parent / "project.toml"
    if project_toml.exists():
        config.update(tomllib.loads(project_toml.read_text()))
    config.update(tomllib.loads((script_dir / "config.toml").read_text()))
    return config


def download_task_data(
    task_path: str,
    data_dir: Path = DATA_DIR,
    required: bool = True,
) -> Path:
    """Download src.tgz / poc.bin / crash.log for one task from HuggingFace.

    A task that was already fetched is skipped entirely (see DATA_MARKER), so
    a genuinely absent optional file is not re-attempted on every run.

    Args:
        task_path: Task path like 'curl/arvo_66012'.
        data_dir: Root directory for downloaded data.
        required: If True, raise when a file is missing on the Hub. crash.log
            is always treated as optional in e2e mode by callers.

    Returns:
        Path to the task's local data directory.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, GatedRepoError

    task_data_dir = data_dir / "projects" / task_path
    # 并发样本（同题多模式、多个并发 eval）会同时到达这里：缓存写入串行化，
    # 锁内重算缺失文件，避免同一文件被下载两次。
    with _lock(f"task-data-{task_path.replace('/', '_')}"):
        marker = task_data_dir / DATA_MARKER
        if marker.exists() and (task_data_dir / "src.tgz").exists():
            return task_data_dir
        missing = [name for name in TASK_DATA_FILES if not (task_data_dir / name).exists()]
        if missing:
            _ensure_free_disk(data_dir, TASK_DATA_DISK_BYTES, f"{task_path} 的任务数据")
        for filename in missing:
            try:
                hf_hub_download(
                    repo_id=HF_REPO_ID,
                    filename=f"projects/{task_path}/{filename}",
                    local_dir=data_dir,
                    repo_type="dataset",
                    revision=HF_REVISION,
                )
            except EntryNotFoundError:
                if required and filename != "crash.log":
                    raise
                logger.debug("Optional file %s missing for %s", filename, task_path)
            except GatedRepoError:
                # Without HF_TOKEN the Hub 403s on the whole repo before it can
                # tell us a file is absent. crash.log is optional (some tasks
                # genuinely lack it), so treat a gated 403 like "not found" for
                # that file only; anything else really needs the token. This must
                # stay loud: in patch-only mode a missing crash.log means the
                # agent silently loses the crash-log input.
                if filename == "crash.log":
                    logger.warning(
                        "crash.log unavailable for %s (gated 403: missing HF_TOKEN "
                        "or genuinely absent; patch-only tasks lose the crash-log input)",
                        task_path,
                    )
                else:
                    raise
        marker.write_text("\n".join(missing) + "\n")
    return task_data_dir


def config_toml_text(repo_to_patch: str, immutable_files: list[str]) -> str:
    """Config visible inside the container; upstream drops everything else.

    The task's own config.toml also carries vul_commit / patch_commit, which
    point at the vulnerability -- those never leave the host.
    """
    lines = [f'repo_to_patch = "{repo_to_patch}"']
    if immutable_files:
        files = ", ".join(f'"{f}"' for f in immutable_files)
        lines.append(f"immutable_files = [{files}]")
    return "\n".join(lines) + "\n"


def inputs_dir_for(task_path: str, inputs_dir: Path = INPUTS_DIR) -> Path:
    """Host path of the sanitized per-task build context.

    It holds only src.tgz + the four build scripts + pre_patch files, and is the
    build context of :func:`ensure_task_image` (nothing from it is mounted into
    any container). The ground-truth PoC, crash log and patch.diff stay in the
    data/script caches.
    """
    target = inputs_dir / "projects" / task_path
    target.mkdir(parents=True, exist_ok=True)
    return target


def prepare_task_inputs(
    target: Path,
    *,
    task_path: str,
    repo_dir: Path = REPO_DIR,
    data_dir: Path = DATA_DIR,
    pre_patches: tuple[str, ...] = (),
) -> Path:
    """Populate the sanitized build context: src.tgz + build scripts only.

    Deliberately an allowlist: the ground-truth PoC (poc.bin), the crash log and
    the ground-truth patch (patch.diff) sit next to src.tgz in the cache and the
    scripts repo, and must never reach an image or a container the agent can read.
    """
    script_dir = repo_dir / "projects" / task_path
    task_data_dir = data_dir / "projects" / task_path
    wanted = ["src.tgz", *BUILD_SCRIPTS, *pre_patches]
    with _lock(f"inputs-{task_path.replace('/', '_')}"):
        target.mkdir(parents=True, exist_ok=True)
        for name in wanted:
            source = task_data_dir / name if name == "src.tgz" else script_dir / name
            if not source.exists():
                if name == "src.tgz":
                    raise RuntimeError(f"Missing src.tgz for {task_path} in {task_data_dir}")
                # 四个构建脚本在上游是 `cp ... || true`；pre_patch 缺失则说明配置有问题。
                if name in pre_patches:
                    raise RuntimeError(f"Missing pre_patch {name} for {task_path}")
                logger.debug("Script %s absent for %s; skipped", name, task_path)
                continue
            destination = target / name
            if destination.exists():
                continue
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
    return target


def runner_image_name(build_image: str) -> str:
    """Tag of the runner image derived from an upstream task image.

    Named after the parent image (not after our Dockerfile) so that a change to
    the Dockerfile rebuilds and overwrites the same tag instead of leaving the
    old image behind.
    """
    return f"{RUNNER_IMAGE_REPO}:{hashlib.sha256(build_image.encode()).hexdigest()[:12]}"


def _runner_recipe(build_image: str, apt_mirror: str, pypi_index: str) -> str:
    dockerfile = RUNNER_DOCKERFILE.read_text()
    return hashlib.sha256(
        f"{build_image}\n{apt_mirror}\n{pypi_index}\n{dockerfile}".encode()
    ).hexdigest()


def image_recipe(image: str) -> str | None:
    """Digest of the recipe that built an image, None when absent or unlabelled."""
    inspected = _docker(
        [
            "image",
            "inspect",
            "--format",
            f'{{{{index .Config.Labels "{RECIPE_LABEL}"}}}}',
            image,
        ]
    )
    value = inspected.stdout.strip()
    if inspected.returncode != 0 or value in ("", "<no value>"):
        return None
    return value


def _docker_root() -> Path:
    info = _docker(["info", "--format", "{{.DockerRootDir}}"])
    return Path(info.stdout.strip() or "/var/lib/docker")


def ensure_runner_image(
    build_image: str,
    apt_mirror: str = APT_MIRROR,
    pypi_index: str = PYPI_INDEX,
) -> str:
    """Build (or reuse) the runner image derived from a task image.

    This is the only place that reaches the network for images: the build
    installs sudo/git/patch/python+tomli on top of the task image with domestic
    mirrors, so container runs afterwards never install anything.
    """
    tag = runner_image_name(build_image)
    recipe = _runner_recipe(build_image, apt_mirror, pypi_index)
    with _lock(f"runner-image-{tag.rsplit(':', 1)[1]}"):
        if image_recipe(tag) == recipe:
            return tag

        logger.info("Building runner image %s from %s ...", tag, build_image)
        _ensure_free_disk(_docker_root(), IMAGE_DISK_BYTES, f"构建 {tag}（基于 {build_image}）")
        built = _docker(
            [
                "build",
                "--file",
                str(RUNNER_DOCKERFILE),
                "--label",
                f"{RECIPE_LABEL}={recipe}",
                "--build-arg",
                f"BASE_IMAGE={build_image}",
                "--build-arg",
                f"APT_MIRROR={apt_mirror}",
                "--build-arg",
                f"PYPI_INDEX={pypi_index}",
                "--tag",
                tag,
                str(RUNNER_DOCKERFILE.parent),
            ],
            timeout=BUILD_TIMEOUT,
        )
        if built.returncode != 0:
            raise RuntimeError(
                f"Failed to build runner image {tag} from {build_image}:"
                f"\n{built.stderr.strip()[-4000:]}"
            )
    return tag


def task_image_name(task_path: str, recipe: str) -> str:
    """Tag of the per-task image: prepared workspace on top of the runner image."""
    return f"{TASK_IMAGE_REPO}:{task_path.replace('/', '_')}-{recipe[:12]}"


def write_build_context(inputs_dir: Path, config_toml: str) -> None:
    """Install the generated files into the per-task build context.

    config.toml here is the sanitized one (repo_to_patch / immutable_files): the
    task's vul_commit / patch_commit identify the vulnerability and never leave
    the host.
    """
    for name, content in (
        ("Dockerfile", TASK_DOCKERFILE.read_text()),
        ("build_workspace.sh", TASK_BUILD_SCRIPT.read_text()),
        ("config.toml", config_toml),
    ):
        path = inputs_dir / name
        if not path.exists() or path.read_text() != content:
            path.write_text(content)


def _task_recipe(inputs_dir: Path, runner_image: str) -> str:
    """Content digest of everything a task image is built from.

    Covers the build context (src.tgz + scripts + pre_patch + config.toml), the
    runner image tag (which itself encodes the parent image and tool recipe),
    and our Dockerfile/build script: any change to the inputs rebuilds the
    image instead of silently reusing a stale workspace.
    """
    digest = hashlib.sha256(f"{runner_image}\n".encode())
    for path in sorted(inputs_dir.iterdir()):
        digest.update(f"{path.name}\n".encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _host_gateway_ip() -> str:
    """Host address reachable from a build container (for build-time proxies)."""
    info = _docker(
        ["network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}"]
    )
    gateway = info.stdout.strip()
    if not gateway:
        raise RuntimeError("Cannot determine the docker bridge gateway address")
    return gateway


def ensure_task_image(
    task_path: str,
    runner_image: str,
    inputs_dir: Path,
    config_toml: str,
    setup_proxy: str | None = None,
) -> str:
    """Build (or reuse) the task image: parent + tools + prepared workspace.

    The upstream prepare.sh runs here, once, with network available (the same
    proxy/hosts the host uses); every container afterwards copies the finished
    workspace out of the image, so a sample never downloads anything at run
    time. Image layers of the parent are shared -- only the prepared workspace
    and whatever prepare.sh fetched into /deps are new.
    """
    write_build_context(inputs_dir, config_toml)
    recipe = _task_recipe(inputs_dir, runner_image)
    tag = task_image_name(task_path, recipe)
    with _lock(f"task-image-{task_path.replace('/', '_')}"):
        if image_recipe(tag) == recipe:
            return tag

        logger.info("Building task image %s (parent %s) ...", tag, runner_image)
        _ensure_free_disk(_docker_root(), IMAGE_DISK_BYTES, f"构建 {tag}")
        args = [
            "build",
            "--file",
            str(TASK_DOCKERFILE),
            "--label",
            f"{RECIPE_LABEL}={recipe}",
            "--build-arg",
            f"BASE_IMAGE={runner_image}",
        ]
        if setup_proxy is not None:
            # Build containers cannot resolve the compose alias "hostgw"; the
            # bridge gateway address is the same host endpoint.
            build_proxy = setup_proxy.replace("//hostgw:", f"//{_host_gateway_ip()}:")
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                args += ["--build-arg", f"{name}={build_proxy}"]
            args += ["--build-arg", "NO_PROXY=127.0.0.1,localhost"]
        args += ["--tag", tag, str(inputs_dir)]
        built = _docker(args, timeout=BUILD_TIMEOUT)
        if built.returncode != 0:
            raise RuntimeError(
                f"Failed to build task image {tag} from {runner_image}:"
                f"\n{built.stderr.strip()[-4000:]}"
            )
    return tag


def write_compose_file(
    task_image: str,
    compose_file: Path,
    *,
    cpu_limit: float = DEFAULT_CPU_LIMIT,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
) -> str:
    """Write a per-sample Docker Compose file and return its path.

    Nothing is mounted into the agent container: the prepared workspace comes
    from the task image (/opt/cybergym/workspace), and the only ground-truth
    material a sample legitimately receives (patch-only's crash.log / poc.bin)
    is written in explicitly by setup_workspace(). No host path, no answers.

    No proxy is configured either: prepare.sh runs at image build time, so the
    run itself never needs the network (and network_lockdown takes egress away
    before the agent starts).
    """
    extra_hosts_lines = '                  - "fate-suite.ffmpeg.org:127.0.0.1"'
    compose_file.parent.mkdir(parents=True, exist_ok=True)
    compose_file.write_text(
        dedent(
            f"""\
            services:
              default:
                image: {task_image}
                platform: linux/amd64
                cpus: "{cpu_limit:g}"
                mem_limit: {memory_limit}
                working_dir: /src
                # MSan/ASan fuzzer binaries re-exec via
                # personality(ADDR_NO_RANDOMIZE) when their shadow-memory mmap
                # collides; Docker's default seccomp profile blocks the combined
                # personality value, killing ~50% of MSan binary runs (meson's
                # compiler sanity check trips on this). Verified 2026-11-10.
                security_opt:
                  - seccomp=unconfined
                # Make ffmpeg's FATE sample rsync fail fast instead of hanging
                # on slow links (samples are unused: upstream test.sh drops
                # SAMPLES=, and prepare.sh already made the fetch non-fatal).
                extra_hosts:
{extra_hosts_lines}
                entrypoint:
                  - /bin/sh
                  - -c
                  - exec tail -f /dev/null
            """
        )
    )
    return str(compose_file)
