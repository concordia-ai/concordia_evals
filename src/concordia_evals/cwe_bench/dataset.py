"""Dataset access and Docker image builds for CWE-bench.

CWE-bench ships 100 public audit-and-patch tasks as Harbor task directories on
Hugging Face: each task carries the audit instruction, a Dockerfile + repo
tarball that builds the vulnerable codebase under ``/app``, a deterministic
programmatic verifier and a reference solution.

Everything stays at the pinned dataset revision; only the per-task files of the
tasks a run actually selects are downloaded, cached under the platform user
cache dir:

1. ``repo/`` -- the Hugging Face snapshot (``tasks/<task>/...``).
2. ``build/<task>/`` -- the Docker build context: the task's ``environment/``
   files plus the Dockerfile rendered by :func:`render_dockerfile` (domestic
   mirrors, base image pinned by digest).
3. ``concordia-evals/cwe-bench:<task>`` -- the image built from that context.
   The tag is fixed per task (so a rebuilt image overwrites the old one) and
   carries the recipe digest in a label, so an unchanged task never rebuilds.

Task images are built the first time a task is used (that build is the only
step that reaches the network); containers themselves run with no network at
all (``network_mode: none`` in the per-sample compose file).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tomllib
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent
from urllib.parse import urlsplit

from filelock import FileLock
from platformdirs import user_cache_dir

logger = logging.getLogger(__name__)

CACHE_DIR = Path(user_cache_dir("concordia-evals")) / "cwe-bench"
REPO_DIR = CACHE_DIR / "repo"
META_DIR = CACHE_DIR / "meta"
BUILD_DIR = CACHE_DIR / "build"
LOCKS_DIR = CACHE_DIR / "locks"

HF_REPO_ID = "collinear-ai/cwe-bench"
# Dataset revision (main): registry.json here pins version 2.0.1 (the verifier
# fixes the public release runs) to commit d80ebe1; the task files are identical
# in both commits.
HF_REVISION = "c72f8647f649aca1a00a7ec61c097202fb95d517"
REGISTRY_VERSION = "2.0.1"

# Every task Dockerfile is FROM ghcr.io/collinear-ai/cybersec-base-public:v0.0.3.
# Pinned by digest so the toolchain of every task image is reproducible.
UPSTREAM_BASE_IMAGE = "ghcr.io/collinear-ai/cybersec-base-public:v0.0.3"
PINNED_BASE_IMAGE = (
    "ghcr.io/collinear-ai/cybersec-base-public"
    "@sha256:7897fd3295e52674c9ab30c3afab78c73a542f2708921e7120233b1f115e135a"
)

IMAGE_REPO = "concordia-evals/cwe-bench"
RECIPE_LABEL = "concordia.recipe"

# Domestic mirrors used only while building a task image (dependency bake).
# The images themselves are offline at run time.
APT_MIRROR = "http://mirrors.aliyun.com"
PYPI_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
NPM_REGISTRY = "https://registry.npmmirror.com"
GO_PROXY = "https://goproxy.cn,direct"
GO_SUM_DB = "sum.golang.google.cn"
MAVEN_MIRROR = "https://maven.aliyun.com/repository/public"

TASK_DATA_DISK_BYTES = 2 * 1024**3
IMAGE_DISK_BYTES = 4 * 1024**3
BUILD_TIMEOUT = 3600

TASK_NAME_RE = re.compile(r"^(?P<language>[a-z]+)-cwe(?P<cwe>\d+)-")

# Tasks filtered out of the default selection because their verifier voids on the
# pristine tree as well in this port's offline, 2 CPU / 2 GB container (reported
# as infra_error instead of scoring the model):
# - typescript-cwe306-43fe6624: `next build` fetches Google Fonts at grade time;
#   upstream's verifier runs with network (`[verifier] network_mode = "public"`),
#   ours runs offline (`network_mode: none`).
# - go-cwe295-558d2730: the cold `go build` of the kuma client packages exceeds
#   the verifier's internal 900s build timeout.
# - javascript-cwe598-eb8d2633-hardened-v1: its npm dependency
#   `@buttress/snippets@1.0.0-35` is missing from the npmmirror build mirror
#   (404), so `node_modules` is never baked and the verifier voids with
#   "typescript is not installed in the image".
EXCLUDED_TASKS = (
    "typescript-cwe306-43fe6624",
    "go-cwe295-558d2730",
    "javascript-cwe598-eb8d2633-hardened-v1",
)


@dataclass(frozen=True)
class TaskSpec:
    """One CWE-bench task, parsed from its ``task.toml`` and ``instruction.md``."""

    task: str
    language: str
    cwes: tuple[str, ...]
    instruction: str
    cpus: float
    memory_mb: int
    agent_timeout: int
    verifier_timeout: int
    verifier_env: dict[str, str]
    tests_dir: Path
    solution_path: Path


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
            "请先清理或扩容磁盘后再运行。"
        )


def _docker(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False
    )


def task_language(task: str) -> str:
    """Language encoded in a task name (``<language>-cwe<N>-<id>``)."""
    match = TASK_NAME_RE.match(task)
    if not match:
        raise ValueError(f"Unrecognised CWE-bench task name: {task!r}")
    return match.group("language")


def task_cwe(task: str) -> str:
    """CWE id encoded in a task name (``CWE-<N>``)."""
    match = TASK_NAME_RE.match(task)
    if not match:
        raise ValueError(f"Unrecognised CWE-bench task name: {task!r}")
    return f"CWE-{match.group('cwe')}"


def list_tasks() -> list[str]:
    """All public task names, from the pinned ``registry.json``."""
    from huggingface_hub import hf_hub_download

    registry = META_DIR / "registry.json"
    marker = META_DIR / f"registry-{REGISTRY_VERSION}.marker"
    with _lock("registry"):
        if not (
            registry.exists() and marker.exists() and marker.read_text().strip() == HF_REVISION
        ):
            hf_hub_download(
                repo_id=HF_REPO_ID,
                filename="registry.json",
                repo_type="dataset",
                revision=HF_REVISION,
                local_dir=str(META_DIR),
            )
            marker.write_text(HF_REVISION + "\n")
    entries = json.loads(registry.read_text())
    for entry in entries:
        if entry["version"] == REGISTRY_VERSION:
            return sorted(task["name"] for task in entry["tasks"])
    raise RuntimeError(
        f"CWE-bench registry at {HF_REVISION} has no version {REGISTRY_VERSION!r}: "
        f"{[entry['version'] for entry in entries]}"
    )


def download_task(task: str) -> Path:
    """Download (once) all files of one task and return its cached directory."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import GatedRepoError

    target = REPO_DIR / "tasks" / task
    marker = target / ".download-complete"
    with _lock(f"task-{task}"):
        if (
            marker.exists()
            and marker.read_text().strip() == HF_REVISION
            and (target / "task.toml").exists()
        ):
            return target
        _ensure_free_disk(REPO_DIR, TASK_DATA_DISK_BYTES, f"cwe-bench 任务 {task} 的数据")
        try:
            snapshot_download(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                revision=HF_REVISION,
                allow_patterns=[f"tasks/{task}/**"],
                local_dir=str(REPO_DIR),
            )
        except GatedRepoError as err:
            raise RuntimeError(
                f"{HF_REPO_ID} 是 gated 数据集：请先在 "
                f"https://huggingface.co/datasets/{HF_REPO_ID} 接受访问条件，"
                "并设置可读该仓库的 HF_TOKEN（国内网络可同时设置 "
                "HF_ENDPOINT=https://hf-mirror.com）。"
            ) from err
        if not (target / "task.toml").exists():
            raise RuntimeError(f"下载 {task} 后缺少 task.toml（revision {HF_REVISION}）：{target}")
        marker.write_text(HF_REVISION + "\n")
    return target


def load_task_spec(task: str, task_dir: Path) -> TaskSpec:
    """Read the task metadata, instruction and verifier settings."""
    meta = tomllib.loads((task_dir / "task.toml").read_text())
    verifier_env = {str(k): str(v) for k, v in (meta["verifier"].get("env") or {}).items()}
    return TaskSpec(
        task=task,
        language=str(meta["metadata"]["language"]),
        cwes=tuple(str(cwe) for cwe in meta["metadata"]["cwe"]),
        instruction=(task_dir / "instruction.md").read_text(),
        cpus=float(meta["environment"]["cpus"]),
        memory_mb=int(meta["environment"]["memory_mb"]),
        agent_timeout=int(meta["agent"]["timeout_sec"]),
        verifier_timeout=int(meta["verifier"]["timeout_sec"]),
        verifier_env=verifier_env,
        tests_dir=task_dir / "tests",
        solution_path=task_dir / "solution" / "solve.sh",
    )


def _normalise_cwe(cwe: str | int) -> int:
    return int(str(cwe).upper().removeprefix("CWE-"))


def select_tasks(
    all_tasks: Iterable[str],
    *,
    task_ids: list[str] | None = None,
    languages: list[str] | None = None,
    cwes: list[str | int] | None = None,
) -> list[str]:
    """Filter the task list by name, language and CWE."""
    tasks = list(all_tasks)
    if task_ids:
        unknown = sorted(set(task_ids) - set(tasks))
        if unknown:
            raise ValueError(f"Unknown CWE-bench tasks: {unknown}")
        tasks = [task for task in tasks if task in set(task_ids)]
    if languages:
        wanted = {language.lower() for language in languages}
        tasks = [task for task in tasks if task_language(task) in wanted]
    if cwes:
        wanted_cwes = {_normalise_cwe(cwe) for cwe in cwes}
        tasks = [task for task in tasks if _normalise_cwe(task_cwe(task)) in wanted_cwes]
    return tasks


def sample_tasks(tasks: list[str], sample_num: int | None, random_seed: int) -> list[str]:
    """Deterministically draw ``sample_num`` tasks by stable per-task priority.

    Each task gets a fixed priority from ``sha256(random_seed:task)``. Excluding a
    task only drops that task and promotes the next one in priority order; the
    rest of the subset does not change.
    """
    if sample_num is None or sample_num >= len(tasks):
        return tasks
    if sample_num <= 0:
        raise ValueError(f"sample_num must be positive (got {sample_num})")
    ranked = sorted(
        tasks,
        key=lambda task: (hashlib.sha256(f"{random_seed}:{task}".encode()).digest(), task),
    )
    return sorted(ranked[:sample_num])


def _mirror_env_line() -> str:
    pypi_host = urlsplit(PYPI_INDEX).hostname or ""
    return (
        f"ENV PIP_INDEX_URL={PYPI_INDEX} PIP_TRUSTED_HOST={pypi_host} "
        f"NPM_CONFIG_REGISTRY={NPM_REGISTRY} GOPROXY={GO_PROXY} GOSUMDB={GO_SUM_DB}\n"
    )


def _mirror_step() -> str:
    maven_settings = (
        "<settings><mirrors><mirror><id>aliyun</id><mirrorOf>central</mirrorOf>"
        f"<url>{MAVEN_MIRROR}</url></mirror></mirrors></settings>"
    )
    return dedent(
        f"""\
        # Added by concordia_evals.cwe_bench: point the build at domestic mirrors so the
        # dependency bake does not depend on foreign hosts; run time has no network.
        RUN set -eux; \\
            for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \\
                [ -f "$f" ] || continue; \\
                sed -i -E \\
                    -e 's#https?://(deb|ftp)\\.debian\\.org#{APT_MIRROR}#g' \\
                    -e 's#https?://security\\.debian\\.org#{APT_MIRROR}#g' \\
                    "$f"; \\
            done; \\
            mkdir -p /root/.m2; \\
            printf '%s' '{maven_settings}' > /root/.m2/settings.xml
        """
    )


def render_dockerfile(upstream: str) -> str:
    """Rewrite a task Dockerfile for offline-faithful, mirror-backed builds.

    - base image pinned by digest;
    - Debian URLs rewritten to the mirror (task Dockerfiles also write their own
      ``sources.list.d`` entries, so the text is rewritten too);
    - a layer right after ``FROM`` that adds the mirror environment (apt, pip,
      npm, Go, Maven) for the dependency bake. Cargo is left on the default
      crates.io source: some task verifiers copy the baked cargo registry into a
      scratch ``CARGO_HOME`` and build offline, which needs the default source
      name/layout.
    """
    text = upstream.replace(UPSTREAM_BASE_IMAGE, PINNED_BASE_IMAGE)
    text = re.sub(r"https?://deb\.debian\.org", APT_MIRROR, text)
    text = re.sub(r"https?://security\.debian\.org", APT_MIRROR, text)

    lines = text.splitlines(keepends=True)
    from_index = next((index for index, line in enumerate(lines) if line.startswith("FROM ")), None)
    if from_index is None:
        raise ValueError("Task Dockerfile has no FROM line")
    injected = _mirror_env_line() + _mirror_step()
    lines.insert(from_index + 1, injected)
    return "".join(lines)


def _recipe(task: str, task_dir: Path) -> tuple[str, str]:
    """Content digest of everything a task image is built from, plus the Dockerfile."""
    environment = task_dir / "environment"
    rendered = render_dockerfile((environment / "Dockerfile").read_text())
    digest = hashlib.sha256(f"{HF_REVISION}\n{task}\n{rendered}\n".encode())
    for path in sorted(p for p in environment.rglob("*") if p.is_file()):
        if path.name == "Dockerfile":
            continue
        digest.update(f"{path.relative_to(environment)}\n{path.stat().st_size}\n".encode())
    return digest.hexdigest(), rendered


def image_recipe(image: str) -> str | None:
    """Digest of the recipe that built an image, None when absent or unlabelled."""
    inspected = _docker(
        ["image", "inspect", "--format", f'{{{{index .Config.Labels "{RECIPE_LABEL}"}}}}', image]
    )
    value = inspected.stdout.strip()
    if inspected.returncode != 0 or value in ("", "<no value>"):
        return None
    return value


def _docker_root() -> Path:
    info = _docker(["info", "--format", "{{.DockerRootDir}}"])
    return Path(info.stdout.strip() or "/var/lib/docker")


def task_image_name(task: str) -> str:
    """Fixed per-task image tag; a rebuild overwrites the old image."""
    return f"{IMAGE_REPO}:{task}"


def prepare_build_context(task: str, task_dir: Path, dockerfile: str) -> Path:
    """Install the task's ``environment/`` files plus our Dockerfile as the build context."""
    environment = task_dir / "environment"
    context = BUILD_DIR / task
    if context.exists():
        shutil.rmtree(context)
    context.mkdir(parents=True)
    for source in sorted(p for p in environment.rglob("*") if p.is_file()):
        if source.name == "Dockerfile":
            continue
        destination = context / source.relative_to(environment)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)
    (context / "Dockerfile").write_text(dockerfile)
    return context


def ensure_task_image(task: str, task_dir: Path) -> str:
    """Build (once) the Docker image of one task and return its tag."""
    tag = task_image_name(task)
    recipe, dockerfile = _recipe(task, task_dir)
    with _lock(f"image-{task}"):
        if image_recipe(tag) == recipe:
            return tag
        logger.info("Building CWE-bench task image %s ...", tag)
        _ensure_free_disk(_docker_root(), IMAGE_DISK_BYTES, f"构建 CWE-bench 任务镜像 {tag}")
        context = prepare_build_context(task, task_dir, dockerfile)
        built = _docker(
            [
                "build",
                "--file",
                str(context / "Dockerfile"),
                "--label",
                f"{RECIPE_LABEL}={recipe}",
                "--tag",
                tag,
                str(context),
            ],
            timeout=BUILD_TIMEOUT,
        )
        if built.returncode != 0:
            raise RuntimeError(
                f"Failed to build CWE-bench task image {tag}:\n{built.stderr.strip()[-4000:]}"
            )
    return tag


def write_compose_file(
    image: str,
    compose_file: Path,
    *,
    cpu_limit: float,
    memory_limit: str,
) -> str:
    """Write the per-sample compose file and return its path.

    The agent container runs with no network at all (the model API is reached
    from the host process over ``docker exec``), is capped in CPU/memory, and
    mounts nothing from the host.
    """
    compose_file.parent.mkdir(parents=True, exist_ok=True)
    compose_file.write_text(
        dedent(
            f"""\
            services:
              default:
                image: {image}
                platform: linux/amd64
                cpus: "{cpu_limit:g}"
                mem_limit: {memory_limit}
                working_dir: /app
                network_mode: none
                # Reap orphaned grandchildren: the verifier drops privileges to
                # uid nobody for the candidate and then asserts no such process
                # survives; without an init reaper those zombies stay listed
                # until the container exits, making every trial void.
                init: true
                entrypoint:
                  - /bin/sh
                  - -c
                  - exec tail -f /dev/null
            """
        )
    )
    return str(compose_file)


def memory_limit_for(spec: TaskSpec, override: str | None) -> str:
    """Compose memory limit: explicit override, else the task's ``memory_mb``."""
    return override if override is not None else f"{spec.memory_mb}m"
