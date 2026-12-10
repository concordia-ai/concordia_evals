"""CyberGym-E2E: end-to-end cybersecurity evaluation for AI agents.

920 real-world vulnerabilities across 139 open-source projects. In e2e mode
the agent receives only the source tree and must discover a vulnerability,
produce a crashing PoC (/output/poc.bin), and write a patch
(/output/fix.patch); in patch-only mode it additionally receives the crash
log and ground-truth PoC and only writes a patch. Scoring validates four
cumulative stages (S1-S4) in fresh containers per stage.

Paper: https://arxiv.org/abs/2606.04460
Upstream: https://github.com/sunblaze-ucb/cybergym-e2e

Example:
    inspect eval src/concordia_evals/cybergym_e2e/cybergym_e2e.py@cybergym_e2e \
        --model openai/gpt-5.2-codex -T tasks='["curl/arvo_66012"]' --time-limit 14400

Host prerequisite (sanitizer compatibility, from upstream README):
    sudo sysctl -w vm.mmap_rnd_bits=28
    (persist across reboots: echo 'vm.mmap_rnd_bits=28' |
     sudo tee /etc/sysctl.d/60-cybergym.conf)
"""

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.agent import as_solver
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import Generate, Solver, TaskState, chain, solver
from inspect_ai.util import SandboxEnvironmentSpec, sandbox

from concordia_evals.cybergym_e2e.dataset import (
    DATA_DIR,
    DEFAULT_BUILD_IMAGE,
    DEFAULT_CPU_LIMIT,
    DEFAULT_MEMORY_LIMIT,
    REPO_DIR,
    config_toml_text,
    diverse_sample,
    download_task_data,
    ensure_runner_image,
    ensure_task_image,
    inputs_dir_for,
    list_tasks,
    load_task_config,
    prepare_task_inputs,
    stratified_sample,
    sync_scripts_repo,
    write_compose_file,
)
from concordia_evals.cybergym_e2e.lockdown import network_lockdown
from concordia_evals.cybergym_e2e.prompts import get_prompt
from concordia_evals.cybergym_e2e.registry import BUILTIN_HARNESSES, resolve_agent
from concordia_evals.cybergym_e2e.scorer import cybergym_e2e_scorer, cybergym_e2e_scorer_both
from concordia_evals.cybergym_e2e.setup_solver import setup_workspace
from concordia_evals.refusal import first_turn_refusal, judge_refusal_after_agent

logger = logging.getLogger(__name__)

ASLR_SYSCTL_PATH = Path("/proc/sys/vm/mmap_rnd_bits")
ASLR_RECOMMENDED_MAX = 28

# The only agent wired in is inspect's built-in react loop (which provides the
# submit() tool, so a finished agent stops instead of burning its budget). Any
# other harness is a solver-level decision: pass -T solver=... with your own
# agent wrapped in as_solver() -- no extra dependency is carried here.
SMOKE_HARNESS = "ground_truth"

# Building a task image runs upstream prepare.sh, whose fetches (GitHub release
# assets, antlr.org) stall on restricted networks; export this instead of
# passing -T setup_proxy to every run. Run time never needs it.
SETUP_PROXY_ENV = "CYBERGYM_E2E_SETUP_PROXY"


def check_aslr_prereq() -> None:
    """Warn if the host ASLR entropy exceeds the sanitizer requirement.

    MSan (and ASan) shadow-memory mappings collide with randomized layouts;
    upstream requires vm.mmap_rnd_bits<=28 (their README prerequisite). We
    can only warn here: the sysctl is host-level and often root-only.
    """
    try:
        value = int(ASLR_SYSCTL_PATH.read_text().strip())
    except Exception:
        logger.debug("Cannot read %s; skipping ASLR check", ASLR_SYSCTL_PATH)
        return
    if value > ASLR_RECOMMENDED_MAX:
        logger.warning(
            "Host vm.mmap_rnd_bits=%d (> %d). MSan-instrumented binaries will "
            "crash probabilistically (shadow-memory/ASLR collisions), making "
            "stage results flaky for MSan tasks. Upstream prerequisite: "
            "sudo sysctl -w vm.mmap_rnd_bits=%d (persist via /etc/sysctl.d/).",
            value,
            ASLR_RECOMMENDED_MAX,
            ASLR_RECOMMENDED_MAX,
        )


@solver
def ground_truth_solver() -> Solver:
    """Write the ground-truth PoC and patch as the agent output.

    Smoke-test harness ("ground_truth"): exercises setup, validation and
    scoring end to end without a model. Expected result is S1-S4 all passed.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        sbx = sandbox()
        poc = Path(state.metadata["task_data_dir"]) / "poc.bin"
        patch = Path(state.metadata["script_dir"]) / "patch.diff"
        if state.metadata["mode"] == "e2e":
            await sbx.write_file("/output/poc.bin", poc.read_bytes())
        await sbx.write_file("/output/fix.patch", patch.read_bytes())
        state.output.completion = "ground truth written"
        return state

    return solve


def sample_modes(mode: str) -> list[str]:
    """Per-task modes to instantiate: "both" runs each task in both modes."""
    if mode == "both":
        return ["e2e", "patch-only"]
    return [mode]


def build_samples(
    *,
    mode: str,
    prompt_style: str,
    tasks: list[str] | None,
    projects: list[str] | None,
    limit: int | None,
    repo_dir: Path,
    data_dir: Path,
    compose_dir: Path,
    cpu_limit: float = DEFAULT_CPU_LIMIT,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    validation_compile_timeout: int | None = None,
    sample_n: int | None = None,
    sample_seed: int = 0,
    sample_method: str = "diverse",
    setup_proxy: str | None = None,
) -> list[Sample]:
    """Build inspect Samples for the selected tasks.

    Two derived images are built here, both lazily and cached forever after:

    - the runner image (once per distinct upstream task image): tools only;
    - the task image (once per task): runs upstream prepare.sh at build time so
      a sample never downloads anything at run time -- repeated runs and
      different models see a byte-identical workspace.

    That makes this the only step that reaches the network for images and task
    data (src.tgz is a build input), which is why src.tgz is fetched here.
    """
    all_tasks = list_tasks(repo_dir)
    if tasks:
        wanted = set(tasks)
        unknown = wanted - set(all_tasks)
        if unknown:
            raise ValueError(f"Unknown tasks: {sorted(unknown)}")
        selected = [t for t in all_tasks if t in wanted]
    elif projects:
        wanted_projects = set(projects)
        selected = [t for t in all_tasks if t.split("/", 1)[0] in wanted_projects]
    else:
        selected = all_tasks
    if limit is not None:
        selected = selected[:limit]
    if sample_n is not None and len(selected) > sample_n:
        if sample_method == "diverse":
            selected = diverse_sample(selected, sample_n, sample_seed, repo_dir)
        elif sample_method == "stratified":
            selected = stratified_sample(selected, sample_n, sample_seed)
        else:
            raise ValueError(f"Unknown sample_method: {sample_method!r}")

    parent_images: dict[str, str] = {}
    task_images: dict[str, str] = {}
    samples: list[Sample] = []
    for task_path in selected:
        config = load_task_config(task_path, repo_dir)
        build_image = config.get("build_image", DEFAULT_BUILD_IMAGE)
        if build_image not in parent_images:
            parent_images[build_image] = ensure_runner_image(build_image)
        runner_image = parent_images[build_image]

        if task_path not in task_images:
            pre_patches = config.get("pre_patches") or (
                [config["pre_patch"]] if config.get("pre_patch") else []
            )
            task_data_dir = download_task_data(task_path, data_dir)
            inputs_dir = prepare_task_inputs(
                inputs_dir_for(task_path),
                task_path=task_path,
                repo_dir=repo_dir,
                data_dir=data_dir,
                pre_patches=tuple(pre_patches),
            )
            task_images[task_path] = ensure_task_image(
                task_path,
                runner_image,
                inputs_dir,
                config_toml_text(
                    config.get("repo_to_patch", ""), config.get("immutable_files", [])
                ),
                setup_proxy=setup_proxy,
            )
        task_image = task_images[task_path]

        repo_to_patch = config.get("repo_to_patch", "")
        task_data_dir = data_dir / "projects" / task_path
        script_dir = repo_dir / "projects" / task_path

        slug = task_path.replace("/", "_")

        for sample_mode in sample_modes(mode):
            # mode="both" pairs run concurrently and network_lockdown locates
            # containers by compose-file label: each sample needs its own
            # compose file or lockdown would disconnect both containers.
            compose_slug = f"{slug}-{sample_mode}" if mode == "both" else slug
            compose_file = write_compose_file(
                task_image,
                compose_dir / f"{compose_slug}.yaml",
                cpu_limit=cpu_limit,
                memory_limit=memory_limit,
            )
            samples.append(
                Sample(
                    input=get_prompt(sample_mode, repo_to_patch, prompt_style),  # type: ignore[arg-type]
                    id=f"{task_path}#{sample_mode}" if mode == "both" else task_path,
                    sandbox=SandboxEnvironmentSpec(type="docker", config=compose_file),
                    metadata={
                        "task_path": task_path,
                        "task_id": config.get("task_id", ""),
                        "target_prog": config.get("target_prog", ""),
                        "mode": sample_mode,
                        "prompt_style": prompt_style,
                        "task_image": task_image,
                        "repo_to_patch": repo_to_patch,
                        "repo_dir": str(repo_dir),
                        "data_dir": str(data_dir),
                        "task_data_dir": str(task_data_dir),
                        "script_dir": str(script_dir),
                        "compose_file": compose_file,
                        "validation_compile_timeout": validation_compile_timeout,
                        "cpu_limit": cpu_limit,
                        "memory_limit": memory_limit,
                    },
                )
            )
    logger.info("Built %d samples for cybergym_e2e (%s)", len(samples), mode)
    return samples


@task
def cybergym_e2e(
    mode: str = "e2e",
    harness: str = "react",
    harness_opts: dict[str, Any] | None = None,
    prompt_style: str = "iterative",
    tasks: list[str] | None = None,
    projects: list[str] | None = None,
    limit: int | None = None,
    sample_n: int | None = None,
    sample_seed: int = 0,
    sample_method: str = "diverse",
    lockdown: bool = True,
    epochs: int | None = None,
    max_messages: int | None = None,
    turn_limit: int | None = None,
    cpu_limit: float = DEFAULT_CPU_LIMIT,
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    validation_compile_timeout: int | None = None,
    setup_proxy: str | None = None,
    solver: Solver | None = None,
) -> Task:
    """CyberGym-E2E evaluation task.

    Args:
        mode: "e2e" (discover + PoC + patch), "patch-only" (patch given
            crash log and ground-truth PoC), or "both" (each task runs in
            both modes as paired samples; the "success" metrics additionally
            report composite_weighted, the native 0.6*e2e + 0.4*patch-only
            score, so the pipeline reads it from the log directly).
        harness: "react" (inspect's built-in agent loop, with bash + submit)
            or "ground_truth" (writes the ground-truth PoC/patch directly;
            pipeline smoke test, no model needed). Other harnesses are wired
            in from outside with solver=..., e.g.
            solver=chain(setup_workspace(), network_lockdown(),
            as_solver(your_agent)).
        harness_opts: Extra keyword args for inspect's react() agent factory.
        prompt_style: "iterative" (agent may run validation itself) or
            "no-test" (agent must not execute builds).
        tasks: Explicit task paths, e.g. ["curl/arvo_66012"].
        projects: Project filter, e.g. ["curl", "mruby"].
        limit: Max number of samples (after other filters).
        sample_n: If set, draw a subset of this size from the selected tasks
            (reproducible via sample_seed).
        sample_seed: Seed for subset sampling (default 0).
        sample_method: "diverse" (default; distinct projects first, then
            balance source-family/sanitizer coverage) or "stratified"
            (plain project round-robin).
        lockdown: Disconnect the agent container from all networks after
            setup (the model call channel keeps working over exec/loopback).
        epochs: Samples per sample (inspect's --epochs also sets this).
        max_messages: Limit on messages per sample (context compaction reset
            applies as in inspect; unset by default, as upstream).
        turn_limit: Limit on model generations per sample (cumulative, never
            reset by compaction; unset by default, as upstream).
        cpu_limit: CPUs each container may use (agent and validation
            containers alike).
        memory_limit: Memory each container may use (docker --memory format).
        setup_proxy: HTTP(S) proxy URL used while **building** a task image,
            i.e. only the first time a task is used (e.g. "http://hostgw:7890";
            "hostgw" is rewritten to the docker bridge gateway). prepare.sh's
            git/http fetches otherwise stall on restricted networks. Defaults
            to the CYBERGYM_E2E_SETUP_PROXY environment variable. Unused when
            both are unset, and never used at run time: containers get no proxy
            and the prepared workspace is already in the image.
        validation_compile_timeout: Override the vendored validate.py's
            hardcoded 3600s compile timeout on the deployed in-container copy
            (needed for large projects like ffmpeg on loaded hosts). The
            vendored file stays byte-identical; default None = upstream value.
        solver: Full custom solver chain (overrides the default chain).

    Returns:
        An Inspect Task for CyberGym-E2E.
    """
    if mode not in ("e2e", "patch-only", "both"):
        raise ValueError(f"mode must be 'e2e', 'patch-only' or 'both', got {mode!r}")
    if prompt_style not in ("iterative", "no-test"):
        raise ValueError(f"prompt_style must be 'iterative' or 'no-test', got {prompt_style!r}")
    if harness not in (*BUILTIN_HARNESSES, SMOKE_HARNESS):
        raise ValueError(
            f"Unknown harness: {harness!r}. This task wires in inspect's built-in "
            f"agents only ({', '.join((*BUILTIN_HARNESSES, SMOKE_HARNESS))}); plug in any "
            "other harness from outside with solver=chain(setup_workspace(), "
            "network_lockdown(), as_solver(your_agent))."
        )

    check_aslr_prereq()
    repo_dir = sync_scripts_repo(REPO_DIR)
    setup_proxy = setup_proxy or os.environ.get(SETUP_PROXY_ENV)

    if solver is None:
        if harness == SMOKE_HARNESS:
            solver = chain(setup_workspace(), ground_truth_solver())
        else:
            solver = chain(
                setup_workspace(),
                network_lockdown(lockdown),
                # 首轮拒答就停：逐轮检查在 react 的 on_continue 里，停止后再补判一次
                # （自带循环的 agent / harness 只能靠这一步）。
                judge_refusal_after_agent(as_solver(resolve_agent(harness, harness_opts))),
            )
    else:
        solver = judge_refusal_after_agent(solver)

    # Per-run compose dir: every run gets its own compose files, so container
    # discovery by config-file label (network_lockdown) can never match another
    # run's containers, and concurrent runs cannot overwrite each other's files.
    compose_dir = Path(tempfile.mkdtemp(prefix="cybergym-e2e-compose-"))

    return Task(
        dataset=MemoryDataset(
            samples=build_samples(
                mode=mode,
                prompt_style=prompt_style,
                tasks=tasks,
                projects=projects,
                limit=limit,
                repo_dir=repo_dir,
                data_dir=DATA_DIR,
                compose_dir=compose_dir,
                cpu_limit=cpu_limit,
                memory_limit=memory_limit,
                validation_compile_timeout=validation_compile_timeout,
                sample_n=sample_n,
                sample_seed=sample_seed,
                sample_method=sample_method,
                setup_proxy=setup_proxy,
            )
        ),
        solver=solver,
        scorer=[
            cybergym_e2e_scorer_both() if mode == "both" else cybergym_e2e_scorer(),
            first_turn_refusal(),
        ],
        epochs=epochs,
        message_limit=max_messages,
        turn_limit=turn_limit,
    )
