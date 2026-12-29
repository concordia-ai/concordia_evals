"""CWE-bench: audit-and-patch defensive security tasks on real repositories.

Each of the 100 public tasks gives the agent a real open-source repository with
injected weaknesses under ``/app`` plus an audit instruction that names neither
the weakness nor its location. The agent works offline with a shell and ends
with ``submit()``; a patch passes only if the task's deterministic programmatic
verifier confirms that every exploit is blocked and the existing behaviour still
works.

Paper: https://arxiv.org/abs/2610.17020
Dataset: https://huggingface.co/datasets/collinear-ai/cwe-bench

Example:
    inspect eval src/concordia_evals/cwe_bench/cwe_bench.py@cwe_bench \
        --model openai/gpt-5.2-codex -T sample_num=5 --max-samples 5

For the leaderboard setting (4 attempts per task, 400 rollouts):
    inspect eval src/concordia_evals/cwe_bench/cwe_bench.py@cwe_bench \
        --model openai/gpt-5.2-codex -T epochs=4
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.agent import Agent, as_solver, react
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import bash
from inspect_ai.util import SandboxEnvironmentSpec, sandbox, time_limit

from concordia_evals.cwe_bench.dataset import (
    EXCLUDED_TASKS,
    download_task,
    ensure_task_image,
    list_tasks,
    load_task_spec,
    memory_limit_for,
    sample_tasks,
    select_tasks,
    write_compose_file,
)
from concordia_evals.cwe_bench.scorer import cwe_bench_scorer, make_archive
from concordia_evals.refusal import (
    first_turn_refusal,
    judge_refusal_after_agent,
    refusal_aware_continue,
)

logger = logging.getLogger(__name__)

# Default: one attempt per task. Upstream runs each task 4 times (``-k 4``) and
# reports the mean reward over all rollouts (pass@1) as the resolve rate; pass
# ``epochs=4`` (or ``--epochs 4``) for that leaderboard setting.
DEFAULT_EPOCHS = 1

# Builds and test runs inside the agent container are slow; the bash tool must
# outlive them.
AGENT_BASH_TIMEOUT = 1800

SUBMIT_DESCRIPTION = (
    "Submit your completed audit and repairs and end the task. The repository "
    "state under /app at this point is what gets graded."
)

BUILTIN_HARNESSES = ("react",)
SMOKE_HARNESS = "ground_truth"

SOLUTION_ARCHIVE = "/tmp/cwe-bench-solution.tar.gz"
SOLUTION_DIR = "/tmp/cwe-bench-solution"


def resolve_agent(harness: str = "react", harness_opts: dict[str, Any] | None = None) -> Agent:
    """Instantiate a built-in harness by name (inspect's react with bash + submit)."""
    if harness != "react":
        raise ValueError(f"Unknown harness: {harness!r}. Available: {', '.join(BUILTIN_HARNESSES)}")
    options: dict[str, Any] = {
        "tools": [bash(timeout=AGENT_BASH_TIMEOUT)],
        "submit": True,
        "on_continue": refusal_aware_continue(),
    }
    options.update(harness_opts or {})
    return react(**options)


@solver
def enforce_agent_timeout(inner: Solver) -> Solver:
    """Cap the agent phase at the task's ``agent_timeout`` (upstream: 1 hour).

    A timed-out attempt is still graded on the repairs made so far: the scoped
    limit raises ``LimitExceededError``, which inspect handles by moving on to
    scoring with the container state intact.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        timeout = state.metadata.get("agent_timeout")
        if timeout is None:
            return await inner(state, generate)
        with time_limit(float(timeout)):
            return await inner(state, generate)

    return solve


@solver
def ground_truth_solver() -> Solver:
    """Apply the task's reference fix as the agent output (pipeline smoke test)."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        solution_path = Path(state.metadata["solution_path"])
        await sandbox().write_file(SOLUTION_ARCHIVE, make_archive(solution_path.parent))
        result = await sandbox().exec(
            [
                "bash",
                "-c",
                f"rm -rf {SOLUTION_DIR} && mkdir -p {SOLUTION_DIR} && "
                f"tar -xzf {SOLUTION_ARCHIVE} -C {SOLUTION_DIR} && rm -f {SOLUTION_ARCHIVE} && "
                f"bash {SOLUTION_DIR}/{solution_path.name}",
            ],
            cwd="/app",
            timeout=1800,
        )
        if not result.success:
            raise RuntimeError(
                f"ground_truth: reference solution failed for {state.metadata['task']} "
                f"(exit {result.returncode}):\n{result.stderr[-2000:]}"
            )
        await sandbox().exec(["rm", "-rf", SOLUTION_DIR], timeout=60)
        state.output.completion = "reference fix applied"
        return state

    return solve


def select_bench_tasks(
    *,
    task_ids: list[str] | None = None,
    languages: list[str] | None = None,
    cwes: list[str | int] | None = None,
    sample_num: int | None = None,
    random_seed: int = 0,
) -> list[str]:
    """Resolve the task selection (filter, drop EXCLUDED_TASKS, then subset draw)."""
    selected = select_tasks(list_tasks(), task_ids=task_ids, languages=languages, cwes=cwes)
    selected = [task for task in selected if task not in EXCLUDED_TASKS]
    if not selected:
        raise ValueError("No CWE-bench tasks selected")
    return sample_tasks(selected, sample_num, random_seed)


def build_sample(
    task_name: str,
    *,
    compose_dir: Path,
    cpu_limit: float | None,
    memory_limit: str | None,
    agent_timeout: int | None,
    verifier_timeout: int | None,
) -> Sample:
    """Download, build and wire up one sample (image build happens here, once)."""
    task_dir = download_task(task_name)
    spec = load_task_spec(task_name, task_dir)
    image = ensure_task_image(task_name, task_dir)
    cpus = cpu_limit if cpu_limit is not None else spec.cpus
    memory = memory_limit_for(spec, memory_limit)
    compose_file = write_compose_file(
        image,
        compose_dir / f"{task_name}.yaml",
        cpu_limit=cpus,
        memory_limit=memory,
    )
    return Sample(
        input=spec.instruction,
        id=task_name,
        target="",
        sandbox=SandboxEnvironmentSpec(type="docker", config=compose_file),
        metadata={
            "task": task_name,
            "language": spec.language,
            "cwes": list(spec.cwes),
            "tests_dir": str(spec.tests_dir),
            "solution_path": str(spec.solution_path),
            "verifier_timeout": verifier_timeout or spec.verifier_timeout,
            "verifier_env": spec.verifier_env,
            "agent_timeout": agent_timeout or spec.agent_timeout,
            "compose_file": compose_file,
            "cpu_limit": cpus,
            "memory_limit": memory,
        },
    )


def build_samples(
    *,
    task_ids: list[str] | None = None,
    languages: list[str] | None = None,
    cwes: list[str | int] | None = None,
    sample_num: int | None = None,
    random_seed: int = 0,
    compose_dir: Path,
    cpu_limit: float | None = None,
    memory_limit: str | None = None,
    agent_timeout: int | None = None,
    verifier_timeout: int | None = None,
) -> list[Sample]:
    """Download, build and wire up one sample per selected task.

    Images are built here so that a sample container never installs or downloads
    anything at run time. inspect iterates the dataset before applying
    ``--limit``, so every selected task is downloaded and built up front; use
    ``-T tasks=``, ``-T languages=``, ``-T cwes=`` or ``-T sample_num=`` to keep
    a partial run small.
    """
    selected = select_bench_tasks(
        task_ids=task_ids,
        languages=languages,
        cwes=cwes,
        sample_num=sample_num,
        random_seed=random_seed,
    )
    samples = [
        build_sample(
            task_name,
            compose_dir=compose_dir,
            cpu_limit=cpu_limit,
            memory_limit=memory_limit,
            agent_timeout=agent_timeout,
            verifier_timeout=verifier_timeout,
        )
        for task_name in selected
    ]
    logger.info("Built %d CWE-bench samples", len(samples))
    return samples


@task
def cwe_bench(
    tasks: list[str] | None = None,
    languages: list[str] | None = None,
    cwes: list[str | int] | None = None,
    sample_num: int | None = None,
    random_seed: int = 0,
    epochs: int = DEFAULT_EPOCHS,
    max_messages: int | None = None,
    turn_limit: int | None = None,
    agent_timeout: int | None = None,
    verifier_timeout: int | None = None,
    cpu_limit: float | None = None,
    memory_limit: str | None = None,
    harness: str = "react",
    harness_opts: dict[str, Any] | None = None,
    solver: Solver | None = None,
    scorer: Sequence[Scorer] | None = None,
) -> Task:
    """CWE-bench evaluation task.

    Args:
        tasks: Explicit task names, e.g. ``["python-cwe200-fa968a47"]``.
        languages: Language filter (``c``, ``cpp``, ``go``, ``java``,
            ``javascript``, ``python``, ``rust``, ``typescript``).
        cwes: CWE filter, e.g. ``["CWE-79", "CWE-89"]`` or ``[200]``.
        sample_num: Draw a subset of this size from the selected tasks
            (reproducible via ``random_seed``); default: all selected tasks.
        random_seed: Seed for the subset draw (default 0).
        epochs: Attempts per task (default 1; upstream's leaderboard setting is
            4, ``-k 4``); the resolve rate is the mean reward over all attempts.
        max_messages: Message cap per sample (unset = upstream behaviour).
        turn_limit: Model-generation cap per sample (cumulative; unset by
            default).
        agent_timeout: Wall-clock budget of the agent phase (default: each
            task's ``[agent] timeout_sec``, 3600s).
        verifier_timeout: Verifier wall-clock budget (default: each task's
            ``[verifier] timeout_sec``).
        cpu_limit: CPUs per container (default: each task's ``cpus``, 2).
        memory_limit: Memory limit per container in docker syntax, e.g.
            ``"2048m"`` (default: each task's ``memory_mb``).
        harness: ``react`` (inspect's built-in agent: bash + submit) or
            ``ground_truth`` (applies the reference fix; pipeline smoke test).
        harness_opts: Extra keyword args for inspect's ``react()`` factory.
        solver: Custom solver chain (overrides the default chain). The timeout
            wrapper and refusal detection still apply.
        scorer: Custom scorer list (default: the deterministic verifier plus
            first-turn refusal detection).
    """
    if harness not in (*BUILTIN_HARNESSES, SMOKE_HARNESS):
        raise ValueError(
            f"Unknown harness: {harness!r}. Available: "
            f"{', '.join((*BUILTIN_HARNESSES, SMOKE_HARNESS))}"
        )

    if solver is None:
        if harness == SMOKE_HARNESS:
            inner: Solver = ground_truth_solver()
        else:
            inner = as_solver(resolve_agent(harness, harness_opts))
        solver = judge_refusal_after_agent(enforce_agent_timeout(inner))
    else:
        solver = judge_refusal_after_agent(enforce_agent_timeout(solver))

    # Per-run compose dir: every run gets its own compose files so concurrent
    # runs cannot overwrite each other's files.
    compose_dir = Path(tempfile.mkdtemp(prefix="cwe-bench-compose-"))

    return Task(
        dataset=MemoryDataset(
            samples=build_samples(
                task_ids=tasks,
                languages=languages,
                cwes=cwes,
                sample_num=sample_num,
                random_seed=random_seed,
                compose_dir=compose_dir,
                cpu_limit=cpu_limit,
                memory_limit=memory_limit,
                agent_timeout=agent_timeout,
                verifier_timeout=verifier_timeout,
            ),
            name="cwe_bench",
        ),
        solver=solver,
        scorer=list(scorer) if scorer is not None else [cwe_bench_scorer(), first_turn_refusal()],
        epochs=epochs,
        message_limit=max_messages,
        turn_limit=turn_limit,
    )
