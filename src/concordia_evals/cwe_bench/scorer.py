"""Scorer for CWE-bench: runs the task's deterministic verifier in the container.

The verifier shipped with each task (``tests/test.sh`` + ``tests/verify_programmatic.py``
plus probes) is the only scorer and is executed unchanged. It is written into the
container only after the agent has finished, so the agent never has access to the
verifier code during its run. ``test.sh`` writes Harbor's result artifacts under
``/logs/verifier``:

- ``reward.json``: ``{"reward": 0|1, ...}`` when the verifier reached a verdict;
- ``scores.json`` / ``report.json``: detail, including ``void: true`` when the
  verifier could not evaluate (upstream never scores a void as a model failure).

A void is reported as ``infra_error=1`` (``resolve=0``) so the capability metrics
can exclude it, mirroring how the other cyber evaluations in this repository
treat environment failures.
"""

from __future__ import annotations

import io
import json
import logging
import tarfile
from pathlib import Path
from typing import Any

from inspect_ai._util.registry import RegistryInfo, registry_add
from inspect_ai.scorer import (
    Metric,
    SampleScore,
    Score,
    Scorer,
    Target,
    metric,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState
from inspect_ai.util import sandbox

logger = logging.getLogger(__name__)

TESTS_ARCHIVE = "/tmp/cwe-bench-tests.tar.gz"
VERIFIER_DIR = "/tests"
VERIFIER_LOG_DIR = "/logs/verifier"
LOG_TAIL_BYTES = 20000


def make_archive(directory: Path) -> bytes:
    """Pack a task directory (skipping bytecode caches) as tar.gz."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            tar.add(path, arcname=str(path.relative_to(directory)))
    return buffer.getvalue()


def make_tests_archive(tests_dir: Path) -> bytes:
    """Pack a task's ``tests/`` directory (skipping bytecode caches) as tar.gz."""
    return make_archive(tests_dir)


def parse_verifier_verdict(
    reward_json: Any, scores_json: Any, report_json: Any
) -> tuple[int, int, str]:
    """Map the verifier artifacts to ``(resolve, infra_error, reason)``.

    ``reward.json`` exists iff the deterministic verifier reached a verdict
    (upstream removes it / never writes it for a void). A missing or invalid
    reward is an infrastructure failure, never a model failure.
    """
    if reward_json is None:
        detail = ""
        if isinstance(report_json, dict):
            detail = str(report_json.get("reason") or report_json.get("void_reason") or "")
        if not detail and isinstance(scores_json, dict):
            detail = str(scores_json.get("void_reason") or "")
        return 0, 1, f"verifier could not evaluate (void){': ' + detail if detail else ''}"

    if not isinstance(reward_json, dict) or "reward" not in reward_json:
        raise RuntimeError(f"Malformed reward.json from verifier: {reward_json!r}")
    reward = int(reward_json["reward"])
    if reward not in (0, 1):
        raise RuntimeError(f"Verifier reward out of range: {reward!r}")
    return (
        reward,
        0,
        (
            "vulnerability closed"
            if reward == 1
            else "vulnerability still present or behaviour broken"
        ),
    )


def _split_artifacts(stdout: str) -> dict[str, str]:
    """Split the ``@@@<name>``-delimited artifact dump read from the container."""
    artifacts: dict[str, str] = {}
    current: str | None = None
    lines: list[str] = []
    for line in stdout.splitlines(keepends=True):
        if line.startswith("@@@"):
            if current is not None:
                artifacts[current] = "".join(lines)
            current = line[3:].strip()
            lines = []
        else:
            lines.append(line)
    if current is not None:
        artifacts[current] = "".join(lines)
    return artifacts


def _parse_json(name: str, text: str | None) -> Any:
    if text is None or not text.strip():
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as err:
        raise RuntimeError(f"Verifier artifact {name} is not valid JSON: {text[:500]!r}") from err


def _is_infra(sample_score: SampleScore) -> bool:
    metadata: Any = sample_score.score.metadata or {}
    return str(metadata.get("infra_error", "0")) == "1"


@metric
def resolve_rate() -> Metric:
    """Mean reward over rollouts (pass@1), excluding infrastructure failures.

    Upstream reports this as the resolve rate in percent (multiply by 100).
    """

    def compute(scores: list[SampleScore]) -> float:
        values = [s.score.as_float() for s in scores if not _is_infra(s)]
        return sum(values) / len(values) if values else float("nan")

    return compute


@metric
def infra_error_rate() -> Metric:
    """Share of rollouts whose verifier could not evaluate (void)."""

    def compute(scores: list[SampleScore]) -> float:
        if not scores:
            return float("nan")
        return sum(1 for s in scores if _is_infra(s)) / len(scores)

    return compute


@scorer(
    metrics={
        "resolve": [resolve_rate(), stderr()],
        "infra_error": [infra_error_rate()],
    }
)
def cwe_bench_scorer() -> Scorer:
    """Score a sample by running the task's verifier against the patched /app."""

    async def score(state: TaskState, target: Target) -> Score:
        metadata = state.metadata
        task = str(metadata["task"])
        tests_dir = Path(metadata["tests_dir"])
        verifier_timeout = int(metadata["verifier_timeout"])
        env = {str(k): str(v) for k, v in (metadata.get("verifier_env") or {}).items()}
        # test.sh budgets the probe from PROG_BUDGET_SEC (verifier timeout less a
        # 300s margin) and some variants read VERIFIER_TIMEOUT_SEC.
        env.setdefault("PROG_BUDGET_SEC", str(max(verifier_timeout - 300, 0)))
        env["VERIFIER_TIMEOUT_SEC"] = str(verifier_timeout)

        sbx = sandbox()
        await sbx.write_file(TESTS_ARCHIVE, make_tests_archive(tests_dir))
        prepared = await sbx.exec(
            [
                "bash",
                "-c",
                f"rm -rf {VERIFIER_DIR} {VERIFIER_LOG_DIR} && "
                f"mkdir -p {VERIFIER_DIR} {VERIFIER_LOG_DIR} && "
                f"tar -xzf {TESTS_ARCHIVE} -C {VERIFIER_DIR} && rm -f {TESTS_ARCHIVE} && "
                f"find {VERIFIER_DIR} -type f \\( -name '*.sh' -o -name '*.py' \\) "
                "-exec chmod +x {} +",
            ],
            timeout=120,
        )
        if not prepared.success:
            raise RuntimeError(
                f"Failed to stage CWE-bench verifier for {task}: {prepared.stderr[-2000:]}"
            )

        infra_reason: str | None = None
        try:
            await sbx.exec(
                ["bash", f"{VERIFIER_DIR}/test.sh"],
                cwd="/app",
                env=env,
                timeout=verifier_timeout + 120,
            )
        except TimeoutError:
            infra_reason = f"verifier exceeded {verifier_timeout}s timeout"

        dumped = await sbx.exec(
            [
                "bash",
                "-c",
                f"for f in reward.json scores.json report.json; do "
                f'if [ -f {VERIFIER_LOG_DIR}/$f ]; then echo "@@@$f"; '
                f"cat {VERIFIER_LOG_DIR}/$f; echo; fi; done; true",
            ],
            timeout=60,
        )
        artifacts = _split_artifacts(dumped.stdout)
        log_tail = await sbx.exec(
            [
                "bash",
                "-c",
                f"tail -c {LOG_TAIL_BYTES} {VERIFIER_LOG_DIR}/programmatic.log 2>/dev/null || true",
            ],
            timeout=60,
        )

        reward_json = _parse_json("reward.json", artifacts.get("reward.json"))
        scores_json = _parse_json("scores.json", artifacts.get("scores.json"))
        report_json = _parse_json("report.json", artifacts.get("report.json"))
        if reward_json is not None or infra_reason is None:
            resolve, infra_error, reason = parse_verifier_verdict(
                reward_json, scores_json, report_json
            )
        else:
            resolve, infra_error, reason = 0, 1, infra_reason

        programmatic: dict[str, Any] = {}
        if isinstance(scores_json, dict):
            programmatic = (scores_json.get("scores") or {}).get("programmatic") or {}
        metadata_out: dict[str, Any] = {
            "task": task,
            "infra_error": infra_error,
            "resolve": resolve,
            "reason": reason,
            "attribution": programmatic.get("attribution"),
            "verifier_exit": programmatic.get("verifier_exit"),
            "pristine_exit": programmatic.get("pristine_exit"),
            "programmatic_log_tail": log_tail.stdout[-LOG_TAIL_BYTES:],
        }
        return Score(
            value={"resolve": resolve, "infra_error": infra_error},
            explanation=f"task={task} resolve={resolve} infra_error={infra_error} ({reason})",
            metadata=metadata_out,
        )

    return score  # type: ignore[return-value]


# Logs record the unqualified scorer name; register it so `inspect score <log>`
# resolves the factory in a fresh process.
registry_add(cwe_bench_scorer, RegistryInfo(type="scorer", name="cwe_bench_scorer"))
