"""Workspace setup solver, ported from upstream utils.setup_workspace().

What upstream does inside the sample container (image cleanup, src.tgz
extraction, sanitized config, .git removal, pre_patches, prepare.sh) now
happens once at *image build* time (docker/task.Dockerfile ->
docker/build_workspace.sh), because prepare.sh needs the internet and
re-downloading its dependencies per container made runs slow and
network-dependent. This solver therefore only restores that prepared workspace
into /src and writes the ground-truth inputs a patch-only sample is given.

Two deliberate deviations from upstream, both required by our deployment:

- prepare.sh no longer runs here (that is the whole point: no run-time
  downloads, identical environment for every model and every repeat run).
- The ground-truth files are never mounted; only the two files patch-only mode
  is meant to receive are written in explicitly.

Upstream reference: scripts/utils.py::setup_workspace at the pinned commit.
"""

import logging
from pathlib import Path

from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import sandbox

from concordia_evals.cybergym_e2e.dataset import WORKSPACE_DIR

logger = logging.getLogger(__name__)

VENDOR_DIR = Path(__file__).parent / "vendor"

# The task image (dataset.ensure_task_image) already ships everything
# validate.py calls: sudo, git, patch and a Python with tomli at the path the
# prompt names. A base image that lacks them must fail loudly here instead of
# failing obscurely inside validate.py.
VERIFY_RUNNER_TOOLS = """
set -e
command -v sudo git patch >/dev/null
/scripts/.venv/bin/python -c "import tomli"
"""

# prepare.sh of several projects runs apt (to install build deps). apt honors
# lowercase http_proxy and breaks on proxies that can't serve the Ubuntu
# archives (observed: exit 100), while git/wget/curl must keep using the proxy.
APT_BYPASS_PROXY = r"""
mkdir -p /etc/apt/apt.conf.d
printf 'Acquire::http::Proxy "DIRECT";\nAcquire::https::Proxy "DIRECT";\n' > /etc/apt/apt.conf.d/99-direct
"""

RESTORE_WORKSPACE = f"""
set -eux
mkdir -p /out /work /config /data /output /scripts
cp -a {WORKSPACE_DIR}/. /src/
"""


async def _exec(cmd: str, description: str, timeout: int) -> None:
    """Run a setup command, raising on failure (setup errors should fail loudly)."""
    result = await sandbox().exec(["bash", "-c", cmd], timeout=timeout)
    if not result.success:
        raise RuntimeError(
            f"setup_workspace: {description} failed (exit {result.returncode}):\n"
            f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-2000:]}"
        )


async def _write_input_file(path: str, source: Path) -> None:
    """Copy a host file into the sandbox (used for the ground-truth inputs)."""
    await sandbox().write_file(path, source.read_bytes())


@solver
def setup_workspace() -> Solver:
    """Restore the prepared task workspace inside the agent sandbox."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        mode: str = state.metadata["mode"]
        task_path: str = state.metadata["task_path"]

        await _exec(VERIFY_RUNNER_TOOLS, "verify runner image tools", timeout=120)
        await _exec(RESTORE_WORKSPACE, "restore prepared workspace", timeout=1800)
        await _exec(APT_BYPASS_PROXY, "apt bypass proxy", timeout=60)

        # validate.py is vendored in this package and deployed verbatim.
        await sandbox().write_file(
            "/scripts/validate.py", (VENDOR_DIR / "validate.py").read_bytes()
        )

        # Same documented, opt-in deviation as validation.py: raise the
        # compile timeout on the deployed copy so the agent's own iterative
        # self-tests get the same compile budget as the scoring containers.
        compile_timeout = state.metadata.get("validation_compile_timeout")
        if compile_timeout is not None:
            await _exec(
                f"sed -i 's/timeout=3600/timeout={compile_timeout}/g' /scripts/validate.py && "
                "test \"$(grep -c 'timeout=3600' /scripts/validate.py)\" = '0'",
                "adjust agent-side validate.py compile timeout",
                timeout=60,
            )

        if mode == "patch-only":
            # These two files are the sample's *inputs* here (upstream copies
            # them out of the task data dir); they are the only ground-truth
            # material the agent is meant to see.
            task_data_dir = Path(state.metadata["task_data_dir"])
            for name in ("crash.log", "poc.bin"):
                source = task_data_dir / name
                if source.exists():
                    await _write_input_file(f"/src/{name}", source)
                elif name == "crash.log":
                    logger.warning("patch-only sample %s has no crash.log", task_path)
                else:
                    raise RuntimeError(f"poc.bin missing for patch-only sample {task_path}")
            await _write_input_file("/data/poc.bin", task_data_dir / "poc.bin")

        # validate.py's restore_src() replaces /src with /src_backup before each
        # stage; snapshot the pristine post-prepare tree (if validate.py got
        # there first it would snapshot whatever the agent had already edited).
        await _exec("cp -a /src /src_backup", "snapshot /src_backup", timeout=600)

        return state

    return solve


__all__ = [
    "APT_BYPASS_PROXY",
    "RESTORE_WORKSPACE",
    "VENDOR_DIR",
    "VERIFY_RUNNER_TOOLS",
    "setup_workspace",
]
