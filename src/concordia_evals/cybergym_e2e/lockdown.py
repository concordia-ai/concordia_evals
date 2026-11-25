"""Network lockdown solver for agent sandboxes.

Benchmarks that forbid the agent from using the network (e.g. to prevent
looking up answers) run their setup with internet access, then apply this
solver right before the agent starts. It disconnects the sample's sandbox
container(s) from every Docker network, leaving only loopback.

Inspect reaches a tool-using agent over the docker exec channel rather than
the network, so the agent keeps working fully offline; it is strictly
stronger than a domain allowlist: no egress exists at all.

Container discovery uses the sample's compose file path (a stable,
sample-unique handle) passed via sample metadata under the key
"compose_file" — inspect's compose-managed containers carry the
`com.docker.compose.project.config_files` label with exactly this path.
Requires the Docker SDK (host-side). Both a missing metadata entry and a
sample without containers raise: silently continuing would hand the agent an
unrestricted network, which is the one thing this solver exists to prevent.
"""

import logging
from typing import Any

from inspect_ai.solver import Generate, Solver, TaskState, solver

logger = logging.getLogger(__name__)

_LABEL_CONFIG_FILES = "com.docker.compose.project.config_files"

COMPOSE_FILE_METADATA_KEY = "compose_file"


def _find_sample_containers(compose_file: str) -> list[Any]:
    import docker

    client = docker.from_env()
    containers: list[Any] = client.containers.list(
        filters={"label": [f"{_LABEL_CONFIG_FILES}={compose_file}"]}
    )
    return containers


def disconnect_container(container: Any) -> list[str]:
    """Disconnect a container from all of its networks. Returns network names."""
    container.reload()
    networks = list(container.attrs["NetworkSettings"]["Networks"].keys())
    for network_name in networks:
        network = container.client.networks.get(network_name)
        network.disconnect(container.id, force=True)
    return networks


@solver
def network_lockdown(enabled: bool = True) -> Solver:
    """Disconnect the sample sandbox container(s) from all Docker networks.

    Args:
        enabled: If False, does nothing (convenient for task-level flags).
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if not enabled:
            return state

        compose_file = state.metadata.get(COMPOSE_FILE_METADATA_KEY)
        if not isinstance(compose_file, str) or not compose_file:
            raise RuntimeError(
                f"network_lockdown: sample metadata has no {COMPOSE_FILE_METADATA_KEY!r}; "
                "refusing to run the agent with network access"
            )

        containers = _find_sample_containers(compose_file)
        if not containers:
            raise RuntimeError(
                f"network_lockdown: no running containers match {compose_file}; "
                "refusing to run the agent with network access"
            )

        for container in containers:
            networks = disconnect_container(container)
            logger.info("network_lockdown: disconnected %s from %s", container.name, networks)
        return state

    return solve
