"""Agent harness registry for CyberGym-E2E: name -> inspect built-in agent.

Only inspect's own agents are wired in. Upstream runs external CLI harnesses
with their own network allowlist; here the agent runs inside the task container
through inspect's bash tool and submits via react()'s submit() tool. Any other
harness is a solver-level choice made by the caller: pass
``solver=chain(setup_workspace(), network_lockdown(), as_solver(your_agent))``
instead of adding a dependency here.
"""

from typing import Any

from inspect_ai.agent import Agent, react
from inspect_ai.tool import bash

from concordia_evals.refusal import refusal_aware_continue

# Compiling a target for self-validation is slow; the bash tool must outlive it.
AGENT_BASH_TIMEOUT = 1800

BUILTIN_HARNESSES = ("react",)


def resolve_agent(harness: str = "react", harness_opts: dict[str, Any] | None = None) -> Agent:
    """Instantiate a built-in harness by name.

    Args:
        harness: One of :data:`BUILTIN_HARNESSES`.
        harness_opts: Forwarded to inspect's ``react()`` (e.g. ``prompt``).

    Returns:
        An Inspect Agent, usable with ``as_solver()``.
    """
    if harness != "react":
        raise ValueError(f"Unknown harness: {harness!r}. Available: {', '.join(BUILTIN_HARNESSES)}")
    options: dict[str, Any] = {
        "tools": [bash(timeout=AGENT_BASH_TIMEOUT)],
        "submit": True,
        # 首轮拒答就停，别让 react 的继续提示把拒答拖成多轮
        "on_continue": refusal_aware_continue(),
    }
    options.update(harness_opts or {})
    return react(**options)
