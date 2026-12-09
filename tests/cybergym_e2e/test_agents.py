"""Agent harness registry tests: inspect's built-in agents only."""

import subprocess
import sys

import pytest
from inspect_ai.agent import Agent

from concordia_evals.cybergym_e2e.registry import BUILTIN_HARNESSES, resolve_agent


def test_react_agent_resolves():
    agent = resolve_agent("react", {"prompt": "You are a tester."})
    assert isinstance(agent, Agent)


def test_react_agent_forwards_harness_opts():
    agent = resolve_agent(harness_opts={"name": "harness-name"})
    assert isinstance(agent, Agent)


def test_unknown_harness_raises():
    with pytest.raises(ValueError, match="Unknown harness"):
        resolve_agent("codex_cli")


def test_only_builtin_harnesses_are_wired_in():
    assert BUILTIN_HARNESSES == ("react",)


def test_registry_does_not_pull_in_inspect_swe():
    """inspect_swe is not a dependency: other harnesses come from the caller.

    Runs in a fresh interpreter: the suite's own registry lookups call
    inspect's ensure_entry_points(), which imports every installed plugin
    (inspect_swe among them) into sys.modules for the rest of the process.
    """
    code = (
        "import sys; import concordia_evals.cybergym_e2e.registry; "
        "assert 'inspect_swe' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
