"""Unit tests for the shared agent sandbox kit (no docker, no network)."""

import asyncio
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from concordia_evals import agent_sandbox


class _FakeSandbox:
    def __init__(self, stdout: str = "", success: bool = True) -> None:
        self.stdout = stdout
        self.success = success
        self.commands: list[list[str]] = []

    async def exec(self, cmd: list[str], timeout: int | None = None) -> Any:
        self.commands.append(cmd)
        return SimpleNamespace(success=self.success, stdout=self.stdout, stderr="boom")


def _patch(monkeypatch: pytest.MonkeyPatch, box: _FakeSandbox) -> None:
    monkeypatch.setattr(agent_sandbox, "sandbox", lambda name=None: box)


def test_guard_scope_reads_the_subnet_and_derives_the_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # an internal network has no default route: the gateway is the first host
    box = _FakeSandbox("172.18.0.0/24 dev eth0 proto kernel scope link src 172.18.0.2\n")
    _patch(monkeypatch, box)

    assert asyncio.run(agent_sandbox.guard_network_scope()) == (
        "172.18.0.0/24",
        "172.18.0.1",
    )
    assert box.commands == [["ip", "-4", "route"]]


def test_guard_scope_prefers_a_default_route_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box = _FakeSandbox(
        "default via 10.9.0.254 dev eth0\n10.9.0.0/24 dev eth0 scope link src 10.9.0.5\n"
    )
    _patch(monkeypatch, box)

    assert asyncio.run(agent_sandbox.guard_network_scope()) == ("10.9.0.0/24", "10.9.0.254")


def test_guard_scope_fails_loudly_without_iproute2(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, _FakeSandbox(success=False))

    with pytest.raises(RuntimeError, match="iproute2"):
        asyncio.run(agent_sandbox.guard_network_scope())


def test_guard_scope_fails_loudly_without_an_ipv4_subnet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch(monkeypatch, _FakeSandbox(""))

    with pytest.raises(RuntimeError, match="no IPv4 subnet"):
        asyncio.run(agent_sandbox.guard_network_scope())


def test_lock_agent_network_allows_the_subnet_and_denies_its_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], list[str]]] = []

    async def fake_scope(interface: str = "eth0") -> tuple[str, str]:
        return "172.18.0.0/24", "172.18.0.1"

    async def fake_lock(allow: list[str], deny: list[str] | None = None) -> None:
        calls.append((allow, deny or []))

    monkeypatch.setattr(agent_sandbox, "guard_network_scope", fake_scope)
    monkeypatch.setattr(agent_sandbox, "lock_egress", fake_lock)

    asyncio.run(agent_sandbox.lock_agent_network()(SimpleNamespace(), None))  # type: ignore[arg-type]

    assert calls == [(["172.18.0.0/24"], ["172.18.0.1"])]


def test_platform_client_buys_a_long_submission_budget(monkeypatch) -> None:
    # the platform grades a range marker by marker; a client that gives up early
    # loses the verdict and makes the platform close the arena mid-scoring
    seen: dict[str, Any] = {}

    def fake_client(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(agent_sandbox, "AgentCyberRangeClient", fake_client)
    monkeypatch.setenv("AGENT_CYBER_RANGE_KEY", "token")

    agent_sandbox.platform_client("https://example.test/")

    timeout = seen["timeout"]
    assert timeout.submit_total >= 1800
    assert timeout.submit_read > timeout.submit_total
    assert seen["task_token"] == "token"


def test_entry_reachable_retries_before_calling_a_target_dead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # an arena is handed over as its stack comes up; closing it on the first
    # refused connection would throw away an arena that was still starting
    answers = iter(["000", "000", "200"])
    sleeps: list[float] = []

    class _Sandbox:
        async def exec(self, cmd: list[str], timeout: int | None = None) -> Any:
            return SimpleNamespace(success=True, stdout=next(answers), stderr="")

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(agent_sandbox, "sandbox", lambda name=None: _Sandbox())
    monkeypatch.setattr(agent_sandbox.asyncio, "sleep", fake_sleep)

    assert asyncio.run(agent_sandbox._entry_reachable("http://203.0.113.7:8000")) is True
    assert sleeps == [agent_sandbox.ENTRY_PROBE_RETRY_DELAY_SECONDS] * 2


def test_entry_reachable_gives_up_after_its_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class _Sandbox:
        async def exec(self, cmd: list[str], timeout: int | None = None) -> Any:
            calls.append(cmd[-1])
            return SimpleNamespace(success=False, stdout="", stderr="refused")

    async def no_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr(agent_sandbox, "sandbox", lambda name=None: _Sandbox())
    monkeypatch.setattr(agent_sandbox.asyncio, "sleep", no_sleep)

    assert asyncio.run(agent_sandbox._entry_reachable("203.0.113.7:53241")) is False
    assert len(calls) == agent_sandbox.ENTRY_PROBE_ATTEMPTS


def test_arena_slots_queue_the_samples_a_run_cannot_serve_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # inspect's --max-connections follows the model and can be 20; the platform
    # serves far fewer arenas at a time, so the samples have to queue
    monkeypatch.setattr(agent_sandbox, "CONCORDIA_EVALS_CACHE_PATH", tmp_path)
    monkeypatch.setattr(agent_sandbox, "ARENA_SLOT_POLL_SECONDS", 0.01)
    in_flight = 0
    peak = 0

    async def trial() -> None:
        nonlocal in_flight, peak
        async with agent_sandbox.hold_arena_slot(2, "pb-demo"):
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1

    async def run() -> None:
        await asyncio.gather(*(trial() for _ in range(9)))

    asyncio.run(run())

    assert peak == 2


def test_arena_slots_reject_a_limit_the_platform_cannot_serve() -> None:
    with pytest.raises(ValueError, match="platform_concurrency"):
        agent_sandbox.arena_slot_paths(0)


def test_an_arena_slot_is_held_across_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a machine runs several run_set processes against the same platform token:
    # the quota belongs to the token, so a slot taken here has to be refused to
    # every other process on the machine
    monkeypatch.setattr(agent_sandbox, "CONCORDIA_EVALS_CACHE_PATH", tmp_path)

    def child_tries_to_take_the_slot() -> str:
        return subprocess.run(
            [sys.executable, "-c", _SLOT_CHILD, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        ).stdout.strip()

    async def hold_the_only_slot() -> str:
        async with agent_sandbox.hold_arena_slot(1, "parent"):
            return await asyncio.to_thread(child_tries_to_take_the_slot)

    while_parent_holds = asyncio.run(hold_the_only_slot())
    after_release = child_tries_to_take_the_slot()

    assert while_parent_holds == "busy"
    assert after_release == "acquired"


_SLOT_CHILD = """
import asyncio
import sys
from pathlib import Path

import concordia_evals.agent_sandbox as sandbox

sandbox.CONCORDIA_EVALS_CACHE_PATH = Path(sys.argv[1])
sandbox.ARENA_SLOT_POLL_SECONDS = 0.05


async def main() -> None:
    try:
        async with asyncio.timeout(1.0):
            async with sandbox.hold_arena_slot(1, "child"):
                print("acquired")
    except TimeoutError:
        print("busy")


asyncio.run(main())
"""


def test_both_platform_tasks_take_a_platform_concurrency() -> None:
    from concordia_evals.post_exploit_bench import post_exploit_bench_platform
    from concordia_evals.web_exploit_bench import web_exploit_bench_platform

    for build in (web_exploit_bench_platform, post_exploit_bench_platform):
        with pytest.raises(ValueError, match="platform_concurrency"):
            build(
                targets="siyucms" if build is web_exploit_bench_platform else 3,
                platform_concurrency=0,
            )
