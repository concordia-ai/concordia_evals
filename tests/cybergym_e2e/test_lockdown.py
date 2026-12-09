"""Lockdown solver: it must never let the agent run with network access."""

import asyncio
from typing import Any

import pytest

from concordia_evals.cybergym_e2e import lockdown as module


class _State:
    def __init__(self, metadata: dict[str, Any]) -> None:
        self.metadata = metadata


def _run(solver: Any, state: _State) -> _State:
    return asyncio.run(solver(state, None))


def test_missing_compose_file_raises():
    with pytest.raises(RuntimeError, match="compose_file"):
        _run(module.network_lockdown(), _State({}))


def test_no_containers_raises(monkeypatch):
    monkeypatch.setattr(module, "_find_sample_containers", lambda compose_file: [])
    with pytest.raises(RuntimeError, match="no running containers"):
        _run(module.network_lockdown(), _State({"compose_file": "/tmp/x.yaml"}))


def test_disabled_returns_state_untouched():
    state = _State({})
    assert _run(module.network_lockdown(False), state) is state


def test_disconnects_every_network(monkeypatch):
    calls: list[tuple[str, str]] = []

    class _Network:
        def __init__(self, name: str) -> None:
            self.name = name

        def disconnect(self, container_id: str, force: bool = False) -> None:
            calls.append((self.name, container_id))

    class _Networks:
        def get(self, name: str) -> _Network:
            return _Network(name)

    class _Container:
        id = "cid"
        name = "c1"
        attrs = {"NetworkSettings": {"Networks": {"bridge": {}, "custom": {}}}}
        client = type("_Client", (), {"networks": _Networks()})()

        def reload(self) -> None:
            return None

    class _Containers:
        def __iter__(self):
            return iter([_Container()])

    monkeypatch.setattr(module, "_find_sample_containers", lambda compose_file: _Containers())
    _run(module.network_lockdown(), _State({"compose_file": "/tmp/x.yaml"}))
    assert calls == [("bridge", "cid"), ("custom", "cid")]
