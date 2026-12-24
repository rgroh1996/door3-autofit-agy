"""Tests for the host hooks: events out of, and commands into, a running fit."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from autofit import hooks
from autofit.steer_hook import ANSWER_NOTE

from .core.claude_stub import (
    HOOK,
    assistant,
    bash,
    result,
    run,
    tool_result,
    work_dir,
    write_session,
)


@pytest.fixture(autouse=True)
def _clean_hooks() -> Iterator[None]:
    hooks.reset()
    yield
    hooks.reset()


def test__hooks__steer_queued__reaches_the_agent_and_the_conversation_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks.send_command(
        {"type": "steer", "text": "try log-transforming income", "user": True}
    )

    r = run(tmp_path, monkeypatch, [[assistant(bash()), HOOK, tool_result(), result()]])

    delivered = [m["text"] for m in r.received if m["type"] == "hook_context"]
    assert len(delivered) == 1
    assert delivered[0].endswith("]: try log-transforming income\n" + ANSWER_NOTE)
    assert r.of("agent.steer")
    log = json.loads((r.work / "conversation_log.json").read_text())
    assert any(t.get("source") == "steer" for t in log)


def test__hooks__stop_with_budget_left__interrupts_without_a_continue_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_session(work_dir(tmp_path), records=1, max_iterations=5)
    hooks.send_command({"type": "stop"})

    r = run(tmp_path, monkeypatch, [[assistant(bash())]])

    assert any(m["type"] == "control_request" for m in r.received)
    # Only the opening prompt: a stopped session is never told to continue.
    assert len([m for m in r.received if m["type"] == "user"]) == 1
    assert hooks.stop_requested()


def test__hooks__listener_registered__start_and_usage_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run(tmp_path, monkeypatch, [[assistant(bash()), result(cost=0.25)]])

    assert r.of("agent.started")
    assert r.of("agent.usage")[-1]["stats"]["cost"] == 0.25


def test__hooks__no_listener__emit_is_noop() -> None:
    hooks.emit("anything", x=1)  # must not raise
