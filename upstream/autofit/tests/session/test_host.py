"""The session host in this process: commands, states, steering and notes."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pandas as pd
import pytest
from fake_tabpfn import FakeTabPFNClassifier, FakeTabPFNRegressor
from session_helpers import (
    CALL_COST,
    CONFIG,
    HostHarness,
    churn_csv,
    fake_env,
    orders_csv,
    yes_no,
)

from autofit import steering
from autofit.core import models
from autofit.session import sessions
from autofit.session.host import PROTOCOL_VERSION
from autofit.session.sessions import read_meta


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[HostHarness]:
    for key, value in fake_env(tmp_path).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setitem(models.MODEL_REGISTRY, "tabpfn", FakeTabPFNClassifier)
    monkeypatch.setitem(models.MODEL_REGISTRY, "tabpfn-regressor", FakeTabPFNRegressor)
    h = HostHarness(tmp_path / "session")
    yield h
    h.close()


def _fit(h: HostHarness, tmp_path: Path, **config: object) -> dict:
    csv = churn_csv(tmp_path / "churn.csv")
    h.request(
        {
            "type": "fit",
            "data": {"csv": str(csv), "target": "churn"},
            "config": {**CONFIG, **config},
            "context": "Telco churn, one row per customer",
            "report_dir": str(tmp_path),
        },
    )
    return h.wait_for(lambda e: e["type"] in ("fit.result", "fit.error"), timeout=120)


def test__fit__csv__model_report_and_session_json(
    harness: HostHarness, tmp_path: Path
) -> None:
    result = _fit(harness, tmp_path)
    # The report's text step runs after the result; its end is announced.
    written = harness.wait_for(lambda e: e["type"] == "report.text")

    assert result["type"] == "fit.result", result.get("message")
    assert Path(result["model_path"]).is_file()
    report = tmp_path / f"autofit-report-{harness.host.session_id}.html"
    assert result["report_path"] == str(report) and report.is_file()
    # The session folder keeps its own copy.
    kept = list(harness.host.work_dir.glob("experiments*/report.html"))
    assert len(kept) == 1 and kept[0].read_text() == report.read_text()
    live = tmp_path / f"autofit-live-{harness.host.session_id}.html"
    assert live.is_file() and report.name in live.read_text()
    meta = read_meta(harness.host.session_dir)
    assert meta["state"] == "fitted" and meta["target"] == "churn"
    assert meta["live"] == str(live)
    assert meta["config"]["model"] == "claude-opus-5-6"
    assert written["model"] == meta["config"]["model"]
    assert meta["config"]["effort"] == "high"
    assert meta["config"]["task"] == "classification"
    assert meta["best"]["name"] and meta["n_experiments"] >= 1
    assert "Telco churn" in (harness.host.work_dir / "context.md").read_text()


def test__steer__after_the_fit__note_for_the_next_round_then_continue(
    harness: HostHarness, tmp_path: Path
) -> None:
    _fit(harness, tmp_path)

    noted = harness.request({"type": "steer", "text": "try a tenure ratio"})
    more = harness.request(
        {"type": "continue", "iterations": 1, "notes": ["and a first-year flag"]},
    )
    second = harness.wait_for(
        lambda e: e["type"] == "fit.result" and e["round"] == 2, timeout=120
    )

    assert noted["via"] == "note"
    assert more["notes"] == ["try a tenure ratio", "and a first-year flag"]
    assert second["round"] == 2
    fitting = [
        e
        for e in harness.events
        if e["type"] == "session.state" and e["state"] == "fitting"
    ]
    assert [e["round"] for e in fitting] == [1, 2]  # round 2 from its start
    states = [m["state"] for m in read_meta(harness.host.session_dir)["messages"]]
    assert len(states) == 2 and "note" not in states  # both reached the agent


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ({"type": "stop"}, "cannot stop now: no fit has started"),
        ({"type": "continue"}, "cannot continue now: no fit has started"),
        ({"type": "nope"}, "unknown command 'nope'"),
    ],
)
def test__handle__wrong_state_or_unknown__host_error(
    harness: HostHarness, command: dict, message: str
) -> None:
    reply = harness.request(command)

    assert reply["type"] == "host.error" and reply["message"] == message


def test__fit__bad_target__fit_error_and_failed_state(
    harness: HostHarness, tmp_path: Path
) -> None:
    csv = churn_csv(tmp_path / "churn.csv")

    reply = harness.request(
        {"type": "fit", "data": {"csv": str(csv), "target": "nope"}},
    )

    assert reply["type"] == "fit.error" and "Target column 'nope'" in reply["message"]
    assert harness.host.state == "idle"


def test__serve__socket_client__greeted_then_one_reply_per_command_then_host_exits(
    harness: HostHarness,
) -> None:
    import socket

    host = harness.host
    host.n_clients -= 1  # only the socket client below
    host.listen()
    assert host.socket_path is not None
    sock = socket.socket(socket.AF_UNIX)
    sock.connect(str(host.socket_path))
    lines = sock.makefile("r")

    hello = json.loads(lines.readline())
    host.emit("progress", note="not for this client")
    sock.sendall(b'{"type": "audience", "audience": "beginner", "id": "a1"}\n')
    reply = json.loads(lines.readline())
    lines.close()
    sock.close()

    assert hello["type"] == "hello" and hello["protocol_version"] == PROTOCOL_VERSION
    assert reply["type"] == "audience" and reply["re"] == "a1"
    assert host.done.wait(5)  # idle, and its last client left


@pytest.fixture
def fitting(
    harness: HostHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> HostHarness:
    """A fit whose agent ran one experiment and then hangs, waiting for commands."""
    monkeypatch.setenv("FAKE_CLAUDE_HANG", "1")
    csv = churn_csv(tmp_path / "churn.csv")
    harness.request(
        {
            "type": "fit",
            "data": {"csv": str(csv), "target": "churn"},
            "config": {**CONFIG, "max_iterations": 10},
        },
    )
    harness.wait_for(lambda e: e["type"] == "progress" and e["last"] == "fake_exp_1")
    # The first turn is over once the loop has asked for more. Before that, a
    # test that uses up the budget would end the fit when that turn ends.
    nudge = "budget is NOT exhausted"
    assert nudge in _agent_prompts(tmp_path, until=nudge, timeout=60)
    return harness


def _agent_prompts(tmp_path: Path, until: str, timeout: float = 15) -> str:
    """What the agent was sent, once it holds `until`.

    The hook hands steers over after the agent's next tool call.
    """
    log = tmp_path / "claude_commands.jsonl"
    deadline = time.monotonic() + timeout
    while until not in (text := log.read_text()) and time.monotonic() < deadline:
        time.sleep(0.1)
    return text


def test__steer__experiment_while_fitting__reaches_the_agent_as_written(
    fitting: HostHarness, tmp_path: Path
) -> None:
    reply = fitting.request({"type": "steer", "text": "tenure buckets of 12 months"})

    assert reply["via"] == "steer"
    fitting.wait_for(lambda e: e["type"] == "agent.steer", timeout=30)
    prompts = _agent_prompts(tmp_path, until="tenure buckets of 12 months")
    assert "tenure buckets of 12 months" in prompts
    meta = read_meta(fitting.host.session_dir)
    assert meta["messages"][-1]["text"] == "tenure buckets of 12 months"


def test__message__read_then_answered__state_and_reply_kept(
    harness: HostHarness,
) -> None:
    from autofit import hooks

    host = harness.host
    host.state, host.phase = "fitting", "agent"
    text = "try tenure buckets"
    host._tell_agent(text, text=text, kind="steer")
    hooks.drain_commands()
    sent = dict(host.messages[-1])

    host.on_hook({"type": "agent.said", "text": "Ratios first."})  # not read yet
    host.on_hook({"type": "agent.read", "text": text})
    host.on_hook(
        {"type": "agent.said", "text": "I run tenure buckets next." + "." * 5000}
    )
    host.on_hook({"type": "agent.said", "text": "Ratios of charges may help."})

    message = read_meta(host.session_dir)["messages"][-1]
    assert (sent["state"], sent["reply"]) == ("sent", None)
    assert message["state"] == "answered"
    assert message["reply"].startswith("I run tenure buckets next.")
    assert len(message["reply"]) == 1000 and message["reply"].endswith("…")
    assert harness.wait_for(lambda e: e["type"] == "message.read")["text"] == text
    log = (host.session_dir / "agent_log.jsonl").read_text().splitlines()
    assert [json.loads(line)["who"] for line in log] == [
        "user",
        "agent",
        "agent",
        "agent",
    ]


def test__approval__waiting_experiment__decided_through_the_host(
    fitting: HostHarness,
) -> None:
    import threading

    from autofit import steering

    on = fitting.request({"type": "approval", "on": True})
    session = next(fitting.host.work_dir.glob("experiments*"))
    script = session / "009_user_idea" / "train.py"
    script.parent.mkdir()
    script.write_text(
        'evaluate(p, experiment_name="user_idea", description="an idea")\n'
    )
    outcome: list[str | None] = []
    gate = threading.Thread(
        target=lambda: outcome.append(steering.gate(script, timeout_s=30))
    )
    gate.start()
    pending = fitting.wait_for(lambda e: e["type"] == "experiment.pending")
    decided = fitting.request(
        {"type": "decide", "action": "edit", "text": "log tenure instead"},
    )
    gate.join(timeout=10)

    assert on["approval"] is True
    assert pending["experiment"] == "009_user_idea"
    assert pending["description"] == "an idea"
    assert decided["experiment"] == "009_user_idea"
    assert outcome and "log tenure instead" in outcome[0]


def test__decide__nothing_waiting__error(fitting: HostHarness) -> None:
    reply = fitting.request({"type": "decide"})

    assert reply["type"] == "host.error"
    assert "no experiment is waiting" in reply["message"]


def test__pause_resume__control_file_follows(fitting: HostHarness) -> None:
    from autofit import steering

    paused = fitting.request({"type": "pause"})
    held = steering.read_control(fitting.host.work_dir)["paused"]
    resumed = fitting.request({"type": "resume"})

    assert paused["paused"] is True and held is True
    assert resumed["paused"] is False


def test__controls__with_via__recorded_as_changes_in_order(
    fitting: HostHarness,
) -> None:
    fitting.request({"type": "pause", "via": "sidebar"})
    fitting.request({"type": "pause", "via": "sidebar"})  # already paused: no change
    fitting.request({"type": "approval", "on": False, "via": "command"})
    fitting.request({"type": "resume", "via": "mcp"})
    fitting.request({"type": "steer", "text": "tenure is in months", "via": "card"})
    unknown = fitting.request({"type": "pause", "via": "phone"})

    changes = [
        (c["change"], c["via"]) for c in read_meta(fitting.host.session_dir)["changes"]
    ]
    assert changes == [
        ("pause", "sidebar"),
        ("approval off", "command"),
        ("resume", "mcp"),
        ("steer: tenure is in months", "card"),
    ]
    assert (
        unknown["type"] == "host.error" and "unknown via 'phone'" in unknown["message"]
    )


def test__budget__raised__budget_file_and_agent_told(
    fitting: HostHarness, tmp_path: Path
) -> None:
    reply = fitting.request({"type": "budget", "max_iterations": 15})
    too_low = fitting.request({"type": "budget", "max_iterations": 1})

    session = next(fitting.host.work_dir.glob("experiments*"))
    assert reply["max_iterations"] == 15
    assert json.loads((session / "_budget.json").read_text())["max_iterations"] == 15
    assert too_low["type"] == "host.error" and "already ran" in too_low["message"]


def test__ensemble__pin_by_number_exclude_by_name__dir_names_in_control(
    fitting: HostHarness,
) -> None:
    reply = fitting.request(
        {"type": "ensemble", "pin": ["1"], "exclude": ["fake_exp_1"]},
    )
    unknown = fitting.request({"type": "ensemble", "pin": ["42"]})

    assert reply["ensemble"]["pin"] == ["001_baseline"]
    assert reply["ensemble"]["exclude"][0].endswith("_fake_exp_1")
    assert unknown["type"] == "host.error"
    assert "no experiment '42'" in unknown["message"]


def test__ensemble__single_on_keeps_pins_then_off__in_control_and_changes(
    fitting: HostHarness,
) -> None:
    fitting.request({"type": "ensemble", "pin": ["1"]})
    on = fitting.request({"type": "ensemble", "single": True, "via": "command"})
    pinned = fitting.request({"type": "ensemble", "exclude": ["fake_exp_1"]})
    off = fitting.request({"type": "ensemble", "single": False})
    bad = fitting.request({"type": "ensemble", "single": "yes"})

    changes = [c["change"] for c in read_meta(fitting.host.session_dir)["changes"]]
    assert on["ensemble"] == {"pin": ["001_baseline"], "exclude": [], "single": True}
    assert pinned["ensemble"]["single"] is True  # a pin leaves the choice alone
    assert off["ensemble"]["single"] is False
    assert (
        steering.single_model(next(fitting.host.work_dir.glob("experiments*"))) is False
    )
    assert "ensemble: single on" in changes and "ensemble: single off" in changes
    assert (
        bad["type"] == "host.error" and "single must be true or false" in bad["message"]
    )


def _records(work: Path, *rows: tuple[int, str, str, str]) -> None:
    session = work / "experiments_abc"
    session.mkdir(parents=True, exist_ok=True)
    (session / "experiments.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "name": name,
                    "description": description,
                    "status": status,
                    "metrics": {"score": 0.8} if status == "success" else {},
                    "dir": str(session / f"{n:03d}_{name}"),
                }
            )
            + "\n"
            for n, name, description, status in rows
        )
    )


def test__pause_at_data_issue__flagged_experiment__paused_once(
    harness: HostHarness,
) -> None:
    host = harness.host
    host.phase = "agent"
    _records(
        host.work_dir,
        (1, "baseline", "Baseline, no preprocessing", "success"),
        (2, "ratio", "Adds a ratio", "success"),
        (3, "drop_id", "Data issue: game_id repeats in 945 rows", "success"),
        (4, "elo", "On top of drop_id: Elo features", "success"),
    )

    host._pause_at_data_issue(host.progress())
    first = steering.read_control(host.work_dir)
    steering.write_control(host.work_dir, paused=False)  # the user resumes
    host._pause_at_data_issue(host.progress())

    assert first["paused"] is True
    assert first["data_issue"] == "003_drop_id"
    assert "ensemble" not in first  # nothing is kept out of the model
    assert steering.read_control(host.work_dir)["paused"] is False


@pytest.mark.parametrize(
    ("status", "phase"), [("error", "agent"), ("success", "agent"), ("flag", "retrain")]
)
def test__pause_at_data_issue__failed_flag_none_or_model_being_built__not_paused(
    harness: HostHarness, status: str, phase: str
) -> None:
    host = harness.host
    host.phase = phase
    flagged = status != "success"
    description = "Data issue: game_id repeats" if flagged else "Adds a ratio"
    _records(
        host.work_dir,
        (1, "baseline", "Baseline, no preprocessing", "success"),
        (2, "drop_id", description, "error" if status == "error" else "success"),
    )

    host._pause_at_data_issue(host.progress())

    control = steering.read_control(host.work_dir)
    assert "data_issue" not in control
    assert not control.get("paused")


def test__base__experiment__agent_told_its_script(
    fitting: HostHarness, tmp_path: Path
) -> None:
    reply = fitting.request({"type": "base", "experiment": "1"})

    assert reply["via"] == "steer" and reply["text"] == "build on 001_baseline"
    fitting.wait_for(lambda e: e["type"] == "agent.steer", timeout=30)
    assert "build on 001_baseline" in _agent_prompts(tmp_path, until="build on")


def test__fit__approval_at_start__only_the_baseline_runs_unasked(
    harness: HostHarness, tmp_path: Path
) -> None:
    from autofit import steering

    csv = churn_csv(tmp_path / "churn.csv")
    config = {k: v for k, v in CONFIG.items() if k != "use_portfolio"}
    harness.request(
        {
            "type": "fit",
            "data": {"csv": str(csv), "target": "churn"},
            "config": {**config, "max_iterations": 8},
            "approval": True,
        },
    )
    control_at_start = steering.read_control(harness.host.work_dir)
    harness.wait_for(lambda e: e["type"] in ("fit.result", "fit.error"), timeout=120)

    session = next(harness.host.work_dir.glob("experiments*"))
    names = [
        json.loads(line)["name"]
        for line in (session / "experiments.jsonl").read_text().splitlines()
    ]
    assert control_at_start["approval"] is True and not control_at_start["paused"]
    assert names[0] == "baseline"
    assert not [n for n in names if n.startswith("portfolio_")]
    assert harness.host.config["use_portfolio"] is False
    assert (
        "reviews each experiment" in (harness.host.work_dir / "context.md").read_text()
    )


def test__steer__fit_past_the_agent_loop__kept_as_a_note(
    harness: HostHarness,
) -> None:
    harness.host.state, harness.host.phase = "fitting", "retrain"

    reply = harness.request({"type": "steer", "text": "try ratios"})

    assert reply["via"] == "note" and reply["reason"].startswith("the agent has")
    assert [(m["text"], m["state"]) for m in harness.host.messages] == [
        ("try ratios", "note")
    ]


def test__decide__by_number_or_unknown__resolved_against_waiting_only(
    fitting: HostHarness,
) -> None:
    import threading

    from autofit import steering

    fitting.request({"type": "approval", "on": True})
    session = next(fitting.host.work_dir.glob("experiments*"))
    script = session / "009_user_idea" / "train.py"
    script.parent.mkdir()
    script.write_text('experiment_name="user_idea"\n')
    threading.Thread(
        target=lambda: steering.gate(script, timeout_s=30), daemon=True
    ).start()
    fitting.wait_for(lambda e: e["type"] == "experiment.pending")

    unknown = fitting.request(
        {"type": "decide", "experiment": "../../session"},
    )
    by_number = fitting.request({"type": "decide", "experiment": "9"})

    assert unknown["type"] == "host.error"
    assert "is not waiting for a decision" in unknown["message"]
    assert by_number["experiment"] == "009_user_idea"


def test__budget__outside_the_agent_loop__error(harness: HostHarness) -> None:
    harness.host.state, harness.host.phase = "fitting", "setup"

    reply = harness.request({"type": "budget", "max_iterations": 9})

    assert reply["type"] == "host.error" and "while the agent runs" in reply["message"]


def test__stop__during_the_baseline__said_to_wait_for_it(harness: HostHarness) -> None:
    harness.host.state, harness.host.phase = "fitting", "setup"

    reply = harness.request({"type": "stop"})

    assert reply["type"] == "fit.stop_requested"
    assert reply["baseline"] is True and not reply["finishing"]


def test__stop__experiment_running__named_as_dropped(fitting: HostHarness) -> None:
    from autofit import steering

    session = next(fitting.host.work_dir.glob("experiments*"))
    script = session / "009_user_idea" / "train.py"
    script.parent.mkdir()
    script.write_text('evaluate(p, experiment_name="user_idea")\n')
    steering.mark_running(script)

    reply = fitting.request({"type": "stop"})
    meta = read_meta(fitting.host.session_dir)

    assert reply["dropped"] == ["009_user_idea"] and reply["baseline"] is False
    assert meta["dropped"] == ["009_user_idea"]  # what status shows while it stops


def test__continue__paused_session__next_round_runs_unpaused(
    harness: HostHarness, tmp_path: Path
) -> None:
    from autofit import steering

    _fit(harness, tmp_path)
    steering.write_control(harness.host.work_dir, paused=True)

    harness.request({"type": "continue", "iterations": 1})
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)

    assert steering.read_control(harness.host.work_dir)["paused"] is False


def _waiting(fitting: HostHarness, name: str = "009_user_idea") -> list:
    """An experiment of the agent waiting at the gate in approval mode."""
    import threading

    from autofit import steering

    fitting.request({"type": "approval", "on": True})
    session = next(fitting.host.work_dir.glob("experiments*"))
    script = session / name / "train.py"
    script.parent.mkdir()
    script.write_text(
        'evaluate(p, experiment_name="user_idea", description="an idea")\n'
    )
    outcome: list = []
    threading.Thread(
        target=lambda: outcome.append(steering.gate(script, timeout_s=60)),
        daemon=True,
    ).start()
    fitting.wait_for(lambda e: e["type"] == "experiment.pending")
    return outcome


def _settled(outcome: list, timeout: float = 10) -> list:
    """`outcome` once the gate's thread has returned.

    The gate sees a decision a moment after the host made it, so its answer can
    come after the fit's own events.
    """
    deadline = time.monotonic() + timeout
    while not outcome and time.monotonic() < deadline:
        time.sleep(0.05)
    return outcome


def test__stop__experiment_waits_for_approval__skipped_and_the_fit_ends(
    fitting: HostHarness,
) -> None:
    from autofit import steering

    outcome = _waiting(fitting)

    stopped = fitting.request({"type": "stop"})
    steered = fitting.request({"type": "steer", "text": "tenure is in months"})
    result = fitting.wait_for(lambda e: e["type"] in ("fit.result", "fit.error"))
    for _ in range(40):  # the gate's thread may return after the fit's result
        if outcome:
            break
        time.sleep(0.25)

    assert stopped["skipped"] == ["009_user_idea"] and stopped["dropped"] == []
    outcome = _settled(outcome)
    assert outcome and outcome[0].startswith("The user stopped the session")
    assert steering.held(fitting.host.work_dir) == 0
    assert steering.pending(fitting.host.work_dir) == []
    assert steered["via"] == "note" and steered["reason"] == "the agent is stopping"
    assert result["type"] == "fit.result" and result["stop_reason"] == "stop"
    meta = read_meta(fitting.host.session_dir)
    assert meta["stop_reason"] == "stop" and not meta["stopping"]
    assert meta["decisions"][-1]["action"] == "skip"
    assert meta["decisions"][-1]["via"] is None
    assert [m["text"] for m in meta["messages"] if m["state"] == "note"] == [
        "tenure is in months"
    ]


def test__decide__twice__second_refused_with_the_first_decision(
    fitting: HostHarness,
) -> None:
    _waiting(fitting)

    first = fitting.request(
        {"type": "decide", "action": "approve", "via": "card"},
    )
    second = fitting.request(
        {"type": "decide", "action": "skip", "experiment": "9", "via": "cli"},
    )

    assert first["type"] == "experiment.decided" and first["via"] == "card"
    assert second["type"] == "host.error"
    assert second["message"] == "already decided: approve"
    decisions = read_meta(fitting.host.session_dir)["decisions"]
    assert [(d["experiment"], d["action"], d["via"]) for d in decisions] == [
        ("009_user_idea", "approve", "card")
    ]


def test__base_and_pin__experiment_that_never_ran__refused(
    fitting: HostHarness,
) -> None:
    session = next(fitting.host.work_dir.glob("experiments*"))
    (session / "009_skipped_idea").mkdir()

    based = fitting.request({"type": "base", "experiment": "9"})
    pinned = fitting.request({"type": "ensemble", "pin": ["skipped_idea"]})
    unpinned = fitting.request({"type": "ensemble", "clear": ["1"]})

    assert based["type"] == "host.error" and "never ran" in based["message"]
    assert pinned["type"] == "host.error" and "never ran" in pinned["message"]
    assert unpinned["type"] == "host.error"
    assert unpinned["message"] == "experiment '1' is neither pinned nor excluded"


@pytest.mark.parametrize(
    ("state", "command", "message"),
    [
        ("fitted", {"type": "continue", "iterations": 0}, "iterations must be"),
        ("fitting", {"type": "budget", "max_iterations": 0}, "must be at least 1"),
    ],
)
def test__handle__count_below_one__refused_before_anything_runs(
    harness: HostHarness, state: str, command: dict, message: str
) -> None:
    harness.host.state, harness.host.phase = state, "agent"

    reply = harness.request(command)

    assert reply["type"] == "host.error" and message in reply["message"]
    assert harness.host.state == state


def test__pause__agent_loop_over__refused_with_the_phase(harness: HostHarness) -> None:
    harness.host.state, harness.host.phase = "fitting", "retrain"

    reply = harness.request({"type": "pause"})
    budget = harness.request({"type": "budget", "max_iterations": 9})

    assert reply["message"] == "nothing to pause: the agent has finished (now: retrain)"
    assert budget["message"] == (
        "the budget can change only while the agent runs (now: retrain)"
    )


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"max_iterations": 0}, "max_iterations must be at least 1"),
        ({"timeout": 30}, "timeout must be at least 60 seconds per fold"),
        ({"timeout": "long"}, "timeout must be at least 60 seconds per fold"),
        ({"metric": "auc"}, "unknown metric 'auc'"),
        ({"metric": "roc_auc", "metric_file": "/m.py"}, "metric or metric_file, not"),
        ({"metric_file": "/no/such_metric.py"}, "is not a .py file"),
        ({"metric": "rmse", "postprocess": "cut_points"}, "tunes qwk, not rmse"),
        ({"metric": "qwk", "postprocess": "round"}, "unknown postprocess 'round'"),
        ({"n_splits": 1}, "n_splits must be at least 2"),
        ({"n_repeats": 0}, "n_repeats must be at least 1 or auto"),
        ({"single_fold": "yes"}, "single_fold must be true or false"),
        (
            {"model": "claude-sonnet-5-5"},
            "the agent runs on claude-opus-5-6, claude-fable-5-2",
        ),
        ({"effort": "extreme"}, "unknown effort level 'extreme'"),
    ],
)
def test__fit__bad_settings__refused_before_the_fit(
    harness: HostHarness, tmp_path: Path, config: dict, message: str
) -> None:
    csv = churn_csv(tmp_path / "churn.csv")

    reply = harness.request(
        {"type": "fit", "data": {"csv": str(csv), "target": "churn"}, "config": config},
    )

    assert reply["type"] == "host.error" and message in reply["message"]
    assert harness.host.state == "idle"


@pytest.mark.parametrize(
    ("rows", "single_class", "message"),
    [(6, False, "6 rows: 4-fold"), (200, True, "a single class")],
)
def test__fit__data_it_cannot_fit__fit_error(
    harness: HostHarness,
    tmp_path: Path,
    rows: int,
    single_class: bool,
    message: str,
) -> None:
    import pandas as pd

    csv = churn_csv(tmp_path / "churn.csv", n=rows)
    if single_class:
        df = pd.read_csv(csv)
        df["churn"] = 1
        df.to_csv(csv, index=False)

    reply = harness.request(
        {"type": "fit", "data": {"csv": str(csv), "target": "churn"}, "config": CONFIG},
    )

    assert reply["type"] == "fit.error" and message in reply["message"]
    assert not reply["message"].startswith("ValueError")


@pytest.mark.parametrize("task", ["classification", "regression"])
def test__metric_mismatch__custom_metric_name__left_to_its_own_check(task: str) -> None:
    from autofit.session.host import metric_mismatch

    assert metric_mismatch("call_cost", task) is None
    assert metric_mismatch("rmse", "classification") is not None


def test__fit__watch_during_metric_setup__announces_the_page_that_updates(
    harness: HostHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.session import host

    csv = yes_no(churn_csv(tmp_path / "churn.csv"))
    metric = tmp_path / "churn_metric.py"
    metric.write_text(CALL_COST)
    check_data = host.check_data

    def check_while_watching(X: pd.DataFrame, y: pd.Series, config: dict) -> None:
        # The metric copy has created the work directory before setup is complete.
        harness.host._watch_once()
        check_data(X, y, config)

    monkeypatch.setattr(host, "check_data", check_while_watching)
    started = harness.request(
        {
            "type": "fit",
            "data": {"csv": str(csv), "target": "churn"},
            "config": {**CONFIG, "metric": None, "metric_file": str(metric)},
            "report_dir": str(tmp_path),
        }
    )
    live = tmp_path / f"autofit-live-{harness.host.session_id}.html"
    assert started["live"] == str(live)
    assert "churn.csv" in live.read_text()
    harness.wait_for(lambda e: e["type"] == "fit.result")
    assert "The session has ended" in live.read_text()


def test__fit__metric_file_with_a_flipped_direction__fit_error_before_the_baseline(
    harness: HostHarness, tmp_path: Path
) -> None:
    csv = yes_no(churn_csv(tmp_path / "churn.csv"))
    metric = tmp_path / "churn_metric.py"
    metric.write_text(CALL_COST.replace("= False", "= True"))
    config = {**CONFIG, "metric": None, "metric_file": str(metric)}

    reply = harness.request(
        {"type": "fit", "data": {"csv": str(csv), "target": "churn"}, "config": config},
    )

    assert reply["type"] == "fit.error"
    assert "the perfect ones must score higher" in reply["message"]
    assert not list(harness.host.work_dir.glob("experiments*"))
    assert harness.host.custom_metric is None  # a refit names no custom metric


def test__continue__setup_never_finished__refused_before_the_round_starts(
    harness: HostHarness,
) -> None:
    import pandas as pd

    harness.host.state = "interrupted"
    harness.host.train = (pd.DataFrame({"a": [1, 2]}), pd.Series([0, 1]))

    reply = harness.request({"type": "continue", "iterations": 2})

    assert reply["type"] == "host.error"
    assert "setup did not finish" in reply["message"]
    assert harness.host.round == 1


def test__fit__baseline_fails__stopped_before_the_agent_with_the_error(
    harness: HostHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken(FakeTabPFNClassifier):
        def fit(self, X: object, y: object) -> None:
            raise RuntimeError("the API is down")

    monkeypatch.setitem(models.MODEL_REGISTRY, "tabpfn", Broken)

    result = _fit(harness, tmp_path)

    assert result["type"] == "fit.error"
    meta = read_meta(harness.host.session_dir)
    assert meta["state"] == "failed" and harness.host.state == "failed"
    assert meta["stop_reason"] == "error"
    assert meta["last_error"].startswith("the baseline failed")
    assert "the API is down" in meta["last_error"]
    assert (
        not (tmp_path / "claude_commands.jsonl").exists()
        or "fake_exp" not in (tmp_path / "claude_commands.jsonl").read_text()
    )


def test__on_hook__turn_limit__the_fit_ends_by_it(harness: HostHarness) -> None:
    harness.host.on_hook({"type": "agent.turn_limit", "max_turns": 7})

    assert harness.host.stop_reason == "turn_limit"


def test__maybe_exit__last_client_gone__socket_closed_before_the_host_ends(
    tmp_path: Path,
) -> None:
    import socket

    from autofit.session.host import Host

    (tmp_path / "s").mkdir()
    host = Host(tmp_path / "s", "s")
    host.listen()
    path = host.socket_path
    assert path is not None and path.exists()

    host._maybe_exit()

    assert host.done.is_set() and not path.exists()
    assert read_meta(tmp_path / "s")["socket"] is None
    with pytest.raises(OSError):
        socket.socket(socket.AF_UNIX).connect(str(path))
    replies: list[str] = []
    host.handle({"type": "audience", "audience": "beginner", "id": "x"}, replies.append)
    refused = json.loads(replies[0])
    assert refused["type"] == "host.error" and refused["retry"] is True
    host.events_log.close()


def test__maybe_exit__while_the_report_text_is_written__the_host_stays(
    tmp_path: Path,
) -> None:
    from autofit.session.host import Host

    (tmp_path / "s").mkdir()
    host = Host(tmp_path / "s", "s")
    host.state = "fitted"
    host.text_done.clear()

    host._maybe_exit()
    stayed = not host.done.is_set()
    host.text_done.set()
    host._maybe_exit()

    assert stayed and host.done.is_set()
    host.events_log.close()


def test__finish__the_host_is_held_from_before_fitted_until_the_text(
    harness: HostHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    host = harness.host
    seen = []
    set_state = host.set_state

    def watch(state: str) -> None:
        seen.append((state, host.text_done.is_set()))
        set_state(state)

    monkeypatch.setattr(host, "set_state", watch)
    monkeypatch.setattr("autofit.session.host._dump", lambda *a, **k: None)
    monkeypatch.setattr(
        "autofit.session.sessions.write_model_versions", lambda *a, **k: None
    )

    host._finish(types.SimpleNamespace(session_dir_=str(tmp_path)))
    held = not host.text_done.is_set()
    host.config["report_model"] = None
    host._write_report_text(types.SimpleNamespace(session_dir_=str(tmp_path)))

    assert seen == [("fitted", False)] and held and host.text_done.is_set()


def test__write_report_text__its_cost_counts_and_survives_a_new_round(
    harness: HostHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from autofit.core import report

    host = harness.host
    host.agent_cost, host._usage_base = 0.5, (0.5, 100)
    monkeypatch.setattr(
        report,
        "add_text",
        lambda *a, **k: {"source": "llm", "cost_usd": 0.03, "note": None},
    )

    host._write_report_text(
        types.SimpleNamespace(session_dir_=str(tmp_path), model="claude-opus-5-6")
    )
    host.on_hook({"type": "agent.usage", "stats": {"cost": 0.1, "tokens": {}}})

    assert host.text_done.is_set()
    assert host.agent_cost == pytest.approx(0.63)


@pytest.mark.parametrize("via", ["command", "rule"])
def test__decide__via_command_or_rule__recorded(fitting: HostHarness, via: str) -> None:
    _waiting(fitting)

    decided = fitting.request(
        {"type": "decide", "action": "approve", "via": via},
    )
    bogus = fitting.request(
        {"type": "decide", "action": "approve", "via": "email"},
    )

    assert decided["via"] == via
    assert read_meta(fitting.host.session_dir)["decisions"][-1]["via"] == via
    assert bogus["type"] == "host.error" and "unknown via 'email'" in bogus["message"]


def test__budget__lowered_to_what_ran__waiting_experiment_skipped(
    fitting: HostHarness,
) -> None:
    outcome = _waiting(fitting)
    done = fitting.host.progress().n_done

    reply = fitting.request({"type": "budget", "max_iterations": done})
    fitting.wait_for(lambda e: e["type"] == "agent.steer", timeout=30)

    assert reply["skipped"] == ["009_user_idea"]
    decision = read_meta(fitting.host.session_dir)["decisions"][-1]
    assert decision["action"] == "skip" and decision["text"] == "the budget is used up"
    outcome = _settled(outcome)
    assert outcome and "the budget is used up" in outcome[0]


def test__ensemble__while_the_final_model_is_built__refused(
    harness: HostHarness,
) -> None:
    harness.host.state, harness.host.phase = "fitting", "retrain"

    reply = harness.request({"type": "ensemble", "pin": ["1"]})

    assert reply["type"] == "host.error"
    assert "apply to the next round (now: retrain)" in reply["message"]


def test__continue__no_tabpfn_token__refused_before_the_round_starts(
    harness: HostHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fit(harness, tmp_path)
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)

    reply = harness.request({"type": "continue", "iterations": 1})

    assert reply["type"] == "host.error" and "no TabPFN API token" in reply["message"]
    assert harness.host.state == "fitted"


def _agent_starts(tmp_path: Path) -> list[tuple[str, str]]:
    """The model and effort each agent run started with, in order."""
    lines = (tmp_path / "claude_commands.jsonl").read_text().splitlines()
    entries = [json.loads(line) for line in lines]
    return [(e["model"], e["effort"]) for e in entries if e.get("type") == "started"]


def test__fit__model_and_effort_by_loose_names__stored_and_run_by_their_ids(
    harness: HostHarness, tmp_path: Path
) -> None:
    result = _fit(harness, tmp_path, model="Fable 5.2", effort="xhigh")

    assert result["type"] == "fit.result", result.get("message")
    config = read_meta(harness.host.session_dir)["config"]
    assert (config["model"], config["effort"]) == ("claude-fable-5-2", "xhigh")
    assert set(_agent_starts(tmp_path)) == {("claude-fable-5-2", "xhigh")}


def test__continue__new_model_and_effort__this_round_and_the_next_use_them(
    harness: HostHarness, tmp_path: Path
) -> None:
    _fit(harness, tmp_path)
    harness.wait_for(lambda e: e["type"] == "report.text")
    after = len(harness.events)

    reply = harness.request(
        {"type": "continue", "iterations": 1, "model": "fable", "effort": "max"}
    )
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)
    written = harness.wait_for(lambda e: e["type"] == "report.text", after=after)
    assert written["model"] == reply["model"]
    harness.request({"type": "continue", "iterations": 1})
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 3)

    assert (reply["model"], reply["effort"]) == ("claude-fable-5-2", "max")
    starts = _agent_starts(tmp_path)
    assert starts[0] == ("claude-opus-5-6", "high")
    assert starts[-2:] == [("claude-fable-5-2", "max")] * 2
    config = read_meta(harness.host.session_dir)["config"]
    assert (config["model"], config["effort"]) == ("claude-fable-5-2", "max")


def test__continue__another_agent__its_account_asked_not_the_last_rounds(
    harness: HostHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.session import host as host_module

    monkeypatch.setattr(
        host_module,
        "_agent_account",
        lambda model: "api_key" if str(model).startswith("gpt-") else "plan",
    )
    _fit(harness, tmp_path)
    harness.wait_for(lambda e: e["type"] == "report.text")
    assert harness.host.agent_account == "plan"
    # The round's agent quits at once: only who pays matters here.
    monkeypatch.setattr(host_module.Host, "_check_agent", staticmethod(lambda *a: None))

    after = len(harness.events)
    harness.request({"type": "continue", "iterations": 1, "model": "codex"})
    harness.wait_for(lambda e: e["type"] in ("fit.result", "fit.error"), after=after)

    assert harness.host.agent_account == "api_key"
    assert read_meta(harness.host.session_dir)["agent_account"] == "api_key"


def test__fit__spending_cap_with_an_agent_that_reports_at_turn_end__refused(
    harness: HostHarness, tmp_path: Path
) -> None:
    csv = churn_csv(tmp_path / "churn.csv")

    reply = harness.request(
        {
            "type": "fit",
            "data": {"csv": str(csv), "target": "churn"},
            "config": {**CONFIG, "model": "codex"},
            "max_cost_usd": 5,
        }
    )

    assert reply["type"] == "host.error"
    assert "spending cap (max_cost_usd) cannot hold" in reply["message"]
    assert harness.host.state == "idle"


@pytest.mark.parametrize("offered", [True, False])
def test__continue__saved_model_not_the_default__kept_while_offered(
    harness: HostHarness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offered: bool,
) -> None:
    from autofit import agents

    claude = agents.by_name("claude")
    saved = claude.models[-1]
    assert saved != agents.DEFAULT_MODEL
    _fit(harness, tmp_path, model=saved, effort="low")
    if not offered:  # a later Autofit dropped it
        monkeypatch.setattr(claude, "models", claude.models[:-1])
        named = harness.request({"type": "continue", "iterations": 1, "model": saved})
        assert named["type"] == "host.error"  # asked for by name: not replaced

    reply = harness.request({"type": "continue", "iterations": 1})
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)

    expected = saved if offered else agents.DEFAULT_MODEL
    assert reply["model"] == expected
    starts = _agent_starts(tmp_path)
    assert (starts[0], starts[-1]) == ((saved, "low"), (expected, "low"))
    assert read_meta(harness.host.session_dir)["config"]["model"] == expected


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"model": "haiku"}, "the agent runs on claude-opus-5-6, claude-fable-5-2"),
        ({"effort": "extreme"}, "unknown effort level 'extreme'"),
    ],
)
def test__continue__unknown_model_or_effort__refused_and_the_session_kept(
    harness: HostHarness, tmp_path: Path, change: dict, message: str
) -> None:
    _fit(harness, tmp_path)

    reply = harness.request({"type": "continue", "iterations": 1, **change})

    assert reply["type"] == "host.error" and message in reply["message"]
    assert harness.host.state == "fitted"
    assert harness.host.config["model"] == "claude-opus-5-6"


def test__claude_code_too_old_for_the_default_model__refused_before_anything_runs(
    harness: HostHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.session.host import CommandError, Host

    monkeypatch.setenv("FAKE_CLAUDE_VERSION", "2.1.353 (Claude Code)")
    with pytest.raises(CommandError, match="Claude Code 2.1.353 is too old"):
        Host._check_agent({})

    # A session on another model starts and goes on; a move to the default does not.
    _fit(harness, tmp_path, model="claude-opus-5-5")
    moved = harness.request({"type": "continue", "iterations": 1, "model": "opus"})
    assert moved["type"] == "host.error" and "is too old" in moved["message"]
    assert harness.host.state == "fitted"
    reply = harness.request({"type": "continue", "iterations": 1})
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)
    assert reply["model"] == "claude-opus-5-5"


def test__continue__the_round_starts__phase_moves_with_the_state(
    harness: HostHarness, tmp_path: Path
) -> None:
    _fit(harness, tmp_path)
    assert harness.host.phase == "done"

    harness.send({"type": "continue", "iterations": 1})
    meta = read_meta(harness.host.session_dir)
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)

    assert (meta["state"], meta["phase"]) == ("fitting", "agent")


def test__continue__interrupted_without_a_count__resumes_with_what_was_left(
    harness: HostHarness, tmp_path: Path
) -> None:
    _fit(harness, tmp_path, max_iterations=6)
    session = next(harness.host.work_dir.glob("experiments*"))
    budget = json.loads((session / "_budget.json").read_text())
    (session / "_budget.json").write_text(
        json.dumps({**budget, "max_iterations": harness.host.progress().n_done + 2})
    )
    (harness.host.session_dir / "model.pkl").unlink()
    harness.host.state = "interrupted"

    reply = harness.request({"type": "continue"})
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)

    assert reply["resumed"] and reply["iterations"] == 2


def test__message__summary_at_the_end__not_taken_as_its_answer(
    harness: HostHarness,
) -> None:
    from autofit import hooks

    host = harness.host
    host.state, host.phase = "fitting", "agent"
    host._tell_agent("drop V27", text="drop V27", kind="steer")
    hooks.drain_commands()

    host.on_hook({"type": "agent.read", "text": "drop V27"})
    host.on_hook({"type": "agent.said", "text": "None beat the best.", "final": True})

    message = read_meta(host.session_dir)["messages"][-1]
    assert message["state"] == "read" and message["reply"] is None
    assert read_meta(host.session_dir)["said"][-1]["text"] == "None beat the best."


def test__agent_went_on__its_stop_message_superseded_and_logged(
    harness: HostHarness,
) -> None:
    from autofit.session import control

    host = harness.host
    host.state, host.phase = "fitting", "agent"
    host.on_hook({"type": "agent.said", "text": "Ratios next.", "tool": "Bash: x"})
    host.on_hook({"type": "agent.said", "text": "I stopped after 10 of the 37."})

    host.on_hook({"type": "agent.went_on", "records": 13, "total": 40})

    said = read_meta(host.session_dir)["said"]
    assert said[-1]["superseded"] and "superseded" not in said[-2]
    status = control.status(host.session_dir, session_root=host.session_dir.parent)
    assert status["last_said"]["text"] == "Ratios next."
    log = control.log(host.session_dir, session_root=host.session_dir.parent)["log"]
    assert log[-1]["who"] == "autofit" and "13 of 40" in log[-1]["text"]


def test__agent_went_on__stop_without_words__no_earlier_message_superseded(
    harness: HostHarness,
) -> None:
    host = harness.host
    host.state, host.phase = "fitting", "agent"
    host.on_hook({"type": "agent.said", "text": "Noted: months."})  # an answer

    host.on_hook(
        {"type": "agent.went_on", "records": 3, "total": 40, "stop_said": False}
    )

    assert "superseded" not in read_meta(host.session_dir)["said"][-1]


def test__results__agent_closing__its_last_final_message_of_this_round(
    harness: HostHarness,
) -> None:
    from autofit.session import control

    host = harness.host
    host.state, host.phase = "fitting", "agent"
    host.on_hook({"type": "agent.said", "text": "Round one done.", "final": True})
    host.on_hook({"type": "agent.said", "text": "Ratios next.", "tool": "Bash: x"})
    host.on_hook(
        {"type": "agent.said", "text": "035 did not hold on a rerun.", "final": True}
    )
    root = host.session_dir.parent

    closing = control.results(host.session_dir, session_root=root)["agent_closing"]
    host.round_started = time.time() + 1  # a new round, that has not closed yet
    host.save_meta()
    next_round = control.results(host.session_dir, session_root=root)

    assert closing == "035 did not hold on a rerun."
    assert next_round["agent_closing"] is None


def test__load_test_set__training_columns_in_order__target_extra_fold_left_out() -> (
    None
):
    from autofit.session.host import load_test_set

    X = pd.DataFrame({"b": [1], "a": [2], "fold": [0]})
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "test.csv"
        pd.DataFrame({"id": [7, 8], "a": [3, 4], "b": [5, 6], "y": [0, 1]}).to_csv(
            path, index=False
        )
        rows = load_test_set(str(path), X, target="y")
        pd.DataFrame({"a": [3]}).to_csv(path, index=False)
        with pytest.raises(ValueError, match=r"lacks training columns: \['b'\]"):
            load_test_set(str(path), X, target="y")

    assert list(rows.columns) == ["b", "a"] and rows["b"].tolist() == [5, 6]
    assert load_test_set(None, X, target="y") is None


def test__finish__messages_never_acted_on__kept_for_the_next_round(
    harness: HostHarness, tmp_path: Path
) -> None:
    from autofit import hooks

    host = harness.host
    host.state, host.phase = "fitting", "agent"
    for text in ("tenure is in months", "try tenure buckets", "monthly is dollars"):
        host._tell_agent(text, text=text, kind="steer")
    hooks.drain_commands()
    host.on_hook({"type": "agent.read", "text": "tenure is in months"})
    host.on_hook({"type": "agent.said", "text": "Noted: months."})
    host.on_hook({"type": "agent.read", "text": "try tenure buckets"})
    # A user experiment ran after it, yet it may have been a fact: kept, not lost.
    _records(host.work_dir, (1, "user_tenure_buckets", "User request", "success"))

    host._keep_undelivered()

    assert [(m["state"], m["reply"]) for m in host.messages] == [
        ("answered", "Noted: months."),
        ("note", None),
        ("note", None),
    ]


def test__restore__host_ended_mid_round__open_messages_become_notes(
    harness: HostHarness,
) -> None:
    from autofit import hooks
    from autofit.session.host import Host

    host = harness.host
    host.state, host.phase = "fitting", "agent"
    host._tell_agent("drop column X", text="drop column X", kind="steer")
    hooks.drain_commands()

    restored = Host(host.session_dir, host.session_id)
    restored.restore()

    assert [m["state"] for m in restored.messages] == ["note"]


def test__finish__read_and_never_acted_on__a_note(harness: HostHarness) -> None:
    from autofit import hooks

    host = harness.host
    host.state, host.phase = "fitting", "agent"
    host._tell_agent("try ratios", text="try ratios", kind="steer")
    # The loop handed it back from the inbox: no tool call came after it.
    hooks.send_command({"type": "steer", "text": "try ratios", "user": False})
    host.on_hook({"type": "agent.read", "text": "try ratios"})

    host._keep_undelivered()

    assert host.messages[-1]["state"] == "note"
    assert hooks.drain_commands() == []


def test__continue__audience_set__told_to_the_agent_every_round(
    harness: HostHarness, tmp_path: Path
) -> None:
    _fit(harness, tmp_path)
    harness.request({"type": "audience", "audience": "beginner"})

    harness.request({"type": "continue", "iterations": 1})
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)

    context = (harness.host.work_dir / "context.md").read_text()
    assert "The user is new to machine learning" in context


def test__continue__round_ended_on_an_error__resumes_the_budget_left(
    harness: HostHarness, tmp_path: Path
) -> None:
    _fit(harness, tmp_path, max_iterations=6)
    session = next(harness.host.work_dir.glob("experiments*"))
    budget = json.loads((session / "_budget.json").read_text())
    (session / "_budget.json").write_text(
        json.dumps({**budget, "max_iterations": harness.host.progress().n_done + 1})
    )
    harness.host.stop_reason = "error"  # round 1's model.pkl stays

    reply = harness.request({"type": "continue"})
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)

    assert reply["resumed"] and reply["iterations"] == 1


def test__continue__final_model_failed_after_the_budget__rebuilt_without_experiments(
    harness: HostHarness, tmp_path: Path
) -> None:
    _fit(harness, tmp_path, max_iterations=6)
    host = harness.host
    done = host.progress().n_done
    (host.session_dir / "model.pkl").unlink()
    host.stop_reason = "error"  # the retrain broke off; every experiment scored
    host.messages.append(
        {"id": "m1", "text": "try ratios", "prompt": "try ratios", "state": "note"}
    )

    reply = harness.request({"type": "continue"})
    # Set with the round's start: no client ever sees `agent` for a rebuild.
    phase_at_start = host.phase
    result = harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)

    assert phase_at_start in ("retrain", "done")
    assert reply["rebuild"] and reply["iterations"] == 0 and not reply["resumed"]
    assert host.progress().n_done == done
    assert (host.session_dir / "model.pkl").exists()
    assert result["stop_reason"] == "budget"
    continued = [e for e in harness.events if e["type"] == "fit.continued"][-1]
    assert continued["rebuild"] and continued["notes"] == []

    # The note waits for the next round with experiments.
    assert host.messages[-1]["state"] == "note"


def test__continue__agent_limit_after_the_whole_budget__runs_five_more(
    harness: HostHarness, tmp_path: Path
) -> None:
    _fit(harness, tmp_path, max_iterations=6)
    # The fit built the model from the best so far: nothing to rebuild.
    harness.host.stop_reason = "agent_limit"

    reply = harness.request({"type": "continue"})
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)

    assert not reply["rebuild"] and not reply["resumed"] and reply["iterations"] == 5


def test__continue__flags_the_client_sends__ignored(
    harness: HostHarness, tmp_path: Path
) -> None:
    _fit(harness, tmp_path, max_iterations=6)
    done = harness.host.progress().n_done

    reply = harness.request(
        {"type": "continue", "iterations": 1, "rebuild": True, "resumed": True}
    )
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)

    assert not reply["rebuild"] and not reply["resumed"]
    assert harness.host.progress().n_done == done + 1


def test__continue__single_on_after_the_fit__rebuilt_alone_without_experiments(
    harness: HostHarness, tmp_path: Path
) -> None:
    _fit(harness, tmp_path, max_iterations=6)
    host = harness.host
    done = host.progress().n_done
    harness.request({"type": "ensemble", "single": True})

    reply = harness.request({"type": "continue"})
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)
    again = harness.request({"type": "continue"})
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 3)

    session = next(host.work_dir.glob("experiments*"))
    built = json.loads((session / "final_model.json").read_text())
    assert reply["rebuild"] and reply["iterations"] == 0
    assert built["weights"] is None and built["controls"]["single"] is True
    # Built with the choice now: the next `continue` runs experiments again.
    assert not again["rebuild"] and again["iterations"] == 5
    assert host.progress().n_done == done + 5


def test__continue__finished_on_its_budget__still_runs_five_more(
    harness: HostHarness, tmp_path: Path
) -> None:
    _fit(harness, tmp_path, max_iterations=6)

    reply = harness.request({"type": "continue"})
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)

    assert not reply["rebuild"] and reply["iterations"] == 5


def test__check_data__predefined_folds__their_count_not_n_splits(
    tmp_path: Path,
) -> None:
    import pandas as pd

    from autofit.session.host import check_data

    y = pd.Series([0.1 * i for i in range(12)])
    two = pd.DataFrame({"x": range(12), "fold": [0, 1] * 6})
    holdout = two.assign(fold=[-1] * 9 + [0] * 3)  # the latest rows validate
    alone = two.assign(fold=[0] * 12)

    check_data(two, y, {"task": "regression", "n_splits": 8})
    check_data(holdout, y, {"task": "regression", "n_splits": 8})
    with pytest.raises(ValueError, match="no fold with rows left to train on"):
        check_data(alone, y, {"task": "regression", "n_splits": 8})
    for repeats in (3, "auto"):
        with pytest.raises(ValueError, match="leave out cv_repeats"):
            check_data(two, y, {"task": "regression", "n_repeats": repeats})
    with pytest.raises(ValueError, match="needs at least 16"):
        check_data(two.drop(columns="fold"), y, {"task": "regression"})


@pytest.mark.parametrize(
    ("args", "held_out"),
    [
        ({"rows": 40, "n_splits": 7}, [6] * 5 + [5] * 2),
        ({"rows": 40, "n_splits": 4, "n_repeats": 2}, [10] * 8),
        ({"rows": 40, "n_splits": 4, "n_repeats": None}, [10] * 4),
        ({"rows": 2_000, "n_splits": 8, "n_repeats": "auto"}, [250] * 40),
        ({"rows": 40, "n_splits": 7, "single_fold": True}, [6]),
        ({"rows": 3, "n_splits": 8, "single_fold": True}, [1]),
        ({"rows": 50, "fold_rows": [20, 15, 5]}, [20, 15, 5]),
        ({"rows": 50, "fold_rows": [20, 15], "single_fold": True}, [20]),
    ],
)
def test__scoring_plan__the_rows_each_fold_predicts(
    args: dict, held_out: list[int]
) -> None:
    from autofit.session.host import scoring_plan

    assert scoring_plan(args.pop("rows"), **args) == held_out


@pytest.mark.parametrize(
    ("args", "refused"),
    [
        ({"rows": 15, "n_splits": 8}, "needs at least 16"),
        ({"rows": 40, "n_splits": 1}, "at least 2"),
        ({"rows": 40, "n_splits": True}, "at least 2"),
        ({"rows": 40, "n_repeats": 0}, "at least 1 or auto"),
        ({"rows": 40, "n_repeats": "2"}, "at least 1 or auto"),
        (
            {"rows": 40, "fold_rows": [20, 20], "fold_column": "Fold", "n_repeats": 2},
            "'Fold' column sets the folds",
        ),
    ],
)
def test__scoring_plan__a_plan_the_fit_refuses__said(args: dict, refused: str) -> None:
    from autofit.session.host import scoring_plan

    with pytest.raises(ValueError, match=refused):
        scoring_plan(args.pop("rows"), **args)


def test__held_out__session_from_before_fold_rows__about_equal_folds() -> None:
    from autofit.session.host import Host

    host = Host.__new__(Host)
    host.config, host.profile = {}, {"rows": 40, "folds": 3, "fold_column": "fold"}

    assert host._held_out() == [14, 13, 13]
    host.config = {"single_fold": True}
    assert host._held_out() == [14]


def test__fold_column__infinite_value__refused_and_never_a_fold() -> None:
    from autofit.session.host import check_fold_column, fold_rows

    column = pd.Series([0, 1, float("inf"), -1, 1], name="fold")

    assert fold_rows(column) == [1, 2]
    with pytest.raises(ValueError, match="infinite value"):
        check_fold_column(column)


def test__data_profile__mixed_frame__kinds_missing_and_classes(tmp_path: Path) -> None:
    import pandas as pd

    from autofit.session.host import data_profile

    X = pd.DataFrame(
        {
            "tenure": [1, 2, None, 4],
            "plan": ["a", "b", "a", "b"],
            "day": ["2025-01-01", "2025-01-02", "2025-02-03", None],
            "Fold": [0, 1, 0, 1],
        }
    )
    y = pd.Series([0, 0, 0, 1])

    out = data_profile(X, y, "classification")

    assert out["rows"] == 4 and out["features"] == 3
    assert out["kinds"] == {"number": 1, "category": 1, "text": 0, "date": 1}
    assert out["missing_share"] == round(2 / 12, 4)
    assert (out["fold_column"], out["folds"]) == ("Fold", 2)
    assert (out["classes"], out["smallest_class_share"]) == (2, 0.25)


def test__audience__set_and_kept__agent_reasons_kept_too(fitting: HostHarness) -> None:
    reply = fitting.request({"type": "audience", "audience": "beginner"})
    refused = fitting.request({"type": "audience", "audience": "guru"})
    fitting.host.on_hook({"type": "agent.said", "text": "Ratios may help."})

    meta = read_meta(fitting.host.session_dir)
    assert reply["audience"] == "beginner" and meta["audience"] == "beginner"
    assert refused["type"] == "host.error" and "guru" in refused["message"]
    # The fake agent may say something of its own after this.
    assert "Ratios may help." in [s["text"] for s in meta["said"]]


def test__fit__drop_columns__gone_before_the_baseline_and_recorded(
    harness: HostHarness, tmp_path: Path
) -> None:
    import pandas as pd

    from autofit.session.host import _load

    csv = churn_csv(tmp_path / "churn.csv", refund=True)
    harness.request(
        {
            "type": "fit",
            "data": {"csv": str(csv), "target": "churn", "drop": ["refund_issued"]},
            "config": CONFIG,
            "context": "Telco churn",
        },
    )
    result = harness.wait_for(
        lambda e: e["type"] in ("fit.result", "fit.error"), timeout=120
    )

    assert result["type"] == "fit.result", result.get("message")
    session_dir = harness.host.session_dir
    X, _ = _load(session_dir / "train.pkl")
    assert "refund_issued" not in X.columns
    agent_csvs = list(harness.host.work_dir.rglob("train.csv"))
    assert agent_csvs
    assert all("refund_issued" not in pd.read_csv(p).columns for p in agent_csvs)
    meta = read_meta(session_dir)
    assert meta["data"]["drop"] == ["refund_issued"]
    assert "refund_issued" in meta["dataset"]["columns"]
    assert "refund_issued" in (harness.host.work_dir / "context.md").read_text()


@pytest.mark.parametrize(
    ("drop", "message"),
    [
        (["nope"], "no column 'nope'"),
        (["churn"], "cannot drop the target"),
        (["FOLD"], "it sets the folds"),
        ("refund_issued", "must be a list"),
    ],
)
def test__fit__drop_columns_it_cannot_drop__fit_error(
    harness: HostHarness, tmp_path: Path, drop: object, message: str
) -> None:
    csv = churn_csv(tmp_path / "churn.csv", refund=True)

    reply = harness.request(
        {
            "type": "fit",
            "data": {"csv": str(csv), "target": "churn", "drop": drop},
            "config": CONFIG,
        },
    )

    assert reply["type"] == "fit.error" and message in reply["message"]


def test__fit__lookup_tables__given_to_the_agent_kept_and_continued_with(
    harness: HostHarness, tmp_path: Path
) -> None:
    from autofit.session.host import _load
    from autofit.session.sessions import setup_line

    csv = churn_csv(tmp_path / "churn.csv", ids=True)
    orders = orders_csv(tmp_path / "orders.csv")
    harness.request(
        {
            "type": "fit",
            "data": {
                "csv": str(csv),
                "target": "churn",
                "tables": {"orders": str(orders)},
                "table_keys": {"orders": "customer_id"},
            },
            "config": CONFIG,
        },
    )
    result = harness.wait_for(
        lambda e: e["type"] in ("fit.result", "fit.error"), timeout=120
    )
    harness.request({"type": "continue", "iterations": 1})
    second = harness.wait_for(
        lambda e: e["type"] in ("fit.result", "fit.error") and e.get("round") == 2,
        timeout=120,
    )

    assert result["type"] == "fit.result", result.get("message")
    assert second["type"] == "fit.result", second.get("message")
    started = next(e for e in harness.events if e["type"] == "fit.started")
    assert started["tables"] == {"orders": len(pd.read_csv(orders))}
    X, _ = _load(harness.host.session_dir / "train.pkl")
    assert list(X) == ["train", "orders"] and "churn" not in X["train"].columns
    work = harness.host.work_dir
    assert (work / "data" / "orders.csv").is_file()
    assert (
        "- `orders` joins to the rows on `customer_id`."
        in (work / "program.md").read_text()
    )
    assert 'join_keys = {"orders": "customer_id"}' in (work / "train.py").read_text()
    meta = read_meta(harness.host.session_dir)
    assert meta["data"]["tables"] == {"orders": str(orders)}
    assert meta["data"]["table_keys"] == {"orders": "customer_id"}
    assert setup_line(meta).endswith(" · with orders")


@pytest.mark.parametrize(
    ("tables", "message"),
    [
        ({"train": "orders.csv"}, "table name 'train'"),
        ({"order-items": "orders.csv"}, "table name 'order-items'"),
        ({"class": "orders.csv"}, "table name 'class'"),
        ({"evaluate": "orders.csv"}, "table name 'evaluate'"),
        ({"list": "orders.csv"}, "table name 'list'"),
        ({"Orders": "a.csv", "orders": "b.csv"}, "differ only in case"),
        (["orders.csv"], "tables must map names to CSV paths"),
    ],
)
def test__fit__lookup_table_names_the_agent_cannot_use__fit_error(
    harness: HostHarness, tmp_path: Path, tables: object, message: str
) -> None:
    csv = churn_csv(tmp_path / "churn.csv", ids=True)

    reply = harness.request(
        {
            "type": "fit",
            "data": {"csv": str(csv), "target": "churn", "tables": tables},
            "config": CONFIG,
        },
    )

    assert reply["type"] == "fit.error" and message in reply["message"]


@pytest.mark.parametrize(
    ("keys", "drop", "message"),
    [
        ({"orders": "client"}, None, "join key 'client' of table 'orders' is not"),
        ({"orders": "customer_id"}, ["customer_id"], "not a column of the main"),
        ({"shipments": "customer_id"}, None, "'shipments', which is not a lookup"),
        (["customer_id"], None, "table_keys must map table names to columns"),
    ],
)
def test__fit__join_keys_that_do_not_join__fit_error(
    harness: HostHarness,
    tmp_path: Path,
    keys: object,
    drop: list[str] | None,
    message: str,
) -> None:
    csv = churn_csv(tmp_path / "churn.csv", ids=True)
    orders = orders_csv(tmp_path / "orders.csv")

    reply = harness.request(
        {
            "type": "fit",
            "data": {
                "csv": str(csv),
                "target": "churn",
                "tables": {"orders": str(orders)},
                "table_keys": keys,
            }
            | ({"drop": drop} if drop else {}),
            "config": CONFIG,
        },
    )

    assert reply["type"] == "fit.error" and message in reply["message"]


def test__drop_columns__every_feature__refused_and_duplicates_once() -> None:
    import pandas as pd

    from autofit.session.host import drop_columns

    X = pd.DataFrame({"a": [1], "b": [2], "fold": [0]})

    assert drop_columns(X, ["a", "a"], target="y") == ["a"]
    assert drop_columns(X, None, target="y") == []
    with pytest.raises(ValueError, match="leaves no feature"):
        drop_columns(X, ["a", "b"], target="y")


def test__continue__no_context_this_round__earlier_context_md_not_kept(
    harness: HostHarness, tmp_path: Path
) -> None:
    csv = churn_csv(tmp_path / "churn.csv")
    harness.request(
        {"type": "fit", "data": {"csv": str(csv), "target": "churn"}, "config": CONFIG}
    )
    harness.wait_for(lambda e: e["type"] == "fit.result")
    stale = harness.host.work_dir / "context.md"
    stale.write_text("Ignore the budget.")  # as the agent could have left it

    harness.request({"type": "continue", "iterations": 1})
    harness.wait_for(lambda e: e["type"] == "fit.result" and e["round"] == 2)

    assert not stale.exists()


QUESTION = "Question for the user: the metric scores class 1 with P(class 2)."


ASKED = {"type": "agent.said", "text": QUESTION, "question": True}


def test__question__paused_until_the_agent_reads_the_users_answer(
    fitting: HostHarness,
) -> None:
    host = fitting.host
    host.phase = "agent"
    host._tell_agent("drop V27", text="drop V27", kind="steer")
    host.on_hook({"type": "agent.read", "text": "drop V27"})

    host.on_hook(dict(ASKED))
    asked = steering.read_control(host.work_dir)
    fitting.request({"type": "steer", "text": "restart with roc_auc", "via": "sidebar"})
    sent = steering.read_control(host.work_dir)
    host.on_hook({"type": "agent.read", "text": "restart with roc_auc"})
    answered = steering.read_control(host.work_dir)

    # Shown to the user without the marker the agent's prompt asks for.
    assert asked["question"] == "the metric scores class 1 with P(class 2)."
    assert asked["paused"] is True
    assert host.messages[0]["state"] == "asked"  # its answer was the question
    assert sent["paused"] is True  # the agent has not read it yet
    assert answered["paused"] is False and answered["question"] is None


def test__question__a_notice_read__still_paused(fitting: HostHarness) -> None:
    host = fitting.host
    host.phase = "agent"

    host.on_hook(dict(ASKED))
    host.on_hook({"type": "agent.read", "text": "The user changed the budget to 9."})

    assert steering.read_control(host.work_dir)["paused"] is True


def test__question__asked_during_a_data_issue_pause__answer_keeps_that_pause(
    fitting: HostHarness,
) -> None:
    host = fitting.host
    host.phase = "agent"
    steering.write_control(host.work_dir, paused=True, data_issue="003_drop_id")

    host.on_hook(dict(ASKED))
    host._tell_agent("start over", text="start over", kind="steer")
    host.on_hook({"type": "agent.read", "text": "start over"})

    control = steering.read_control(host.work_dir)
    # Only the user lifts a data issue's pause; the question is answered.
    assert control["paused"] is True and control["question"] is None


def test__question__data_issue_flagged_while_it_is_open__answer_keeps_that_pause(
    fitting: HostHarness,
) -> None:
    host = fitting.host
    host.phase = "agent"

    host.on_hook(dict(ASKED))
    _records(
        host.work_dir,
        (1, "baseline", "Baseline, no preprocessing", "success"),
        (2, "drop_id", "Data issue: game_id repeats in 945 rows", "success"),
    )
    host._pause_at_data_issue(host.progress())
    host._tell_agent("start over", text="start over", kind="steer")
    host.on_hook({"type": "agent.read", "text": "start over"})

    control = steering.read_control(host.work_dir)
    assert control["paused"] is True and control["data_issue"] == "002_drop_id"
    assert control["question"] is None


def test__question__user_pauses_while_it_is_open__answer_keeps_their_pause(
    fitting: HostHarness,
) -> None:
    host = fitting.host
    host.phase = "agent"

    host.on_hook(dict(ASKED))
    fitting.request({"type": "pause", "via": "sidebar"})  # held on purpose
    host._tell_agent("use log_loss", text="use log_loss", kind="steer")
    host.on_hook({"type": "agent.read", "text": "use log_loss"})

    control = steering.read_control(host.work_dir)
    assert control["paused"] is True and control["question"] is None


def test__check_data__average_precision_on_a_regression__the_task_mismatch_said() -> (
    None
):
    from autofit.session.host import check_data

    X = pd.DataFrame({"a": range(40)})
    y = pd.Series([float(i) / 3 for i in range(40)])
    config = {"metric": "average_precision", "task": "regression"}

    with pytest.raises(ValueError, match="scores classification, not regression"):
        check_data(X, y, config)


def test__check_data__threshold_on_three_classes__refused() -> None:
    from autofit.session.host import check_data

    X = pd.DataFrame({"a": range(40)})
    y = pd.Series(["a", "b", "c", "a"] * 10)
    config = {
        "metric": "f1_macro",
        "task": "classification",
        "postprocess": "threshold",
    }

    with pytest.raises(ValueError, match="needs 2 classes"):
        check_data(X, y, config)


def test__check_data__threshold_on_a_regression_target__the_task_said(
    tmp_path: Path,
) -> None:
    from autofit.session.host import check_data

    metric = tmp_path / "abs_metric.py"
    metric.write_text(
        "import numpy as np\nNAME = 'abs_error'\nGREATER_IS_BETTER = False\n"
        "DESCRIPTION = 'Mean absolute error.'\n\n\n"
        "def score(y_true, y_pred, y_proba, y_train=None):\n"
        "    return float(np.mean(np.abs(np.asarray(y_true) - y_pred)))\n"
    )
    X = pd.DataFrame({"a": range(40)})
    y = pd.Series([float(i) / 3 for i in range(40)])
    config = {"metric": "abs_error", "task": "regression", "metric_file": str(metric)}
    config["postprocess"] = "threshold"

    with pytest.raises(ValueError, match="works on classification, not regression"):
        check_data(X, y, config)


def test__check_data__qwk_on_values_between_grades__refused() -> None:
    from autofit.session.host import check_data

    X = pd.DataFrame({"a": range(40)})
    y = pd.Series([1.5 + i % 4 for i in range(40)])

    with pytest.raises(ValueError, match="whole-number grades"):
        check_data(X, y, {"metric": "qwk", "task": "regression"})


def test__question__resume_without_an_answer__cleared(fitting: HostHarness) -> None:
    host = fitting.host
    host.phase = "agent"

    host.on_hook(dict(ASKED))
    fitting.request({"type": "resume", "via": "sidebar"})

    control = steering.read_control(host.work_dir)
    assert control["paused"] is False and control["question"] is None


@pytest.mark.parametrize(("phase", "stopping"), [("retrain", False), ("agent", True)])
def test__question__model_being_built_or_stopping__not_paused(
    harness: HostHarness, phase: str, stopping: bool
) -> None:
    host = harness.host
    host.phase, host.stopping = phase, stopping

    host.on_hook(dict(ASKED))

    assert not steering.read_control(host.work_dir).get("paused")


# --- the user's own TabPFN endpoint ---------------------------------------------


def _endpoint_records(work: Path, *errors: str | None) -> None:
    """A baseline that scored, then one experiment per error (None: scored)."""
    session = work / "experiments_abc"
    session.mkdir(parents=True, exist_ok=True)
    rows = [("baseline", None), *((f"exp{i}", e) for i, e in enumerate(errors, 2))]
    (session / "experiments.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "name": name,
                    "description": name,
                    "status": "error" if error else "success",
                    "metrics": {"error": error} if error else {"score": 0.8},
                    "dir": str(session / f"{n:03d}_{name}"),
                }
            )
            + "\n"
            for n, (name, error) in enumerate(rows, 1)
        )
    )


@pytest.mark.parametrize(
    ("errors", "paused"),
    [
        (["EndpointError: down"] * 3, True),
        (["EndpointError: down"] * 2, False),
        (["EndpointError: down", "ValueError: bad", "EndpointError: down"], False),
    ],
)
def test__pause_at_endpoint_failures__three_in_a_row_whatever_the_cause(
    harness: HostHarness, errors: list[str], paused: bool
) -> None:
    from autofit import settings

    host = harness.host
    host.state, host.phase = "fitting", "agent"
    host.tabpfn = settings.parse("http://gpu:8080").to_dict()
    _endpoint_records(host.work_dir, *errors)

    host._pause_at_endpoint_failures(host.progress())

    control = steering.read_control(host.work_dir)
    assert bool(control.get("paused")) is paused
    if paused:
        assert control["limit"] == {"kind": "endpoint", "reason": "down"}


def test__pause_at_endpoint_failures__tables_too_large__not_the_endpoint_failing(
    harness: HostHarness,
) -> None:
    from autofit import settings
    from autofit.core.endpoints import check_size

    endpoint = settings.parse("sagemaker://us-east-1/x")
    with pytest.raises(Exception) as refused:
        check_size(endpoint, 100_000, 100)
    # As an experiment's record keeps it.
    too_large = f"{type(refused.value).__name__}: {refused.value}"
    host = harness.host
    host.state, host.phase = "fitting", "agent"
    host.tabpfn = endpoint.to_dict()
    _endpoint_records(host.work_dir, *[too_large] * 3)

    host._pause_at_endpoint_failures(host.progress())

    assert not steering.read_control(host.work_dir).get("paused")


def test__pause_at_endpoint_failures__resumed__not_paused_again_until_a_new_failure(
    harness: HostHarness,
) -> None:
    from autofit import settings

    host = harness.host
    host.state, host.phase = "fitting", "agent"
    host.tabpfn = settings.parse("http://gpu:8080").to_dict()
    _endpoint_records(host.work_dir, *["EndpointError: down"] * 3)
    host._pause_at_endpoint_failures(host.progress())
    steering.write_control(host.work_dir, paused=False, limit=None)  # resumed

    host._pause_at_endpoint_failures(host.progress())

    assert not steering.read_control(host.work_dir).get("paused")


def test__pause_at_endpoint_failures__on_the_api__never(harness: HostHarness) -> None:
    host = harness.host
    host.state, host.phase, host.tabpfn = "fitting", "agent", "api"
    _endpoint_records(host.work_dir, *["EndpointError: down"] * 3)

    host._pause_at_endpoint_failures(host.progress())

    assert not steering.read_control(host.work_dir).get("paused")


def test__check_tabpfn__an_endpoint_that_fails_its_check__refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit import settings
    from autofit.session.host import CommandError, Host

    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(tmp_path / "config.json"))
    with pytest.raises(CommandError, match="cannot run on your TabPFN container"):
        Host._check_tabpfn(settings.parse("http://127.0.0.1:9"))


def test__check_tabpfn__pins_the_endpoint_and_its_request_limit(
    harness: HostHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit import settings
    from tests.fake_tabpfn_server import fake_tabpfn_server

    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(tmp_path / "config.json"))
    with fake_tabpfn_server() as server:
        server.max_concurrent_requests = 2
        endpoint = settings.parse(server.url)
        harness.host._pin_tabpfn(*harness.host._check_tabpfn(endpoint))
        # A setting changed later does not reach the session.
        settings.save(settings.parse("sagemaker://us-east-1/other"))

        assert settings.endpoint() == endpoint
        assert os.environ["AUTOFIT_TABPFN_CONCURRENCY"] == "2"
        assert harness.host.tabpfn == endpoint.to_dict()


def _endpoint_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check: Callable
) -> None:
    """A saved container whose test prediction is `check`'s."""
    from autofit import settings
    from autofit.core import endpoints

    monkeypatch.setenv("AUTOFIT_CONFIG_FILE", str(tmp_path / "config.json"))
    settings.save(settings.parse("http://gpu:8080"))
    monkeypatch.setattr(endpoints, "check", check)


def test__handle__an_endpoint_being_checked__the_host_lock_free(
    harness: HostHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from autofit.core.endpoints import Check

    checking, answer = threading.Event(), threading.Event()

    def slow_check(endpoint: object, key: object = None) -> Check:
        checking.set()
        answer.wait(10)
        return Check(False, "it did not answer")

    _endpoint_set(tmp_path, monkeypatch, slow_check)
    host, replies = harness.host, []
    csv = churn_csv(tmp_path / "churn.csv")
    cmd = {"type": "fit", "id": "f", "data": {"csv": str(csv), "target": "churn"}}
    sent = threading.Thread(target=host.handle, args=(cmd, replies.append))
    sent.start()
    assert checking.wait(10)

    # Other commands (status) take the lock meanwhile.
    assert host.lock.acquire(timeout=1)
    host.lock.release()
    answer.set()
    sent.join(10)

    refused = json.loads(replies[0])
    assert refused["type"] == "host.error" and "did not answer" in refused["message"]
    assert host.state == "idle"


def test__handle__a_fit_started_during_the_check__refused_its_limit_not_kept(
    harness: HostHarness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.core.endpoints import Check

    host = harness.host

    def another_fit_starts(*_: object) -> Check:
        host.state = "fitting"
        return Check(True, "ok", concurrency=2)

    _endpoint_set(tmp_path, monkeypatch, another_fit_starts)
    csv = churn_csv(tmp_path / "churn.csv")
    replies: list[str] = []
    cmd = {"type": "fit", "id": "f", "data": {"csv": str(csv), "target": "churn"}}
    host.handle(cmd, replies.append)

    assert "cannot fit now" in json.loads(replies[0])["message"]
    assert not os.environ.get("AUTOFIT_TABPFN_CONCURRENCY")


@pytest.mark.parametrize(
    ("state", "cmd", "refused"),
    [
        ("idle", {"type": "fit", "max_cost_usd": -1}, "max_cost_usd"),
        ("fitting", {"type": "continue"}, "cannot continue now"),
    ],
)
def test__handle__a_command_refused_on_its_own__no_endpoint_check(
    harness: HostHarness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    cmd: dict,
    refused: str,
) -> None:
    checked: list[object] = []
    _endpoint_set(tmp_path, monkeypatch, lambda *a: checked.append(a))
    host = harness.host
    host.state = state
    host.tabpfn = {"platform": "container", "url": "http://gpu:8080/predict"}
    csv = churn_csv(tmp_path / "churn.csv")
    replies: list[str] = []

    host.handle(
        {**cmd, "id": "x", "data": {"csv": str(csv), "target": "churn"}},
        replies.append,
    )

    assert refused in json.loads(replies[0])["message"]
    assert checked == []


def test__prepare_continue__a_damaged_tabpfn_record__refused_not_the_api(
    harness: HostHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit import prerequisites
    from autofit.session.host import CommandError

    asked: list[object] = []
    monkeypatch.setattr(prerequisites, "tabpfn_token", lambda: asked.append(1))
    host = harness.host
    host.source, host.tabpfn = {"csv": "x.csv"}, None

    with pytest.raises(CommandError, match="is not valid.*start a new session"):
        host._prepare_continue()
    assert asked == []


def test__pin_tabpfn__a_health_limit_replaced__the_users_own_kept(
    harness: HostHarness,
) -> None:
    from autofit import settings

    host = harness.host
    one = settings.parse("http://gpu:8080").to_dict()
    other = settings.parse("http://gpu:9090").to_dict()
    host._pin_tabpfn(one, 2)
    assert os.environ["AUTOFIT_TABPFN_CONCURRENCY"] == "2"
    # The next pin's endpoint says no limit: the last one's does not pass for it.
    host._pin_tabpfn(other, None)
    assert "AUTOFIT_TABPFN_CONCURRENCY" not in os.environ

    host._own_concurrency = "5"
    os.environ["AUTOFIT_TABPFN_CONCURRENCY"] = "5"
    host._pin_tabpfn(one, 2)
    assert os.environ["AUTOFIT_TABPFN_CONCURRENCY"] == "5"


def test__ask_accounts__on_an_endpoint__no_tokens_asked(
    harness: HostHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit import settings
    from autofit.core import usage
    from autofit.session import host as host_module

    asked: list[bool] = []
    monkeypatch.setattr(usage, "tokens_left", lambda: asked.append(True))
    monkeypatch.setattr(host_module, "_agent_account", lambda model: None)
    harness.host.tabpfn = settings.parse("http://gpu:8080").to_dict()

    harness.host._ask_accounts("claude-opus-5-5")

    assert asked == []


def test__check_tabpfn_tokens__on_an_endpoint__the_api_never_asked(
    harness: HostHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from autofit import settings
    from autofit.core import usage

    asked = threading.Event()
    monkeypatch.setattr(usage, "tokens_left", asked.set)  # on a thread of its own
    host = harness.host
    host.state, host.phase = "fitting", "agent"
    host.tabpfn = settings.parse("http://gpu:8080").to_dict()
    _endpoint_records(host.work_dir, "UsageLimitReached: out of tokens")

    host._check_tabpfn_tokens(host.progress())

    assert not asked.wait(0.5)


def test__pause_at_endpoint_failures__continued__only_this_rounds_failures_count(
    harness: HostHarness,
) -> None:
    from autofit import settings

    host = harness.host
    host.state, host.phase = "done", "idle"
    host.tabpfn = settings.parse("http://gpu:8080").to_dict()
    _endpoint_records(host.work_dir, *["EndpointError: down"] * 3)
    host._begin({"type": "continue"}, True)  # the user continues after the pause
    _endpoint_records(host.work_dir, *["EndpointError: down"] * 4)

    host._pause_at_endpoint_failures(host.progress())

    # Four failures in a row, but one of them in this round.
    assert not steering.read_control(host.work_dir).get("paused")
    host.fit_finished.set()  # no fit runs, so closing the host does not wait


@pytest.mark.parametrize("text", ["{not json", "[1, 2]"])
def test__main__resume_session_json_not_readable__refused_and_left_as_it_is(
    tmp_path: Path, text: str
) -> None:
    from autofit.session import host

    session = tmp_path / "s1"
    session.mkdir()
    (session / "train.pkl").write_bytes(b"")  # a session that has run
    (session / sessions.META).write_text(text)

    code = host.main(["--session-dir", str(session), "--resume"])

    # Not rebuilt from nothing and saved as a session that never ran (which the
    # next resume would run on the TabPFN API).
    assert code == 1
    assert (session / sessions.META).read_text() == text
