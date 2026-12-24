"""The user's controls: the control file, the gate before each experiment."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from autofit import steering


@pytest.mark.parametrize(
    ("text", "asked"),
    [
        ("Question for the user: which metric?", True),
        ("**Question for the user:** which metric?", True),
        ("**Question for the user**: which metric?", True),
        ("Got it.\n\n## Question for the user\nWhich metric?", True),
        ("1. Question for the user: which metric?", True),
        ("> question for the user: which metric?", True),
        ("I have no question for the user: going on.", False),
        ("A question for the user's data came up.", False),
        ("Ran 007; next, a ratio of V8 to V5.", False),
    ],
)
def test__asks__marker_past_markdown__found(text: str, asked: bool) -> None:
    assert steering.asks(text) is asked


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("Question for the user: which metric?", "which metric?"),
        ("**Question for the user:** which metric?", "which metric?"),
        ("**Question for the user**: which metric?", "which metric?"),
        # The question's own markdown stays.
        ("Question for the user: `fold` leaks; drop it?", "`fold` leaks; drop it?"),
        ("Question for the user: **Keep V28?**", "**Keep V28?**"),
        ("Found X.\n**Question for the user:** pick one", "Found X.\npick one"),
        (
            "Got it.\n\n## Question for the user\nWhich metric?",
            "Got it.\n\nWhich metric?",
        ),
    ],
)
def test__without_marker__marker_and_its_markdown_gone__question_kept(
    text: str, shown: str
) -> None:
    assert steering.without_marker(text) == shown


_TRAIN = """\
evaluate(
    pipeline,
    experiment_name="tenure_ratio",
    description="Tenure divided by monthly spend",
)
"""


@pytest.fixture
def train_py(tmp_path: Path) -> Path:
    script = tmp_path / "work" / "experiments_ab" / "005_tenure_ratio" / "train.py"
    script.parent.mkdir(parents=True)
    script.write_text(_TRAIN)
    return script


def _decide_when_asked(work: Path, action: str, text: str = "") -> threading.Thread:
    def run() -> None:
        while not steering.pending(work):
            time.sleep(0.05)
        steering.answer(work, steering.pending(work)[0]["experiment"], action, text)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def test__write_control__merges_changes__read_back(tmp_path: Path) -> None:
    steering.write_control(tmp_path, paused=True)
    steering.write_control(tmp_path, approval=True)

    assert steering.read_control(tmp_path) == {"paused": True, "approval": True}
    assert steering.read_control(tmp_path / "missing") == {}


def test__describe__description_split_over_lines__read_whole(train_py: Path) -> None:
    train_py.write_text(
        "evaluate(\n"
        "    pipeline,\n"
        '    experiment_name="charge_vs_plan",\n'
        "    description=(\n"
        '        "How much more a customer pays "\n'
        "        'than others on the same plan.'\n"
        "    ),\n"
        ")\n"
    )

    described = steering.describe(train_py)

    assert described["experiment_name"] == "charge_vs_plan"
    assert described["description"] == (
        "How much more a customer pays than others on the same plan."
    )


def test__describe__script_that_does_not_parse__no_name_or_description(
    train_py: Path,
) -> None:
    train_py.write_text('evaluate(experiment_name="x", description="half')

    described = steering.describe(train_py)

    assert described["experiment_name"] is None and described["description"] is None


def test__describe__train_py__name_and_description(train_py: Path) -> None:
    described = steering.describe(train_py)

    assert described["experiment"] == "005_tenure_ratio"
    assert described["experiment_name"] == "tenure_ratio"
    assert described["description"] == "Tenure divided by monthly spend"


def test__gate__no_controls__runs_at_once(train_py: Path) -> None:
    assert steering.gate(train_py, timeout_s=1) is None


@pytest.mark.parametrize(
    ("action", "text", "expected"),
    [
        ("approve", "", None),
        (
            "edit",
            "use log tenure",
            "Message from the user [c0de]: I reviewed this experiment and want "
            "changes before it runs: use log tenure",
        ),
        (
            "skip",
            "not useful",
            "Message from the user [c0de]: I skipped this experiment: not useful",
        ),
    ],
)
def test__gate__approval__decision_becomes_the_users_signed_message(
    train_py: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    text: str,
    expected: str | None,
) -> None:
    monkeypatch.setenv(steering.STEER_CODE_ENV, "c0de")
    work = train_py.parents[2]
    steering.write_control(work, approval=True)
    decider = _decide_when_asked(work, action, text)

    message = steering.gate(train_py, timeout_s=10)
    decider.join(timeout=5)

    assert (message is None) if expected is None else expected in message
    # A held experiment logs no record; `held` counts it for the agent loop.
    assert steering.held(work) == (0 if expected is None else 1)
    assert steering.pending(work) == []
    assert not list((work / steering.PENDING_DIR).glob("*.json"))


def test__gate__no_decision_in_time__asks_the_agent_to_run_again(
    train_py: Path,
) -> None:
    steering.write_control(train_py.parents[2], approval=True)

    message = steering.gate(train_py, timeout_s=0.3)

    assert message is not None and "Run the same command again" in message


@pytest.mark.parametrize("release", ["approve", "approval_off"])
def test__gate__paused_while_waiting_for_a_decision__runs_only_after_resume(
    train_py: Path, release: str
) -> None:
    work = train_py.parents[2]
    steering.write_control(work, approval=True)

    def pause_then_release() -> None:
        while not steering.pending(work):
            time.sleep(0.05)
        steering.write_control(work, paused=True)
        if release == "approve":
            steering.answer(work, steering.pending(work)[0]["experiment"], "approve")
        else:
            steering.write_control(work, approval=False)
        time.sleep(0.6)
        steering.write_control(work, paused=False)

    threading.Thread(target=pause_then_release, daemon=True).start()
    message = steering.gate(train_py, timeout_s=10)

    assert message is None
    assert steering.read_control(work)["paused"] is False  # it waited for resume


def test__gate__paused__waits_until_resumed(train_py: Path) -> None:
    work = train_py.parents[2]
    steering.write_control(work, paused=True)
    threading.Timer(0.6, lambda: steering.write_control(work, paused=False)).start()

    started = time.monotonic()
    message = steering.gate(train_py, timeout_s=10)

    assert message is None and time.monotonic() - started >= 0.5


def test__answer__nothing_waiting__error(tmp_path: Path) -> None:
    with pytest.raises(LookupError, match="not waiting"):
        steering.answer(tmp_path, "005_x", "approve")
    with pytest.raises(ValueError, match="unknown decision"):
        steering.answer(tmp_path, "005_x", "maybe")


def test__ensemble_control__pins_and_excludes(tmp_path: Path) -> None:
    steering.write_control(
        tmp_path, ensemble={"pin": ["003_b", "002_a"], "exclude": ["004_c"]}
    )

    pinned, excluded = steering.ensemble_control(tmp_path / "experiments_ab")

    assert pinned == ["003_b", "002_a"] and excluded == {"004_c"}


def test__pending__run_py_gone__stale_request_removed(tmp_path: Path) -> None:
    import json
    import subprocess

    finished = subprocess.Popen(["true"])
    finished.wait()
    folder = tmp_path / steering.PENDING_DIR
    folder.mkdir()
    for name, pid in (("005_dead", finished.pid), ("006_nopid", None)):
        request = {"experiment": name, "ts": 1, "pid": pid}
        (folder / f"{name}.json").write_text(json.dumps(request))

    assert steering.pending(tmp_path) == []
    assert not list(folder.glob("*.json"))


def test__clear_pending__requests_and_answers__all_removed(train_py: Path) -> None:
    work = train_py.parents[2]
    folder = work / steering.PENDING_DIR
    folder.mkdir()
    (folder / "005_x.json").write_text("{}")
    (folder / "005_x.answer.json").write_text("{}")

    steering.clear_pending(work)

    assert not list(folder.glob("*.json"))


def test__mark_running__while_run_py_lives__listed_then_stale_marker_removed(
    train_py: Path,
) -> None:
    import json
    import subprocess

    work = train_py.parents[2]
    marker = steering.mark_running(train_py)

    (entry,) = steering.running(work)
    assert entry["experiment"] == "005_tenure_ratio"
    assert entry["description"] == "Tenure divided by monthly spend"

    finished = subprocess.Popen(["true"])
    finished.wait()
    marker.write_text(json.dumps({**entry, "pid": finished.pid}))
    assert steering.running(work) == []
    assert not marker.exists()


def test__gate__paused_past_the_timeout__handed_to_the_agent_loop(
    train_py: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The gate runs inside one Bash call of the agent, which has a time limit:
    # a longer pause goes on in the agent loop, at no cost.
    work = train_py.parents[2]
    monkeypatch.setenv(steering.STEER_CODE_ENV, "c0de")
    steering.write_control(work, paused=True)

    message = steering.gate(train_py, timeout_s=0.2)

    assert message is not None
    assert message.startswith("Message from the user [c0de]: I paused the session")
    assert "End your turn now" in message
    # Not the user's skip, and no budget used: counted apart.
    assert steering.held(work) == 0 and steering.held(work, by="pause") == 1


def test__gate__paused_before_the_question__decision_time_starts_when_asked(
    train_py: Path,
) -> None:
    work = train_py.parents[2]
    steering.write_control(work, approval=True, paused=True)

    def resume_then_approve() -> None:
        time.sleep(0.7)
        steering.write_control(work, paused=False)
        time.sleep(0.6)  # 1.3 s after the gate started, past its 1 s
        steering.answer(work, steering.pending(work)[0]["experiment"], "approve")

    threading.Thread(target=resume_then_approve, daemon=True).start()
    message = steering.gate(train_py, timeout_s=1.0)

    assert message is None and steering.held(work) == 0


def test__held_experiments__one_experiment_held_twice__named_once(
    tmp_path: Path,
) -> None:
    log = tmp_path / steering.HELD_LOG
    log.write_text(
        '{"experiment": "010_x", "ts": 1.0}\n'
        '{"experiment": "010_x", "ts": 2.0}\n'
        '{"experiment": "011_y", "ts": 3.0, "by": "budget"}\n'
    )

    names = steering.held_experiments(tmp_path)

    assert names == {"010_x"}
    assert steering.held(tmp_path) == 2  # the agent loop counts each hold
    assert steering.held_experiments(tmp_path, by="budget") == {"011_y"}


@pytest.mark.parametrize("controls", [{"paused": True}, {"approval": True}])
def test__gate__stop_while_waiting__released_with_the_stop_and_not_held(
    train_py: Path, controls: dict
) -> None:
    work = train_py.parents[2]
    steering.write_control(work, **controls)
    threading.Timer(0.3, lambda: steering.request_stop(work)).start()

    message = steering.gate(train_py, timeout_s=10)

    assert message is not None and "stopped the session" in message
    assert steering.held(work) == 0 and steering.pending(work) == []


def test__pending__answered_but_not_read__no_longer_listed(train_py: Path) -> None:
    import json
    import os

    work = train_py.parents[2]
    folder = work / steering.PENDING_DIR
    folder.mkdir()
    request = {"experiment": "005_tenure_ratio", "ts": 1, "pid": os.getpid()}
    (folder / "005_tenure_ratio.json").write_text(json.dumps(request))
    listed = steering.pending(work)

    steering.answer(work, "005_tenure_ratio", "skip", "no")

    assert [e["experiment"] for e in listed] == ["005_tenure_ratio"]
    assert steering.pending(work) == []
    assert steering.answered(work, "005_tenure_ratio")["action"] == "skip"


def test__gate__paused_and_the_host_dies__gives_up_without_a_held_entry(
    train_py: Path,
) -> None:
    import subprocess

    host = subprocess.Popen(["sleep", "30"])
    work = train_py.parents[2]
    steering.write_control(work, paused=True, owner=host.pid)
    threading.Timer(0.3, lambda: (host.kill(), host.wait())).start()

    message = steering.gate(train_py, timeout_s=10)

    assert message is not None and "host has stopped" in message
    assert steering.held(work) == 0


def test__gate__skipped_by_the_budget__held_apart_from_the_users(
    train_py: Path,
) -> None:
    work = train_py.parents[2]
    steering.write_control(work, approval=True)

    def skip() -> None:
        while not steering.pending(work):
            time.sleep(0.05)
        name = steering.pending(work)[0]["experiment"]
        steering.answer(work, name, "skip", "the budget is used up", by="budget")

    threading.Thread(target=skip, daemon=True).start()
    message = steering.gate(train_py, timeout_s=10)

    assert message is not None and "budget is used up" in message
    assert steering.held(work) == 0
    assert steering.held(work, by="budget") == 1
    assert steering.held(work, by="budget", since=time.time() + 1) == 0


def test__gate__approved_while_paused_then_handed_over__not_asked_again(
    train_py: Path,
) -> None:
    work = train_py.parents[2]
    steering.write_control(work, approval=True)

    def pause_then_approve() -> None:
        while not steering.pending(work):
            time.sleep(0.05)
        steering.write_control(work, paused=True)
        steering.answer(work, steering.pending(work)[0]["experiment"], "approve")

    threading.Thread(target=pause_then_approve, daemon=True).start()
    handed_over = steering.gate(train_py, timeout_s=0.6)
    steering.write_control(work, paused=False)  # the user resumes
    again = steering.gate(train_py, timeout_s=0.6)

    assert handed_over is not None and "I paused the session" in handed_over
    assert again is None  # the approval stood: no second question
    assert steering.pending(work) == []
    assert not list((work / steering.PENDING_DIR).glob("*.approved"))
