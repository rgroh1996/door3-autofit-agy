from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest

from autofit import agents, hooks, steering
from autofit.agents import codex
from autofit.core import agent

from .claude_stub import work_dir, write_session
from .codex_stub import (
    HANG,
    HANG_HARD,
    TAKE,
    command,
    completed,
    failed,
    file_change,
    run,
    said,
)


@pytest.fixture(autouse=True)
def _clean_hooks() -> Iterator[None]:
    hooks.reset()
    yield
    hooks.reset()


def _option(argv: list[str], key: str) -> str:
    """The value of `-c key=value` in a Codex call."""
    found = [a.split("=", 1)[1] for a in argv if a.startswith(f"{key}=")]
    assert len(found) == 1, (key, argv)
    return found[0]


def test__run_agent_loop__codex__runs_without_the_users_config_or_a_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn = [said("Tenure in buckets may separate churners."), *command(), said("done")]

    r = run(tmp_path, monkeypatch, [[*turn, completed()]], effort="max")

    (call,) = r.calls
    argv = call["argv"]
    assert argv[:2] == ["exec", "--json"] and argv[-1] == "-"
    assert "--ignore-user-config" in argv and "--ignore-rules" in argv
    assert argv[argv.index("-m") + 1] == "gpt-6.3-astra"
    # Codex's sandbox depends on the machine; Claude Code runs without one too.
    assert _option(argv, "sandbox_mode") == '"danger-full-access"'
    assert not any(a.startswith("sandbox_workspace_write.") for a in argv)
    assert _option(argv, "approval_policy") == '"never"'
    # A login shell's profile could put another Python first on PATH; Codex drops
    # variables named like tokens (TABPFN_TOKEN) unless told not to.
    assert _option(argv, "allow_login_shell") == "false"
    assert _option(argv, "shell_environment_policy.ignore_default_excludes") == "true"
    assert _option(argv, "model_reasoning_effort") == '"max"'
    rules = tomllib.loads("x = " + _option(argv, "developer_instructions"))["x"]
    nonce = re.search(r"Message from the user \[(\w+)\]", rules).group(1)
    assert "a timeout of 3600000 ms" in rules and "run.py" in rules
    env = call["env"]
    assert env["AUTOFIT_STEER_CODE"] == nonce
    assert Path(env["AUTOFIT_STEER_INBOX"]).name == "inbox"
    assert env["TMPDIR"] == str((r.work / "tmp").resolve())
    assert r.text == "done"
    assert [e["text"] for e in r.of("agent.said")] == [
        "Tenure in buckets may separate churners.",
        "done",
    ]
    said_tool = r.of("agent.said")[0]["tool"]
    assert said_tool == "bash: python run.py x/train.py"
    started = r.of("agent.started")[0]
    assert (started["agent"], started["model"], started["effort"]) == (
        "codex",
        "gpt-6.3-astra",
        "max",
    )
    log = json.loads((r.work / "conversation_log.json").read_text())
    assert [t["role"] for t in log] == [
        "user",
        "assistant",
        "assistant",
        "tool",
        "assistant",
    ]


def test__run_agent_loop__codex_usage__priced_at_the_turns_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1M input tokens of which 0.5M cached, 0.1M output: $4 + $0.20 + $4.
    turn = [said("done"), completed(1_000_000, 500_000, 100_000)]

    r = run(tmp_path, monkeypatch, [turn])

    stats = json.loads((r.work / "agent_stats.json").read_text())
    assert stats["cost"] == pytest.approx(8.2)
    assert stats["usage"] == {
        "input": 500_000,
        "cache_read": 500_000,
        "cache_write": 0,
        "output": 100_000,
    }


def test__run_agent_loop__codex_stops_with_budget_left__resumes_the_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_session(work_dir(tmp_path), records=1, max_iterations=5)

    r = run(
        tmp_path,
        monkeypatch,
        [[said("A recap."), completed()], [said("Stopping again."), completed()]],
    )

    first, second = r.calls
    assert "resume" not in first["argv"]
    argv = second["argv"]
    assert argv[:2] == ["exec", "resume"] and argv[-2:] == ["thread-1", "-"]
    assert "--ignore-user-config" in argv and "-m" in argv
    assert "The experiment budget is NOT exhausted" in second["prompt"]
    assert len(r.of("agent.went_on")) == 1


def test__run_agent_loop__codex_stop__interrupts_the_turn_without_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_session(work_dir(tmp_path), records=1, max_iterations=5)
    threading.Timer(1.0, lambda: hooks.send_command({"type": "stop"})).start()

    r = run(tmp_path, monkeypatch, [[*command(), HANG]])

    assert r.of("agent.stopping")
    assert len(r.calls) == 1  # no continue prompt after a stop
    assert not r.of("agent.went_on")
    assert hooks.drain_commands() == []


@pytest.mark.parametrize(
    "message",
    [
        "You've hit your usage limit. Try again at 3:00 PM.",
        "Quota exceeded. Check your plan and billing details.",
        "Your workspace is out of credits. Add credits to continue.",
        "You hit your spend cap set in your workspace. Increase your spend cap "
        "to continue.",
    ],
)
def test__run_agent_loop__codex_usage_limit_without_a_host__says_so_and_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str
) -> None:

    r = run(tmp_path, monkeypatch, [[failed(message)]])

    expected = f"Codex's usage limit is reached: {message}"
    assert [(e["message"], e.get("ended")) for e in r.of("agent.limit")] == [
        (expected, None),
        (expected, True),
    ]


def test__run_agent_loop__codex_turn_fails__raises_after_saving_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RuntimeError, match="codex agent loop failed: model not found"):
        run(tmp_path, monkeypatch, [[failed("model not found")]])
    assert (tmp_path / "work" / "conversation_log.json").exists()


def test__run_agent_loop__codex_steer_while_working__handed_over_by_run_py(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks.send_command({"type": "steer", "text": "monthly is in dollars", "user": True})

    # `_take` stands for `run.py`, which hands over the inbox after an experiment.
    r = run(
        tmp_path, monkeypatch, [[*command()[:1], TAKE, *command()[1:], completed()]]
    )

    ((message,),) = r.taken
    assert re.match(r"Message from the user \[\w+\]: monthly is in dollars\n", message)
    # Read once it was handed over, with the command's result.
    assert [e["text"] for e in r.of("agent.read")] == ["monthly is in dollars"]
    assert hooks.drain_commands() == []


def test__run_agent_loop__codex_steer_left_in_the_inbox__goes_with_the_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_session(work_dir(tmp_path), records=1, max_iterations=5)
    hooks.send_command({"type": "steer", "text": "monthly is in dollars", "user": True})

    # No experiment ran in the first turn: nothing handed the steer over.
    r = run(tmp_path, monkeypatch, [[said("A recap."), completed()], [completed()]])

    second = r.calls[1]["prompt"]
    assert re.match(r"Message from the user \[\w+\]: monthly is in dollars\n", second)
    assert "The experiment budget is NOT exhausted" in second
    assert [e["text"] for e in r.of("agent.read")] == ["monthly is in dollars"]


@pytest.mark.parametrize(
    "text",
    [
        'quotes " and \\ backslashes',
        "lines\nand\ttabs and a bell \x07",
        "unicode: é, — and an emoji 🙂, and DEL \x7f",
    ],
)
def test__toml_string__any_text__read_back_by_toml_unchanged(text: str) -> None:
    assert tomllib.loads(f"x = {codex.toml_string(text)}")["x"] == text


@pytest.mark.parametrize(
    ("status", "account"),
    [
        ("Logged in using ChatGPT", "plan"),
        ("Logged in using an API key - sk-...abcd", "api_key"),
    ],
)
def test__codex_checks__signed_in__ready_and_who_pays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, account: str
) -> None:
    fake = tmp_path / "codex"
    fake.write_text(f"#!/bin/sh\necho '{status}'\n")
    fake.chmod(0o755)
    monkeypatch.setattr(codex, "resolve_executable", lambda: str(fake))

    rows, found = agents.by_name("codex").checks()

    assert [(r.name, r.ok) for r in rows] == [("codex", True), ("codex_login", True)]
    assert found == account


def test__codex_checks__not_signed_in__fix_names_codex_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "codex"
    fake.write_text("#!/bin/sh\necho 'Not logged in' >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setattr(codex, "resolve_executable", lambda: str(fake))

    rows, found = agents.by_name("codex").checks()

    assert rows[1].ok is False and "`codex login`" in rows[1].fix
    assert found is None


def test__codex_ask__answer_and_cost_from_the_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        {"type": "thread.started", "thread_id": "t"},
        said('{"summary": "ok"}'),
        completed(1_000_000, 0, 0),
    ]
    fake = tmp_path / "codex"
    fake.write_text(
        "#!/bin/sh\ncat > /dev/null\n"
        + "".join(f"echo '{json.dumps(e)}'\n" for e in events)
    )
    fake.chmod(0o755)
    monkeypatch.setattr(codex, "resolve_executable", lambda: str(fake))

    text, cost = agents.by_name("codex").ask(
        "system", "prompt", "gpt-6.2-astra", 30, {"PATH": "/usr/bin:/bin"}
    )

    assert text == '{"summary": "ok"}' and cost == pytest.approx(8.0)


def test__model_id__codex_names__its_models() -> None:
    assert agents.model_id("codex") == "gpt-6.3-astra"
    assert agents.model_id("GPT-6.2-Astra") == "gpt-6.2-astra"
    assert agents.model_id("gpt-6.3-astra") == "gpt-6.3-astra"
    assert agents.for_model("gpt-6.3-astra").name == "codex"
    assert agents.for_model("claude-opus-5-5").name == "claude"


def test__rules__name_the_runner__the_workers_own() -> None:
    from autofit.agents.base import RUNNER_NAME
    from autofit.core.worker import RUNNER_NAME as WORKER_RUNNER

    assert RUNNER_NAME == WORKER_RUNNER
    for each in agents.AGENTS:
        assert f"python {RUNNER_NAME}" in each.rules


def test__agents__load_without_autofit_core() -> None:
    # `autofit doctor` checks the agents; it may not pay for pandas and the
    # TabPFN client.
    code = "import sys, autofit.agents\nprint('autofit.core' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert out.stdout.strip() == "False", out.stderr


def test__loop_prompts__each_agents_rules(tmp_path: Path) -> None:
    (tmp_path / "program.md").write_text("program")

    claude_prompt, _ = agent.loop_prompts(str(tmp_path), 3, agents.by_name("claude"))
    codex_prompt, _ = agent.loop_prompts(str(tmp_path), 3, agents.by_name("codex"))

    assert "stops after 10 minutes" in claude_prompt
    assert "3600000 ms" in codex_prompt and "stops after 10" not in codex_prompt
    assert steering.STEER_INBOX_ENV == "AUTOFIT_STEER_INBOX"


def test__hand_over_steers__inbox_named__prints_each_signed_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from autofit.core import worker

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "0001.user.txt").write_text("monthly is in dollars")
    (inbox / "0002.txt").write_text("The budget is now 8 experiments.")
    monkeypatch.setenv(steering.STEER_INBOX_ENV, str(inbox))
    monkeypatch.setenv(steering.STEER_CODE_ENV, "k3y")

    worker._hand_over_steers(steering)
    worker._hand_over_steers(steering)

    out = capsys.readouterr().out
    assert "Message from the user [k3y]: monthly is in dollars" in out
    assert "The budget is now 8 experiments." in out
    assert out.count("monthly is in dollars") == 1
    assert list(inbox.iterdir()) == []


def test__hand_over_steers__no_inbox_named__prints_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from autofit.core import worker

    monkeypatch.delenv(steering.STEER_INBOX_ENV, raising=False)
    monkeypatch.setenv(steering.STEER_CODE_ENV, "k3y")

    worker._hand_over_steers(steering)

    assert capsys.readouterr().out == ""


def test__run_agent_loop__codex__its_own_codex_folder_with_the_users_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex reads AGENTS.md, skills and hooks from its folder whatever the flags.
    r = run(tmp_path, monkeypatch, [[said("done"), completed()]])

    (call,) = r.calls
    home = Path(call["env"]["CODEX_HOME"])
    assert home.name == "codex-home" and home != tmp_path / "user-codex"
    assert call["auth_link"]
    assert call["auth"] == str((tmp_path / "user-codex" / "auth.json").resolve())
    assert not home.exists()  # removed with the run


def test__keep_sign_in__renewed_in_the_runs_folder__handed_back_to_the_user(
    tmp_path: Path,
) -> None:
    user = tmp_path / "user-codex"
    user.mkdir()
    (user / "auth.json").write_text("old tokens")
    env = {"CODEX_HOME": str(user)}
    home = codex.private_home(tmp_path / "run", env)
    assert home is not None
    # Codex renews the tokens by writing a new file in place of the link.
    (home / "auth.json").unlink()
    (home / "auth.json").write_text("new tokens")

    codex.keep_sign_in(home, env)

    assert (user / "auth.json").read_text() == "new tokens"
    assert (home / "auth.json").is_symlink()
    assert (user / "auth.json").stat().st_mode & 0o777 == 0o600


def test__private_home__no_auth_json__runs_on_the_users_folder(tmp_path: Path) -> None:
    # A sign-in in the keychain has no file to link: their folder it is.
    env = {"CODEX_HOME": str(tmp_path / "user-codex")}

    assert codex.private_home(tmp_path / "run", env) is None


def test__run_agent_loop__codex_usage_of_the_thread_so_far__each_turn_counted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_session(work_dir(tmp_path), records=1, max_iterations=5)
    # Codex reports the thread's usage so far: the second turn's includes the first.
    turns = [
        [said("A recap."), completed(1000, 0, 100)],
        [said("Stopping again."), completed(3000, 0, 300)],
    ]

    r = run(tmp_path, monkeypatch, turns)

    stats = json.loads((r.work / "agent_stats.json").read_text())
    assert stats["usage"] == {
        "input": 3000,
        "cache_read": 0,
        "cache_write": 0,
        "output": 300,
    }
    assert stats["cost"] == pytest.approx((3000 * 8 + 300 * 40) / 1e6)
    assert stats["tokens"] == {"total": 3300}


def test__run_agent_loop__codex_file_change__its_result_before_the_turns_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The reader has the turn's end queued already when the edit is reported.
    r = run(tmp_path, monkeypatch, [[file_change(), said("done"), completed()]])

    log = json.loads((r.work / "conversation_log.json").read_text())
    roles = [t["role"] for t in log]
    assert roles == ["user", "assistant", "tool", "assistant"]
    tool = log[2]["content"][0]
    assert "x/train.py" in tool["content"] and not tool["is_error"]


def test__run_agent_loop__codex_ignores_sigint__killed_after_the_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_session(work_dir(tmp_path), records=1, max_iterations=5)
    monkeypatch.setattr(codex, "_INTERRUPT_GRACE_S", 0.5)
    threading.Timer(1.0, lambda: hooks.send_command({"type": "stop"})).start()
    started = time.monotonic()

    r = run(tmp_path, monkeypatch, [[*command(), HANG_HARD]])

    assert r.of("agent.stopping")
    assert time.monotonic() - started < 15


def test__run_agent_loop__codex_exits_before_reading_its_prompt__error_and_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "codex"
    fake.write_text("#!/bin/sh\necho 'error: unknown flag' >&2\nexit 2\n")
    fake.chmod(0o755)
    monkeypatch.setattr(codex, "resolve_executable", lambda: str(fake))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "user-codex"))
    work = work_dir(tmp_path)

    with pytest.raises(RuntimeError, match="unknown flag"):
        agent.run_agent_loop(str(work), max_iterations=2, model="codex")
    assert (work / "conversation_log.json").exists()
    assert (work / "agent_stats.json").exists()


def test__jsonl_reader__a_buffered_pipe__each_line_as_it_comes() -> None:
    from queue import Queue

    from autofit.agents.base import JsonlReader

    code = "import time; print('{\"a\": 1}', flush=True); time.sleep(3)"
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    queue: Queue = Queue()
    JsonlReader(proc.stdout, queue, "test").start()
    try:
        assert queue.get(timeout=1.5) == {"a": 1}
    finally:
        proc.kill()
        proc.wait()


def test__codex_ask__no_tools_no_session_tokens_an_error_on_the_way_kept_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        {"type": "error", "message": "Reconnecting... 1/5"},
        said("The report."),
        completed(1000, 0, 0),
    ]
    seen = tmp_path / "seen.json"
    fake = tmp_path / "codex"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "sys.stdin.read()\n"
        f"json.dump({{'argv': sys.argv[1:], 'env': dict(os.environ)}}, "
        f"open({str(seen)!r}, 'w'))\n"
        + "".join(f"print({json.dumps(json.dumps(e))})\n" for e in events)
    )
    fake.chmod(0o755)
    monkeypatch.setattr(codex, "resolve_executable", lambda: str(fake))
    user = tmp_path / "user-codex"
    user.mkdir()
    (user / "auth.json").write_text("{}")
    env = {
        "PATH": "/usr/bin:/bin",
        "CODEX_HOME": str(user),
        "TABPFN_TOKEN": "secret",
        "PYTHONPATH": "/x",
    }

    text, _ = agents.by_name("codex").ask("system", "prompt", "gpt-6.3-astra", 30, env)

    assert text == "The report."
    call = json.loads(seen.read_text())
    assert "features.shell_tool=false" in call["argv"]
    assert "features.unified_exec=false" in call["argv"]
    assert "TABPFN_TOKEN" not in call["env"] and "PYTHONPATH" not in call["env"]
    assert call["env"]["CODEX_HOME"] != str(user)


def test__claude_session_next__events_it_skips__the_result_behind_them_returned() -> (
    None
):
    from queue import Queue

    from autofit.agents import claude
    from autofit.agents.base import TurnEnd

    # Claude Code may quit right after its result: a skipped event must not read
    # as "nothing more" while the result waits behind it.
    session = object.__new__(claude.ClaudeSession)
    session.queue = Queue()
    session.done = False
    session.reader_error = None
    for event in (
        {"type": "system", "subtype": "status"},
        {"type": "control_response", "response": {}},
        {"type": "result", "is_error": False, "total_cost_usd": 0.1},
    ):
        session.queue.put(event)

    assert isinstance(session.next(1.0), TurnEnd)


def test__run_agent_loop__codex_message_and_its_command__one_response_toward_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Five items, three responses: each message with the command after it, and
    # the last message.
    turn = [
        said("First idea.", item="m1"),
        *command(item="c1"),
        said("Second idea.", item="m2"),
        *command(item="c2"),
        said("done", item="m3"),
    ]

    r = run(tmp_path, monkeypatch, [[*turn, completed()]], max_turns=4)

    assert not r.of("agent.turn_limit")
    assert [e["text"] for e in r.of("agent.said")] == [
        "First idea.",
        "Second idea.",
        "done",
    ]


@pytest.mark.parametrize(
    ("model", "vendor"),
    [("codex", "Codex"), ("GPT-6.3-Astra", "Codex"), ("opus", "Claude")],
)
def test__vendor__a_name_model_id_takes__its_agent(model: str, vendor: str) -> None:
    assert agents.vendor(model) == vendor
