from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from autofit import agents, hooks
from autofit.agents import antigravity

from .antigravity_stub import (
    HANG,
    HANG_HARD,
    TAKE,
    command,
    completed,
    failed,
    run,
    said,
    streamed_text,
    write_done_only,
)
from .claude_stub import work_dir, write_session


@pytest.fixture(autouse=True)
def _clean_hooks() -> Iterator[None]:
    hooks.reset()
    yield
    hooks.reset()


def test__run_agent_loop__antigravity__isolated_flags_streamed_chunks_and_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn = [
        *streamed_text(
            ["Haversine ", "freight distance ", "may separate late orders."],
            step_index=1,
        ),
        *command("python run.py exp_01/train.py", step_index=2),
        *said("done", step_index=3),
        completed("done"),
    ]

    r = run(tmp_path, monkeypatch, [turn], model="gemini-4-neon", effort="max")

    (proc,) = r.processes
    argv = proc["argv"]
    assert "--no-server" in argv
    assert argv[argv.index("--input-format") + 1] == "stream-json"
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    assert "--dangerously-skip-permissions" in argv
    assert "--disable-slash-commands" in argv
    assert "-p" not in argv  # `-p` drops stdin prompts in stream-json mode
    assert argv[argv.index("--model") + 1] == "gemini-4-neon"
    # `max` clamps to `xhigh` on Gemini 4 Neon, avoiding `agy` CLI rejection.
    assert argv[argv.index("--effort") + 1] == "xhigh"
    cfg = json.loads(argv[argv.index("--settings") + 1])
    assert cfg["toolPermission"] == "always-proceed"
    assert cfg["enableTerminalSandbox"] is False

    first_prompt = r.calls[0]["prompt"]
    assert "[System Instructions]" in first_prompt
    nonce = re.search(r"Message from the user \[(\w+)\]", first_prompt).group(1)
    assert proc["env"]["AUTOFIT_STEER_CODE"] == nonce
    assert Path(proc["env"]["AUTOFIT_STEER_INBOX"]).name == "inbox"
    assert proc["env"]["AGY_CLI_GRAPHICS"] == "off"

    # Partial `ACTIVE` text_delta chunks reassemble without `\n\n` breaks.
    assert [e["text"] for e in r.of("agent.said")] == [
        "Haversine freight distance may separate late orders.",
        "done",
    ]
    assert r.of("agent.said")[0]["tool"] == "bash: python run.py exp_01/train.py"
    assert r.text == "done"
    log = json.loads((r.work / "conversation_log.json").read_text())
    assert [t["role"] for t in log] == [
        "user",
        "assistant",
        "assistant",
        "tool",
        "assistant",
    ]


@pytest.mark.parametrize(
    ("model", "effort", "expected"),
    [
        ("gemini-4-neon", "max", "xhigh"),
        ("gemini-4-neon", "xhigh", "xhigh"),
        ("gemini-4-carbon", "max", "high"),
        ("gemini-4-carbon", "xhigh", "high"),
        ("gemini-4-carbon", "low", "low"),
        ("gemini-4-carbon-high", "low", None),
        ("gemini-pro-orchestrator", "high", None),
        ("gemini-pro-orchestrator-neon", "max", None),
    ],
)
def test__effective_effort__clamps_and_omits_where_agy_requires(
    model: str, effort: str, expected: str | None
) -> None:
    assert antigravity.effective_effort(model, effort) == expected


def test__run_agent_loop__antigravity_live_and_cumulative_usage__priced_accurately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # gemini-4-carbon: input $2/M, cache_read $0.20/M, output $12/M.
    # 500k net input ($1.00) + 500k cache_read ($0.10) + 100k output ($1.20) = $2.30.
    turn = [
        *said(
            "done",
            step_index=1,
            input_tokens=500_000,
            cache_read_tokens=500_000,
            output_tokens=100_000,
        ),
        completed("done"),
    ]

    r = run(tmp_path, monkeypatch, [turn], model="carbon")

    usage_events = r.of("agent.usage")
    # Live cost reported mid-turn before TurnEnd, and matches final stats.
    assert len(usage_events) >= 2
    assert usage_events[0]["stats"]["cost"] == pytest.approx(2.30)
    stats = json.loads((r.work / "agent_stats.json").read_text())
    assert stats["cost"] == pytest.approx(2.30)
    assert stats["tokens"] == {"total": 1_100_000}
    assert stats["usage"] == {
        "input": 500_000,
        "cache_read": 500_000,
        "cache_write": 0,
        "output": 100_000,
    }


def test__run_agent_loop__antigravity_multi_turn__reuses_single_warm_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_session(work_dir(tmp_path), records=1, max_iterations=5)

    r = run(
        tmp_path,
        monkeypatch,
        [
            [*said("Mid-run recap.", step_index=1), completed("Mid-run recap.")],
            [*said("Stopping again.", step_index=2), completed("Stopping again.")],
        ],
    )

    assert len(r.processes) == 1  # one persistent process across both turns
    assert len(r.calls) == 2
    assert "[System Instructions]" in r.calls[0]["prompt"]
    assert "[System Instructions]" not in r.calls[1]["prompt"]
    assert "The experiment budget is NOT exhausted" in r.calls[1]["prompt"]
    assert len(r.of("agent.went_on")) == 1


def test__run_agent_loop__antigravity_nonzero_command_and_done_only_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn = [
        *said("Writing and running.", step_index=1),
        write_done_only("exp_01/train.py", step_index=2),
        *command(
            "python run.py exp_01/train.py",
            step_index=3,
            output="Command exited with code 1.\n\nTraceback: KeyError\n",
        ),
        *said("Fixed.", step_index=4),
        completed("Fixed."),
    ]

    r = run(tmp_path, monkeypatch, [turn])

    log = json.loads((r.work / "conversation_log.json").read_text())
    tool_entries = [t for t in log if t["role"] == "tool"]
    assert len(tool_entries) == 2
    assert tool_entries[0]["content"][0]["is_error"] is False
    assert tool_entries[1]["content"][0]["is_error"] is True


def test__run_agent_loop__antigravity_message_and_tool__count_as_one_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn = [
        *said("First idea.", step_index=1),
        *command("python run.py a/train.py", step_index=2),
        *said("Second idea.", step_index=3),
        *command("python run.py b/train.py", step_index=4),
        *said("done", step_index=5),
        completed("done"),
    ]

    r = run(tmp_path, monkeypatch, [turn], max_turns=4)

    assert not r.of("agent.turn_limit")
    assert [e["text"] for e in r.of("agent.said")] == [
        "First idea.",
        "Second idea.",
        "done",
    ]


def test__run_agent_loop__antigravity_steer_via_run_py_and_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks.send_command(
        {"type": "steer", "text": "Use Haversine distance in km", "user": True}
    )
    cmd = command("python run.py exp_01/train.py", step_index=2)

    r = run(
        tmp_path,
        monkeypatch,
        [[*said("Running.", step_index=1), cmd[0], TAKE, cmd[1], completed()]],
    )

    ((message,),) = r.taken
    assert re.match(
        r"Message from the user \[\w+\]: Use Haversine distance in km\n", message
    )
    assert [e["text"] for e in r.of("agent.read")] == ["Use Haversine distance in km"]


def test__run_agent_loop__antigravity_stop_and_hard_hang_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    soft = tmp_path / "soft"
    soft.mkdir()
    write_session(work_dir(soft), records=1, max_iterations=5)
    threading.Timer(0.6, lambda: hooks.send_command({"type": "stop"})).start()
    r1 = run(soft, monkeypatch, [[*command(), HANG]])
    assert r1.of("agent.stopping")

    hooks.reset()
    hard = tmp_path / "hard"
    hard.mkdir()
    write_session(work_dir(hard), records=1, max_iterations=5)
    monkeypatch.setattr(antigravity, "_INTERRUPT_GRACE_S", 0.5)
    threading.Timer(0.8, lambda: hooks.send_command({"type": "stop"})).start()
    t0 = time.monotonic()

    r = run(hard, monkeypatch, [[*command(), HANG_HARD]])

    assert r.of("agent.stopping")
    assert time.monotonic() - t0 < 10.0


@pytest.mark.parametrize(
    "message",
    [
        "Weekly limit reached for Gemini Models. Resets 2026-12-26T22:19:10Z.",
        "Five-hour limit reached; try again later.",
        "RESOURCE_EXHAUSTED: model quota exceeded for gemini-4-neon",
    ],
)
def test__run_agent_loop__antigravity_usage_limit__emits_agent_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str
) -> None:
    r = run(tmp_path, monkeypatch, [[failed(message)]])

    expected = f"Gemini's usage limit is reached: {message}"
    assert [(e["message"], e.get("ended")) for e in r.of("agent.limit")] == [
        (expected, None),
        (expected, True),
    ]


@pytest.mark.parametrize(
    ("status", "api_key", "expected_account"),
    [
        ("Signed in as user@gmail.com (Google OAuth).", "", "plan"),
        ("Signed in with Google Cloud ADC (project my-gcp).", "", "cloud"),
        ("Not signed in", "AIzaSyFakeKey", "api_key"),
    ],
)
def test__antigravity_checks__status_and_account_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    api_key: str,
    expected_account: str,
) -> None:
    fake = tmp_path / "agy"
    rc = 0 if "Signed in" in status else 1
    fake.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then echo "1.6.3"; exit 0; fi\n'
        f"echo '{status}'\nexit {rc}\n"
    )
    fake.chmod(0o755)
    monkeypatch.setattr(antigravity, "resolve_executable", lambda: str(fake))
    if api_key:
        monkeypatch.setenv("GEMINI_API_KEY", api_key)
    else:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    rows, acct = agents.by_name("antigravity").checks()

    assert [(row.name, row.ok) for row in rows] == [
        ("antigravity", True),
        ("antigravity_version", True),
        ("antigravity_login", True),
    ]
    assert acct == expected_account


def test__antigravity_ask__denies_all_tools_and_strips_session_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = tmp_path / "seen_ask.json"
    fake = tmp_path / "agy"
    envelope = {
        "conversation_id": "c-ask",
        "status": "SUCCESS",
        "response": '{"summary": ["Clean narrative."], "groups": []}',
        "usage": {
            "input_tokens": 1_000_000,
            "cache_read_tokens": 0,
            "output_tokens": 100_000,
        },
    }
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "d = {'argv': sys.argv[1:], 'env': dict(os.environ), 'cwd': os.getcwd()}\n"
        f"json.dump(d, open({str(seen)!r}, 'w'))\n"
        f"print({json.dumps(json.dumps(envelope))})\n"
    )
    fake.chmod(0o755)
    monkeypatch.setattr(antigravity, "resolve_executable", lambda: str(fake))
    env = {
        "PATH": "/usr/bin:/bin",
        "TABPFN_TOKEN": "top-secret",
        "PYTHONPATH": "/internal/autofit",
    }

    reply, cost = agents.by_name("antigravity").ask(
        "sys", "facts", "google/gemini-4-carbon", 30, env
    )

    assert reply == '{"summary": ["Clean narrative."], "groups": []}'
    # $2.00 + 0.1 * $12.00 = $3.20
    assert cost == pytest.approx(3.20)
    call = json.loads(seen.read_text())
    assert "TABPFN_TOKEN" not in call["env"]
    assert "PYTHONPATH" not in call["env"]
    cfg = json.loads(call["argv"][call["argv"].index("--settings") + 1])
    assert cfg["toolPermission"] == "strict"
    assert "command(*)" in cfg["permissions"]["deny"]


def test__model_id_and_vendor__antigravity_aliases() -> None:
    assert agents.model_id("antigravity") == "gemini-4-neon"
    assert agents.model_id("agy") == "gemini-4-neon"
    assert agents.model_id("gemini") == "gemini-4-neon"
    assert agents.model_id("carbon") == "gemini-4-carbon"
    assert agents.model_id("gemini-4-carbon-high") == "gemini-4-carbon"
    assert agents.model_id("helium") == "gemini-helium"
    assert agents.model_id("orchestrator-carbon") == "gemini-pro-orchestrator"
    assert agents.for_model("google/gemini-3.8-flash-high").name == "antigravity"
    assert agents.vendor("carbon") == "Gemini"


def test__antigravity_module__stdlib_only_without_autofit_core() -> None:
    code = (
        "import sys, autofit.agents.antigravity\nprint('autofit.core' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False", out.stderr


def test__account_of_and_login_status__not_signed_in_is_not_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert antigravity.account_of("Not signed in.", env={}) is None
    assert antigravity.account_of("User is not logged in", env={}) is None

    fake = tmp_path / "agy"
    fake.write_text("#!/bin/sh\necho 'Not signed in'\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    signed_in, _ = antigravity.login_status(str(fake))
    assert signed_in is False


def test__tiered_model_slug_and_interrupted_turn__retains_step_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Tiered slug `gemini-4-carbon-high` must resolve to `gemini-4-carbon` pricing
    # AND step-level cost must survive an interrupted turn that exits without `result`.
    fake = tmp_path / "agy"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "_ = sys.stdin.readline()\n"
        "print(json.dumps({'event': 'init', 'conversation_id': 'c-int'}), flush=True)\n"
        "print(json.dumps({'event': 'step_update', 'step_update': {\n"
        "    'step_type': 'agent_response', 'state': 'DONE', 'step_index': 1,\n"
        "    'text_delta': 'Partial work.',\n"
        "    'usage': {\n"
        "        'input_tokens': 500000,\n"
        "        'cache_read_tokens': 0,\n"
        "        'output_tokens': 50000,\n"
        "    }\n"
        "}}), flush=True)\n"
        "sys.exit(1)\n"
    )
    fake.chmod(0o755)
    ag = agents.by_name("antigravity")
    sess = antigravity.AntigravitySession(
        ag,
        str(fake),
        "google/gemini-4-carbon-high",
        "low",
        "sys",
        tmp_path,
        {"PATH": "/usr/bin:/bin"},
    )
    assert sess.effort is None
    sess.send("go")
    ev1 = sess.next(5.0)
    ev2 = sess.next(5.0)
    sess.close()
    assert isinstance(ev1, antigravity.Said)
    # 0.5 * $2.00 + 0.05 * $12.00 = $1.60
    assert ev1.cost == pytest.approx(1.60)
    assert isinstance(ev2, antigravity.TurnEnd)
    assert ev2.cost == pytest.approx(1.60)
    assert ev2.tokens == 550_000
