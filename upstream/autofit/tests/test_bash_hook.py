from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from autofit import bash_hook


def _run_like_claude_code(command: str, timeout: float) -> int | None:
    """Run `command` as Claude Code runs a Bash call: stdin a pipe it never closes.

    The exit code, or None when the command still runs after `timeout` seconds.
    """
    proc = subprocess.Popen(
        ["bash", "-c", command],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        return proc.wait(timeout)
    except subprocess.TimeoutExpired:
        return None
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)  # the shell and its `cat`
        proc.wait()
        assert proc.stdin is not None
        proc.stdin.close()


def test__updated_input__stdin_reader_before_a_heredoc__returns_instead_of_hanging(
    tmp_path: Path,
) -> None:
    # A stdin reader before a heredoc: without the fix it blocks until the Bash timeout.
    command = (
        f"cat > {tmp_path / 'proto.py'} 2>/dev/null; {sys.executable} - <<'EOF'\n"
        f"open({str(tmp_path / 'ran')!r}, 'w').close()\n"
        "EOF"
    )
    updated = bash_hook.updated_input({"command": command}, "run.py", 600_000)

    assert _run_like_claude_code(command, timeout=1) is None
    assert _run_like_claude_code(updated["command"], timeout=10) == 0
    assert (tmp_path / "ran").exists()  # the heredoc still feeds its own command


@pytest.mark.parametrize(
    ("command", "timeout", "expected"),
    [
        ("python explore.py", None, 600_000),
        ("python explore.py", 3_600_000, 600_000),
        ("python explore.py", 60_000, 60_000),
        ("cat run.py.bak", None, 600_000),
        ("python run.py fca184/005_nb/train.py", None, None),
        ("cd work && python3 ./run.py fca184/005_nb/train.py", 120_000, 120_000),
        (
            "cat > s/006_x/train.py <<'EOF'\nx = 1\nEOF\npython run.py s/006_x/train.py"
            " 2>&1 | tail -5",
            None,
            None,
        ),
    ],
)
def test__updated_input__timeout__capped_except_for_an_experiment_run(
    command: str, timeout: int | None, expected: int | None
) -> None:
    tool_input = {"command": command, "description": "d"}
    if timeout is not None:
        tool_input["timeout"] = timeout

    updated = bash_hook.updated_input(tool_input, "run.py", 600_000)

    assert updated.get("timeout") == expected
    assert updated["description"] == "d"


def test__script__run_by_path_isolated__prints_the_updated_input() -> None:
    event = {"tool_name": "Bash", "tool_input": {"command": "read x"}}
    probe = (
        "import runpy, sys; "
        "sys.argv = ['hook', 'run.py', '600000']; "
        f"runpy.run_path({bash_hook.__file__!r}, run_name='__main__'); "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in "
        "('pandas', 'autofit', 'tabpfn_client')))"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        input=json.dumps(event),
        capture_output=True,
        text=True,
        check=True,
    )

    printed, imported = out.stdout.strip().splitlines()
    assert json.loads(printed)["hookSpecificOutput"] == {
        "hookEventName": "PreToolUse",
        "updatedInput": {"command": "exec </dev/null\nread x", "timeout": 600_000},
    }
    assert imported == "[]"
