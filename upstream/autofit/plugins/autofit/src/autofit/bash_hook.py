"""The agent's PreToolUse hook for Bash: empty stdin and a short timeout.

Claude Code gives a Bash command a stdin it never writes to or closes, unless it
adds `< /dev/null` itself, which it skips for a command with a heredoc. A reader
of stdin in such a command (`cat > f; python - <<EOF`, `read`, `input()`) then
waits until the command times out. Every command here starts with
`exec </dev/null`, and every command but an experiment run (`python run.py ...`)
gets a short timeout. Standard library only, run by path like `steer_hook`.
"""

from __future__ import annotations

import json
import re
import sys


def updated_input(tool_input: dict, runner: str, timeout_ms: int) -> dict:
    """The Bash input with empty stdin; the timeout capped unless it runs `runner`."""
    command = tool_input["command"]
    updated = {**tool_input, "command": f"exec </dev/null\n{command}"}
    # Any mention counts: the agent mostly writes train.py with a heredoc and runs
    # it in the same command, so a stricter match would cap experiment runs.
    if not re.search(rf"(?:^|[\s/]){re.escape(runner)}(?:\s|$)", command):
        updated["timeout"] = min(tool_input.get("timeout") or timeout_ms, timeout_ms)
    return updated


def main(runner: str, timeout_ms: str) -> None:
    """Print the hook's updated input for the Bash call on stdin."""
    tool_input = json.load(sys.stdin)["tool_input"]
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "updatedInput": updated_input(tool_input, runner, int(timeout_ms)),
        }
    }
    print(json.dumps(output))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
