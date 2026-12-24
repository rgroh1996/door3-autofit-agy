"""The agent's PostToolUse hook: hand every waiting steer to the agent.

Claude Code runs it after every tool call of the agent, so it is the standard
library only and runs by path (`python -I steer_hook.py <inbox> <code>`): importing
`autofit.core` would cost seconds on every call. `core.agent` writes the
steers into the inbox, one file each: `<n>.user.txt` for what the user wrote,
`<n>.txt` for the host's notices (approval, budget, audience changed).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# After each message the user wrote: the user sees the agent's first words after it.
ANSWER_NOTE = (
    "(Start your next message with your answer to this, in a sentence or two, "
    "before anything about the work in progress.)"
)
USER_SUFFIX = ".user.txt"


def take(inbox: str | Path) -> list[tuple[str, bool]]:
    """Every steer in the inbox, oldest first, with whether the user wrote it.

    Each is claimed by one caller only: a file is claimed by renaming it first, so
    hooks of tool calls that run in parallel never hand the same steer over twice.
    """
    steers = []
    for f in sorted(Path(inbox).glob("*.txt")):
        claimed = f.with_name(f"{f.name}.{os.getpid()}")
        try:
            f.rename(claimed)
        except OSError:
            continue  # another hook took it
        try:
            steers.append((claimed.read_text(), f.name.endswith(USER_SUFFIX)))
        finally:
            claimed.unlink(missing_ok=True)
    return steers


def message(text: str, code: str, *, user: bool) -> str:
    """A steer as the agent reads it, signed with the run's code."""
    signed = f"Message from the user [{code}]: {text}"
    return f"{signed}\n{ANSWER_NOTE}" if user else signed


def main(inbox: str, code: str) -> None:
    """Print the waiting steers as the hook's context."""
    steers = [(t.strip(), user) for t, user in take(inbox) if t.strip()]
    if steers:
        context = "\n\n".join(message(t, code, user=user) for t, user in steers)
        output = {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": context,
            }
        }
        print(json.dumps(output))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
