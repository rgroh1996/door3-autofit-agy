"""What the experiment loop needs from a headless coding agent.

Standard library only, like the rest of `autofit.agents`: `autofit doctor` checks
the agents without loading `autofit.core` (pandas, scikit-learn, the TabPFN
client).

The loop (`autofit.core.agent.run_agent_loop`) holds everything that is Autofit's
own: the prompts, the budget, nudges, pauses, questions, the turn cap and the
conversation log. An `Agent` holds what differs from one coding agent to the
next: how to start it headless, how to hand it a message, how to stop it, and how
to read what it does. It reports what it does as a few `Event`s, so the loop never
reads an agent's own wire format.

To add an agent, write a module beside `claude.py` and `codex.py` with an `Agent`
subclass and add it to `AGENTS` in `__init__.py`. Its models are its own (`owns`),
so the model a session picks also picks its agent.

The user's messages reach the agent in one of two ways:

- mid-turn, when the agent has a channel for it (`mid_turn_steers`): Claude Code
  runs a hook after every tool call that reads the loop's inbox;
- otherwise from `run.py`, which prints what waits in the inbox
  (`steering.STEER_INBOX_ENV`) after each experiment, and with the next turn
  when the agent is idle.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from typing import IO

from autofit.steering import STEER_INBOX_ENV  # noqa: F401 (for agents)

# The script that runs one experiment (`autofit.core.worker.RUNNER_NAME`, which a
# test keeps the same): the agents' rules name it.
RUNNER_NAME = "run.py"

# How long one command of the agent may run, in seconds: an experiment
# (`python run.py ...`) has to wait through full CV, and evaluate()'s own
# wall-clock cap stays under this so the call always returns a record.
BASH_TIMEOUT_SECONDS = int(os.environ.get("AUTOFIT_BASH_TIMEOUT_SECONDS", 60 * 60))
# How long any other command may run, where the agent lets Autofit cap it: long
# enough to load a large table or try a prototype, and the most a stuck command
# can cost.
COMMAND_TIMEOUT_SECONDS = min(10 * 60, BASH_TIMEOUT_SECONDS)


# An account's own limit (a plan's usage limit, a spend cap, an API key out of
# credit), as the agents word it: no retry gets through before it resets.
LIMIT_TEXT = re.compile(
    r"hit your (?:\w+ )?limit|usage limit|spend(?:ing)? (?:limit|cap)|"
    r"credit balance is too low|out of (?:extra )?usage|insufficient_quota|"
    r"quota exceeded|out of credits|rate limit reached for requests per day",
    re.IGNORECASE,
)


@dataclass
class Said:
    """One model response, or the part of it that arrived.

    `blocks` are conversation_log blocks: `{"type": "text", "text"}` and
    `{"type": "tool_use", "tool", "input", "_id"}`. An agent that sends one
    response in parts gives each part the response's `id` and the response's
    usage so far: the loop counts a response once.
    """

    id: str
    blocks: list[dict]
    cost: float = 0.0
    tokens: int = 0


@dataclass
class Results:
    """The results of tool calls.

    `blocks`: `{"type": "tool_result", "tool", "is_error", "content"}`.
    """

    blocks: list[dict]


@dataclass
class TurnEnd:
    """The agent's turn ended: it waits for the next message.

    `error` when the turn failed, with `limit` when the account's own limit
    refused it. `cost` and `tokens` are the agent's exact spend in USD and its
    tokens for the run so far when it gives them (they replace the loop's
    estimate); `stats` goes to `agent_stats.json`.
    """

    error: str | None = None
    limit: bool = False
    cost: float | None = None
    tokens: int | None = None
    stats: dict = field(default_factory=dict)


Event = Said | Results | TurnEnd


class Session:
    """One headless conversation with an agent, from start to close."""

    # Set by `close` when the agent ended badly on its own (an exit code).
    exit_problem: str | None = None

    def send(self, text: str) -> None:
        """Start a turn with the user's message `text`."""
        raise NotImplementedError

    def interrupt(self) -> None:
        """End the running turn; a `TurnEnd` follows."""
        raise NotImplementedError

    def next(self, timeout: float) -> Event | None:
        """The next event, or None when none came within `timeout` seconds."""
        raise NotImplementedError

    def exited(self) -> bool:
        """Whether the agent is gone and no event will come any more."""
        raise NotImplementedError

    def close(self) -> str:
        """End the conversation; what the agent wrote on stderr, for an error."""
        raise NotImplementedError


@dataclass
class Check:
    """A row of `autofit doctor` about the agent: `{name, ok, detail, fix}`."""

    name: str
    ok: bool
    detail: str
    fix: str | None = None


class Agent:
    """A coding agent Autofit can run headless to write its experiments."""

    # Its short name (`claude`), the program the user installs (`Claude Code`) and
    # whose use it is (`Claude`), for messages.
    name = ""
    program = ""
    vendor = ""
    # The subscription whose usage limits it counts toward on a sign-in (`Claude`).
    plan = ""
    # The models the loop may run on, the default first, and how hard it thinks.
    models: tuple[str, ...] = ()
    efforts: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
    # USD per million tokens, per model in `models`: input, output, cache_read,
    # cache_write.
    prices: dict[str, dict[str, float]] = {}
    # A rough range of what one experiment costs, in USD, per model; None when
    # not known yet.
    usd_per_experiment: dict[str, tuple[float, float]] = {}
    # Whether a message reaches the agent during its turn (see the module).
    # Without, the loop names its inbox in `STEER_INBOX_ENV` for `run.py`.
    mid_turn_steers = False
    # Whether it reports its spend as it goes, not only as a turn ends: a
    # spending cap (`max_cost_usd`) needs it, since one turn can run the round.
    live_cost = False
    # Rules added to the loop's own, for how this agent runs commands.
    rules = ""

    def owns(self, model: str) -> bool:
        """Whether `model` is one of this agent's models (any, not only `models`)."""
        raise NotImplementedError

    def model_id(self, name: str) -> str | None:
        """The id in `models` that `name` means, case and `.` or `-` aside, or None."""
        for full in self.models:
            if normalized(name) == normalized(full):
                return full
        return None

    def executable(self) -> str:
        """Its program on PATH; RuntimeError with how to install it otherwise."""
        raise NotImplementedError

    def ready(self, model: str) -> None:
        """RuntimeError when it cannot run `model` here: by default, no program."""
        self.executable()

    def account(self) -> str | None:
        """Who pays for its use: `api_key`, `cloud`, `plan`, or None when unknown."""
        raise NotImplementedError

    def checks(self) -> tuple[list[Check], str | None]:
        """`autofit doctor`'s rows about it, and `account()`, asked once."""
        raise NotImplementedError

    def start(
        self,
        *,
        working_dir: Path,
        system_prompt: str,
        model: str,
        effort: str,
        env: dict[str, str],
        inbox: Path,
        nonce: str,
        run_dir: Path,
    ) -> Session:
        """Start it headless in `working_dir`; the first message comes by `send`.

        `env` is the environment its commands run in. `inbox` is the loop's inbox
        of steers and `nonce` signs the user's messages; `run_dir` is the loop's
        own folder, outside the working dir, removed when the run ends.
        """
        raise NotImplementedError

    def ask(
        self, system: str, prompt: str, model: str, timeout: float, env: dict[str, str]
    ) -> tuple[str, float]:
        """One answer without tools: its text and its cost in USD."""
        raise NotImplementedError

    def cost(self, model: str, usage: dict) -> float:
        """USD for `usage`: its tokens by each key of `prices` (`input`, …)."""
        price = self.prices.get(model)
        if price is None:
            return 0.0
        return sum(usage.get(k, 0) * price.get(k, 0.0) for k in price) / 1e6


def normalized(name: str) -> str:
    """A model name compared loosely: lower case, spaces and dots as dashes."""
    return re.sub(r"[\s.]+", "-", str(name).strip().lower())


def child_env() -> dict[str, str]:
    """The agent's environment: this one, with Autofit's Python first on PATH."""
    venv_bin = os.path.dirname(sys.executable)
    autofit_src = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{autofit_src}:{existing}" if existing else autofit_src
    return env


def last_line(text: str, default: str = "no output") -> str:
    """The last non-empty line of `text`, for an error message."""
    lines = [line for line in (text or "").strip().splitlines() if line.strip()]
    return lines[-1].strip() if lines else default


class JsonlReader(threading.Thread):
    r"""Reads JSON lines from a stream into a queue, then None at its end.

    U+2028/U+2029 are legal inside JSON strings, so lines split on `\n` only,
    with an optional trailing `\r` stripped. A line that is not JSON is printed
    and skipped.
    """

    def __init__(self, stream: IO[bytes], out_queue: Queue, label: str) -> None:
        """Read `stream` into `out_queue`; `label` names it in messages."""
        super().__init__(daemon=True)
        self.stream = stream
        self.out_queue = out_queue
        self.label = label

    def _put(self, line: bytes) -> None:
        raw = line.decode("utf-8", errors="replace")
        try:
            self.out_queue.put(json.loads(raw))
        except json.JSONDecodeError:
            print(f"[{self.label}] non-JSON stdout: {raw[:200]!r}", flush=True)

    def run(self) -> None:
        """Read until the stream ends."""
        buf = b""
        # What has arrived, not a full 4096 bytes: a buffered pipe's `read` waits
        # for them, and a short event would wait out a long experiment.
        read = getattr(self.stream, "read1", self.stream.read)
        try:
            while True:
                chunk = read(4096)
                if not chunk:
                    if buf.strip():
                        self._put(buf)
                    return
                buf += chunk
                while (nl := buf.find(b"\n")) != -1:
                    line, buf = buf[:nl], buf[nl + 1 :]
                    if line.endswith(b"\r"):
                        line = line[:-1]
                    if line:
                        self._put(line)
        except Exception as e:  # pragma: no cover — defensive
            self.out_queue.put({"type": "_reader_error", "error": repr(e)})
        finally:
            self.out_queue.put(None)


class StderrDrain(threading.Thread):
    """Keeps what a process writes on stderr, so it never blocks on a full pipe."""

    def __init__(self, stream: IO[bytes]) -> None:
        """Keep what `stream` holds."""
        super().__init__(daemon=True)
        self.stream = stream
        self.chunks: list[bytes] = []

    def run(self) -> None:
        """Read until the stream ends."""
        while data := self.stream.read(4096):
            self.chunks.append(data)

    def text(self) -> str:
        """What it kept, as text."""
        return b"".join(self.chunks).decode("utf-8", errors="replace").strip()
