"""For the host and session tests: fakes, data and an in-process host.

Nothing here calls an LLM or the TabPFN API: `fake_claude.py` stands in for Claude
Code and `fake_tabpfn.py` for TabPFN.
"""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import stat
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

TESTS = Path(__file__).parent
FAKE_CLAUDE = TESTS / "fake_claude.py"

CONFIG = {
    "max_iterations": 3,
    "n_splits": 4,
    "use_portfolio": False,
    "metric": "roc_auc",
}


def fake_env(tmp_path: Path) -> dict[str, str]:
    """Environment for a host process that uses the fake claude and fake TabPFN."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    claude = bin_dir / "claude"
    claude.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_CLAUDE}" "$@"\n')
    claude.chmod(claude.stat().st_mode | stat.S_IXUSR)
    return {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PYTHONPATH": f"{TESTS / 'startup'}:{TESTS}",  # sitecustomize: fake TabPFN
        "FAKE_CLAUDE_LOG": str(tmp_path / "claude_commands.jsonl"),
        "TABPFN_TOKEN": "fake-token",  # the fake TabPFN takes any
        "HOME": str(tmp_path / "home"),  # no global ~/.autofit/AUTOFIT.md
        "CLAUDE_PROJECT_DIR": str(tmp_path),  # reports here, not in the checkout
    }


def churn_data(n: int = 160) -> tuple[pd.DataFrame, pd.Series]:
    """Synthetic churn: tenure carries the signal."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "tenure": rng.integers(1, 72, n),
            "monthly": rng.normal(60, 20, n).round(2),
            "plan": rng.choice(["basic", "pro", "max"], n),
        }
    )
    y = pd.Series((X["tenure"] < 20).astype(int) ^ (rng.random(n) < 0.1), name="churn")
    return X, y


def churn_csv(
    path: Path, n: int = 1200, *, refund: bool = False, ids: bool = False
) -> Path:
    """Churn data as CSV; with `refund`, plus `refund_issued`, known after the outcome.

    `refund_issued` is not a perfect leak; `drop_columns` removes it. `ids` adds a
    `customer_id` (0 to n-1), the key of `orders_csv`.
    """
    X, y = churn_data(n)
    if refund:
        rng = np.random.default_rng(1)
        X["refund_issued"] = (y.to_numpy() * (rng.random(n) < 0.5)).astype(int)
    if ids:
        X.insert(0, "customer_id", range(n))
    X["churn"] = y
    X.to_csv(path, index=False)
    return path


def orders_csv(path: Path, n_customers: int = 1200, *, seed: int = 2) -> Path:
    """A lookup table for `churn_csv(ids=True)`: 0 to 3 orders per customer."""
    rng = np.random.default_rng(seed)
    customers = np.repeat(np.arange(n_customers), rng.integers(0, 4, n_customers))
    pd.DataFrame(
        {
            "customer_id": customers,
            "amount": rng.normal(40, 15, len(customers)).round(2),
        }
    ).to_csv(path, index=False)
    return path


def yes_no(path: Path) -> Path:
    """The CSV's churn labels as "yes" and "no", in place."""
    df = pd.read_csv(path)
    df["churn"] = np.where(df["churn"], "yes", "no")
    df.to_csv(path, index=False)
    return path


# A metric file on "yes"/"no" churn labels: a class position in place of a label
# scores differently.
CALL_COST = """\
import numpy as np

NAME = "call_cost"
GREATER_IS_BETTER = False
DESCRIPTION = "A missed churner costs 5, a needless call 1; call above 30%."


def score(y_true, y_pred, y_proba, y_train=None):
    classes = list(np.unique(y_train))
    call = y_proba[:, classes.index("yes")] > 0.3
    yes = np.asarray(y_true) == "yes"
    return float(np.mean(5 * (yes & ~call) + 1 * (~yes & call)))
"""


def call_cost(y: pd.Series, proba_yes: np.ndarray) -> float:
    """`CALL_COST` computed directly."""
    call, yes = proba_yes > 0.3, np.asarray(y) == "yes"
    return float(np.mean(5 * (yes & ~call) + 1 * (~yes & call)))


_HELD_LOCKS: list[IO[str]] = []


def hold_host_lock(session_dir: Path) -> None:
    """Hold the session's host lock as a live host does, until the test ends."""
    f = open(session_dir / "host.lock", "w")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    _HELD_LOCKS.append(f)


def release_host_locks() -> None:
    """Let go of every lock `hold_host_lock` took (the hosts are gone)."""
    while _HELD_LOCKS:
        _HELD_LOCKS.pop().close()


def read_events(session_dir: Path, etype: str | None = None) -> list[dict]:
    """The session's events.jsonl, optionally of one type."""
    lines = (session_dir / "events.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in lines]
    return [e for e in events if etype is None or e["type"] == etype]


class _Tee:
    """The host's event log, with every line it writes also handed to `collect`."""

    def __init__(self, log: IO[str], collect: Callable[[dict], None]) -> None:
        self.log = log
        self.collect = collect

    def write(self, line: str) -> None:
        self.log.write(line)
        self.collect(json.loads(line))

    def flush(self) -> None:
        self.log.flush()

    def close(self) -> None:
        self.log.close()


class HostHarness:
    """A `Host` in this process: commands in, events collected, no subprocess.

    The caller sets the fake Claude Code's environment and installs the fake TabPFN.
    """

    def __init__(self, session_dir: Path) -> None:
        """Start a host on `session_dir` that hands this harness every event."""
        from autofit import hooks
        from autofit.session.host import Host

        session_dir.mkdir(parents=True, exist_ok=True)
        self.host = Host(session_dir, session_dir.name)
        self.events: list[dict] = []
        self.cond = threading.Condition()
        self.host.events_log = _Tee(self.host.events_log, self._collect)
        self.host.n_clients += 1  # the harness: the host stays while it is open
        hooks.reset()
        hooks.set_listener(self.host.on_hook)
        threading.Thread(target=self.host.watch_files, daemon=True).start()

    def _collect(self, event: dict) -> None:
        with self.cond:
            self.events.append(event)
            self.cond.notify_all()

    def send(self, command: dict) -> str:
        """Hand one command to the host; returns its id."""
        rid = command.get("id") or secrets.token_hex(4)
        self.host.handle({**command, "id": rid})
        return rid

    def wait_for(
        self, match: Callable[[dict], bool], *, after: int = 0, timeout: float = 120
    ) -> dict:
        """The first event (from index `after`) that `match` accepts."""
        deadline = time.monotonic() + timeout
        with self.cond:
            while True:
                for e in self.events[after:]:
                    if match(e):
                        return e
                left = deadline - time.monotonic()
                if left <= 0:
                    types_seen = [e["type"] for e in self.events]
                    errors = [e["message"] for e in self.events if "message" in e]
                    raise TimeoutError(
                        f"no matching event; saw {types_seen}; errors {errors}"
                    )
                self.cond.wait(left)

    def request(self, command: dict, timeout: float = 120) -> dict:
        """Send a command and wait for its reply (or an error) by request id."""
        rid = self.send(command)
        return self.wait_for(lambda e: e.get("re") == rid, timeout=timeout)

    def close(self) -> None:
        """Stop the host's fit if one runs and release the hooks."""
        from autofit import hooks

        self.host.close()
        hooks.reset()
        self.host.events_log.close()
