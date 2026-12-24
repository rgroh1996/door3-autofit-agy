"""Process-wide hooks that let a host observe and steer a running fit.

Autofit runs one session per process when it is hosted (see the
`autofit.session` package), so a module-level listener and command queue is
enough: the host registers a listener before `fit()`, and the agent loop pushes
events to it and drains commands from it. With no listener registered every
hook is a no-op, so library use is unchanged.

Commands the agent loop understands:
    {"type": "steer", "text": ...}      delivered after the current tool call
    {"type": "stop"}                    abort the agent; fit() finalizes with
                                        the experiments recorded so far
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator
from queue import Empty, Queue
from typing import Callable

Listener = Callable[[dict], None]

_listener: Listener | None = None
_commands: Queue[dict] = Queue()
_stop = threading.Event()
_stoppable = False


class Stopped(BaseException):
    """A stop came while an experiment in `stoppable()` ran: it is dropped, unscored.

    Not an `Exception`, so the handlers that turn an experiment's error into an
    error record let it through.
    """


def set_listener(listener: Listener | None) -> None:
    """Register (or with None, clear) the callback that receives every event."""
    global _listener
    _listener = listener


def emit(event_type: str, **fields: object) -> None:
    """Send one event to the listener; a failing listener never breaks the fit."""
    listener = _listener
    if listener is None:
        return
    try:
        listener({"type": event_type, "ts": time.time(), **fields})
    except Exception:  # pragma: no cover - defensive
        pass


def send_command(command: dict) -> None:
    """Queue a command for the agent loop. A stop also sets the stop flag."""
    if command.get("type") == "stop":
        _stop.set()
    _commands.put(command)


def drain_commands() -> list[dict]:
    """All commands queued since the last drain, oldest first."""
    out = []
    while True:
        try:
            out.append(_commands.get_nowait())
        except Empty:
            return out


def stop_requested() -> bool:
    """Whether the host asked the session to stop early."""
    return _stop.is_set()


@contextlib.contextmanager
def stoppable() -> Iterator[None]:
    """A stop ends the experiments evaluated in this block (`check_stop`)."""
    global _stoppable
    _stoppable = True
    try:
        yield
    finally:
        _stoppable = False


def check_stop() -> None:
    """Raise `Stopped` once the host asked for a stop inside `stoppable()`."""
    if _stoppable and _stop.is_set():
        raise Stopped("the user stopped the session during this experiment")


def reset() -> None:
    """Clear the listener, queued commands and stop flag (tests, new sessions)."""
    set_listener(None)
    drain_commands()
    _stop.clear()


def has_listener() -> bool:
    """Whether a host is listening (extra RPC traffic is only worth it then)."""
    return _listener is not None


def clear_stop() -> None:
    """Re-arm after a stop so the same host can run another round."""
    drain_commands()
    _stop.clear()
