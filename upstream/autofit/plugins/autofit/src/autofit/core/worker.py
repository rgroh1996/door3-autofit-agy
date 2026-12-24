"""Experiment runner: what the agent calls to run one experiment script.

Each experiment is a self-contained `train.py` the agent runs as
`python run.py <train.py>`, through the shim `write_runner` drops in the
working directory. The runner checks the budget and the user's controls
(approval, pause) before the script runs, runs it in this process the way
`python <train.py>` would, and logs an error record for a script that failed
before it wrote one.

Top-level imports are stdlib only: the user's controls are checked before the
seconds of library loading an experiment pays when it imports autofit.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import os
import runpy
import sys
import time
import traceback
from pathlib import Path
from types import ModuleType

_ERROR_CHARS = 500  # of a failed script's error, kept in its record
_DEFAULT_BASH_TIMEOUT_SECONDS = 60 * 60


RUNNER_NAME = "run.py"

# When the agent's command running this experiment is killed, as `time.time()`:
# `evaluate` ends a server job before then, so the experiment leaves a record.
EXPERIMENT_DEADLINE_ENV = "AUTOFIT_EXPERIMENT_DEADLINE"

# Imports nothing from the autofit package, which costs seconds of library
# loading: the shim reaches worker.py by path and leaves it as the process's
# __main__.
_RUNNER_TEMPLATE = '''\
"""Run one Autofit experiment."""

import runpy
import sys

sys.argv = ["worker.py", *sys.argv[1:]]
runpy.run_path({worker_py!r}, run_name="__main__")
'''


def write_runner(working_dir: str | Path) -> Path:
    """Drop the experiment-runner shim into the agent's working directory.

    It exists to keep the run command short: the agent retypes the command for
    every experiment, and a long absolute path in it comes back with a segment
    dropped often enough to cost a real share of the iteration budget.
    """
    path = Path(working_dir) / RUNNER_NAME
    path.write_text(_RUNNER_TEMPLATE.format(worker_py=str(Path(__file__).resolve())))
    return path


def _run_timeout() -> float:
    """The time limit of the agent's command the experiment runs in."""
    return float(
        os.environ.get("AUTOFIT_BASH_TIMEOUT_SECONDS", _DEFAULT_BASH_TIMEOUT_SECONDS)
    )


def _load(name: str) -> ModuleType:
    """A standard-library-only module of the package, such as `steering.py`.

    Loaded by path: importing the package would cost the seconds of library
    loading this client avoids.
    """
    spec = importlib.util.spec_from_file_location(
        f"_autofit_{name}", Path(__file__).parents[1] / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _steering() -> ModuleType:
    """`steering.py`, the user's controls."""
    return _load("steering")


def _hand_over_steers(steering: ModuleType) -> None:
    """Print the user's messages that wait for the agent, signed.

    Only for an agent that takes no message during its turn: the loop then names
    its inbox in `STEER_INBOX_ENV`, and the agent reads them in this run's output.
    """
    inbox = os.environ.get(steering.STEER_INBOX_ENV)
    code = os.environ.get(steering.STEER_CODE_ENV)
    if not inbox or not code or not Path(inbox).is_dir():
        return
    steer_hook = _load("steer_hook")
    steers = [(t.strip(), user) for t, user in steer_hook.take(inbox) if t.strip()]
    if steers:
        print(
            "\n" + "\n\n".join(steer_hook.message(t, code, user=u) for t, u in steers),
            flush=True,
        )


def _run_script(train_py: str) -> str | None:
    """Execute an experiment script as `__main__`; None on clean completion.

    Reproduces `python <train.py>`: the script's directory leads `sys.path` and
    `evaluate()` recovers its output paths from `__main__.__file__`. evaluate()
    catches per-experiment ML errors itself and still returns, so a failure here
    means the script raised out of evaluate (import/syntax error, a model it
    refuses, exhausted budget), the same outcome that makes `python train.py`
    exit non-zero. Returns what went wrong, in one line.
    """
    train_py = str(Path(train_py).resolve())
    script_dir = str(Path(train_py).parent)
    sys.path.insert(0, script_dir)
    try:
        runpy.run_path(train_py, run_name="__main__")
        return None
    except SystemExit as e:
        return f"it exited with code {e.code}" if e.code else None
    except BaseException as e:
        traceback.print_exc()
        return _error_line(e, train_py)
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(script_dir)


def _recorded_outcome(train_py: str) -> bool | None:
    """This experiment's logged status, or None if it left no record.

    `log_experiment` appends one record per completed experiment, carrying the
    experiment directory, so the log is the authority on whether the work
    actually happened.
    """
    exp_dir = Path(train_py).resolve().parent
    log_path = exp_dir.parent / "experiments.jsonl"
    if not log_path.exists():
        return None
    outcome: bool | None = None
    for line in log_path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        recorded_dir = record.get("dir")
        if recorded_dir and Path(recorded_dir).resolve() == exp_dir:
            outcome = record.get("status") == "success"
    return outcome


def _error_line(error: BaseException, train_py: str) -> str:
    """An exception as one line: its type and message, and where in train.py."""
    message = " ".join(traceback.format_exception_only(type(error), error)[-1].split())
    in_script = [
        f.lineno
        for f in traceback.extract_tb(error.__traceback__)
        if f.filename == train_py
    ]
    where = f" (train.py line {in_script[-1]})" if in_script else ""
    text = message + where
    return text if len(text) <= _ERROR_CHARS else text[: _ERROR_CHARS - 3] + "..."


def _record_unlogged_failure(train_py: str, reason: str) -> None:
    """Log an error record for an experiment that failed before writing one.

    A script that raises before reaching `evaluate()` — an import or syntax
    error, a missing data file — leaves its directory on disk and nothing in
    experiments.jsonl, so the leaderboard reports neither a score nor a
    failure and the lost iteration is invisible. The leaderboard is rewritten
    too, since that is the file the agent reads after every experiment.
    """
    exp_dir = Path(train_py).resolve().parent
    if not exp_dir.is_dir() or _recorded_outcome(train_py) is not None:
        return
    from autofit.core.evaluate import BudgetExhausted, _check_budget
    from autofit.core.leaderboard import write_leaderboard
    from autofit.core.log import log_experiment

    session_dir = exp_dir.parent
    try:
        _check_budget(str(session_dir), str(session_dir / "experiments.jsonl"))
    except BudgetExhausted:
        # `evaluate()` refused the run (budget used up), which
        # is no failed experiment: an error record would take budget and show
        # as a crash in the leaderboard.
        return
    except (OSError, ValueError):
        pass  # no budget file: nothing refused the run
    from autofit.steering import describe

    # By the name the script gives it, as a record it logs itself would be: the
    # host matches experiments the user asked for by name (`user_*`).
    log_experiment(
        describe(train_py)["experiment_name"] or exp_dir.name,
        {"error": reason},
        {},
        status="error",
        experiment_dir=exp_dir,
        log_path=str(session_dir / "experiments.jsonl"),
    )
    write_leaderboard(session_dir)


def _budget_refusal(train_py: str, steering: ModuleType) -> str | None:
    """The budget's refusal of this experiment, when the gate would make it wait.

    Checked only under the user's controls (approval, pause): it imports the
    evaluation module, which the fast path of this client avoids.
    """
    session_dir = Path(train_py).resolve().parents[1]
    control = steering.read_control(session_dir.parent)
    if not (control.get("approval") or control.get("paused")):
        return None
    from autofit.core.evaluate import BudgetExhausted, _check_budget

    try:
        _check_budget(str(session_dir), str(session_dir / "experiments.jsonl"))
    except BudgetExhausted as e:
        return str(e)
    except (OSError, ValueError):
        pass
    return None


def _run(train_py: str) -> int:
    """Run the experiment at `train_py` once the gate lets it through; its exit code."""
    if not Path(train_py).is_file():
        # Almost always a retyped path, so point at the short form rather than
        # letting runpy raise a bare FileNotFoundError deeper down.
        sys.stderr.write(
            f"No experiment script at {train_py!r} (resolved from "
            f"{Path.cwd()}). Pass the path relative to the working directory, "
            f"as `python {RUNNER_NAME} experiments_<id>/NNN_<name>/train.py`.\n"
        )
        return 1
    steering = _steering()
    refused = _budget_refusal(train_py, steering)
    if refused is not None:
        # The user is never asked about an experiment `evaluate()` would refuse.
        print(refused, flush=True)
        return 1
    # The wait takes at most half the bash ceiling, so an experiment let go late
    # still has the other half to run.
    message = steering.gate(train_py, timeout_s=max(60.0, _run_timeout() / 2))
    if message is not None:
        # Not run and not recorded: a skipped or held experiment uses no budget.
        print(message, flush=True)
        _hand_over_steers(steering)
        return 2
    marker = steering.mark_running(train_py)
    try:
        return _run_experiment(train_py)
    finally:
        marker.unlink(missing_ok=True)
        _hand_over_steers(steering)


def _run_experiment(train_py: str) -> int:
    """Run an experiment in this process; log an error record if it failed early."""
    error = _run_script(train_py)
    if error is not None:
        # The error goes into the record, which the agent and the user read.
        reason = "script failed before logging a result"
        _record_unlogged_failure(train_py, f"{reason}: {error}")
        return 1
    return 0


def _unshadow_package() -> None:
    """Drop this file's own dir from sys.path so the package imports cleanly.

    Running `python .../autofit/core/worker.py ...` prepends the package
    directory to sys.path, where the sibling autofit.py module shadows the
    package and breaks `import autofit.core`. Removed here so the package
    resolves via PYTHONPATH (or an installed distribution) instead.
    """
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != pkg_dir]


def main(argv: list[str]) -> int:
    """CLI entry: run the experiment script named last in `argv`."""
    os.environ[EXPERIMENT_DEADLINE_ENV] = str(time.time() + _run_timeout())
    _unshadow_package()
    return _run(argv[-1])


if __name__ == "__main__":
    code = main(sys.argv[1:])
    # A fold the experiment gave up on (a timeout, a failed fold) may still
    # wait on an API call. The record is written: exit without joining it.
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
