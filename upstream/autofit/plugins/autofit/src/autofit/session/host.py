"""Session host: one Autofit fit in its own process, steered over JSONL.

    python -m autofit.session.host --session-dir DIR [--session-id ID] [--resume]

The host runs `autofit.core.Autofit` in a background thread, so the fit
goes on while clients come and go. Clients (the `autofit` CLI, the MCP server)
connect to the owner-only Unix socket named in DIR/session.json. The host greets
each with `{"type": "hello", "protocol_version": N, ...}`; the client then sends
commands, one JSON object per line, and gets one reply per command. Whoever starts
the host points its output at DIR/host.log; every event the host has is appended
to DIR/events.jsonl.

Commands are JSON objects with a `type` and an `id`; the reply to one carries
`re` = that id, and a reply whose type ends in `error` refuses it. Each command
names the states it is valid in (`idle`, `fitting`, `fitted`, `interrupted`,
`failed`):

    fit         {data, config, context, approval, ...}  start the loop (idle)
    continue    {iterations, notes}                     more experiments
    steer       {text}                                  tell the agent something
    base        {experiment}                            build on this experiment
    approval    {on, rule}                              review each experiment
    decide      {action, text, experiment, via}         approve, edit or skip it
    pause, resume                                       hold the next experiment
    budget      {max_iterations}                        experiments in all
    ensemble    {pin, exclude, clear, single}           the final model's members
    stop                                                end the fit early

The controls (pause, approval, ensemble) live in `work/_control.json`, which the
loop reads (`autofit.steering`).

A host exits once no fit runs and no client is connected (and, just started,
once no client came within `_IDLE_EXIT_S`). An exiting host closes its socket
first and refuses commands with `retry` set, so a client starts or finds the next
host instead. `--resume` restores a session from its files; it waits for the lock
of a host that is still exiting.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import cloudpickle

from autofit import agents, hooks, settings, steering
from autofit.records import (
    FINAL_MODEL_FILE,
    experiment_dir_name,
    read_budget,
    read_json,
    read_jsonl,
)
from autofit.session import fingerprint, sessions
from autofit.session.progress import (
    AutofitProgress,
    build_progress,
    find_session_dir,
    logged_at,
)

if TYPE_CHECKING:
    import pandas as pd

    from autofit.core import Autofit
    from autofit.core.usage import TokensLeft

# The socket protocol between a host and its clients (`control.py`). A client
# refuses a host of another version (`control._connect`), and a running host keeps
# the version that started it, so bump it whenever one side of another version
# would misread the other: a command added, removed or renamed; a command's fields
# or its reply changed in meaning; the `hello` changed. An optional field the
# other side can ignore needs no bump. The version does not cover the files
# clients read without the host (`session.json`, `work/_control.json`): change
# those so that both the old and the new reader cope.
PROTOCOL_VERSION = 10

# States in which the host is working (it does not exit while in one).
_WORKING = ("fitting",)
_WATCH_INTERVAL_S = 0.5

# How long a host started with --resume waits for an exiting host's lock.
_LOCK_WAIT_S = 30.0
# A host no client reached this long after its start exits.
_IDLE_EXIT_S = 60.0
_DECISIONS_KEPT = 20
# The user's endpoint failing this many experiments in a row pauses the session.
_ENDPOINT_FAILURES_TO_PAUSE = 3
_CHANGES_KEPT = 20
_MESSAGES_KEPT = 50  # answered ones; those still open are always kept
_REPLY_CHARS = 1000  # of the agent's answer to a message, kept from its start
# A message the agent has not answered yet: on its way, read, or kept for the
# next round.
_OPEN = ("sent", "read", "note")
AGENT_LOG = "agent_log.jsonl"  # what the agent said and was told, every round
# How the agent's description starts when it found that the data makes earlier
# scores too good (the agent's prompt asks for it).
DATA_ISSUE = "Data issue:"
_ERROR_CHARS = 300
# Where a decision was made: the Claude Code card or sidebar, the user's
# `/af` command, the CLI, an MCP client, Claude by the user's rule, or Claude.
VIA = ("card", "sidebar", "command", "cli", "mcp", "rule", "claude")
TASKS = ("classification", "regression")
_STOP_TEXT = {
    "stop": "the user stopped the session",
    "cost_limit": "the LLM cost limit was reached",
    "error": "the fit stopped on an error",
}
# A limit of the user's accounts pauses the fit (`control.limit`); it ends it only
# when the agent quit at its account's limit. `continue` then resumes with what
# the budget had left, once the limit resets, as after an error.
LIMIT_STOPS = ("agent_limit",)
RESUMABLE_STOPS = ("error", *LIMIT_STOPS)
# Experiments a `continue` without a count adds to a session that finished.
MORE_ITERATIONS = 5


def continue_plan(
    state: str | None, stop_reason: str | None, left: int, *, outdated: bool = False
) -> dict:
    """What `continue` without a count does, from how the last round ended.

    `resume`: a round an error, a limit or the host's end cut short runs the
    `left` experiments of its budget. `rebuild`: one that scored its whole budget
    but built no final model (an error, or the host's end) builds it again from
    the logged experiments, with no new experiment; a limit stop built it from the
    best so far. So does a finished one whose final model was built before the
    user changed the ensemble's controls (`outdated`, from `model_outdated`).
    `more`: anything else runs `MORE_ITERATIONS` more.
    """
    early = state == "interrupted" or (
        state == "fitted" and stop_reason in RESUMABLE_STOPS
    )
    if early and left >= 1:
        return {"mode": "resume", "iterations": left}
    if state == "interrupted" or (
        state == "fitted" and (stop_reason == "error" or outdated)
    ):
        return {"mode": "rebuild", "iterations": 0}
    return {"mode": "more", "iterations": MORE_ITERATIONS}


def model_outdated(experiments_dir: str | Path | None) -> bool:
    """Whether the final model was built with other ensemble controls than now.

    Pins, exclusions and `single` change the final model only when it is built
    again. False when no final model was built.
    """
    if experiments_dir is None:
        return False
    built = read_json(Path(experiments_dir) / FINAL_MODEL_FILE)
    if not built:
        return False
    default = {"pin": [], "exclude": [], "single": False}
    return (built.get("controls") or default) != steering.model_controls(
        experiments_dir
    )


AUDIENCES = ("beginner", "intermediate", "expert")
# What the agent is asked to say, by how much machine learning the user knows: the
# reasoning it writes before running an experiment reaches the user (`said`).
_AUDIENCE_NOTES = {
    "beginner": "The user is new to machine learning. Write each experiment's "
    "`description` in plain words a newcomer understands: what it changes and why "
    "it could help, without jargon. A description that flags a data issue still "
    "starts with `Data issue:`. Before you run an experiment, say in two or "
    "three plain sentences why you try it.",
    "intermediate": "Before you run an experiment, say in one or two sentences why "
    "you try it.",
    "expert": "Before you run an experiment, say in one sentence why you try it.",
}
_SAID_KEPT = 30  # the agent's recent reasoning, kept in session.json

# For the agent when the user reviews each experiment (`approval`).
_APPROVAL_NOTE = (
    "\n\nThe user reviews each experiment before it runs: `run.py` waits for their "
    "decision. When they change or skip it, `run.py` prints what they want instead "
    "of running it; follow it."
)


def infer_task(y: pd.Series) -> str:
    """Classification for labels and small integer codes, else regression."""
    import pandas as pd

    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    values = y.dropna()
    integral = bool((values == values.round()).all())
    return "classification" if integral and values.nunique() <= 20 else "regression"


def load_data(data: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Features and target from a CSV and its target column."""
    import pandas as pd  # here: `autofit status` and friends never need it

    df = pd.read_csv(data["csv"])
    target = data["target"]
    if target not in df.columns:
        raise ValueError(f"Target column {target!r} not in {list(df.columns)}")
    return df.drop(columns=[target]), df[target]


def load_test_set(path: object, X: pd.DataFrame, *, target: str) -> pd.DataFrame | None:
    """The fixed test set's rows, with the training columns of `X` in its order.

    Its target column, if there, and the columns the training rows do not have
    (an id, columns dropped at the start) are left out; a training column it
    lacks is an error, as `predict` would refuse it too. A `fold` column of the
    training rows is not needed.
    """
    import pandas as pd

    if not path:
        return None
    if not isinstance(path, str):
        raise ValueError(f"test_set must be a CSV path, not {path!r}")
    rows = pd.read_csv(path).drop(columns=[target], errors="ignore")
    columns = [c for c in X.columns if str(c).lower() != "fold"]
    missing = [c for c in columns if c not in rows.columns]
    if missing:
        raise ValueError(f"the test set lacks training columns: {missing}")
    return rows[columns]


def load_tables(tables: object) -> dict[str, pd.DataFrame]:
    """The lookup tables by name, each read from its CSV."""
    import pandas as pd

    from autofit.core.prompt import check_table_name

    if not tables:
        return {}
    if not isinstance(tables, dict) or not all(
        isinstance(n, str) and isinstance(p, str) for n, p in tables.items()
    ):
        raise ValueError(f"tables must map names to CSV paths, not {tables!r}")
    seen: dict[str, str] = {}
    for name in tables:
        if name == sessions.MAIN_TABLE:
            raise ValueError(f"table name {name!r} is the main table's")
        check_table_name(name)
        # The agent's copy is data/<name>.csv: on a case-insensitive file system
        # `Orders` and `orders` would be one file.
        if name.lower() in seen:
            raise ValueError(
                f"table names {seen[name.lower()]!r} and {name!r} differ only in case"
            )
        seen[name.lower()] = name
    return {name: pd.read_csv(path) for name, path in tables.items()}


def socket_path(session_dir: Path) -> Path:
    """The host's socket: in the session dir, unless that path is too long.

    AF_UNIX paths are limited to about 100 bytes; a long session dir gets a short
    name in the temp dir (or /tmp), kept in session.json.
    """
    digest = hashlib.sha1(str(session_dir).encode()).hexdigest()[:12]
    for path in (
        session_dir / "host.sock",
        Path(tempfile.gettempdir()) / f"autofit-{os.getuid()}-{digest}.sock",
        Path("/tmp") / f"autofit-{os.getuid()}-{digest}.sock",
    ):
        if len(str(path)) < 100:
            return path
    return path


def _dump(path: Path, obj: object) -> None:
    from autofit.core import pickling

    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(pickling.dumps(obj))
    os.replace(tmp, path)


def _load(path: Path) -> Any:
    # Only files this host wrote into its own session dir (train.pkl, model.pkl).
    with open(path, "rb") as f:
        return cloudpickle.load(f)


def _script_mtimes(session: Path) -> dict[Path, int]:
    """Track both sides of live diffs across edits under the same experiment name."""
    folders = [session.parent]  # baseline
    with os.scandir(session) as entries:
        folders.extend(Path(e.path) for e in entries if e.is_dir(follow_symlinks=False))
    mtimes = {}
    for folder in folders:
        script = folder / "train.py"
        try:
            mtimes[script] = script.lstat().st_mtime_ns
        except OSError:
            continue
    return mtimes


def _agent_account(model: str | None) -> str | None:
    """Who pays for the use of the agent that runs `model` (`Agent.account`)."""
    try:
        return agents.for_model(model).account()
    except ValueError:  # an unknown model: the start says so
        return None


def read_records(session: Path | None) -> list[dict]:
    """An Autofit session's experiments.jsonl ([] if missing)."""
    if session is None:
        return []
    return [
        r
        for r in read_jsonl(session / "experiments.jsonl")
        if isinstance(r, dict) and r.get("dir")
    ]


def one_line(text: object, limit: int = _ERROR_CHARS) -> str:
    """A message on one line, at most `limit` characters."""
    line = " ".join(str(text).split())
    return line if len(line) <= limit else line[: limit - 3] + "..."


def error_text(e: BaseException) -> str:
    """An error as the user reads it: the message, with the type only for crashes."""
    if isinstance(e, (CommandError, ValueError, LookupError, OSError)):
        return str(e)
    return f"{type(e).__name__}: {e}"


class CommandError(ValueError):
    """A command the host rejects: wrong state or bad arguments."""


Handler = Callable[["Host", dict], None]
# Command type -> (handler, the states it runs in or None for any, fit work).
_COMMANDS: dict[str, tuple[Handler, frozenset[str] | None, bool]] = {}


def command(
    name: str, *, states: Iterable[str] | None = None, fit: bool = False
) -> Callable[[Handler], Handler]:
    """Register a `Host` method as the handler of command `name`.

    A `fit` command runs in its own thread, with the host `fitting` from the
    moment the command is accepted until the work settles it.
    """

    def register(fn: Handler) -> Handler:
        _COMMANDS[name] = (fn, frozenset(states) if states else None, fit)
        return fn

    return register


class Host:
    """State of one hosted session and the handlers for its commands."""

    def __init__(self, session_dir: Path, session_id: str) -> None:
        """Open the session's event log; clients connect once it listens."""
        self.session_dir = session_dir
        self.session_id = session_id
        self.work_dir = session_dir / "work"
        self.events_log = open(session_dir / "events.jsonl", "a")
        # transport
        self.emit_lock = threading.Lock()
        self._replies: dict[str, Callable[[str], object]] = {}  # command id -> client
        self.n_clients = 0  # socket clients connected now
        self.socket_path: Path | None = None
        self.server: socket.socket | None = None
        self.done = threading.Event()  # set: the host should exit
        self.closed = threading.Event()  # set: the host is exiting
        # The user's own request limit for endpoints, if any: it wins over the
        # one an endpoint's health says (`_pin_tabpfn`).
        self._own_concurrency = os.environ.get(settings.CONCURRENCY_VARIABLE, "")
        # lifecycle
        self.lock = threading.RLock()
        self.state = "idle"
        self.round = 1
        self.fit_finished = threading.Event()
        self.fit_finished.set()
        # Clear while the model writes the report's text after the fit: the host
        # stays until it is done, though the session is already `fitted`.
        self.text_done = threading.Event()
        self.text_done.set()
        self.created = time.time()
        # the session
        self.source: dict = {}  # the data spec the session started from
        self.config: dict = {}
        self.context: str | None = None
        self.max_cost_usd: float | None = None
        # (X, y) for Autofit; X is `{MAIN_TABLE: X, **lookup tables}` with tables.
        self.train: tuple[pd.DataFrame | dict, pd.Series] | None = None
        # The fixed test set (`test_set`): the rows the steps may learn from as
        # rows to predict (`unlabeled_rows`); None without one.
        self.unlabeled: pd.DataFrame | None = None
        # The user's messages to the agent (steers and bases), oldest first, the
        # one record of them: {id, kind, text, prompt, via, ts, state, reply,
        # read_ts}. `state` is `sent`, `read` once the agent has it, then
        # `answered` (`reply` is what it said first after reading it) or `asked`
        # (it answered with its question); `note` waits for the next round.
        self.messages: list[dict] = []
        self._message_id = 0
        self.decisions: list[dict] = []  # the user's decisions, oldest first
        # Who changed a control (pause, approval, budget, stop, ensemble) or told
        # the agent something, and when: {change, via, ts}, oldest first.
        self.changes: list[dict] = []
        self.approval_rule: str | None = None  # a standing rule for approvals
        self.profile: dict | None = None  # the training data, for the setup view
        self.dataset: dict | None = None  # which table: hash, name, rows, columns
        self.cv_key: str | None = None  # sessions with the same key compare scores
        # A metric file's direction and description: {greater_is_better, description}.
        self.custom_metric: dict | None = None
        self.audience: str | None = None  # how much ML the user knows
        self.report: str | None = None  # where the report goes: the user's folder
        self.said: list[dict] = []  # the agent's reasoning before its tool calls
        self._announced: set[str] = set()  # pending decisions already sent
        self.agent_cost = 0.0  # the agent's LLM spend in USD, over every round
        self.agent_tokens = 0
        self._usage_base = (0.0, 0)  # the agent's spend before this agent run
        self.phase = "idle"  # Autofit's phase, for progress
        self.stopping = False  # a stop was asked for and the fit goes on
        self.dropped: list[str] = []  # the experiments that stop dropped
        self.round_started = 0.0  # when the last fit or round started
        self.stop_reason: str | None = None  # why the last fit ended
        self.last_error: str | None = None
        self._baseline_unchecked = False  # a new fit: stop it on a failed baseline
        self._baseline_failed = False
        # TabPFN tokens one experiment takes (`_experiment_tokens`), once asked.
        self._tokens_per_experiment: int | None = None
        # Experiments recorded at the last token check; a round starts it at the
        # experiments before it, so an earlier round's refusal stops nothing.
        self._tokens_checked = 0
        # What the TabPFN account had left at the last check (`usage.TokensLeft`
        # as a dict), and who pays for the agent's use (`Agent.account`), asked
        # as each round starts.
        self.tabpfn_left: dict | None = None
        self.agent_account: str | None = None
        # The TabPFN the session runs on, settled as it starts and kept for every
        # round (`autofit.settings.pin`): the endpoint's settings, or "api".
        self.tabpfn: dict | str | None = None
        # Experiments recorded at the last check for endpoint failures, and
        # before this round: an earlier round's failures pause nothing.
        self._endpoint_checked = 0
        self._endpoint_round_start = 0
        self._last_mtimes: tuple = ()
        self.live_path: str | None = None  # the live page, once written
        self._live_key: tuple | None = None  # what the live page last showed
        self._live_lock = threading.Lock()  # the watch and the fit thread both write

    # -- output -------------------------------------------------------------

    def emit(self, etype: str, **fields: object) -> None:
        """Log one event; the first one that answers a command goes to its client."""
        with self.emit_lock:
            event = {"ts": time.time(), "type": etype, **fields}
            line = json.dumps(event, default=str)
            try:
                self.events_log.write(line + "\n")
                self.events_log.flush()
            except ValueError:  # the log is closed: the host is gone
                return
            reply = self._replies.pop(str(fields.get("re")), None)
            if reply is not None:
                try:
                    reply(line)
                except OSError:
                    pass  # the client is gone; the command ran all the same

    def progress(self) -> AutofitProgress:
        """A fresh progress snapshot of the session, from its files."""
        return build_progress(
            self.work_dir if self.work_dir.exists() else None,
            session_id=self.session_id,
            phase=self.phase,
            metric=self.config.get("metric"),
            greater_is_better=(self.custom_metric or {}).get("greater_is_better"),
            llm_cost_usd=self.agent_cost,
            llm_tokens=self.agent_tokens,
            model=self.config.get("model"),
        )

    def publish_progress(self) -> None:
        """Keep session.json's best current and log where the session stands.

        The event is a summary: clients read the experiments from the files, and
        the log would otherwise grow with turns times experiments.
        """
        try:
            progress = self.progress()
        except Exception as e:  # a half-written file must not kill the host
            self.emit("host.error", message=f"progress: {e!r}")
            return
        with self.lock:
            self.save_meta(progress)
        self._pause_at_data_issue(progress)
        self._check_tabpfn_tokens(progress)
        self._pause_at_endpoint_failures(progress)
        last = progress.experiments[-1] if progress.experiments else None
        self.emit(
            "progress",
            phase=progress.phase,
            n_done=progress.n_done,
            last=last.name if last else None,
            best=progress.best.name if progress.best else None,
            best_score=progress.best.score if progress.best else None,
        )

    def _pause_at_data_issue(self, progress: AutofitProgress) -> None:
        """Pauses the session when the agent flags `Data issue:`.

        The agent flags data that makes the scores so far too good (repeated
        records, an id that identifies them, a leaking column). The baseline and
        every experiment before the flag are scored with the issue, so the user
        decides before more budget is spent: a new session on data without it,
        or `resume`. Once per session (`data_issue` in the controls), and only
        for a flagged experiment that succeeded.
        """
        flagged = next(
            (
                r
                for r in progress.experiments
                if r.status == "success"
                and r.dir
                and r.description.lstrip().startswith(DATA_ISSUE)
            ),
            None,
        )
        if flagged is None or self.phase != "agent":
            return
        name = Path(flagged.dir).name  # type: ignore[arg-type]
        with self.lock:
            control = steering.read_control(self.work_dir)
            if control.get("data_issue"):
                return
            # The data issue holds the session too: an answer to an open question
            # must not resume it (`question_paused` lets `_read` lift only the
            # pause the question took).
            control = steering.write_control(
                self.work_dir, paused=True, data_issue=name, question_paused=None
            )
            self.save_meta()
        self.emit("data_issue", experiment=name)
        self.emit("control", **control, state=self.state)

    def _pause_at_question(self, text: str) -> None:
        """Pauses the session when the agent stops to ask the user something.

        The agent asks when it cannot go on well by itself (the scores are wrong,
        it cannot do what the user asked). Nothing more runs until the user
        answers (any message to the agent) or resumes.
        """
        if self.phase != "agent" or self.stopping:
            return
        with self.lock:
            # Whether the question paused it: answering it lifts only that pause.
            held = bool(steering.read_control(self.work_dir).get("paused"))
            control = steering.write_control(
                self.work_dir, paused=True, question=text, question_paused=not held
            )
            self.save_meta()
        self.emit("question", text=text)
        self.emit("control", **control, state=self.state)

    def _held_out(self) -> list[int]:
        """The rows each fold of an experiment predicts, every repeat's included."""
        profile = self.profile or {}
        rows = int(profile.get("rows") or 0)
        predefined = None
        if profile.get("folds"):
            # Sessions from before `fold_rows` was kept: about equal folds.
            predefined = profile.get("fold_rows") or kfold_sizes(
                rows, int(profile["folds"])
            )
        repeats = self.config.get("n_repeats") or 1
        if repeats == "auto":
            repeats = profile.get("n_repeats") or "auto"
        return scoring_plan(
            rows,
            fold_rows=predefined,
            fold_column=profile.get("fold_column"),
            n_splits=self.config.get("n_splits") or 8,
            n_repeats=1 if predefined else repeats,
            single_fold=bool(self.config.get("single_fold")),
        )

    def _experiment_tokens(self) -> int | None:
        """The TabPFN tokens an experiment takes, as the API quotes it; None unknown."""
        if self._tokens_per_experiment is None and self.profile:
            from autofit.core.usage import experiment_tokens

            self._tokens_per_experiment = experiment_tokens(
                int(self.profile.get("rows") or 0),
                int(self.profile.get("features") or 0),
                self._held_out(),
            )
        return self._tokens_per_experiment

    def _tabpfn_budget(self, experiments: int) -> dict | None:
        """What `experiments` take of the TabPFN tokens left, for the start.

        None when the API cannot tell either, or the account has no limit.
        """
        from autofit.core.usage import budget_fit, with_tokens_left

        if self._endpoint is not None:
            return None  # an endpoint counts no TabPFN tokens: the API is not asked
        per, left = with_tokens_left(self._experiment_tokens)
        self._keep_tabpfn_left(left)
        fit = budget_fit(per, left, experiments)
        return fit if fit and fit["tokens_left"] is not None else None

    def _ask_accounts(self, model: str | None) -> None:
        """Who pays for the agent's use on `model`, and the TabPFN tokens left."""
        from autofit.core.usage import tokens_left

        account = _agent_account(model)
        with self.lock:
            self.agent_account = account
            self.save_meta()
        if self._endpoint is None:  # an endpoint counts no TabPFN tokens
            self._keep_tabpfn_left(tokens_left())

    def _keep_tabpfn_left(self, left: TokensLeft | None) -> None:
        """Keep what the TabPFN account has left, for `status`; not an unknown."""
        if left is not None:
            with self.lock:
                self.tabpfn_left = asdict(left)
                self.save_meta()

    def _pause_at_limit(self, kind: str, reason: str) -> None:
        """Pauses the session at a limit of the user's accounts (`agent`, `tabpfn`).

        Nothing more runs or is spent until the user resumes, once the limit has
        reset (an experiment refused again pauses it again), or stops, which
        builds the final model from the best so far. The agent keeps its
        conversation while it waits.
        """
        with self.lock:
            control = steering.read_control(self.work_dir)
            if (
                control.get("limit")
                or self.stopping
                or self.state != "fitting"
                or self.phase not in ("setup", "agent")
            ):
                return
            # The limit holds the session: an answer to an open question must not
            # resume it (`question_paused`).
            control = steering.write_control(
                self.work_dir,
                paused=True,
                limit={"kind": kind, "reason": one_line(reason)},
                question_paused=None,
            )
            self.save_meta()
        self.emit("limit", kind=kind, message=reason)
        self.emit("control", **control, state=self.state)

    def _check_tabpfn_tokens(self, progress: AutofitProgress) -> None:
        """Pause once the TabPFN tokens left do not cover the next experiment.

        Asked once per new experiment record while experiments still run, after a
        first one scored: the API's refusal of the last one for the token limit,
        or fewer tokens left than an experiment takes, pauses the fit
        (`_pause_at_limit`). A refused baseline is the failed baseline's to
        report, and once the budget is used up the fit ends on it anyway.
        """
        from autofit.core.models import UsageLimitReached

        n = progress.n_done
        with self.lock:
            if (
                self._endpoint is not None  # no TabPFN API tokens to run out of
                or n == self._tokens_checked
                or progress.best is None
                or self.stopping
                or self.state != "fitting"
                or self.phase not in ("setup", "agent")
            ):
                return
            self._tokens_checked = n
        # The budget file is written once the setup's runs are done.
        budget = progress.max_iterations or int(self.config.get("max_iterations") or 20)
        if n >= budget:
            return  # no experiment comes next
        last = progress.experiments[-1]
        refused = last.status == "error" and (last.error or "").startswith(
            f"{UsageLimitReached.__name__}: "
        )
        threading.Thread(
            target=self._pause_at_tabpfn_limit,
            args=(last.error if refused else None,),
            name="tabpfn-tokens",
            daemon=True,
        ).start()

    def _pause_at_endpoint_failures(self, progress: AutofitProgress) -> None:
        """Pause once the user's endpoint failed the last experiments in a row.

        Whatever the cause (down, a refused key, expired AWS credentials, a
        deleted endpoint): only the user can fix it, and the agent would keep
        writing experiments that fail the same way. Asked once per new
        experiment record; the baseline's failure stops the fit instead
        (`_stop_if_the_baseline_failed`).
        """
        from autofit.core.endpoints import EndpointError

        n = progress.n_done
        with self.lock:
            if (
                n == self._endpoint_checked
                or self.tabpfn in (None, "api")
                or self.stopping
                or self.state != "fitting"
                or self.phase not in ("setup", "agent")
            ):
                return
            self._endpoint_checked = n
            round_start = self._endpoint_round_start
        budget = progress.max_iterations or int(self.config.get("max_iterations") or 20)
        if n >= budget:
            return  # no experiment comes next
        failed = 0
        for record in reversed(progress.experiments[round_start:]):
            error = (record.error or "") if record.status == "error" else ""
            if not error.startswith(f"{EndpointError.__name__}: "):
                break
            failed += 1
        if failed >= _ENDPOINT_FAILURES_TO_PAUSE and progress.best is not None:
            last = progress.experiments[-1].error or ""
            self._pause_at_limit("endpoint", last.split(": ", 1)[-1])

    def _pause_at_tabpfn_limit(self, refusal: str | None) -> None:
        """Pause: the API refused an experiment, or too few tokens are left.

        What is left is asked either way, for `status`.
        """
        from autofit.core.usage import tokens_left

        left = tokens_left()
        self._keep_tabpfn_left(left)
        if refusal is not None:
            reason = refusal.split(": ", 1)[-1]
        else:
            per = self._experiment_tokens()
            if per is None or left is None or left.left is None or left.left >= per:
                return
            reason = (
                f"the TabPFN API has {left.left:,} tokens left of its {left.period} "
                f"limit and an experiment takes about {per:,}"
                + (f"; the limit resets at {left.resets}" if left.resets else "")
            )
        # The answer may come late: `_pause_at_limit` checks the fit is still on.
        self._pause_at_limit("tabpfn", reason)

    def watch_files(self) -> None:
        """Publish progress whenever the session's files change."""
        while not self.closed.is_set():
            try:
                self._watch_once()
            except Exception as e:  # a moving file must not end the watch for good
                self.emit("host.error", message=f"watch: {e!r}")
            time.sleep(_WATCH_INTERVAL_S)

    def _watch_once(self) -> None:
        session = find_session_dir(self.work_dir) if self.work_dir.exists() else None
        if session is not None:
            mtimes = tuple(
                (session / name).stat().st_mtime if (session / name).exists() else 0
                for name in ("experiments.jsonl", "_budget.json")
            )
            if mtimes != self._last_mtimes:
                self._last_mtimes = mtimes
                self.publish_progress()
        self._announce_pending()
        # A custom metric can create the work directory before the fit has
        # chosen where to publish the live page. The source is set afterwards.
        if self.source:
            self.write_live()

    def _announce_pending(self) -> None:
        """Tell the clients about each experiment that waits for a decision."""
        waiting = steering.pending(self.work_dir)
        names = {r["experiment"] for r in waiting}
        for request in waiting:
            if request["experiment"] not in self._announced:
                self.emit(
                    "experiment.pending",
                    experiment=request["experiment"],
                    experiment_name=request.get("experiment_name"),
                    description=request.get("description"),
                    train_py=request.get("train_py"),
                )
        self._announced = names

    def _keep_undelivered(self) -> None:
        """What the user said that the agent never acted on waits for the next round.

        Its loop had ended (or was stopping): what it handed back is dropped (a
        message among it is still `sent`), and so are the host's own notices. A
        message it read and never answered becomes a note too: nothing tells a
        fact from a request for an experiment it may have run, and a fact must not
        be lost (an experiment that already ran is in the agent's leaderboard).
        """
        hooks.drain_commands()
        with self.lock:
            for m in self.messages:
                if m.get("state") in ("sent", "read"):
                    m["state"] = "note"
            self.save_meta()

    def _report_html(self) -> str | None:
        """Where the report goes: the user's folder, as an HTML page.

        A session started before the report became a page has a `.md` path saved.
        """
        return (
            None if self.report is None else str(Path(self.report).with_suffix(".html"))
        )

    def _report_labels(self) -> dict:
        """What the report names that the training data does not carry."""
        csv = (self.source or {}).get("csv")
        data = Path(csv).name if csv else (self.dataset or {}).get("name")
        tables = (self.source or {}).get("tables")
        if data and tables:
            data += " with " + ", ".join(Path(p).name for p in tables.values())
        target = (self.source or {}).get("target")
        title = None
        if target:
            title = f"Predicting {target}" + (f" from {data}" if data else "")
        return {
            "title": title,
            "data": data,
            "target": target,
            "session_id": self.session_id,
            "model": str(self.session_dir / "model.pkl"),
            # The user's own words: the agent's context has Autofit's notes too.
            "context": self.context,
        }

    def write_live(self, *, force: bool = False) -> None:
        """Rewrite the live page when what it shows has changed.

        It goes next to the report in the user's folder (`autofit-live-<id>.html`),
        else into the session folder. Never raises: the page is a view.
        """
        with self._live_lock:
            moved = self._write_live(force)
        if moved:
            # Saved once the live lock is let go: `handle` holds `self.lock` while
            # `set_state` takes the live lock, so the two are never taken the
            # other way round.
            with self.lock:
                self.save_meta()

    def _write_live(self, force: bool) -> bool:
        """Write the page if it changed; whether it went to a new path."""
        try:
            work = self.work_dir if self.work_dir.exists() else None
            # Only a fitting session's page moves; the end is written once, forced,
            # when the fit ends. A host started for one command on a finished
            # session draws nothing: rendering imports the whole Autofit core.
            if work is None or (self.state != "fitting" and not force):
                return False
            session = find_session_dir(work)
            running = steering.running(work) if self.state == "fitting" else []
            pending = steering.pending(work) if self.state == "fitting" else []
            paused = bool(steering.read_control(work).get("paused"))
            mtimes = tuple(
                (session / n).stat().st_mtime
                if session and (session / n).exists()
                else 0
                for n in ("experiments.jsonl", "_budget.json")
            )
            key = (
                self.state,
                self.phase,
                mtimes,
                _script_mtimes(session) if session else None,
                tuple(r.get("experiment") for r in running),
                tuple(r.get("experiment") for r in pending),
                paused,
                round(self.agent_cost, 2),
            )
            if key == self._live_key and not force:
                return False
            from autofit.session.live import render_live

            report = self._report_html()
            page = render_live(
                self.progress(),
                state=self.state,
                running=running,
                pending=pending,
                paused=paused,
                agent_account=self.agent_account,
                agent_vendor=agents.vendor(self.config.get("model")),
                labels=self._report_labels(),
                report=report if report and Path(report).exists() else None,
            )
            folder = Path(self.report).parent if self.report else self.session_dir
            path = folder / f"autofit-live-{self.session_id}.html"
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            tmp.write_text(page, encoding="utf-8")
            tmp.replace(path)
            self._live_key = key  # only once the page shows it
            if self.live_path != str(path):
                self.live_path = str(path)
                return True
        except Exception as e:  # a view must never stop the session
            self.emit("host.error", message=f"live page: {e!r}")
        return False

    def _agent_context(self) -> str:
        """What the agent is told at the start of each round, besides the notes.

        The user's context, the columns they dropped, how to explain to them and,
        in approval mode, that `run.py` waits for their decisions.
        """
        context = (self.context or "") + _drop_note(self.source)
        if self.audience:
            context += "\n\n" + _AUDIENCE_NOTES[self.audience]
        if steering.read_control(self.work_dir).get("approval"):
            context += _APPROVAL_NOTE
        return context

    def _read(self, prompt: str) -> None:
        """The agent has the message: the next thing it says is its answer.

        A message of the user read while the agent's question is open answers it:
        the session goes on.
        """
        with self.lock:
            message = next(
                (
                    m
                    for m in self.messages
                    if m.get("prompt") == prompt and m.get("state") == "sent"
                ),
                None,
            )
            if message is None:
                return  # a notice of the host
            message["state"], message["read_ts"] = "read", time.time()
            control = steering.read_control(self.work_dir)
            if not control.get("question"):
                control = None
            elif control.get("question_paused"):
                control = steering.write_control(self.work_dir, paused=False)
            else:  # paused before it asked (a data issue): that pause stays
                control = steering.write_control(
                    self.work_dir, question=None, question_paused=None
                )
            self.save_meta()
        if control is not None:
            self.emit("control", **control, state=self.state)
        self.emit("message.read", id=message.get("id"), text=message.get("text"))

    def _answered(self, text: str, *, state: str) -> None:
        """What the agent said answers the messages it read and left unanswered."""
        for m in self.messages:
            if m.get("state") == "read":
                m["state"] = state
                m["reply"] = (
                    text
                    if len(text) <= _REPLY_CHARS
                    else text[: _REPLY_CHARS - 1] + "…"
                )

    def _log(self, **entry: object) -> None:
        """One line of the agent log (`autofit log`): who said what, and when."""
        try:
            with (self.session_dir / AGENT_LOG).open("a") as f:
                f.write(json.dumps({"ts": time.time(), **entry}) + "\n")
        except OSError as e:  # a full disk must not stop the fit
            self.emit("host.error", message=f"agent log: {e!r}")

    # -- lifecycle ------------------------------------------------------------

    def set_state(self, state: str) -> None:
        """Move to `state`, persist it and tell the clients.

        Entering `fitting` clears a stop and commands queued before, so a stop sent
        in an earlier round cannot end this fit, and how the last fit ended.
        """
        with self.lock:
            if state == "fitting" and self.state != "fitting":
                hooks.clear_stop()
                steering.clear_stop(self.work_dir)
                self.fit_finished.clear()
                self.stop_reason = self.last_error = None
                self.round_started = time.time()
                self._baseline_failed = False
            elif state != "fitting":
                self.fit_finished.set()
            if state != "fitting":
                self.stopping, self.dropped = False, []
            self.state = state
            self.save_meta()
        self.emit("session.state", state=state, round=self.round)

    def save_meta(self, progress: AutofitProgress | None = None) -> None:
        """Write session.json: what a later host, the CLI and `sessions` read."""
        best, n_experiments = None, 0
        try:
            progress = progress or self.progress()
            n_experiments = progress.n_done
            if progress.best is not None:
                b = progress.best
                best = {"number": b.number, "name": b.name, "score": b.score}
        except Exception:  # a half-written file; the next save catches up
            pass
        sessions.write_meta(
            self.session_dir,
            {
                "session_id": self.session_id,
                "created": self.created,
                "updated": time.time(),
                "state": self.state,
                "phase": self.phase,
                "stopping": self.stopping,
                "dropped": self.dropped,
                "stop_reason": self.stop_reason,
                "last_error": self.last_error,
                "pid": None if self.closed.is_set() else os.getpid(),
                "socket": None
                if self.done.is_set() or self.socket_path is None
                else str(self.socket_path),
                "data": self.source,
                "target": self.source.get("target"),
                "metric": self.config.get("metric"),
                "config": self.config,
                "context": self.context,
                "round": self.round,
                "round_started": self.round_started,
                "max_cost_usd": self.max_cost_usd,
                "llm_cost_usd": self.agent_cost,
                "agent_account": self.agent_account,
                "tabpfn_left": self.tabpfn_left,
                "tabpfn": self.tabpfn,
                "llm_tokens": self.agent_tokens,
                "messages": self.messages,
                "decisions": self.decisions[-_DECISIONS_KEPT:],
                "changes": self.changes[-_CHANGES_KEPT:],
                "approval_rule": self.approval_rule,
                "profile": self.profile,
                "dataset": self.dataset,
                "cv_key": self.cv_key,
                "custom_metric": self.custom_metric,
                "audience": self.audience,
                "report": self.report,
                "live": self.live_path,
                "said": self.said[-_SAID_KEPT:],
                "control": steering.read_control(self.work_dir),
                "best": best,
                "n_experiments": n_experiments,
            },
        )

    def restore(self) -> None:
        """Rebuild the session from its directory (a host started with --resume).

        Raises:
            SettingsError: If its `session.json` cannot be read: rebuilt from
                nothing, the session would be saved as one that never ran, and
                run on the TabPFN API next time.
        """
        d = self.session_dir
        meta = sessions.read_meta_strict(d)
        self.session_id = str(meta.get("session_id") or self.session_id)
        self.created = float(meta.get("created") or self.created)
        self.source = meta.get("data") or {}
        self.config = meta.get("config") or {}
        self.context = meta.get("context")
        self.round = int(meta.get("round") or 1)
        self.max_cost_usd = meta.get("max_cost_usd")
        self.agent_account = meta.get("agent_account")
        self.tabpfn_left = meta.get("tabpfn_left")
        # A session from before endpoints ran on the API; a record that is there
        # is kept as it is, so one not valid is refused (`_endpoint`), never
        # taken for the API.
        if "tabpfn" in meta:
            self.tabpfn = meta["tabpfn"]
        else:
            self.tabpfn = settings.API if self.source else None
        self.profile = meta.get("profile")
        self.dataset = meta.get("dataset")
        self.cv_key = meta.get("cv_key")
        self.custom_metric = meta.get("custom_metric")
        self.audience = meta.get("audience")
        self.report = meta.get("report")
        self.live_path = meta.get("live")
        self.said = list(meta.get("said") or [])
        self.agent_cost = float(meta.get("llm_cost_usd") or 0.0)
        self.agent_tokens = int(meta.get("llm_tokens") or 0)
        self.messages = list(meta.get("messages") or [])
        for m in self.messages:  # the host before this one ended mid-round
            if m.get("state") in ("sent", "read"):
                m["state"] = "note"
        self._message_id = max(
            (int(m.get("id") or 0) for m in self.messages), default=0
        )
        self.decisions = list(meta.get("decisions") or [])
        self.changes = list(meta.get("changes") or [])
        self.approval_rule = meta.get("approval_rule")
        self.last_error = meta.get("last_error")
        self.stop_reason = meta.get("stop_reason")
        self.round_started = float(meta.get("round_started") or 0.0)
        if (d / "train.pkl").exists():
            self.train = _load(d / "train.pkl")
        if (d / "test_set.pkl").exists():
            self.unlabeled = _load(d / "test_set.pkl")
        self.phase = "done" if (d / "model.pkl").exists() else "idle"
        self.state = sessions.disk_state(d)
        if meta.get("state") == "failed" and self.state == "interrupted":
            self.state = "failed"  # the baseline failed: nothing to continue from
        if self.stop_reason is None and meta.get("state") == "fitting":
            # The last host ended in the middle of a fit.
            self.stop_reason = "error"
            self.last_error = self.last_error or "the session host stopped mid-fit"

    # -- clients ----------------------------------------------------------------

    def serve(self, sock: socket.socket) -> None:
        """Greet one socket client, then run its commands until it goes."""
        reader = sock.makefile("r", encoding="utf-8")

        def send(line: str) -> None:
            sock.sendall((line + "\n").encode())

        try:
            hello = {
                "type": "hello",
                "protocol_version": PROTOCOL_VERSION,
                "session_id": self.session_id,
                "state": self.state,
            }
            send(json.dumps(hello))
            for line in reader:
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(raw, dict):
                    self.handle(raw, send)
        except (OSError, ValueError):
            pass
        finally:
            with self.emit_lock:
                self.n_clients -= 1
            reader.close()
            sock.close()
            self._maybe_exit()

    def _maybe_exit(self) -> None:
        """Exit once no fit runs and no client is connected.

        Decided under the lock that counts clients, so no client is accepted once
        the host is exiting; the socket closes at once, so the next client finds
        no host and starts one instead of reaching this one as it ends.
        """
        with self.emit_lock:
            if self.n_clients or self.state in _WORKING or not self.text_done.is_set():
                return
            self.done.set()
        self._stop_listening()

    def _stop_listening(self) -> None:
        """Close and remove the socket, and say so in session.json."""
        if self.server is not None:
            try:
                self.server.close()
            except OSError:
                pass
        if self.socket_path is not None:
            self.socket_path.unlink(missing_ok=True)
        with self.lock:
            self.save_meta()

    def listen(self) -> None:
        """Accept later clients on the session's Unix socket."""
        path = socket_path(self.session_dir)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        # Created owner-only from the start: a chmod after bind would leave a moment
        # in which another local user could connect.
        umask = os.umask(0o177)
        try:
            path.unlink(missing_ok=True)
            server.bind(str(path))
            server.listen()
        except OSError as e:
            server.close()
            print(f"[host] no socket at {path}: {e}", flush=True)
            return
        finally:
            os.umask(umask)
        self.server, self.socket_path = server, path
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        assert self.server is not None
        while not self.closed.is_set():
            try:
                sock, _ = self.server.accept()
            except OSError:
                return
            with self.emit_lock:
                exiting = self.done.is_set()
                if not exiting:
                    self.n_clients += 1
            if exiting:
                sock.close()  # the client sees the host gone and tries again
                continue
            threading.Thread(target=self.serve, args=(sock,), daemon=True).start()

    def close(self) -> None:
        """Stop a running fit and wait until its model is saved; then let go."""
        self._stop_listening()
        if self.state == "fitting":
            self._request_stop("stop")
        self.fit_finished.wait()
        self.text_done.wait()
        self.closed.set()
        with self.lock:
            self.save_meta()

    # -- commands -------------------------------------------------------------

    def handle(self, raw: dict, reply: Callable[[str], object] | None = None) -> None:
        """Check one command's state and run its handler; fit work in a thread.

        `reply` gets the first event that answers the command (by its `id`).
        """
        rid = raw.get("id")
        if reply is not None and rid is not None:
            with self.emit_lock:
                self._replies[str(rid)] = reply
        entry = _COMMANDS.get(str(raw.get("type")))
        if entry is None:
            self.emit(
                "host.error", re=rid, message=f"unknown command {raw.get('type')!r}"
            )
            return
        fn, states, fit = entry
        if self.done.is_set():
            # Nothing new starts in a host that is exiting; the client tries again
            # and reaches (or starts) the next host.
            self.emit(
                "host.error", re=rid, message="the session host is exiting", retry=True
            )
            return
        check = getattr(self, f"_check_{raw.get('type')}", None)
        # What takes long (an endpoint's test prediction) runs after the command's
        # own checks and outside the lock, so `status` and the other commands
        # still answer meanwhile; the state is checked again after it.
        prepare = getattr(self, f"_prepare_{raw.get('type')}", None)
        try:
            with self.lock:
                self._check_state(raw, states)
                if check is not None:
                    check(raw)
                if prepare is None:
                    self._begin(raw, fit)
            if prepare is not None:
                ready = prepare()
                with self.lock:
                    self._check_state(raw, states)  # another may have started
                    raw.update(ready)
                    self._begin(raw, fit)
        except CommandError as e:
            self.emit("host.error", re=rid, message=str(e))
            return
        if fit:
            threading.Thread(target=self._run, args=(fn, raw, fit), daemon=True).start()
        else:
            self._run(fn, raw, fit)

    def _check_state(self, raw: dict, states: frozenset[str] | None) -> None:
        """Refuse a command its state does not allow (`CommandError`); locked."""
        if states is not None and self.state not in states:
            raise CommandError(f"cannot {raw['type']} now: {self._situation()}")

    def _begin(self, raw: dict, fit: bool) -> None:
        """Move a fit command's round into `fitting`; under the lock."""
        if not fit:
            return
        # The phase moves with the state, so no one sees a round that fits while
        # it is still `done` or `idle`.
        self.phase = (
            "setup"
            if raw["type"] == "fit"
            else "retrain"
            if raw.get("rebuild")
            else "agent"
        )
        if raw["type"] == "continue":
            self.round += 1
        # Only what this round records counts for the token and endpoint checks.
        continued = raw["type"] == "continue"
        self._tokens_checked = self.progress().n_done if continued else 0
        self._endpoint_checked = self._endpoint_round_start = self._tokens_checked
        self.set_state("fitting")

    def _run(self, fn: Handler, raw: dict, fit: bool) -> None:
        try:
            fn(self, raw)
        except Exception as e:
            message = error_text(e)
            if fit:
                with self.lock:
                    # The first error of a fit is the cause (a failed baseline,
                    # say); what fails after it follows from it.
                    self.last_error = self.last_error or one_line(message)
                    self.stop_reason = "error"
                self._keep_undelivered()
                self._settle()
                failed = (
                    self._baseline_failed
                    and not (self.session_dir / "model.pkl").exists()
                )
                self.set_state(
                    "failed" if failed else sessions.disk_state(self.session_dir)
                )
            self.emit(
                "fit.error" if fit else "host.error",
                re=raw.get("id"),
                message=message,
                traceback=traceback.format_exc(),
            )
        finally:
            if fit:
                self.text_done.set()  # whatever happened, nothing more is written
                # The page as the fit left it (done, failed, stopped), written
                # here on the fit thread: not under the lock `handle` holds.
                self.write_live(force=True)
                self._maybe_exit()

    def _situation(self) -> str:
        """Why a command cannot run now, from the session's state."""
        if self.state == "fitting":
            return f"the session is fitting (now: {self.phase})"
        return {
            "idle": "no fit has started",
            "fitted": "the fit has ended",
            "interrupted": "the fit was interrupted",
            "failed": "the fit failed",
        }.get(self.state, f"the session is {self.state}")

    def _request_stop(self, reason: str) -> list[str]:
        """End the fit early: tell the agent loop and every gate; skip what waits.

        Returns the experiments that waited for a decision and were skipped.
        """
        with self.lock:
            if not self.stopping:  # read before the stop ends them
                running = steering.running(self.work_dir)
                self.dropped = [e["experiment"] for e in running]
            self.stopping = True
            self.stop_reason = self.stop_reason or reason
            steering.request_stop(self.work_dir)
            hooks.send_command({"type": "stop"})
            text = _STOP_TEXT.get(reason, "the fit is ending")
            skipped = self._skip_waiting(text, by="stop")
            self.save_meta()
        return skipped

    def _skip_waiting(self, text: str, *, by: str) -> list[str]:
        """Skip every experiment that waits for a decision; returns their names.

        `by` (budget, stop) keeps these apart from what the user held back.
        """
        skipped = []
        with self.lock:
            for entry in steering.pending(self.work_dir):
                steering.answer(self.work_dir, entry["experiment"], "skip", text, by=by)
                self._record_decision(entry["experiment"], "skip", text, None)
                skipped.append(entry["experiment"])
        return skipped

    def _settle(self) -> None:
        """A fit that ended leaves nothing waiting and nothing paused."""
        steering.clear_pending(self.work_dir)
        with self.lock:
            if steering.read_control(self.work_dir).get("paused"):
                steering.write_control(self.work_dir, paused=False)

    def _record_decision(
        self, experiment: str, action: str, text: str, via: str | None
    ) -> dict:
        decision = {
            "experiment": experiment,
            "action": action,
            "text": text,
            "via": via,
            "ts": time.time(),
        }
        self.decisions = (self.decisions + [decision])[-_DECISIONS_KEPT:]
        return decision

    @staticmethod
    def _via(cmd: dict) -> str | None:
        """Where a command came from (`VIA`), checked before it takes effect."""
        via = cmd.get("via")
        if via is not None and via not in VIA:
            raise CommandError(f"unknown via {via!r}: one of {', '.join(VIA)}")
        return via

    def _record_change(self, change: str, via: str | None) -> None:
        """Note a control change and who made it, for `status`.

        A change the user made in Claude Code (the card, the sidebar, a typed
        `/af`) is theirs: Claude reads it here and does not undo it.
        """
        with self.lock:
            entry = {"change": change, "via": via, "ts": time.time()}
            self.changes = (self.changes + [entry])[-_CHANGES_KEPT:]
            self.save_meta()

    # -- fitting ----------------------------------------------------------------

    def _check_fit(self, cmd: dict) -> None:
        """Settings a fit cannot run with, refused before it starts."""
        from autofit.core.evaluate import METRIC_FUNCTIONS

        config = dict(cmd.get("config") or {})
        iterations = config.get("max_iterations", 20)
        if not isinstance(iterations, int) or iterations < 1:
            raise CommandError(
                f"max_iterations must be at least 1 (it counts the baseline), "
                f"not {iterations!r}"
            )
        metric, task = config.get("metric"), config.get("task")
        metric_file = config.get("metric_file")
        if metric_file is not None:
            if metric is not None:
                raise CommandError("give metric or metric_file, not both")
            # Loaded on the fit thread (`_fit`), not under the lock: it runs code.
            if not str(metric_file).endswith(".py") or not Path(metric_file).is_file():
                raise CommandError(f"metric_file {metric_file} is not a .py file")
        if isinstance(metric, str) and metric not in METRIC_FUNCTIONS:
            raise CommandError(
                f"unknown metric {metric!r}: one of {', '.join(METRIC_FUNCTIONS)}"
            )
        postprocess = config.get("postprocess")
        if postprocess is not None:
            from autofit.core.postprocess import check_postprocess

            try:
                task = task or ("regression" if metric == "qwk" else None)
                check_postprocess(
                    postprocess, metric, task, metric_file=metric_file is not None
                )
            except ValueError as e:
                raise CommandError(str(e)) from None
        if task is not None and task not in TASKS:
            raise CommandError(f"unknown task {task!r}: classification or regression")
        mismatch = metric_mismatch(metric, task)
        if mismatch:
            raise CommandError(mismatch)
        folds, repeats = config.get("n_splits", 8), config.get("n_repeats", 1)
        if not isinstance(folds, int) or isinstance(folds, bool) or folds < 2:
            raise CommandError(f"n_splits must be at least 2, not {folds!r}")
        if repeats != "auto" and (
            not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1
        ):
            raise CommandError(f"n_repeats must be at least 1 or auto, not {repeats!r}")
        if not isinstance(config.get("single_fold", False), bool):
            raise CommandError("single_fold must be true or false")
        timeout = config.get("timeout", 1800)
        if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout < 60:
            raise CommandError(
                f"timeout must be at least 60 seconds per fold, not {timeout!r}"
            )
        self._check_agent(config, cmd.get("max_cost_usd"))
        audience = cmd.get("audience")
        if audience is not None and audience not in AUDIENCES:
            raise CommandError(
                f"audience must be one of {', '.join(AUDIENCES)}, not {audience!r}"
            )
        cost = cmd.get("max_cost_usd")
        if cost is not None and (
            not isinstance(cost, (int, float)) or isinstance(cost, bool) or cost <= 0
        ):
            raise CommandError(f"max_cost_usd must be above 0, not {cost!r}")

    @staticmethod
    def _check_agent(config: dict, max_cost_usd: object = None) -> None:
        """The agent's model and effort exist, and its program can run the model.

        A spending cap needs an agent that reports its spend as it goes.
        """
        from autofit.core.agent import effort_level, model_id

        try:
            model = model_id(config.get("model"))
            effort_level(config.get("effort"))
            agent = agents.for_model(model)
            agent.ready(model)
        except (ValueError, RuntimeError) as e:
            raise CommandError(str(e)) from None
        if max_cost_usd is not None and not agent.live_cost:
            raise CommandError(
                f"{agent.program} reports its spend only as each turn ends, and one "
                "turn can run the whole round, so a spending cap (max_cost_usd) "
                "cannot hold: leave it out, or run the agent on a Claude model"
            )

    def _prepare_fit(self) -> dict:
        """The new session's TabPFN, checked before the lock (`_check_tabpfn`)."""
        tabpfn, concurrency = self._check_tabpfn(_settled_endpoint())
        return {"tabpfn": tabpfn, "tabpfn_concurrency": concurrency}

    def _prepare_continue(self) -> dict:
        """The session's own TabPFN, checked again before the lock."""
        try:
            endpoint = self._endpoint
        except settings.SettingsError as e:
            raise CommandError(f"{e}: start a new session") from None
        _, concurrency = self._check_tabpfn(endpoint)
        return {"tabpfn_concurrency": concurrency}

    @staticmethod
    def _check_tabpfn(
        endpoint: settings.Endpoint | None,
    ) -> tuple[dict | str, int | None]:
        """Check that the session's TabPFN can run.

        What the session keeps of it, and the requests the endpoint takes at
        once when its health says (for `_pin_tabpfn`). An endpoint must answer a
        test prediction, refused here rather than experiment by experiment. On
        the API, the token is only looked at: a fit checks it anyway.
        """
        from autofit.prerequisites import (
            NO_TOKEN,
            TOKEN_NOT_VALID,
            tabpfn_token,
            token_well_formed,
        )

        if endpoint is not None:
            from autofit.core.endpoints import check

            result = check(endpoint)
            if not result.ok:
                raise CommandError(
                    f"TabPFN cannot run on {endpoint.label}: {result.detail}. Fix it, "
                    f"or change it with {settings.HOW_TO_CONFIGURE}"
                )
            return endpoint.to_dict(), result.concurrency
        token = tabpfn_token()
        if token is None:
            raise CommandError(NO_TOKEN)
        if not token_well_formed(token):
            raise CommandError(TOKEN_NOT_VALID)
        return settings.API, None

    @property
    def _endpoint(self) -> settings.Endpoint | None:
        """The endpoint the session runs on; None for the TabPFN API.

        Raises:
            SettingsError: If the session's record of it is not valid.
        """
        if self.tabpfn is None and not self.source:
            return None  # no fit yet: nothing runs
        return settings.session_endpoint({"tabpfn": self.tabpfn})

    def _pin_tabpfn(self, tabpfn: dict | str, concurrency: int | None = None) -> None:
        """Run on the session's TabPFN, whatever the setting says later.

        In this process's environment, which the agent and every experiment it
        runs inherit (`autofit.settings.pin`). `concurrency`, the requests the
        endpoint's health says it takes at once, caps them
        (`AUTOFIT_TABPFN_CONCURRENCY`), unless the user set a cap of their own.
        """
        self.tabpfn = tabpfn
        os.environ.update(settings.pin(self._endpoint))
        if self._own_concurrency.strip():
            return
        if concurrency:
            os.environ[settings.CONCURRENCY_VARIABLE] = str(concurrency)
        else:
            os.environ.pop(settings.CONCURRENCY_VARIABLE, None)

    @command("fit", states={"idle"}, fit=True)
    def _fit(self, cmd: dict) -> None:
        """Run Autofit on the data (fit thread)."""
        from autofit.core import Autofit
        from autofit.core.agent import effort_level, model_id
        from autofit.core.endpoints import EndpointError, check_size
        from autofit.core.evaluate import load_custom_metric
        from autofit.core.prompt import check_table_keys

        self._pin_tabpfn(cmd["tabpfn"], cmd.get("tabpfn_concurrency"))
        source = dict(cmd["data"])
        X, y = load_data(source)
        tables = load_tables(source.get("tables"))
        target = source.get("target") or str(y.name or "target")
        drop = drop_columns(X, source.pop("drop", None), target=target)
        if drop:
            source["drop"] = drop
        # Hashed with the dropped columns, so the session is still found by its
        # data file; they go into the CV key instead.
        dataset = fingerprint.dataset(X, y, target=target, source=source)
        X = X.drop(columns=drop)
        try:
            check_size(self._endpoint, len(X), X.shape[1])
        except EndpointError as e:
            raise CommandError(str(e)) from None
        check_table_keys(X, tables, source.get("table_keys"))
        unlabeled = load_test_set(source.get("test_set"), X, target=target)
        config = dict(cmd.get("config") or {})
        # By their ids, so status, the sidebar and later rounds name what runs.
        config["model"] = model_id(config.get("model"))
        config["effort"] = effort_level(config.get("effort"))
        # Grades like 1 to 8 look like classes; qwk scores them as numbers. Any
        # other regression metric on such a target is refused (`metric_mismatch`):
        # rmse on a yes/no target is more likely a slip than a regression.
        config.setdefault(
            "task", "regression" if config.get("metric") == "qwk" else infer_task(y)
        )
        self.custom_metric = None
        custom = None
        if config.get("metric_file"):
            # The session's own copy: the user's file may change, this one may not.
            copy = self.work_dir / "custom_metric.py"
            self.work_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(config["metric_file"], copy)
            config["metric_file"] = str(copy)
            custom = load_custom_metric(copy)
            config["metric"] = custom.name
        # Named, so lists and status say which metric scores the session.
        config["metric"] = config.get("metric") or fingerprint.default_metric(
            config["task"], y
        )
        check_data(X, y, config)
        if custom is not None:
            self.custom_metric = {
                "greater_is_better": custom.greater_is_better,
                "description": custom.description,
                "postprocess": custom.postprocess is not None,
            }
        self.audience = cmd.get("audience") or self.audience
        if cmd.get("report_dir"):
            self.report = str(
                Path(cmd["report_dir"]) / f"autofit-report-{self.session_id}.html"
            )
        self._new_round()
        if cmd.get("approval"):
            # Only the baseline, the reference, runs on its own: the setup probes
            # are skipped and every experiment of the agent waits for the user.
            # The control is set before the loop starts, so nothing races it.
            config.setdefault("use_portfolio", False)
            with self.lock:
                steering.write_control(self.work_dir, approval=True)
        self.source, self.config = source, config
        self.context = cmd.get("context")
        self.max_cost_usd = cmd.get("max_cost_usd")
        self.train = ({sessions.MAIN_TABLE: X, **tables} if tables else X, y)
        self.profile = data_profile(X, y, config["task"])
        self.profile["tables"] = {n: len(t) for n, t in tables.items()}
        folds = [c for c in X.columns if str(c).lower() == "fold"]
        self.dataset = dataset
        self.cv_key = fingerprint.cv_key(
            config,
            table=dataset["hash"],
            target=target,
            y=y,
            folds=X[folds[0]] if folds else None,
            drop=drop,
            tables={
                n: fingerprint.table_hash(t, keep_fold=True) for n, t in tables.items()
            },
        )
        if config.get("n_repeats") == "auto":
            from autofit.core.evaluate import _auto_n_repeats

            # What `auto` comes to for this data, for the setup view.
            self.profile["n_repeats"] = _auto_n_repeats(len(X))
        _dump(self.session_dir / "train.pkl", self.train)
        self.unlabeled = unlabeled
        if unlabeled is not None:
            _dump(self.session_dir / "test_set.pkl", unlabeled)
        self._tokens_per_experiment = None
        from concurrent.futures import ThreadPoolExecutor

        # Asked while the TabPFN API answers, which holds up the start anyway.
        with ThreadPoolExecutor(1, thread_name_prefix="agent-auth") as pool:
            account = pool.submit(_agent_account, config.get("model"))
            tabpfn = self._tabpfn_budget(int(config.get("max_iterations") or 20))
        self.agent_account = account.result()
        self.round = 1
        self.phase = "setup"
        self._baseline_unchecked = True
        with self.lock:
            self.save_meta()
        self.write_live(force=True)
        self.emit(
            "fit.started",
            re=cmd.get("id"),
            config=config,
            n_rows=len(X),
            n_features=X.shape[1],
            tables={n: len(t) for n, t in tables.items()},
            work_dir=str(self.work_dir),
            live=self.live_path,
            tabpfn=tabpfn,
            agent_account=self.agent_account,
        )
        af = Autofit(
            **{**config, "report_model": None},
            working_dir=str(self.work_dir),
            table_keys=source.get("table_keys"),
            report_path=self.report,
            report_labels=self._report_labels(),
        )
        earlier = cmd.get("scripts") or {}
        for name, text in earlier.items():
            path = self.work_dir / "earlier" / f"{name}.py"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        af.fit(
            *self.train,
            context=(self._agent_context() + _earlier_note(earlier)) or None,
            unlabeled=self.unlabeled,
        )
        self._finish(af)
        self._write_report_text(af)

    def _check_continue(self, cmd: dict) -> None:
        # Refused now, not as a fit error later: this host may have been started
        # from somewhere without the token (the CLI in a shell; TabPFN is checked
        # in `_prepare_continue`), and a refused round must not count in `round`.
        self._check_agent(self._round_agent(cmd), self.max_cost_usd)
        iterations = cmd.get("iterations")
        if iterations is not None and (
            not isinstance(iterations, int) or iterations < 1
        ):
            raise CommandError(
                f"iterations must be a whole number of at least 1, not {iterations!r}"
            )
        if self.train is None:
            raise CommandError("nothing to continue: the session has no training data")
        session = find_session_dir(self.work_dir) if self.work_dir.exists() else None
        if session is None or "metric" not in read_budget(session):
            raise CommandError(
                "nothing to continue: the session's setup did not finish (the "
                "baseline was never scored); start a new session"
            )
        # Decided here only, never taken from the client's command.
        cmd["resumed"] = cmd["rebuild"] = False
        if iterations is None:
            progress = self.progress()
            left = (progress.max_iterations or 0) - progress.n_done
            plan = continue_plan(
                self.state, self.stop_reason, left, outdated=model_outdated(session)
            )
            cmd["iterations"] = plan["iterations"]
            cmd["resumed"] = plan["mode"] == "resume"
            cmd["rebuild"] = plan["mode"] == "rebuild"

    def _round_agent(self, cmd: dict) -> dict:
        """The agent's model and effort for a `continue`: as given, else as before.

        A session saved with a model Autofit no longer offers goes on with the
        default; a model the command names is not replaced, only checked.
        """
        from autofit.core.agent import DEFAULT_MODEL, model_id

        try:
            model = model_id(self.config.get("model"))
        except ValueError:
            model = DEFAULT_MODEL
        before = {"model": model, "effort": self.config.get("effort")}
        return {**before, **_agent_choice(cmd)}

    @command("continue", states={"fitted", "interrupted"}, fit=True)
    def _continue(self, cmd: dict) -> None:
        """Another round of experiments in the same session (fit thread).

        Autofit's `continue_from` resumes the session in the work dir with a budget
        of `iterations` more experiments (from `continue_plan` when not given);
        what the user said since the fit and `notes` go into the agent's context.
        A rebuild runs no experiment: it builds the final model again, and the
        notes wait for the next round with experiments.
        """
        from autofit.core import Autofit
        from autofit.core.agent import effort_level, model_id

        self._pin_tabpfn(self.tabpfn, cmd.get("tabpfn_concurrency"))
        rebuild = bool(cmd.get("rebuild"))
        iterations = cmd["iterations"]  # `_check_continue` set it
        # By their ids, so status, the sidebar and later rounds name what runs.
        agent = self._round_agent(cmd)
        agent = {
            "model": model_id(agent.get("model")),
            "effort": effort_level(agent.get("effort")),
        }
        self._new_round()
        # Both may have changed since the last round; nothing below waits for them.
        threading.Thread(
            target=self._ask_accounts,
            args=(agent["model"],),
            name="accounts",
            daemon=True,
        ).start()
        extra = [str(n).strip() for n in cmd.get("notes") or [] if str(n).strip()]
        for text in extra:
            self._new_message(text, text, kind="steer", via="note")
        with self.lock:
            # All of them reach the agent now, in its first prompt; a rebuild
            # starts no agent, so they wait.
            notes = (
                []
                if rebuild
                else [m for m in self.messages if m.get("state") == "note"]
            )
            for m in notes:
                m["state"], m["read_ts"] = "read", time.time()
            # From this round on, and for the rounds after it.
            self.config = {**self.config, **agent}
        context = self._agent_context()
        if notes:
            context += f"\n\n## Round {self.round}: the user's notes\n" + "".join(
                f"- {n['prompt']}\n" for n in notes
            )
        with self.lock:
            self.save_meta()
        self.emit(
            "fit.continued",
            re=cmd.get("id"),
            round=self.round,
            iterations=iterations,
            resumed=bool(cmd.get("resumed")),
            rebuild=rebuild,
            notes=[n["text"] for n in notes],
            model=self.config.get("model"),
            effort=self.config.get("effort"),
        )
        config = {**self.config, "max_iterations": iterations}
        af = Autofit(
            **{**config, "report_model": None},
            working_dir=str(self.work_dir),
            continue_from=str(self.work_dir),
            table_keys=self.source.get("table_keys"),
            report_path=self._report_html(),
            report_labels=self._report_labels(),
        )
        # Written afresh each round, or not at all: never one from an earlier round,
        # which the agent could have changed.
        (self.work_dir / "context.md").unlink(missing_ok=True)
        af.fit(*self.train, context=context or None, unlabeled=self.unlabeled)
        self._finish(af)
        self._write_report_text(af)

    def _new_round(self) -> None:
        """A fit or round starts unpaused, with no requests left from before.

        This host owns the fit: a gate stops waiting once it is gone.
        """
        with self.lock:
            steering.write_control(self.work_dir, paused=False, owner=os.getpid())
        steering.clear_pending(self.work_dir)

    def _finish(self, af: object) -> None:
        """Save the model, settle the state, send fit.result."""
        self._keep_undelivered()
        self._settle()
        model_path = self.session_dir / "model.pkl"
        _dump(model_path, af)
        sessions.write_model_versions(self.session_dir)  # `load_model` checks them
        progress = self.progress()
        with self.lock:
            self.stop_reason = self.stop_reason or self._ended_by()
        # Held from before `fitted`: the report's text comes next on this thread,
        # and no client leaving in between may end the host (`_write_report_text`
        # lets go; so does `_run`, whatever happens).
        self.text_done.clear()
        self.set_state("fitted")
        self.write_live(force=True)  # the done page, before the result is out
        self.emit(
            "fit.result",
            stopped_early=hooks.stop_requested(),
            stop_reason=self.stop_reason,
            model_path=str(model_path),
            report_path=getattr(af, "report_path_", None),
            progress=progress.to_dict(),
            round=self.round,
        )

    def _write_report_text(self, af: Autofit) -> None:
        """Have the model write the report's text, once the model is saved.

        The fit wrote the page with template text; this replaces it with the
        model's text when that passes the check. It runs after `fitted`, so a
        slow model never holds back the model, `wait` or the live page. Skipped
        after a stop (the user asked for the end) or with `report_model` None.
        """
        from autofit.core.report import add_text

        model = self.config.get("report_model", "agent")
        if model == "agent":
            model = af.model
        session_dir = getattr(af, "session_dir_", None)
        # The agent's usage limit would refuse the call: the template text stands.
        if not model or not session_dir or self.stop_reason in ("stop", "agent_limit"):
            self.text_done.set()
            return
        try:
            text = add_text(session_dir, self._report_html(), model=model)
        except Exception as e:  # the page with template text stands
            self.emit("host.error", message=f"report text: {e!r}")
            return
        finally:
            self.text_done.set()
        if text is None:
            return
        cost = float(text.get("cost_usd") or 0.0)
        with self.lock:
            # One call of its own: it counts as the session's LLM spend. The base
            # moves too, or a round started meanwhile would count over it.
            self.agent_cost += cost
            base_cost, base_tokens = self._usage_base
            self._usage_base = (base_cost + cost, base_tokens)
            self.save_meta()
        self.emit(
            "report.text",
            source=text["source"],
            model=model,
            cost_usd=cost,
            note=text.get("note"),
        )

    def _ended_by(self) -> str:
        """Why the agent loop ended on its own: the budget, or not."""
        from autofit.core.evaluate import BudgetExhausted, _check_budget

        session = find_session_dir(self.work_dir) if self.work_dir.exists() else None
        if session is None:
            return "agent_finished"
        try:
            _check_budget(str(session), str(session / "experiments.jsonl"))
        except BudgetExhausted:
            return "budget"
        except (OSError, ValueError, TypeError):
            pass
        return "agent_finished"

    @command("steer", states={"fitting", "fitted", "interrupted"})
    def _steer(self, cmd: dict) -> None:
        """To the agent while it runs; after the fit, a note for the next round."""
        text = str(cmd.get("text") or "").strip()
        if not text:
            raise CommandError("empty message")
        source = self._via(cmd)
        via, reason = self._tell_agent(text, text=text, kind="steer")
        self._record_change(f"steer: {text[:200]}", source)
        self.emit(
            "user.message",
            re=cmd.get("id"),
            via=via,
            reason=reason,
            text=text,
            kind="steer",
        )

    @command("stop", states={"fitting"})
    def _stop(self, cmd: dict) -> None:
        # Queued in the hooks until the agent loop drains it; during setup it
        # makes Autofit skip the agent and finish with the setup experiments.
        # Once the loop has ended, the model is being built: nothing to stop.
        finishing = self.phase not in ("setup", "agent")
        already = self.stopping
        source = self._via(cmd)
        # Read before the stop: the baseline runs on, as the fit needs it.
        baseline = self.phase == "setup" and self.progress().n_done == 0
        skipped = [] if finishing else self._request_stop("stop")
        if not finishing and not already:
            self._record_change("stop", source)
        self.emit(
            "fit.stop_requested",
            re=cmd.get("id"),
            finishing=finishing,
            already=already,
            baseline=baseline,
            dropped=[] if finishing else self.dropped,
            skipped=skipped,
        )

    # -- steering ------------------------------------------------------------------

    def _not_now(self) -> str | None:
        """Why the agent cannot read a message now, or None when it can.

        Before the agent starts (setup) the loop picks a message up when it does;
        once the loop is stopping or has ended (retrain, report) nothing would
        read it.
        """
        if self.state != "fitting":
            return "the fit has ended"
        if self.stopping:
            return "the agent is stopping"
        if self.phase not in ("setup", "agent"):
            return f"the agent has finished (now: {self.phase})"
        return None

    def _tell_agent(self, prompt: str, *, text: str, kind: str) -> tuple[str, str]:
        """Send what the user said to the agent if it can read it, else keep a note.

        `prompt` is what the agent gets, `text` the user's own words; returns how
        it went (`steer` or `note`) and, for a note, why.
        """
        with self.lock:  # the fit cannot end between this check and the send
            reason = self._not_now()
            if reason is None:
                hooks.send_command({"type": "steer", "text": prompt, "user": True})
            via = "steer" if reason is None else "note"
            self._new_message(text, prompt, kind=kind, via=via)
        return via, reason or ""

    def _new_message(self, text: str, prompt: str, *, kind: str, via: str) -> None:
        """Record a message of the user: on its way to the agent, or a note."""
        with self.lock:
            self._message_id += 1
            message = {
                "id": self._message_id,
                "kind": kind,
                "text": text,
                "prompt": prompt,
                "via": via,
                "ts": time.time(),
                "state": "sent" if via == "steer" else "note",
                "reply": None,
            }
            done = [m for m in self.messages if m.get("state") not in _OPEN]
            dropped = {id(m) for m in done[: max(0, len(done) - _MESSAGES_KEPT + 1)]}
            self.messages = [m for m in self.messages if id(m) not in dropped] + [
                message
            ]
            self.save_meta()
        self._log(who="user", id=message["id"], text=text)

    def _notify_agent(self, prompt: str) -> None:
        """The host's own notice to the agent; dropped when it cannot read it."""
        with self.lock:
            if self._not_now() is None:
                hooks.send_command({"type": "steer", "text": prompt})

    def _experiment_dir(self, ref: object, *, scored: bool = False) -> str:
        """The folder name of an experiment that ran (`experiment_dir_name`)."""
        session = find_session_dir(self.work_dir) if self.work_dir.exists() else None
        if session is None:
            raise CommandError("the session has no experiments yet")
        try:
            return experiment_dir_name(session, ref, scored=scored)
        except ValueError as e:
            raise CommandError(str(e)) from None

    @command("base", states={"fitting", "fitted", "interrupted"})
    def _base(self, cmd: dict) -> None:
        """The experiment the agent should build on from now on."""
        name = self._experiment_dir(cmd.get("experiment"))
        session = find_session_dir(self.work_dir)
        assert session is not None
        script = (session / name / "train.py").relative_to(self.work_dir)
        source = (
            f'start from its script {script} (based_on="{name}")'
            if (session / name / "train.py").exists()
            else "start from its pipeline (a setup run: it has no script)"
        )
        text = f"build on {name}"
        via, reason = self._tell_agent(
            f"The user wants your next experiments to build on {name}: {source} "
            "and change one thing at a time.",
            text=text,
            kind="base",
        )
        self.emit(
            "user.message",
            re=cmd.get("id"),
            via=via,
            reason=reason,
            text=text,
            kind="base",
            experiment=name,
        )

    @command("audience")
    def _audience(self, cmd: dict) -> None:
        """How much machine learning the user knows: how much to explain."""
        audience = cmd.get("audience")
        if audience not in AUDIENCES:
            raise CommandError(
                f"audience must be one of {', '.join(AUDIENCES)}, not {audience!r}"
            )
        with self.lock:
            self.audience = audience
            self.save_meta()
        self._notify_agent(_AUDIENCE_NOTES[audience])
        self.emit("audience", re=cmd.get("id"), audience=audience)

    @command("approval")
    def _approval(self, cmd: dict) -> None:
        """Turn the user's review of each experiment on or off.

        `rule` is a standing rule the user gave for the decisions; turning approval
        off drops it.
        """
        on = bool(cmd.get("on", True))
        rule = str(cmd.get("rule") or "").strip()
        source = self._via(cmd)
        with self.lock:
            steering.write_control(self.work_dir, approval=on)
            if not on:
                self.approval_rule = None
            elif rule:
                self.approval_rule = rule
            self.save_meta()
        self._record_change(
            f"approval on (rule: {rule})"
            if on and rule
            else f"approval {'on' if on else 'off'}",
            source,
        )
        self._notify_agent(
            "The user now reviews each experiment before it runs: `run.py` "
            "waits for their decision and prints it when they change or skip "
            "it. Follow it."
            if on
            else "The user no longer reviews each experiment; `run.py` runs "
            "them at once again."
        )
        self.emit(
            "control",
            re=cmd.get("id"),
            **steering.read_control(self.work_dir),
            approval_rule=self.approval_rule,
            state=self.state,
        )

    @command("decide", states={"fitting"})
    def _decide(self, cmd: dict) -> None:
        """Approve, change or skip the experiment that waits (the oldest by default).

        Each experiment is decided once: whoever answers first wins, and a later
        decision on it is refused with the one that stands.
        """
        action = str(cmd.get("action") or "approve")
        if action not in ("approve", "edit", "skip"):
            raise CommandError(f"unknown decision {action!r}: approve, edit or skip")
        text = str(cmd.get("text") or "").strip()
        if action == "edit" and not text:
            raise CommandError("say what to change")
        ref = str(cmd.get("experiment") or "").strip()
        via = cmd.get("via")
        if via is not None and via not in VIA:
            raise CommandError(f"unknown via {via!r}: one of {', '.join(VIA)}")
        with self.lock:
            waiting = steering.pending(self.work_dir)
            # Only a waiting experiment, by its directory, number or name: the
            # answer file is named after it.
            found = [r["experiment"] for r in waiting if not ref or _refers(ref, r)]
            if not found:
                earlier = self._decided(ref)
                if earlier is not None:
                    raise CommandError(f"already decided: {earlier}")
                if not ref:
                    raise CommandError("no experiment is waiting for a decision")
                raise CommandError(f"experiment {ref!r} is not waiting for a decision")
            experiment = found[0]
            steering.answer(self.work_dir, experiment, action, text)
            self._record_decision(experiment, action, text, via)
            self.save_meta()
        self.emit(
            "experiment.decided",
            re=cmd.get("id"),
            experiment=experiment,
            action=action,
            text=text,
            via=via,
        )

    def _decided(self, ref: str) -> str | None:
        """The decision that stands on `ref` (or, with no ref, on any request)."""
        folder = self.work_dir / steering.PENDING_DIR
        for path in sorted(folder.glob("*.answer.json")):
            experiment = path.name.removesuffix(".answer.json")
            if not ref or _refers(ref, {"experiment": experiment}):
                answer = steering.answered(self.work_dir, experiment)
                if answer is not None:
                    return str(answer.get("action"))
        if not ref:
            return None
        for decision in reversed(self.decisions):
            if _refers(ref, {"experiment": decision["experiment"]}):
                return str(decision["action"])
        return None

    @command("pause", states={"fitting"})
    def _pause(self, cmd: dict) -> None:
        """Hold the next experiment before it runs; `resume` lets it go."""
        reason = self._not_now()
        if reason is not None:
            raise CommandError(f"nothing to pause: {reason}")
        source = self._via(cmd)
        with self.lock:
            was = bool(steering.read_control(self.work_dir).get("paused"))
            # The user holds it now: answering the agent's question leaves it held.
            control = steering.write_control(
                self.work_dir, paused=True, question_paused=None
            )
            self.save_meta()
        if not was:
            self._record_change("pause", source)
        self.emit("control", re=cmd.get("id"), **control, was_paused=was)

    @command("resume")
    def _resume(self, cmd: dict) -> None:
        source = self._via(cmd)
        with self.lock:
            was = bool(steering.read_control(self.work_dir).get("paused"))
            control = steering.write_control(self.work_dir, paused=False)
            self.save_meta()
        if was:
            self._record_change("resume", source)
        self.emit("control", re=cmd.get("id"), **control, was_paused=was)

    @command("budget", states={"fitting"})
    def _budget(self, cmd: dict) -> None:
        """Change how many experiments the session may run in all.

        Only while the agent runs: Autofit writes `_budget.json` itself when a fit
        or round sets up, and would overwrite an earlier change.
        """
        total = cmd.get("max_iterations")
        if not isinstance(total, int) or total < 1:
            raise CommandError(f"the budget must be at least 1, not {total!r}")
        source = self._via(cmd)
        session = find_session_dir(self.work_dir) if self.work_dir.exists() else None
        if self.stopping:
            raise CommandError("the budget cannot change: the agent is stopping")
        if self.phase != "agent" or session is None:
            raise CommandError(
                f"the budget can change only while the agent runs (now: {self.phase})"
            )
        done = self.progress().n_done
        if total < done:
            raise CommandError(
                f"{done} experiments already ran; ask for {done} or more"
            )
        path = session / "_budget.json"
        budget = {**json.loads(path.read_text()), "max_iterations": total}
        steering.write_json(path, budget)  # evaluate() reads it between experiments
        self._notify_agent(
            f"The user changed the budget to {total} experiments in all ({done} done)."
        )
        self._record_change(f"budget {total}", source)
        # Nothing more may run: what waits for a decision would be refused, and a
        # pause has nothing left to hold.
        skipped = []
        if total <= done:
            skipped = self._skip_waiting("the budget is used up", by="budget")
            with self.lock:
                steering.write_control(self.work_dir, paused=False)
        with self.lock:
            self.save_meta()
        self.emit(
            "budget", re=cmd.get("id"), max_iterations=total, done=done, skipped=skipped
        )
        self.publish_progress()

    @command("ensemble")
    def _ensemble(self, cmd: dict) -> None:
        """Pin experiments into the final ensemble or keep them out of it.

        `single` true makes the final model the best experiment alone (the
        ensembles are still scored, for comparison); false goes back to the
        ensemble. Pins and exclusions apply to the ensemble of every later
        experiment and to the final model. For a finished session, `continue`
        builds the model again. While the final model is built (retrain) none of
        it can change: that build has already read the members.
        """
        if self.state == "fitting" and self.phase in ("retrain", "done"):
            raise CommandError(
                "the final model is being built with the members it has; pins and "
                f"exclusions apply to the next round (now: {self.phase})"
            )
        single = cmd.get("single")
        if single is not None and not isinstance(single, bool):
            raise CommandError("single must be true or false")
        source = self._via(cmd)
        with self.lock:
            current = steering.read_control(self.work_dir).get("ensemble") or {}
            pin = list(current.get("pin") or [])
            exclude = list(current.get("exclude") or [])
            single = bool(current.get("single")) if single is None else single
            for ref in cmd.get("pin") or []:
                name = self._experiment_dir(ref, scored=True)
                exclude = [e for e in exclude if e != name]
                pin += [name] if name not in pin else []
            for ref in cmd.get("exclude") or []:
                name = self._experiment_dir(ref)
                pin = [p for p in pin if p != name]
                exclude += [name] if name not in exclude else []
            for ref in cmd.get("clear") or []:
                text = str(ref).strip()
                stored = [n for n in pin + exclude if _refers(text, {"experiment": n})]
                if not stored:
                    raise CommandError(
                        f"experiment {text!r} is neither pinned nor excluded"
                    )
                pin = [p for p in pin if p not in stored]
                exclude = [e for e in exclude if e not in stored]
            control = steering.write_control(
                self.work_dir,
                ensemble={"pin": pin, "exclude": exclude, "single": single},
            )
            self.save_meta()
        asked = "; ".join(
            f"{verb} {', '.join(str(r) for r in cmd.get(verb) or [])}"
            for verb in ("pin", "exclude", "clear")
            if cmd.get(verb)
        )
        if asked:
            self._record_change(f"ensemble: {asked}", source)
        # Its own entry, so the sidebar names it whatever came with it.
        if cmd.get("single") is not None:
            self._record_change(f"ensemble: single {'on' if single else 'off'}", source)
        self.emit("control", re=cmd.get("id"), **control, state=self.state)

    # -- hooks from the running fit ----------------------------------------------

    def on_hook(self, event: dict) -> None:
        """Forward an Autofit hook event; track phase, spend and the cost limit."""
        etype = event.pop("type")
        event.pop("ts", None)
        if etype == "fit.phase":
            self.phase = str(event.get("phase"))
            if self.phase == "agent" and self._baseline_unchecked:
                self._baseline_unchecked = False
                self._stop_if_the_baseline_failed()
        elif etype == "agent.read":
            self._read(str(event.get("text")))
        elif etype == "agent.said":
            text = str(event.get("text") or "")
            question = bool(event.get("question"))
            if question:
                text = steering.without_marker(text)
            with self.lock:
                entry = {"text": text, "ts": time.time(), "tool": event.get("tool")}
                if event.get("final"):
                    entry["final"] = True  # its closing message of the round
                self.said = [*self.said[-(_SAID_KEPT - 1) :], entry]
                if question:
                    self._answered(text, state="asked")
                elif not event.get("final"):  # its summary answers no message
                    self._answered(text, state="answered")
                self.save_meta()
            self._log(who="agent", text=text)
            if question:
                self._pause_at_question(text)
        elif etype == "agent.went_on":
            # It stopped with budget left and the harness sent it on: its last
            # words (a recap, "I stopped after ...") are no longer the state.
            with self.lock:
                if (
                    event.get("stop_said", True)
                    and self.said
                    and not self.said[-1].get("tool")
                ):
                    self.said[-1] = {**self.said[-1], "superseded": True}
                    self.save_meta()
            self._log(
                who="autofit",
                text=f"Budget left ({event.get('records')} of {event.get('total')} "
                "experiments recorded): the agent goes on.",
            )
        elif etype == "agent.turn_limit":
            with self.lock:
                self.stop_reason = self.stop_reason or "turn_limit"
        elif etype == "agent.limit" and event.get("ended"):
            # The agent quit at its account's limit: the fit builds the model.
            with self.lock:
                if self.stop_reason is None:
                    self.stop_reason = "agent_limit"
                    self.last_error = one_line(str(event.get("message") or ""))
        elif etype == "agent.limit":
            # Before the event returns: the agent loop waits out the pause.
            self._pause_at_limit("agent", str(event.get("message") or ""))
        elif etype == "agent.started":
            # Each agent run (a round, a restart) counts its spend from zero.
            self._usage_base = (self.agent_cost, self.agent_tokens)
        elif etype == "agent.usage":
            stats = event.get("stats") or {}
            cost = stats.get("cost")
            base_cost, base_tokens = self._usage_base
            if isinstance(cost, (int, float)):
                self.agent_cost = base_cost + float(cost)
            tokens = int((stats.get("tokens") or {}).get("total") or 0)
            self.agent_tokens = base_tokens + tokens
            if (
                self.max_cost_usd is not None
                and self.agent_cost >= self.max_cost_usd
                and not hooks.stop_requested()
            ):
                self.emit("fit.cost_limit", max_cost_usd=self.max_cost_usd)
                self._request_stop("cost_limit")
        self.emit(etype, **event)
        if etype in ("fit.phase", "agent.usage", "agent.stopping", "agent.turn_limit"):
            self.publish_progress()

    def _stop_if_the_baseline_failed(self) -> None:
        """A fit whose baseline failed has no reference: stop before the agent runs."""
        session = find_session_dir(self.work_dir) if self.work_dir.exists() else None
        records = read_records(session)
        baseline = records[0] if records else None
        if baseline is not None and baseline.get("status") == "success":
            return
        error = ((baseline or {}).get("metrics") or {}).get("error") or "no result"
        if self._endpoint is not None and error.startswith("EndpointError: "):
            # No reference to resume from: the endpoint is the user's to fix.
            error += (
                f". Fix {self._endpoint.label} ({settings.HOW_TO_CONFIGURE}), then "
                "start the session again"
            )
        with self.lock:
            self.last_error = one_line(f"the baseline failed: {error}")
            self._baseline_failed = True
        self._request_stop("error")
        self.emit("fit.baseline_failed", message=self.last_error)


def _refers(ref: str, entry: dict) -> bool:
    """Whether `ref` (a dir name, a name or a number) names this experiment."""
    experiment = str(entry.get("experiment") or "")
    number, _, name = experiment.partition("_")
    return ref in (experiment, name, entry.get("experiment_name")) or (
        ref.isdigit() and number.isdigit() and int(ref) == int(number)
    )


def _settled_endpoint() -> settings.Endpoint | None:
    """The endpoint a new session runs on, None for the TabPFN API.

    Raises:
        CommandError: If the setting cannot be read or is not valid: the session
            runs on neither, rather than on the API.
    """
    try:
        return settings.endpoint()
    except settings.SettingsError as e:
        raise CommandError(f"{e}. Fix it with {settings.HOW_TO_CONFIGURE}") from None


def _agent_choice(cmd: dict) -> dict:
    """The agent's model and effort a `continue` command changes, as given."""
    return {k: cmd[k] for k in ("model", "effort") if cmd.get(k) is not None}


def _timestamp(record: dict) -> float:
    """When an experiment was logged (0 when the record does not say)."""
    return logged_at(record) or 0.0


def metric_mismatch(metric: object, task: object) -> str | None:
    """Why `metric` cannot score `task`, or None.

    The regression metrics are those with a point-estimate aggregation declared
    in `core.metrics`; every other built-in metric scores classification. A custom
    metric's own check (`check_custom_metric`) runs it on the target instead.
    """
    from autofit.core.metrics import DISPLAY_NAMES, REGRESSION_OUTPUT_TYPE

    if not isinstance(metric, str) or metric not in DISPLAY_NAMES or task not in TASKS:
        return None
    kind = "regression" if metric in REGRESSION_OUTPUT_TYPE else "classification"
    if kind == task:
        return None
    return f"metric {metric!r} scores {kind}, not {task}"


def data_profile(X: pd.DataFrame, y: pd.Series, task: str) -> dict:
    """What the setup view shows about the training data, from a look at its frame.

    Columns by kind (number, category, text, date), the share of missing cells,
    the classes and the smallest class's share (classification) or the target's
    range (regression), and the predefined fold column when there is one.
    """
    import pandas as pd

    folds = [c for c in X.columns if str(c).lower() == "fold"]
    features = X.drop(columns=folds)
    kinds = {"number": 0, "category": 0, "text": 0, "date": 0}
    for column in features.columns:
        values = features[column]
        if pd.api.types.is_bool_dtype(values) or isinstance(
            values.dtype, pd.CategoricalDtype
        ):
            kinds["category"] += 1
        elif pd.api.types.is_numeric_dtype(values):
            kinds["number"] += 1
        elif pd.api.types.is_datetime64_any_dtype(values):
            kinds["date"] += 1
        elif _looks_like_dates(values):
            kinds["date"] += 1  # dates read from a CSV arrive as strings
        else:
            distinct = values.nunique(dropna=True)
            kinds[
                "text" if distinct > 30 and distinct > len(values) / 2 else "category"
            ] += 1
    cells = features.size or 1
    out: dict = {
        "rows": len(X),
        "features": features.shape[1],
        "kinds": kinds,
        "missing_share": round(float(features.isna().sum().sum()) / cells, 4),
        "fold_column": str(folds[0]) if folds else None,
        "folds": None,
    }
    if folds:
        out["fold_rows"] = fold_rows(X[folds[0]])
        out["folds"] = len(out["fold_rows"])
    if task == "classification":
        shares = y.value_counts(normalize=True, dropna=True)
        out["classes"] = int(len(shares))
        out["smallest_class_share"] = (
            round(float(shares.min()), 4) if len(shares) else None
        )
        if len(shares) == 2:
            # The class binary metrics score as "yes": the second in sorted order,
            # whose chance is the model's second probability column.
            out["positive_class"] = str(sorted(shares.index)[-1])
    else:
        numbers = pd.to_numeric(y, errors="coerce")
        out["target_range"] = [float(numbers.min()), float(numbers.max())]
    return out


def _looks_like_dates(values: pd.Series) -> bool:
    """Whether nearly all of a string column's values (a sample) parse as dates."""
    import warnings

    import pandas as pd

    sample = values.dropna().astype(str).head(200)
    if sample.empty or not sample.str.contains(r"\d").all():
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return bool(parsed.notna().mean() >= 0.9)


def drop_columns(X: pd.DataFrame, names: object, *, target: str) -> list[str]:
    """The columns to remove before the fit, checked against the data.

    Refuses names that are not columns, the target, the `fold` column and a drop
    that leaves no feature. A name given twice counts once.
    """
    if names is None:
        return []
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"drop_columns must be a list of column names, not {names!r}")
    names = list(dict.fromkeys(names))
    if target in names:
        raise ValueError(f"cannot drop the target {target!r}")
    fold = next((n for n in names if n.lower() == "fold"), None)
    if fold is not None:
        raise ValueError(
            f"cannot drop {fold!r}: it sets the folds; to let Autofit split the "
            "rows, start on a copy of the data without it"
        )
    columns = [str(c) for c in X.columns]
    unknown = [n for n in names if n not in columns]
    if unknown:
        raise ValueError(
            f"no column {', '.join(map(repr, unknown))} to drop in {columns}"
        )
    if not [c for c in columns if c not in names and c.lower() != "fold"]:
        raise ValueError("dropping these columns leaves no feature")
    return names


def _drop_note(source: dict) -> str:
    """The agent's line on the columns removed before the fit; empty if none."""
    drop = source.get("drop")
    if not drop:
        return ""
    return (
        "\n\nThe user removed these columns before the baseline; they are not in "
        f"the data: {', '.join(drop)}."
    )


def _earlier_note(scripts: dict) -> str:
    """The agent's line on the earlier scripts in `earlier/`; empty if none."""
    if not scripts:
        return ""
    listed = ", ".join(f"`earlier/{name}.py`" for name in scripts)
    return (
        "\n\nThe user wants you to start from these scripts of an earlier session: "
        f"{listed}. Copy each whole into an experiment folder of its own with `cp` "
        "(do not retype it), and change only `experiment_name`, `description`, "
        '`based_on` (`"baseline"`) and any `evaluate(...)` argument that differs '
        "from this session's `train.py`. Run them unchanged first; build on them "
        "after. Their scores in the earlier session were made on other data or "
        "settings: compare them only with this session's baseline and with each "
        "other, never with their earlier scores or rankings."
    )


def fold_rows(column: pd.Series) -> list[int]:
    """The rows each predefined fold validates on, in the order they run.

    One per non-negative value of the `fold` column, lowest first (the one a
    single fold keeps); negative rows only ever train.
    """
    import numpy as np
    import pandas as pd

    values = pd.to_numeric(column, errors="coerce")
    counts = (
        values[np.isfinite(values) & (values >= 0)]
        .astype(int)
        .value_counts()
        .sort_index()
    )
    return [int(n) for n in counts]


def check_fold_column(column: pd.Series) -> None:
    """Refuse a `fold` column that leaves no fold with rows to train on.

    One fold is a holdout (the latest rows of a time order) and needs rows
    that train: a negative value.
    """
    import numpy as np
    import pandas as pd

    values = pd.to_numeric(column, errors="coerce")
    if np.isinf(values).any():
        raise ValueError(
            f"the {column.name!r} column has an infinite value: give each row "
            "the number of its fold, or a negative one to only train"
        )
    n_folds = len(fold_rows(column))
    if n_folds < 1 or (n_folds == 1 and not (values < 0).any()):
        raise ValueError(
            f"the {column.name!r} column validates on no fold with rows left to "
            "train on: give at least 2 folds, or 1 fold and the training rows "
            "a negative value"
        )


def kfold_sizes(rows: int, n_splits: int) -> list[int]:
    """The rows each of `n_splits` shuffled folds predicts; the first get a row more."""
    size, extra = divmod(rows, n_splits)
    return [size + (i < extra) for i in range(n_splits)]


def scoring_plan(
    rows: int,
    *,
    fold_rows: list[int] | None = None,
    fold_column: str | None = None,
    n_splits: int = 8,
    n_repeats: int | str | None = 1,
    single_fold: bool = False,
) -> list[int]:
    """The rows each fold of one experiment predicts, in the order they run.

    Every repeat's folds are included; with `single_fold`, only the first.
    `fold_rows` are a `fold` column's own folds (`fold_rows()`), which replace
    `n_splits` and run once. `n_repeats` is a number or "auto". Raises
    ValueError on a plan the fit refuses, the same for the quote and the start.
    """
    if fold_rows is not None:
        if n_repeats not in (None, 1):
            # Autofit runs predefined folds once: they are the same every time.
            raise ValueError(
                f"the {fold_column or 'fold'!r} column sets the folds, and "
                "Autofit runs them once: leave out cv_repeats (n_repeats)"
            )
        return list(fold_rows[:1] if single_fold else fold_rows)
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
        raise ValueError(f"cv_folds (n_splits) must be at least 2, not {n_splits!r}")
    if n_repeats == "auto":
        from autofit.core.evaluate import _auto_n_repeats

        n_repeats = _auto_n_repeats(rows)
    elif n_repeats is None:
        n_repeats = 1
    elif not isinstance(n_repeats, int) or isinstance(n_repeats, bool) or n_repeats < 1:
        raise ValueError(
            f"cv_repeats (n_repeats) must be at least 1 or auto, not {n_repeats!r}"
        )
    if not single_fold and rows < 2 * n_splits:
        raise ValueError(
            f"{rows} rows: {n_splits}-fold cross-validation needs at least "
            f"{2 * n_splits}"
        )
    sizes = kfold_sizes(rows, n_splits)
    return sizes[:1] if single_fold else sizes * n_repeats


def check_data(X: pd.DataFrame, y: pd.Series, config: dict) -> None:
    """Data a fit cannot run on, refused before it starts."""
    folds = [c for c in X.columns if str(c).lower() == "fold"]
    # Predefined folds (Autofit's reserved `fold` column) replace n_splits:
    # each non-negative value validates once, negative rows only ever train.
    scoring_plan(
        len(X),
        fold_rows=fold_rows(X[folds[0]]) if folds else None,
        fold_column=str(folds[0]) if folds else None,
        n_splits=config.get("n_splits") or 8,
        n_repeats=config.get("n_repeats", 1),
        single_fold=bool(config.get("single_fold")),
    )
    if folds:
        check_fold_column(X[folds[0]])
    if config.get("task") == "classification" and y.nunique(dropna=True) < 2:
        raise ValueError("the target has a single class: nothing to classify")
    classes = y.nunique(dropna=True)
    if (
        config.get("metric") == "average_precision"
        and config.get("task") == "classification"
        and classes != 2
    ):
        raise ValueError(
            f"average_precision scores two classes and the target has {classes}: "
            "use roc_auc_ovr, log_loss or accuracy"
        )
    mismatch = metric_mismatch(config.get("metric"), config.get("task"))
    if mismatch:
        raise ValueError(f"{mismatch} (the task was inferred from the target)")
    if config.get("postprocess"):
        from autofit.core.postprocess import check_postprocess

        check_postprocess(
            config["postprocess"],
            config.get("metric"),
            config["task"],
            classes if config["task"] == "classification" else None,
            metric_file=bool(config.get("metric_file")),
        )
    if config.get("metric") == "qwk":
        from autofit.core.postprocess import grades

        grades(y)
    if config.get("metric_file"):
        from autofit.core.evaluate import check_custom_metric, load_custom_metric

        check_custom_metric(
            load_custom_metric(config["metric_file"]),
            y,
            config["task"],
            config.get("postprocess"),
            X=X,
        )


def _lock_session(session_dir: Path, wait_s: float = 0.0) -> IO[str] | None:
    """Hold the session's lock file, so one host at a time serves a session.

    Waits up to `wait_s` for a host that is exiting (it no longer listens) to
    let go; gives up at once while another host serves the session.
    """
    f = open(session_dir / sessions.HOST_LOCK, "w")
    deadline = time.monotonic() + wait_s
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except OSError:
            if time.monotonic() >= deadline or sessions.info(session_dir).running:
                f.close()
                return None
            time.sleep(0.1)


def main(argv: list[str] | None = None) -> int:
    """Entry point of `python -m autofit.session.host`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session-dir", required=True, type=Path)
    parser.add_argument("--session-id", default=None)
    parser.add_argument(
        "--resume", action="store_true", help="restore the session from its files"
    )
    args = parser.parse_args(argv)

    session_dir: Path = args.session_dir.expanduser().resolve()
    session_dir.mkdir(parents=True, exist_ok=True)
    # Owner-only: the session holds a copy of the user's data (train.pkl, work/).
    session_dir.chmod(0o700)
    lock = _lock_session(session_dir, _LOCK_WAIT_S if args.resume else 0.0)
    if lock is None:
        print(f"another host is serving {session_dir}", file=sys.stderr)
        return 1
    session_id = args.session_id or (
        session_dir.name if args.resume else secrets.token_hex(3)
    )

    host = Host(session_dir, session_id)
    if args.resume:
        try:
            host.restore()
        except settings.SettingsError as e:
            # Before `save_meta`: the file is left as it is, to be repaired.
            print(f"cannot resume {session_dir}: {e}", file=sys.stderr)
            return 1
    hooks.reset()
    hooks.set_listener(host.on_hook)
    host.listen()
    with host.lock:
        host.save_meta()  # names the socket: clients can connect from now on
    threading.Thread(target=host.watch_files, daemon=True).start()
    host.emit(
        "host.ready",
        session_id=host.session_id,
        pid=os.getpid(),
        protocol_version=PROTOCOL_VERSION,
        state=host.state,
        resumed=args.resume,
    )
    idle_exit = threading.Timer(_IDLE_EXIT_S, host._maybe_exit)
    idle_exit.daemon = True
    idle_exit.start()
    host.done.wait()
    host.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
