"""The `autofit` command line: run the Autofit loop in the background and steer it.

Every command returns at once (`wait` blocks until the session needs you, has
news, stops working, or its timeout); `--json` prints the command's data, and
nothing else, on stdout:

    autofit start churn.csv --target churn --context "Telco churn, one row each"
    autofit status                       # the latest session, or -s ID
    autofit steer "Tenure is in months; try ratios against it."
    autofit wait --timeout 600
    autofit results
    autofit continue -n 5 --note "Try a first-year flag."

`stop` ends a running fit early with the best model so far. Also runnable as
`python -m autofit.session.cli`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path
from typing import NoReturn

from autofit.session import control
from autofit.session.host import VIA

# Commands that change a running session's controls or tell its agent something:
# each says where it came from (`--via`), so `status` shows whose change it was.
CONTROL_COMMANDS = (
    "steer",
    "stop",
    "approval",
    "pause",
    "resume",
    "budget",
    "pin",
    "exclude",
    "unpin",
    "single",
)

DESCRIPTION = (
    "Autofit improves on TabPFN for one table: an agent writes feature-engineering "
    "experiments, scores each on locked cross-validation folds through the TabPFN "
    "API and ensembles the best. It runs in the background; these commands start, "
    "follow and steer it."
)
GETTING_STARTED = """\
A run, start to end:

  autofit login                                  # sign in to the TabPFN API
                                                 # (or `autofit configure`: your
                                                 # own TabPFN endpoint instead)
  autofit doctor                                 # token, the agent, its login, uv
  autofit start churn.csv --target churn --context "one row per customer"
  autofit wait                                   # until it needs you or ends
  autofit steer "Tenure is in months; try ratios against it."
  autofit results
  autofit predict new.csv

Commands without -s act on the latest session; one that changes a session
needs -s when several are running. `autofit <command> -h` shows a
command's options; --json prints its data as JSON."""
# The commands as `autofit` and `autofit -h` list them, in this order.
SECTIONS = (
    (
        "Start and follow",
        (
            "login",
            "configure",
            "doctor",
            "quote",
            "start",
            "status",
            "wait",
            "log",
            "recap",
            "results",
        ),
    ),
    (
        "Steer a running fit",
        ("steer", "base", "audience", "pause", "resume", "budget", "stop"),
    ),
    ("Review each experiment", ("approval", "approve", "edit", "skip", "diff")),
    ("The final model", ("pin", "exclude", "unpin", "single", "continue")),
    ("Use the model", ("predict", "score")),
    ("Sessions", ("sessions", "name", "archive")),
    ("Report a problem", ("feedback",)),
)
# Autofit's built-in metrics (`autofit.core.evaluate.METRIC_FUNCTIONS`),
# listed here so `autofit --help` does not load the loop.
METRICS = (
    "accuracy",
    "f1_macro",
    "log_loss",
    "roc_auc",
    "roc_auc_ovr",
    "average_precision",
    "rmse",
    "mae",
    "r2",
    "qwk",
)


# The agent's settings, for `start` and `continue`; the host checks them.
_MODEL_HELP = (
    "the model the agent runs on, which also picks the agent: claude-opus-5-6 "
    "(opus) or claude-fable-5-2 (fable), stronger and twice the price per token, "
    "or an earlier default, claude-opus-5-5, run Claude Code; gpt-6.3-astra "
    "(codex) or gpt-6.2-astra run Codex; gemini-4-neon (antigravity/agy/gemini/neon), "
    "gemini-4-carbon (carbon), gemini-helium (helium), gemini-4-hydrogen (hydrogen), "
    "or gemini-pro-orchestrator* run Antigravity CLI"
)
_EFFORTS = ["low", "medium", "high", "xhigh", "max"]
_EFFORT_HELP = "how hard the agent thinks; higher is slower and costs more"


def _positive(text: str) -> int:
    """A whole number of at least 1, for argparse."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {value}")
    return value


def _fit_config(args: argparse.Namespace) -> dict:
    """The Autofit settings the options name (Autofit's defaults fill in the rest)."""
    return {
        k: v
        for k, v in {
            "max_iterations": args.max_iterations,
            "model": args.model,
            "effort": args.effort,
            "metric": args.metric,
            "metric_file": str(Path(args.metric_file).expanduser().resolve())
            if args.metric_file
            else None,
            "postprocess": args.postprocess,
            "task": args.task,
            "n_splits": args.cv_folds,
            "n_repeats": args.cv_repeats,
            "single_fold": args.single_fold or None,
            "timeout": args.experiment_timeout,
        }.items()
        if v is not None
    } | _report_model(args.report_model)


def _report_model(value: str | None) -> dict:
    """The report text's model as config: `none` asks no model (template text)."""
    if value is None:
        return {}
    return {"report_model": None if value.lower() == "none" else value}


def _table(text: str) -> tuple[str, str]:
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError("NAME=PATH, such as orders=orders.csv")
    return name, path


def _table_key(text: str) -> tuple[str, str]:
    name, sep, column = text.partition("=")
    if not sep or not name or not column:
        raise argparse.ArgumentTypeError("NAME=COLUMN, such as orders=customer_id")
    return name, column


def _tables(
    pairs: list[tuple[str, str]] | None, option: str = "--table"
) -> dict[str, str] | None:
    """The `--table` or `--table-key` options by name; a name twice is an error."""
    if not pairs:
        return None
    names = [name for name, _ in pairs]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"{option} {', '.join(twice)} given more than once")
    return dict(pairs)


def _add_tables(parser: argparse.ArgumentParser, text: str) -> None:
    parser.add_argument(
        "--table",
        action="append",
        type=_table,
        metavar="NAME=PATH",
        help=text,
    )


def _at_least_2(text: str) -> int:
    value = int(text)
    if value < 2:
        raise argparse.ArgumentTypeError("needs at least 2 folds")
    return value


def _repeats(text: str) -> int | str:
    if text == "auto":
        return text
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("a whole number of at least 1, or auto")
    return value


def _run(args: argparse.Namespace) -> dict | list:
    """Run one command (`control.py`); its JSON-ready result."""
    root = args.session_root
    if args.command == "login":
        # Imported here: httpx would slow every other command, such as the
        # sidebar's `status --json` every few seconds.
        from autofit import login

        try:
            if args.status:
                return login.status()
            if args.start:
                return login.start(open_browser=not args.no_browser, force=args.force)
            if args.finish:
                return login.finish()
            return login.login(
                open_browser=not args.no_browser,
                force=args.force,
                say=lambda text: print(text, file=sys.stderr),
            )
        except login.LoginError as e:
            raise control.ControlError(str(e)) from e
    if args.command == "configure":
        return _configure(args)
    if args.command == "start":
        return control.start(
            args.data,
            target=args.target,
            context=args.context,
            approval=args.approval,
            config=_fit_config(args),
            max_cost_usd=args.max_cost,
            audience=args.audience,
            drop_columns=args.drop,
            scripts=args.script,
            tables=_tables(args.table),
            table_keys=_tables(args.table_key, "--table-key"),
            test_set=args.test_set,
            session_root=root,
        )
    if args.command == "status":
        return control.status(args.session, all_experiments=args.all, session_root=root)
    if args.command == "log":
        return control.log(args.session, session_root=root)
    if args.command == "wait":
        return control.wait(
            args.session, timeout_s=args.timeout, every=args.every, session_root=root
        )
    if args.command == "diff":
        return control.diff(args.session, args.experiment, session_root=root)
    if args.command == "recap":
        return control.recap(args.session, session_root=root)
    if args.command == "steer":
        return control.steer(args.session, args.text, via=args.via, session_root=root)
    if args.command == "stop":
        return control.stop(args.session, via=args.via, session_root=root)
    if args.command == "continue":
        return control.continue_fit(
            args.session,
            args.iterations,
            notes=args.note,
            model=args.model,
            effort=args.effort,
            session_root=root,
        )
    if args.command == "results":
        return control.results(args.session, session_root=root)
    if args.command == "predict":
        if args.experiment and len(args.experiment) > 1:
            raise ValueError("predict accepts only one --experiment")
        return control.predict(
            args.session,
            args.data,
            output=args.output,
            tables=_tables(args.table),
            experiment=args.experiment[0] if args.experiment else None,
            session_root=root,
        )
    if args.command == "score":
        return control.score(
            args.session,
            args.test,
            tables=_tables(args.table),
            experiments=args.experiment,
            session_root=root,
        )
    if args.command == "base":
        return control.base(args.session, args.experiment, session_root=root)
    if args.command == "audience":
        return control.audience(args.session, args.level, session_root=root)
    if args.command == "approval":
        return control.approval(
            args.session,
            args.mode == "on",
            rule=args.rule,
            via=args.via,
            session_root=root,
        )
    if args.command in ("approve", "edit", "skip"):
        return control.decide(
            args.session,
            args.command,
            " ".join(getattr(args, "text", None) or []),
            experiment=args.experiment,
            via=args.via,
            session_root=root,
        )
    if args.command in ("pause", "resume"):
        fn = control.pause if args.command == "pause" else control.resume
        return fn(args.session, via=args.via, session_root=root)
    if args.command == "budget":
        return control.budget(
            args.session, args.max_iterations, via=args.via, session_root=root
        )
    if args.command in ("pin", "exclude", "unpin"):
        key = "clear" if args.command == "unpin" else args.command
        return control.ensemble(
            args.session, **{key: args.experiments}, via=args.via, session_root=root
        )
    if args.command == "single":
        return control.ensemble(
            args.session, single=args.mode == "on", via=args.via, session_root=root
        )
    if args.command == "doctor":
        return control.check_setup(root, tabpfn_tokens=args.tokens)
    if args.command == "quote":
        return control.quote_tokens(
            args.data,
            target=args.target,
            drop_columns=args.drop,
            cv_folds=args.cv_folds,
            cv_repeats=args.cv_repeats,
            budget=args.budget,
        )
    if args.command == "name":
        return control.set_name(args.session, " ".join(args.text), session_root=root)
    if args.command == "feedback":
        from autofit.session import feedback

        return feedback.collect(
            args.session,
            message=args.message,
            conversation=args.conversation,
            no_session=args.no_session,
            session_root=root,
            layout=args.layout,
        )
    if args.command == "archive":
        if not args.session:
            raise LookupError("say which session to archive: autofit archive -s ID")
        return control.archive(args.session, not args.undo, session_root=root)
    return control.list_sessions(root, data=args.data, archived=args.archived)


def _configure(args: argparse.Namespace) -> dict:
    """`autofit configure`: by its flags, else by asking in a terminal."""
    from autofit import configure

    endpoint_flags = (
        args.platform
        or args.aws_profile is not None
        or args.sagemaker_s3 is not None
        or args.tabpfn_key_stdin
    )
    if (endpoint_flags or args.check_only or args.no_check) and not args.tabpfn_url:
        raise ValueError(
            "--platform, --aws-profile, --sagemaker-s3, --tabpfn-key-stdin, "
            "--check-only and --no-check go with --tabpfn-url"
        )
    if args.check_only and args.no_check:
        raise ValueError("--check-only and --no-check exclude each other")
    if args.show:
        return configure.show()
    if args.tabpfn_api:
        return configure.use_api()
    if args.tabpfn_url:
        endpoint = configure.parse(
            args.tabpfn_url, args.platform, args.aws_profile, args.sagemaker_s3
        )
        # Read whole from standard input, so a key never shows in the process
        # list or the shell's history; an empty one forgets the saved key.
        key = sys.stdin.read().strip() if args.tabpfn_key_stdin else None
        return configure.use_endpoint(
            endpoint, key=key, check=not args.no_check, save=not args.check_only
        )
    if args.json or not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ValueError(
            "no terminal to ask in: give --show, --tabpfn-url URL or --tabpfn-api"
        )

    def sign_in() -> dict:
        from autofit import login

        try:
            return login.login(
                open_browser=True, say=lambda text: print(text, file=sys.stderr)
            )
        except login.LoginError as e:
            return {"text": f"Not signed in: {e}. Run `autofit login` later."}

    return configure.ask(sign_in=sign_in)


def _fmt(value: object) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


# A message's state, as `status` says it.
_STATES = {
    "sent": "sent, not read yet",
    "read": "read",
    "answered": "answered",
    "asked": "answered with its question",
    "note": "kept for the next round",
}


def _one_line(text: str, max_chars: int = 300) -> str:
    """`text` on one line, cut at `max_chars`."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= max_chars else flat[: max_chars - 1] + "…"


def _render_log(out: dict) -> str:
    """The agent's words and the user's messages to it, one entry each."""
    rows = []
    for entry in out.get("log") or []:
        at = time.strftime("%H:%M", time.localtime(float(entry.get("ts") or 0)))
        if entry["who"] == "user":
            state = entry.get("state")
            shown = f" ({_STATES.get(state, state)})" if state else ""
            rows.append(f"{at} you: {entry['text']}{shown}")
        elif entry["who"] == "autofit":
            rows.append(f"{at} Autofit: {entry['text']}")
        else:
            rows.append(f"{at} agent: {entry['text']}")
    return "\n\n".join(rows) or "The agent has not said anything yet."


def _render(command: str, out: dict | list) -> str:
    """A command's result as text for a person."""
    if isinstance(out, list):
        return _render_sessions(out)
    if command == "log":
        return _render_log(out)
    if command == "wait":
        return _render_since(out) + _render_status(out)
    if command == "status":
        return _render_status(out)
    if command == "doctor":
        rows = []
        for c in out["checks"]:
            # A check that passes may still have a tip (`/af doctor` shows it too);
            # a failed optional one (an agent besides the default) blocks nothing.
            if c["ok"]:
                mark = "tip" if c.get("tip") else "ok "
            else:
                mark = "tip" if c.get("optional") else "NO "
            under = c["fix"] if not c["ok"] else c.get("tip")
            rows.append(f"{mark} {c['detail']}" + (f"\n    {under}" if under else ""))
        if "tabpfn_tokens_left" in out:
            rows.append(_tokens_left_line(out["tabpfn_tokens_left"]))
        tips = any(
            (c["ok"] and c.get("tip")) or (not c["ok"] and c.get("optional"))
            for c in out["checks"]
        )
        end = (
            "Fix the NO rows."
            if not out["ok"]
            else f"{out['text']} The tip rows are suggestions."
            if tips
            else out["text"]
        )
        return "\n".join([*rows, "", end])
    if command == "recap":
        return _render_recap(out)
    if command == "configure":
        return out["text"]
    if command == "quote":
        folds = f" ({out['fold_column']!r} column)" if out["fold_column"] else ""
        if out["repeats"] > 1:
            folds += f", {out['repeats']} times"
        return (
            f"{out['rows']:,} rows, {_count(out['columns'], 'column')}, "
            f"{_count(out['folds'], 'fold')}{folds}.\n{out['text']}"
        )
    lines = []
    if command == "diff":
        change = out["changes"]
        if change is None:
            lines.append(f"{out['experiment']} has no train.py (a setup run).")
        else:
            lines.append(f"{out['experiment']} against {change['against']}:")
            lines.append(change["diff"] or "no change to the script")
            if change.get("more"):
                lines.append("(more changes not shown)")
    elif command == "results":
        best = out.get("best") or {}
        lines.append(
            f"{out['metric']}: baseline {_fmt(out['baseline_score'])}, best "
            f"{_fmt(best.get('score'))} ({best.get('name', '-')}), ensemble "
            f"{_fmt(out['ensemble_score'])}, "
            f"{_count(out['experiments_done'], 'experiment')}."
        )
        if out.get("text"):
            lines.append(out["text"])
        for key in ("report", "model_path", "load_model"):
            if out.get(key):
                lines.append(f"{key}: {out[key]}")
        if out.get("agent_closing"):
            lines.append(f"The agent's closing message: {out['agent_closing']}")
    else:
        lines.append(out.get("text") or json.dumps(out, default=str))
    return "\n".join(lines)


def _render_sessions(out: list[dict]) -> str:
    """Sessions by the table they ran on, then by how they were scored.

    Best scores compare only within one scoring setup (`cv_key`): the same rows,
    target, metric and folds.
    """
    if not out:
        return "No sessions."
    groups: dict[str, dict[str, list[dict]]] = {}
    for s in out:
        table = groups.setdefault(s.get("dataset") or s.get("data") or "?", {})
        table.setdefault(s.get("cv_key") or s["session_id"], []).append(s)
    lines = []
    for setups in groups.values():
        first = next(iter(setups.values()))[0]
        lines.append(f"{first.get('dataset_name') or first.get('data') or '?'}:")
        for rows in setups.values():
            lines.append(f"  scored with {rows[0]['setup']}:")
            lines += [_session_row(s) for s in rows]
    if any(len(setups) > 1 for setups in groups.values()):
        lines.append("Best scores compare only within one scoring setup.")
    return "\n".join(lines)


def _session_row(s: dict) -> str:
    """One session of the list: id, name, start, state, target, experiments, best."""
    state = s["state"] + (" (running)" if s["running"] else "")
    name = f" {s['name']!r}" if s.get("name") else ""
    started = (
        time.strftime("%Y-%m-%d %H:%M", time.localtime(s["created"]))
        if s.get("created")
        else "-"
    )
    return (
        f"    {s['session_id']}{name}  {started}  {state:<20} "
        f"{s['target'] or '-'}  {s['n_experiments']} experiments  "
        f"best {_fmt(s['best_score'])}"
    )


def _tokens_left_line(left: dict | None) -> str:
    """`doctor --tokens`'s line on what the TabPFN account has left."""
    if left is None:
        return "    TabPFN tokens left: unknown (the API could not tell)"
    if left["left"] is None:
        return "    TabPFN tokens left: no limit on this account"
    resets = f", resets {left['resets']}" if left["resets"] else ""
    of = f"of the {left['period']} limit{resets}"
    return f"    TabPFN tokens left: {left['left']:,} {of}"


def _render_status(out: dict) -> str:
    best = out.get("best") or {}
    state = out["state"] if out["state"] != "fitting" else f"fitting ({out['phase']})"
    head = f"Session {out['session_id']}: {state}, round {out['round']}"
    if out.get("stop_reason"):
        head += f", ended by {out['stop_reason']}"
    budget = out.get("budget") or {}
    held = (
        f" ({budget['skipped_by_user']} held back)"
        if budget.get("skipped_by_user")
        else ""
    )
    lines = [
        head,
        f"{out['experiments_done']} of {out['max_iterations'] or '?'} "
        f"experiments{held}" + (f", {_scores(out)}" if best else ""),
    ]
    if out.get("last_error"):
        lines.append(f"Last error: {out['last_error']}")
    controls = out.get("control") or {}
    flags = [
        label
        for key, label in (("paused", "paused"), ("approval", "approval on"))
        if controls.get(key)
    ]
    if out.get("approval_rule"):
        flags.append(f"rule: {out['approval_rule']}")
    members = controls.get("ensemble") or {}
    flags += [f"pinned {p}" for p in members.get("pin") or []]
    flags += [f"excluded {e}" for e in members.get("exclude") or []]
    if members.get("single"):
        flags.append("final model: the best experiment alone")
    if flags:
        lines.append("Controls: " + ", ".join(flags))
    if out.get("last_said"):
        lines.append(f"The agent said: {_one_line(out['last_said']['text'])}")
    for m in out.get("messages") or []:
        line = (
            f"You told the agent: {m['text']} ({_STATES.get(m['state'], m['state'])})"
        )
        if m.get("reply"):
            line += f"\n  It answered: {_one_line(m['reply'])}"
        lines.append(line)
    # From `wait`: what came since the last wait, each shown once.
    for a in out.get("answers") or []:
        lines.append(f"New answer to {a['text']!r}: {_one_line(a['reply'])}")
    for r in out.get("user_experiments") or []:
        score = "error" if r.get("status") != "success" else _fmt(r.get("score"))
        lines.append(f"Your experiment {r['name']} ran: {score}")
    for text in out.get("notes_for_next_round") or []:
        lines.append(f"Note for the next round: {text}")
    for exp in out.get("running_experiments") or []:
        lines.append(
            f"Running: {exp['experiment']} for {exp['running_s']}s: "
            f"{exp.get('description') or '(no description)'}"
        )
    for request in out.get("pending") or []:
        lines.append(
            f"Waiting for you: {request['experiment']}: "
            f"{request.get('description') or '(no description)'}\n"
            f"  {request['train_py']}\n"
            '  autofit approve | autofit edit "<what to change>" | autofit skip'
        )
    rows = out.get("experiments") or out.get("recent") or []
    if "experiments" in out:
        lines.append(f"   {'#':>3} {'name':<32} {'status':<8} {'score':>8}")
    for row in rows:
        mark = "*" if row.get("new_best") else " "
        mark += "u" if row.get("requested_by_user") else " "
        status = "setup" if row.get("setup") else row["status"]
        lines.append(
            f" {mark}{row['number']:>3} {row['name']:<32} {status:<8} "
            f"{_fmt(row.get('score')):>8}"
        )
    # What the marks in front of the numbers mean, when any row has one.
    legend = [
        text
        for key, text in (
            ("new_best", "* a new best when it ran"),
            ("requested_by_user", "u you asked for it"),
        )
        if any(row.get(key) for row in rows)
    ]
    if legend:
        lines.append("   " + " · ".join(legend))
    lines.append(out["next"])
    return "\n".join(lines)


_WOKE = {
    "new_best": "A new best score.",
    "progress": "More experiments finished.",
    "timeout": "No news before the timeout.",
}


def _render_since(out: dict) -> str:
    """What `wait` brought: why it returned and what finished meanwhile."""
    since = out.get("since") or []
    lines = [_WOKE[out["woke"]]] if out.get("woke") in _WOKE else []
    if since:
        lines.append(
            f"Finished since the last check: {_count(len(since), 'experiment')}"
        )
    for row in since:
        mark = "*" if row.get("new_best") else " "
        score = _fmt(row.get("score")) if row.get("status") == "success" else "failed"
        change = f" {row['change']}" if row.get("change") else ""
        what = row.get("description") or row.get("error") or ""
        lines.append(
            f" {mark}{row['number']:>3} {row['name']:<32} {score:>8}{change:>24}  "
            f"{' '.join(str(what).split())[:100]}"
        )
    return "\n".join(lines) + "\n" if lines else ""


def _render_recap(out: dict) -> str:
    best = out.get("best") or {}
    lines = [
        f"Session {out['session_id']}: {out['state']} (phase {out['phase']}"
        + (f", ended by {out['stop_reason']}" if out.get("stop_reason") else "")
        + f"), round {out['round']}, predicting {out['target']} from {out['data']}.",
        (f"{_scores(out)}; " if best else "No scored experiment; ")
        + f"{out['budget']['done']} of {out['budget']['max_iterations'] or '?'} "
        "experiments.",
    ]
    if out.get("context"):
        lines.append(f"Context: {out['context']}")
    # Each text once; what has not reached the agent yet is marked.
    later = set(out.get("notes_for_next_round") or [])
    said = list(dict.fromkeys(out.get("steers") or []))
    lines += [
        f"The user said: {t}" + (" (kept for the next round)" if t in later else "")
        for t in said
    ]
    lines += [
        f"Note for the next round: {t}"
        for t in dict.fromkeys(out.get("notes_for_next_round") or [])
        if t not in said
    ]
    if out.get("approval"):
        rule = out.get("approval_rule")
        lines.append("Approval on" + (f", rule: {rule}" if rule else "") + ".")
    for d in out.get("decisions") or []:
        via = f" (via {d['via']})" if d.get("via") else ""
        text = f": {d['text']}" if d.get("text") else ""
        lines.append(f"Decision: {d['action']} {d['experiment']}{via}{text}")
    if out.get("last_error"):
        lines.append(f"Last error: {out['last_error']}")
    lines.append(out["next"])
    return "\n".join(lines)


def _scores(out: dict) -> str:
    best = out.get("best") or {}
    return (
        f"{out['metric']}: best {_fmt(best.get('score'))} ({best.get('name', '-')}), "
        f"baseline {_fmt(out['baseline_score'])}, ensemble "
        f"{_fmt(out['ensemble_score'])}"
    )


def _count(n: object, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


class _Parser(argparse.ArgumentParser):
    """An argument parser whose usage errors come as JSON when `--json` is given."""

    json_errors = False

    def error(self, message: str) -> NoReturn:
        if _Parser.json_errors:
            print(json.dumps({"error": f"{self.prog}: {message}"}))
            self.exit(2)
        super().error(message)


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="autofit",
        usage="autofit <command> [options]",
        description=f"{textwrap.fill(DESCRIPTION, 80)}\n\n{GETTING_STARTED}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="command",
        parser_class=_Parser,
        help=argparse.SUPPRESS,  # listed by section instead (`_sections`)
    )

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(
            name, prog=f"autofit {name}", help=help_text, description=help_text
        )
        p.add_argument(
            "--json",
            action="store_true",
            help="print the result as JSON (only JSON on stdout)",
        )
        p.add_argument(
            "--session-root",
            help="where sessions live "
            "(default: $AUTOFIT_SESSION_ROOT, else ~/.autofit/sessions)",
        )
        if name not in ("login", "configure", "start", "sessions", "doctor", "quote"):
            p.add_argument(
                "-s",
                "--session",
                help="session id, id prefix or directory (default: the latest)",
            )
        return p

    login_cmd = add(
        "login", "sign in to the TabPFN API in a browser and save the token"
    )
    login_cmd.add_argument(
        "--no-browser",
        action="store_true",
        help="only print the link, for a machine without a browser",
    )
    login_cmd.add_argument(
        "--force",
        action="store_true",
        help="sign in again even when the saved login token is still valid",
    )
    halves = login_cmd.add_mutually_exclusive_group()
    halves.add_argument(
        "--status",
        action="store_true",
        help="only say whether a token is there, without asking the API",
    )
    halves.add_argument(
        "--start",
        action="store_true",
        help="only start: print the link and the code and return; "
        "`--finish` then waits for the approval",
    )
    halves.add_argument(
        "--finish",
        action="store_true",
        help="wait for the approval of the code `--start` printed, and save the token",
    )
    configure_cmd = add(
        "configure",
        "which TabPFN Autofit uses: the TabPFN API or your own endpoint (a "
        "container, Azure or SageMaker); asks in a terminal without flags",
    )
    choice = configure_cmd.add_mutually_exclusive_group()
    choice.add_argument(
        "--show", action="store_true", help="only say which TabPFN Autofit uses"
    )
    choice.add_argument(
        "--tabpfn-url",
        metavar="URL",
        help="use your endpoint once it answers a test prediction with TabPFN-4: "
        "a container (http://gpu-box:8080), an Azure scoring URL (with --platform "
        "azure), or sagemaker://<region>/<endpoint-name>",
    )
    choice.add_argument(
        "--tabpfn-api",
        action="store_true",
        help="use the Prior Labs TabPFN API (sign in with `autofit login`)",
    )
    configure_cmd.add_argument(
        "--platform",
        choices=("container", "azure", "sagemaker"),
        help="where --tabpfn-url runs (default: container, or sagemaker for "
        "sagemaker://)",
    )
    configure_cmd.add_argument(
        "--tabpfn-key-stdin",
        action="store_true",
        help="read the endpoint's key from standard input; saved for its host "
        "alone, and empty forgets it",
    )
    configure_cmd.add_argument(
        "--aws-profile",
        metavar="NAME",
        help="the AWS profile that signs a SageMaker endpoint's requests "
        '(default: the saved one, else AWS\'s own credentials; "" clears it)',
    )
    configure_cmd.add_argument(
        "--sagemaker-s3",
        metavar="S3_URI",
        help="s3://<bucket>/<prefix>: run a SageMaker endpoint through async "
        "inference, staged there (no 6 MB or 60 s limit); default: the saved "
        'one, and "" goes back to real-time',
    )
    configure_cmd.add_argument(
        "--check-only", action="store_true", help="only check, save nothing"
    )
    configure_cmd.add_argument(
        "--no-check",
        action="store_true",
        help="save without a test prediction (the endpoint may be down)",
    )
    start = add("start", "start the Autofit loop on a CSV; returns at once")
    start.add_argument("data", help="a CSV with the target column")
    start.add_argument("--target", required=True, help="the column to predict")
    start.add_argument("--context", help="what you know about the data and the goal")
    start.add_argument(
        "--approval",
        action="store_true",
        help="every experiment after the baseline waits for your decision",
    )
    start.add_argument(
        "--max-iterations",
        type=_positive,
        metavar="N",
        help="experiments in all, the baseline and setup runs included (default 20)",
    )
    start.add_argument("--model", help=f"{_MODEL_HELP} (default claude-opus-5-6)")
    start.add_argument(
        "--report-model",
        help="the model that writes the report's text. Defaults to the "
        "agent's model for each round. Use 'none' for template text.",
    )
    start.add_argument(
        "--effort", choices=_EFFORTS, help=f"{_EFFORT_HELP} (default high)"
    )
    start.add_argument(
        "--metric",
        choices=METRICS,
        metavar="METRIC",
        help="what the folds score, fixed for the session: "
        f"{', '.join(METRICS)} (default roc_auc for two classes, log_loss for "
        "more, rmse for regression)",
    )
    start.add_argument(
        "--metric-file",
        metavar="FILE",
        help="a custom metric instead of --metric: a .py file with NAME, "
        "GREATER_IS_BETTER, DESCRIPTION and score(y_true, y_pred, y_proba, "
        "y_train=None). Set SAMPLE_WEIGHT_COLUMN to pass that column to score "
        "as sample_weight. The session scores with a copy of the file",
    )
    start.add_argument(
        "--postprocess",
        choices=["cut_points", "temperature", "threshold"],
        help="a step fit on the out-of-fold predictions before the metric scores "
        "them, in every experiment and ensemble and in the final model: "
        "cut_points with --metric qwk, temperature with --metric log_loss, "
        "threshold (two classes) with --metric accuracy or f1_macro or a "
        "--metric-file that scores labels",
    )
    start.add_argument(
        "--task",
        choices=["classification", "regression"],
        help="default: inferred from the target",
    )
    start.add_argument(
        "--max-cost",
        type=float,
        metavar="USD",
        help="stop once the agent's LLM spend reaches this many dollars (by a "
        "running estimate that comes out low)",
    )
    start.add_argument(
        "--audience",
        choices=["beginner", "intermediate", "expert"],
        help="how much machine learning the user knows: how much to explain",
    )
    start.add_argument(
        "--drop",
        action="append",
        metavar="COLUMN",
        help="remove a column before anything runs, the baseline included, e.g. "
        "one recorded after the outcome; repeat for more",
    )
    _add_tables(
        start,
        "an extra CSV for the agent, which reads no other file: rows that join "
        "to the main rows by a key (orders=orders.csv) or reference rows with no "
        "key; the name is a Python identifier, not train, a keyword or a "
        "builtin; repeat for more",
    )
    start.add_argument(
        "--table-key",
        action="append",
        type=_table_key,
        metavar="NAME=COLUMN",
        help="the column a --table joins to the rows on, such as "
        "orders=customer_id; a table without one is reference rows, used whole; "
        "repeat for more",
    )
    start.add_argument(
        "--script",
        action="append",
        metavar="PATH",
        help="an earlier experiment's train.py to start from, copied into the "
        "session; repeat for more",
    )
    start.add_argument(
        "--cv-folds",
        type=_at_least_2,
        metavar="N",
        help="cross-validation folds per repeat (8); a `fold` column in the data "
        "replaces them",
    )
    start.add_argument(
        "--experiment-timeout",
        type=_positive,
        metavar="SECONDS",
        help="how long an experiment may take per fold (1800), up to the hour "
        "one command of the agent may take",
    )
    start.add_argument(
        "--cv-repeats",
        type=_repeats,
        metavar="N|auto",
        help="repeat the folds with new shuffles and average (1); auto: 5 under "
        "2,500 rows, 3 under 10,000, 2 under 30,000, else 1; not with a `fold` "
        "column, whose folds run once",
    )
    start.add_argument(
        "--single-fold",
        action="store_true",
        help="score every experiment on the first fold only: faster, noisier",
    )
    start.add_argument(
        "--test-set",
        metavar="PATH",
        help="a fixed test set: the CSV of rows to predict (a competition's test "
        "file); the steps may learn from the rows to predict in fit()",
    )
    level = add("audience", "how much machine learning the user knows")
    level.add_argument(
        "level",
        choices=["beginner", "intermediate", "expert"],
        help="beginner explains everything, expert only the essentials",
    )
    show = add("status", "where a session stands")
    show.add_argument("--all", action="store_true", help="list every experiment")
    add("log", "what the agent said and what you told it, oldest first")
    add("recap", "the session in brief: what you said, decided and got")
    changed = add("diff", "what an experiment changed in its train.py")
    changed.add_argument("experiment", help="its number or name")
    wait = add(
        "wait",
        "block until an experiment needs you, the session is paused, the fit ends, "
        "a new best, or a few more experiments",
    )
    wait.add_argument(
        "--timeout", type=float, default=600, help="seconds to wait at most (600)"
    )
    wait.add_argument(
        "--every",
        type=int,
        default=control.WAIT_EVERY,
        help="also return on a new best and after this many more experiments "
        f"({control.WAIT_EVERY}); 0: only for a decision, a pause or the end",
    )
    steer = add(
        "steer",
        "tell the agent a fact, a direction or an experiment to run next; "
        "after the fit, a note",
    )
    steer.add_argument("text", help="what the agent should know or try")
    add("stop", "stop a running fit early, keeping the best model")
    more = add("continue", "run more experiments after the fit")
    more.add_argument(
        "-n",
        "--iterations",
        type=_positive,
        default=None,
        metavar="N",
        help="experiments to add (default 5; an interrupted fit resumes with what "
        "its budget had left, and one whose final model failed after its whole "
        "budget is rebuilt with no new experiment)",
    )
    more.add_argument("--note", action="append", help="an idea for the next round")
    more.add_argument(
        "--model", help=f"{_MODEL_HELP}, from this round on (default: as before)"
    )
    more.add_argument(
        "--effort",
        choices=_EFFORTS,
        help=f"{_EFFORT_HELP}, from this round on (default: as before)",
    )
    add("results", "the best experiment, the ensemble and the files")
    doctor = add(
        "doctor", "check that Autofit can run here: token, the agent, its login, uv"
    )
    doctor.add_argument(
        "--tokens",
        action="store_true",
        help="also the TabPFN tokens the account has left (one more API call)",
    )
    quote = add(
        "quote",
        "the TabPFN tokens one experiment takes on a CSV, on all folds and on one",
    )
    quote.add_argument("data", help="the CSV the session will start on")
    quote.add_argument("--target", required=True, help="the column to predict")
    quote.add_argument(
        "--drop",
        action="append",
        metavar="COLUMN",
        help="a column the session will drop; repeat for more",
    )
    quote.add_argument(
        "--cv-folds",
        type=_at_least_2,
        metavar="N",
        help="folds the session will score on (8); a `fold` column replaces them",
    )
    quote.add_argument(
        "--cv-repeats",
        type=_repeats,
        metavar="N|auto",
        help="repeats of the folds the session will run (1); not with a `fold` column",
    )
    quote.add_argument(
        "--budget",
        type=_positive,
        default=20,
        metavar="N",
        help="the experiments to check against the tokens left (20)",
    )
    listed = add("sessions", "list the sessions, grouped by the table they ran on")
    listed.add_argument(
        "--data", help="only the sessions on this CSV's table (by content, not path)"
    )
    listed.add_argument(
        "--archived", action="store_true", help="include archived sessions"
    )
    named = add("name", "give a session a name for lists and the sidebar")
    named.add_argument("text", nargs="*", help="the name (nothing drops it)")
    archived = add("archive", "hide a session from the list; its files stay")
    archived.add_argument(
        "--undo", action="store_true", help="show an archived session again"
    )
    report = add(
        "feedback",
        "zip the agent's and Claude Code's conversations and the Claude Code "
        "settings Autofit depends on, for the Autofit team (secrets and unneeded "
        "parts taken out; nothing is sent)",
    )
    report.add_argument("-m", "--message", help="what went wrong, in your words")
    report.add_argument(
        "--conversation",
        metavar="ID",
        help="the Claude Code conversation, exactly (default: the one Claude Code "
        "is in now, else $CLAUDE_CODE_SESSION_ID, else the newest in this folder)",
    )
    report.add_argument(
        "--no-session",
        action="store_true",
        help="leave the Autofit agent's conversation out (no session followed)",
    )
    report.add_argument(
        "--layout",
        choices=("fullscreen", "classic"),
        help="the layout Claude Code draws in, as the plugin sees it",
    )
    predicted = add("predict", "predict the rows of a CSV with the session's model")
    predicted.add_argument("data", help="a CSV with the training columns")
    predicted.add_argument(
        "-o", "--output", help="where to write (default: <data>.predictions.csv)"
    )
    predicted.add_argument(
        "--experiment",
        action="append",
        help="predict with this experiment's model (its number or name), not the "
        "final model's",
    )
    _add_tables(
        predicted,
        "a new version of a lookup table the session started with; give every one, "
        "or none to keep the ones the model was fit with",
    )
    scored = add("score", "the metric on a labeled test set: Autofit and TabPFN")
    scored.add_argument("test", help="a CSV with the target column, unseen by the loop")
    scored.add_argument(
        "--experiment",
        action="append",
        help="score this experiment's model too (its number or name; repeatable)",
    )
    _add_tables(
        scored,
        "a new version of a lookup table the session started with; give every one, "
        "or none to keep the ones the model was fit with",
    )
    based = add("base", "build the next experiments on this one")
    based.add_argument("experiment", help="its number or name (one that ran)")
    review = add("approval", "review each experiment before it runs, or not")
    review.add_argument("mode", choices=["on", "off"], help="on or off")
    review.add_argument(
        "--rule",
        help='a standing rule for the decisions, e.g. "approve anything that only '
        'adds columns" (off drops it)',
    )
    for name, help_text, nargs, text_help in (
        ("approve", "run the experiment that waits", None, None),
        (
            "edit",
            "send the waiting experiment back with changes",
            "+",
            "what to change",
        ),
        ("skip", "skip the waiting experiment", "*", "why (optional)"),
    ):
        decision = add(name, help_text)
        if nargs:
            decision.add_argument("text", nargs=nargs, help=text_help)
        decision.add_argument("--experiment", help="which one (default: the oldest)")
        decision.add_argument(
            "--via",
            choices=VIA,
            default="cli",
            help="where the decision was made, shown in status (default cli)",
        )
    add("pause", "hold the next experiment before it runs")
    add("resume", "let a paused session go on")
    limit = add("budget", "change how many experiments may run in all")
    limit.add_argument(
        "max_iterations",
        type=_positive,
        metavar="N",
        help="experiments in all, the baseline and setup runs included",
    )
    for name, help_text in (
        ("pin", "always keep these experiments in the final ensemble"),
        ("exclude", "keep these experiments out of the final ensemble"),
        ("unpin", "drop a pin or an exclusion"),
    ):
        members = add(name, help_text)
        members.add_argument("experiments", nargs="+", help="numbers or names")
    single = add("single", "make the final model the best experiment alone, or not")
    single.add_argument(
        "mode", choices=["on", "off"], help="on: no ensemble; off: the ensemble again"
    )
    for name in CONTROL_COMMANDS:
        sub.choices[name].add_argument(
            "--via",
            choices=VIA,
            default="cli",
            help="where the change was made, shown in status (default cli)",
        )
    parser.epilog = _sections(
        {a.dest: str(a.help) for a in sub._choices_actions}  # noqa: SLF001
    )
    return parser


def _sections(helps: dict[str, str]) -> str:
    """The commands grouped by what they are for, each with its one-line help."""
    width = max(map(len, helps)) + 2
    blocks = []
    for title, names in SECTIONS:
        lines = [f"  {name:<{width}}{helps[name]}" for name in names]
        blocks.append(f"{title}:\n" + "\n".join(lines))
    return "\n\n".join(blocks)


@contextlib.contextmanager
def _stdout_to_stderr() -> Iterator[None]:
    """Send stdout to stderr, fd 1 too: what libraries print stays out of the JSON."""
    sys.stdout.flush()
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def main(argv: list[str] | None = None) -> int:
    """Entry point of `autofit`."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv:  # plain `autofit`: what it does and how to use it
        _parser().print_help()
        return 0
    _Parser.json_errors = "--json" in argv
    args = _parser().parse_args(argv)
    try:
        with _stdout_to_stderr() if args.json else contextlib.nullcontext():
            out = _run(args)
    except (control.ControlError, LookupError, OSError, ValueError) as e:
        if args.json:
            print(json.dumps({"error": str(e)}))
        else:
            print(f"autofit {args.command}: {e}", file=sys.stderr)
        return 1
    if args.json and args.command == "wait":
        # Read in the background, again on every return: the trimmed form of
        # `wait_for_session`. The sidebar reads `status --json` in full.
        print(control.compact_json(control.trim_status(out, fixed=False)))
    elif args.json:
        print(json.dumps(out, indent=2, default=str))
    else:
        print(_render(args.command, out))
    # A failed check of an endpoint fails the command, for scripts.
    failed = args.command == "configure" and out.get("ok") is False
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
