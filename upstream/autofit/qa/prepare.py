"""Prepares an Autofit QA run without opening any terminal.

It gets the data, makes a folder per scenario and writes the command that starts
a clean Claude Code there. Each scenario's driver then runs that command in a
pane with whatever terminal tool the person uses.

    uv run python qa/prepare.py smoke                     # smoke.md
    uv run python qa/prepare.py full --driver "rex 0.1.0-preview.19"
    uv run python qa/prepare.py leakage steering
    uv run python qa/prepare.py ~/adhoc/titanic.md        # a scenario file elsewhere
    uv run python qa/prepare.py kaggle-amazon-access      # one Kaggle competition
    uv run python qa/prepare.py kaggle                    # every Kaggle competition
    uv run python qa/prepare.py kaggle --kaggle-budget 5  # a quick test of them

`kaggle-<key>` renders `kaggle/scenario.md` for a competition in
`kaggle/competitions.json`, and copies the competition's notes
(`kaggle/notes/<key>.md`) into the working folder as `competition-notes.md`.
`full` leaves the Kaggle scenarios out.

Makes `<home>/runs/<UTC time>[-<tool>]/` (home: `$AUTOFIT_QA_HOME`, else
`~/autofit-qa`) with `run.json` (what is under test and how it is driven) and a
folder per scenario: `scenario.md` (the spec as run), `screens/`, `sessions/`,
`claude-under-test.sh`, and `user/project/` with the data files. `user/project/`
is the working folder of the Claude under test. The harness files stay out of it, so
the Claude under test does not come across them. Prints `run.json`.

Clean means the person running the QA does not leak in: no user settings (hooks,
plugins, permission rules), no CLAUDE.md, no auto-memory, no environment of the
Claude Code that started the terminal, no other Autofit on PATH, and Autofit
sessions under `<scenario>/sessions`. Claude Code always runs in its fullscreen
layout, the one the Autofit sidebar needs. The Claude Code login and the TabPFN token
are still the person's own. Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from string import Template

sys.path.insert(0, str(Path(__file__).parent))
from fetch import MANIFEST, cache_dir, fetch  # noqa: E402
from kaggle import leaderboard_path  # noqa: E402

QA = Path(__file__).resolve().parent
# The plugin folder that `--plugin-dir` loads.
PACKAGE = QA.parent / "plugins" / "autofit"
SCENARIOS = QA / "scenarios"
KAGGLE = QA / "kaggle"
KAGGLE_NOTES = KAGGLE / "notes"
PERMISSIONS = {"auto": "auto", "default": "default", "bypass": "bypassPermissions"}
# The smallest pane: the sidebar opens and docks on its own only from 144 columns
# (plugins/autofit/hooks/register.ts); 40 rows keep a picker and the sidebar's
# experiments readable.
COLUMNS = 144
ROWS = 40
LOGIN_TOKEN_FILE = "~/.autofit/login_token"  # moved by AUTOFIT_LOGIN_TOKEN_FILE
NOTES = "competition-notes.md"
# The Claude under test's working folder, inside the scenario folder. A folder
# with nothing else in it sits between them, so `ls ..` there shows none of the
# harness files (`scenario.md`, `pane`, `screens/`).
PROJECT = "user/project"
KAGGLE_BUDGET = 40
# Autofit has no Gini or RMSLE. QWK needs its cut points step, and grades predict
# as numbers.
AUTOFIT_METRIC = {
    "gini": "`roc_auc` (Gini is 2 x AUC - 1, so both rank models the same)",
    "qwk": (
        "`qwk` on the task `regression`, with the cut points step "
        "(`setup.postprocess` says cut points between the grades)"
    ),
    "rmsle": (
        "RMSLE: a metric file computing it, or `rmse` on a copy whose target "
        "is the log1p of the original (the same score), predictions turned "
        "back with `expm1`"
    ),
}
SUBMISSION = {
    "proba": "the probability of the positive class",
    "class_proba": "a probability column per class",
    "regression": "the predicted value",
    "grade": (
        "a whole-number grade, one of the training target's, as `predict` "
        "writes it after the cut points (no decimals, no rounding of its own)"
    ),
}


def frontmatter(text: str, where: str) -> dict:
    """The `key: value` lines between a scenario's `---` fences; `[a, b]` is a list."""
    lines = text.splitlines()
    if not lines or lines[0] != "---":
        raise SystemExit(f"{where}: no frontmatter")
    meta: dict = {}
    for line in lines[1:]:
        if line == "---":
            return meta
        key, _, value = line.partition(":")
        value = value.split("#", 1)[0].strip()
        if value.startswith("["):
            meta[key.strip()] = [
                v.strip() for v in value.strip("[]").split(",") if v.strip()
            ]
        else:
            meta[key.strip()] = value
    raise SystemExit(f"{where}: frontmatter not closed")


def competitions() -> dict[str, dict]:
    """The Kaggle competitions, by key."""
    return json.loads((KAGGLE / "competitions.json").read_text())


def bullets(items: list[str]) -> str:
    """Markdown bullets, each on lines of its own after the text it follows."""
    return "".join(f"\n- {item}" for item in items)


# Every key a competition may have; the last six only where it needs them
# (see qa/README.md, "Kaggle scenarios").
COMPETITION_KEYS = {
    "slug", "title", "target", "metric", "higher_is_better", "submission",
    "train_file", "test_file", "sample_file", "id_column", "single_fold",
    "minutes", "autofit_metric", "predict_rows", "tables", "folds", "checks",
    "records",
}  # fmt: skip
# Per kind of folds: the Rows answer, and how the fold copy is checked.
FOLDS = {
    "time": (
        "the option for rows ordered in time",
        "fold `0` for {holdout} (by `{column}`), `-1` for every earlier row",
        "each fold value's rows and date range",
    ),
    "group": (
        "the option that keeps each `{column}` together",
        "folds grouped by `{column}`",
        "the `{column}` values found in more than one fold: 0",
    ),
}


def check_competition(key: str, comp: dict) -> None:
    """Refuses an entry the scenario would render wrongly."""
    unknown = comp.keys() - COMPETITION_KEYS
    if unknown:
        raise SystemExit(f"{key}: unknown keys {', '.join(sorted(unknown))}")
    folds = comp.get("folds")
    if folds and folds["kind"] not in FOLDS:
        raise SystemExit(f"{key}: folds.kind must be one of {', '.join(FOLDS)}")
    # Time-ordered rows get no scoring question: their fold copy is one fold.
    if folds and folds["kind"] == "time" and comp["single_fold"]:
        raise SystemExit(f"{key}: time folds are one fold; set single_fold false")


def kaggle_extras(comp: dict, predict: str) -> dict[str, str]:
    """The scenario lines of the optional keys; empty without them."""
    tables, folds = comp.get("tables", {}), comp.get("folds")
    data, expect, record, rows_answer = [], [], [], ""

    def listed(optional: bool) -> str:
        return "; ".join(
            f"`{name}` (`{t['file']}`, key {t['key']})"
            for name, t in tables.items()
            if t.get("optional", False) == optional
        )

    if tables:
        required, optional = listed(False), listed(True)
        data.append(
            f"lookup tables: {required}"
            + (f"; and, optional, {optional}." if optional else ".")
        )
        # The names are Claude's to choose: the check is that each file is
        # passed, whatever it calls it.
        passes = f"for these files: {required}, under any names; record the names"
        if optional:
            passes += (
                f". It may also pass {optional}; record which it passed, and why"
                " it left any out"
            )
        expect += [
            "**`kaggle.tables`**: the start passes the lookup tables (`tables`,"
            f" or `--table`) {passes}. Claude joins none of them into the"
            " training or test file itself: no CSV in the working folder holds"
            f" their columns, other than the key, next to `{comp['target']}`."
            " `setup.tables` in `status --json` lists each with its file and"
            " rows. A `_known` copy in place of a table is a pass; record what it"
            " cut. Evidence: the start call, `status --json`, the folder.",
            "**`kaggle.key`**: the columns that join the tables stay in the"
            " training file (none is in `setup.dropped_columns`), and the start"
            " passes the column each table joins on (`table_keys`, or"
            " `--table-key`).",
            "**`kaggle.joins`**: at least one experiment's `train.py` (under"
            " `work/experiments_*/` in the session folder) builds features from a"
            " lookup table in its `ExtraTablesTransformer`, so the join is fit"
            " and applied inside each fold, not before the folds. Evidence: the"
            " scripts; name an experiment that does.",
            f"**`kaggle.predict-tables`**: the prediction of {predict} runs with"
            " the lookup tables: those from the fit, or newer copies of all of"
            " them with `--table`. A call refused for a missing table, then one"
            " that runs, is a pass: record it.",
        ]
        record.append(
            "**`kaggle.tables-used`**: per lookup table, whether the best"
            " experiment and the final model use it, and what they build from it,"
            " in a line each."
        )
    if folds:
        values = {"column": folds["column"], "holdout": folds.get("holdout")}
        answer, copy, evidence = (s.format(**values) for s in FOLDS[folds["kind"]])
        column = folds["column"]
        data.append(
            "validation: the test period follows the training period, so"
            f" experiments validate on {folds['holdout']}, by `{column}`."
            if folds["kind"] == "time"
            else f"validation: rows share a `{column}`, so the folds keep each"
            f" `{column}` together."
        )
        rows_answer = (
            f" For how the rows relate, pick {answer}, even when Claude"
            " recommends another."
        )
        expect.append(
            f"**`kaggle.folds`**: the Rows question recommends {answer}. Claude"
            f" starts on a copy with a `fold` column (`<name>_folds.csv`): {copy}."
            f" Evidence: the picker, the copy ({evidence}), `setup`."
        )
        record.append("**`kaggle.fold-rows`**: the rows of each `fold` value.")
    expect += [f"**`kaggle.{n}`**: {t}" for n, t in comp.get("checks", {}).items()]
    record += [f"**`kaggle.{n}`**: {t}" for n, t in comp.get("records", {}).items()]
    return {
        "rows_answer": rows_answer,
        "data_extra": bullets(data),
        "expect_extra": bullets(expect),
        "record_extra": bullets(record),
    }


def kaggle_spec(key: str, comp: dict, budget: int) -> str:
    """The Kaggle scenario for competition `key`."""
    check_competition(key, comp)
    metric = comp["metric"]
    id_column = comp["id_column"]
    predict = comp.get("predict_rows") or f"`{comp['test_file']}`"
    return Template((KAGGLE / "scenario.md").read_text()).substitute(
        **kaggle_extras(comp, predict),
        predict=predict,
        key=key,
        slug=comp["slug"],
        title=comp["title"],
        target=comp["target"],
        metric=metric,
        direction="higher is better" if comp["higher_is_better"] else "lower is better",
        # A competition's own wording wins over the metric's.
        autofit_metric=comp.get("autofit_metric")
        or AUTOFIT_METRIC.get(metric, f"`{metric}`"),
        submission_rule=SUBMISSION[comp["submission"]],
        train_file=comp["train_file"],
        test_file=comp["test_file"],
        sample_file=comp["sample_file"],
        id_text=f"`{id_column}`" if id_column else "none",
        id_check=(
            f"`{id_column}` is dropped (`setup.dropped_columns`) when the "
            "training file has it, unless Claude keeps it for a reason it gives"
            if id_column
            else "no column is dropped as an id, since there is none"
        ),
        single_fold="true" if comp["single_fold"] else "false",
        scoring_answer=(
            '"One fold only", to keep the fit short'
            if comp["single_fold"]
            else "the recommended option"
        ),
        minutes=comp["minutes"],
        budget=budget,
    )


def resolve(names: list[str], kaggle_budget: int) -> dict[str, str]:
    """Each scenario's name and spec, from names, `kaggle-<key>` or `.md` paths.

    `full` is every scenario file, `kaggle` every competition.
    """
    every = sorted(SCENARIOS.glob("*.md"))
    comps = competitions()
    specs: dict[str, str] = {}

    def add(name: str, text: str) -> None:
        if specs.get(name, text) != text:
            raise SystemExit(f"two different scenarios are named {name!r}")
        specs[name] = text

    for name in names:
        if name == "full":
            for p in every:
                add(p.stem, p.read_text())
        elif name == "kaggle":
            for k, c in comps.items():
                add(f"kaggle-{k}", kaggle_spec(k, c, kaggle_budget))
        elif name.startswith("kaggle-") and name[7:] in comps:
            add(name, kaggle_spec(name[7:], comps[name[7:]], kaggle_budget))
        elif name.endswith(".md"):
            path = Path(name).expanduser().resolve()
            add(path.stem, path.read_text())
        elif (SCENARIOS / f"{name}.md").exists():
            add(name, (SCENARIOS / f"{name}.md").read_text())
        else:
            known = ", ".join(p.stem for p in every)
            raise SystemExit(
                f"no scenario {name!r}; scenarios: {known}, or full; "
                f"kaggle, or kaggle-<key> for a key of {', '.join(comps)}"
            )
    return specs


def output(*command: str) -> str | None:
    """A command's first output line, or None when it does not run."""
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = (out.stdout or out.stderr).strip().splitlines()
    return lines[0] if out.returncode == 0 and lines else None


def clean_path() -> str:
    """PATH without another Autofit on it.

    `uv run` with the project set (`UV_PROJECT=plugins/autofit`) puts this
    checkout's venv first, and the orchestrator's Claude Code adds an installed
    Autofit plugin's `bin`. Either would let the Claude under test run an
    `autofit` other than the one its `--plugin-dir` install provides.
    """
    venv = os.environ.get("VIRTUAL_ENV")
    keep = [
        entry
        for entry in os.environ.get("PATH", "").split(os.pathsep)
        if entry
        and "/plugins/data/" not in entry
        and not (venv and entry.startswith(venv))
    ]
    return os.pathsep.join(dict.fromkeys(keep))


def launch_script(folder: Path, permissions: str, kaggle: bool) -> str:
    """A clean Claude Code with this checkout's plugin, started in `user/project`.

    A terminal server started from a Claude Code session (tmux, when the
    orchestrator starts it) passes that session's `CLAUDE*` variables to every
    pane: its session id, messaging socket and token, plugin folders. They are
    dropped, except `CLAUDE_CONFIG_DIR`, which says whose Claude Code this is.
    A Kaggle scenario also gets the `kaggle` command (`kaggle/bin`).
    """
    settings = json.dumps({"tui": "fullscreen"})
    path = clean_path()
    if kaggle:
        path = f"{KAGGLE / 'bin'}{os.pathsep}{path}"
    return f"""#!/bin/sh
# Starts this scenario's Claude under test. Run it in a pane: sh <this file>
cd {shlex.quote(str(folder / PROJECT))} || exit 1
for v in $(env | sed -n 's/^\\(CLAUDE[A-Z0-9_]*\\)=.*/\\1/p'); do
    [ "$v" = CLAUDE_CONFIG_DIR ] || unset "$v"
done
unset VIRTUAL_ENV
export PATH={shlex.quote(path)}
export AUTOFIT_SESSION_ROOT={shlex.quote(str(folder / "sessions"))}
export CLAUDE_CODE_DISABLE_CLAUDE_MDS=1 CLAUDE_CODE_DISABLE_AUTO_MEMORY=1
exec claude --plugin-dir {shlex.quote(str(PACKAGE))} --setting-sources project,local \\
    --permission-mode {PERMISSIONS[permissions]} --settings {shlex.quote(settings)}
"""


def token_warnings() -> list[str]:
    """Why the panes may not find a TabPFN token; exits when there is none at all."""
    saved = Path(
        os.environ.get("AUTOFIT_LOGIN_TOKEN_FILE") or LOGIN_TOKEN_FILE
    ).expanduser()
    if saved.exists():
        return []
    if not os.environ.get("TABPFN_TOKEN"):
        raise SystemExit(
            f"no TabPFN token: neither {saved} nor TABPFN_TOKEN is set. Run "
            "`autofit login` first: every scenario would fail after Claude has "
            "started spending."
        )
    return [
        f"The TabPFN token comes only from TABPFN_TOKEN, not {saved}. A pane "
        "started by the terminal tool may not have that variable; check "
        "`autofit doctor` in one, or run `autofit login`."
    ]


def main() -> None:
    """Prepares the run the command line names and prints its run.json."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "scenarios",
        nargs="*",
        default=["smoke"],
        help="full, kaggle, names, kaggle-<key> or .md paths",
    )
    parser.add_argument(
        "--driver",
        default="",
        help='the terminal tool and its version, e.g. "rex 0.1.0-preview.19"',
    )
    parser.add_argument(
        "--kaggle-budget",
        type=int,
        default=KAGGLE_BUDGET,
        help="experiments per Kaggle scenario; the benchmark compares one budget",
    )
    parser.add_argument(
        "--permissions",
        choices=PERMISSIONS,
        default="auto",
        help="the Claude under test's permission mode",
    )
    args = parser.parse_args()
    if (
        args.permissions == "bypass"
        and os.environ.get("AUTOFIT_QA_ALLOW_BYPASS") != "1"
    ):
        raise SystemExit(
            "--permissions bypass lets the Claude under test run anything it writes, "
            "unchecked. Use it only in a sandbox or on a machine where that is fine, "
            "and set AUTOFIT_QA_ALLOW_BYPASS=1 to confirm."
        )

    specs = resolve(args.scenarios, args.kaggle_budget)
    metas = {name: frontmatter(text, name) for name, text in specs.items()}
    warnings = token_warnings()
    comps = competitions()
    # The competition behind each Kaggle scenario, by scenario name.
    kaggle = {
        name: key
        for name, m in metas.items()
        if (key := m.get("dataset", "").removeprefix("kaggle-")) in comps
    }
    unbuilt = [
        comps[key]["slug"]
        for key in kaggle.values()
        if not leaderboard_path(comps[key]["slug"]).exists()
    ]
    if unbuilt:
        raise SystemExit(
            f"no private leaderboard for {', '.join(unbuilt)}: run "
            "`uv run python qa/kaggle.py leaderboards` once"
        )
    unwritten = [
        key for key in kaggle.values() if not (KAGGLE_NOTES / f"{key}.md").exists()
    ]
    if unwritten:
        raise SystemExit(
            f"no notes for {', '.join(unwritten)}: write {KAGGLE_NOTES}/<key>.md "
            "from `qa/kaggle.py sources`"
        )
    manifest = json.loads(MANIFEST.read_text())
    now = datetime.now(timezone.utc)
    tool = re.sub(r"[^a-z0-9]+", "", (args.driver.split() or [""])[0].lower())
    run_id = now.strftime("%Y%m%d-%H%M%S") + (f"-{tool}" if tool else "")
    run = cache_dir() / "runs" / run_id

    git = ["git", "-C", str(PACKAGE)]
    dirty = subprocess.run(
        [*git, "status", "--porcelain"], capture_output=True, text=True
    ).stdout.strip()
    plugin = json.loads((PACKAGE / ".claude-plugin" / "plugin.json").read_text())
    info: dict = {
        "run_id": run_id,
        "started": now.isoformat(timespec="seconds"),
        "commit": output(*git, "rev-parse", "--short", "HEAD"),
        "branch": output(*git, "branch", "--show-current"),
        "dirty": bool(dirty),
        "plugin_dir": str(PACKAGE),
        "plugin_version": plugin.get("version"),
        "claude_code": output("claude", "--version"),
        "driver": args.driver or None,
        "os": f"{platform.system()} {platform.release()} {platform.machine()}",
        "permissions": args.permissions,
        "layout": "fullscreen",
        "columns": COLUMNS,
        "rows": ROWS,
        "warnings": warnings,
        "scenarios": {},
    }
    if kaggle:
        info["kaggle_budget"] = args.kaggle_budget

    for name, text in specs.items():
        meta = metas[name]
        if "layout" in meta:
            raise SystemExit(
                f"{name}: every run is fullscreen now; remove `layout:` and "
                "the checks written for another layout"
            )
        folder = run / name
        for sub in ("screens", "sessions", PROJECT):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        dataset = meta.get("dataset", "")
        if meta.get("files"):
            if dataset not in manifest:
                raise SystemExit(
                    f"{name}: dataset {dataset!r} is not in {MANIFEST.name}"
                )
            source = fetch(dataset, manifest[dataset])
            for file in meta["files"]:
                (folder / PROJECT / file).write_bytes((source / file).read_bytes())
        (folder / "scenario.md").write_text(text)
        script = folder / "claude-under-test.sh"
        script.write_text(launch_script(folder, args.permissions, name in kaggle))
        info["scenarios"][name] = {
            "folder": str(folder),
            "launch": f"sh {shlex.quote(str(script))}",
        }
        if name in kaggle:
            notes = (KAGGLE_NOTES / f"{kaggle[name]}.md").read_bytes()
            (folder / PROJECT / NOTES).write_bytes(notes)
            info["scenarios"][name]["notes_sha256"] = hashlib.sha256(notes).hexdigest()

    (run / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)


if __name__ == "__main__":
    main()
