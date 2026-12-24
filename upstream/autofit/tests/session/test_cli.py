"""The `autofit` session commands: arguments, JSON and text output, exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from session_helpers import churn_csv, fake_env

from autofit.session.cli import main


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for key, value in fake_env(tmp_path).items():
        monkeypatch.setenv(key, value)
    return tmp_path / "sessions"


def test__main__start_wait_status_results__json_and_text(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = churn_csv(tmp_path / "churn.csv")
    common = ["--session-root", str(root)]

    assert main(["start", str(csv), "--target", "churn"] + common
                + ["--max-iterations", "2", "--json"]) == 0  # fmt: skip
    started = json.loads(capsys.readouterr().out)
    assert (
        main(
            ["wait", "-s", started["session_id"], "--timeout", "120", "--every", "0"]
            + common
        )
        == 0
    )
    waited = capsys.readouterr().out
    assert main(["wait", "-s", started["session_id"], "--json"] + common) == 0
    waited_json = capsys.readouterr().out
    assert main(["status", "-s", started["session_id"], "--json"] + common) == 0
    status = json.loads(capsys.readouterr().out)
    assert main(["results", "--json"] + common) == 0
    results = json.loads(capsys.readouterr().out)
    assert main(["sessions"] + common) == 0
    listed = capsys.readouterr().out

    assert started["state"] == "fitting"
    assert f"Session {started['session_id']}: fitted, round 1" in waited
    assert "baseline" in waited and "Done: the budget is used up" in waited
    # `wait --json` is trimmed; `status --json` keeps every key (sidebar).
    assert waited_json.count("\n") == 1 and "setup" not in json.loads(waited_json)
    assert status["setup"] and all("error" in e for e in status["recent"])
    assert results["model_path"] and results["report"]
    assert started["session_id"] in listed


def test__main__stop_without_a_fit__exit_code_1_and_message(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["stop", "--session-root", str(root)])

    assert code == 1
    assert "autofit stop: no sessions under" in capsys.readouterr().err


def test__import__cli__loads_without_the_autofit_loop() -> None:
    # `autofit status` runs every few seconds under the Claude Code mod, and
    # `autofit doctor` at every session start and on `/af doctor`: neither may pay
    # for pandas, scikit-learn and the TabPFN client.
    import subprocess
    import sys

    code = (
        "import sys, autofit.session.cli\n"
        "from autofit.session import control\n"
        "control.check_setup()\n"
        "print('autofit.core' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert out.stdout.strip() == "False", out.stderr


def test__main__json_while_a_library_prints__stdout_is_only_the_json(
    root: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    import os

    from autofit.session import control

    def noisy(*args: object, **kwargs: object) -> dict:
        print("[Autofit] loading the model")
        os.write(1, b"raw noise\n")
        return {"session_id": "ab12cd", "text": "done"}

    monkeypatch.setattr(control, "results", noisy)

    assert main(["results", "--json", "--session-root", str(root)]) == 0
    out, err = capfd.readouterr()

    assert json.loads(out) == {"session_id": "ab12cd", "text": "done"}
    assert "loading the model" in err and "raw noise" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["continue", "-n", "0"],
        ["budget", "-1"],
        ["start", "x.csv", "--target", "y", "--max-iterations", "0"],
        ["start", "x.csv", "--target", "y", "--metric", "auc"],
        ["approve", "--via", "email"],
    ],
)
def test__main__bad_option_values__refused_by_the_parser(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(argv)

    assert exit_info.value.code == 2


def test__parser__every_command_and_option__has_help() -> None:
    from autofit.session.cli import _parser

    parser = _parser()
    commands = parser._subparsers._group_actions[0]  # noqa: SLF001

    assert parser.description
    missing = [
        f"{name} {action.dest}"
        for name, sub in commands.choices.items()
        for action in sub._actions  # noqa: SLF001
        if action.dest != "help" and not action.help
    ]
    assert missing == []
    assert all(choice.help for choice in commands._choices_actions)  # noqa: SLF001


@pytest.mark.parametrize(
    ("command", "out", "expected"),
    [
        (
            "steer",
            {"session_id": "ab", "text": "Saved as a note."},
            "Saved as a note.",
        ),
        (
            "results",
            {
                "session_id": "ab",
                "metric": "roc_auc",
                "baseline_score": 0.8,
                "best": None,
                "ensemble_score": None,
                "experiments_done": 1,
            },
            "1 experiment.",
        ),
    ],
)
def test__render__command_result__a_sentence_without_a_session_header(
    command: str, out: dict, expected: str
) -> None:
    from autofit.session.cli import _render

    text = _render(command, out)

    assert expected in text and "(?)" not in text and "Session ab" not in text


def test__render__doctor__a_passing_check_with_a_tip_shows_it() -> None:
    from autofit.session.cli import _render

    out = {
        "ok": True,
        "text": "Autofit is ready.",
        "checks": [
            {
                "name": "tabpfn_token",
                "ok": True,
                "detail": "TABPFN_TOKEN refused: Autofit uses your sign-in",
                "fix": None,
                "tip": "Remove TABPFN_TOKEN.",
            },
            {"name": "uv", "ok": True, "detail": "uv 0.11", "fix": None},
        ],
    }

    assert _render("doctor", out) == (
        "tip TABPFN_TOKEN refused: Autofit uses your sign-in\n"
        "    Remove TABPFN_TOKEN.\n"
        "ok  uv 0.11\n"
        "\n"
        "Autofit is ready. The tip rows are suggestions."
    )


def test__render__doctor__only_an_optional_agent_failed__ready_with_a_tip() -> None:
    from autofit.session.cli import _render

    out = {
        "ok": True,
        "text": "Autofit is ready.",
        "checks": [
            {"name": "uv", "ok": True, "detail": "uv 0.11", "fix": None},
            {
                "name": "codex_login",
                "ok": False,
                "detail": "Codex is not signed in",
                "fix": "Run `codex login`.",
                "optional": True,
            },
        ],
    }

    assert _render("doctor", out).endswith(
        "tip Codex is not signed in\n"
        "    Run `codex login`.\n"
        "\n"
        "Autofit is ready. The tip rows are suggestions."
    )


@pytest.mark.parametrize(("unlabeled", "said"), [(3, True), (0, False)])
def test__render__score__rows_without_a_target_said_when_there_are_any(
    unlabeled: int, said: bool
) -> None:
    from autofit.session.cli import _render
    from autofit.session.control import _score_text

    out = {
        "session_id": "ab",
        "metric": "roc_auc",
        "rows": 97,
        "unlabeled_rows": unlabeled,
        "autofit": 0.9,
        "tabpfn": 0.8,
    }

    text = _render("score", {**out, "text": _score_text(out, "test.csv")})

    assert "test.csv, 97 rows, roc_auc (higher is better)" in text
    assert ("Left out 3 rows without a target." in text) is said
    assert ("Left out" in text) is said


def test__main__control_error__message_without_a_class_name(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["pause", "--session-root", str(root)])

    err = capsys.readouterr().err
    assert code == 1 and err.startswith("autofit pause: no sessions under")
    assert "Error:" not in err


def test__main__usage_error_with_json__error_as_json_on_stdout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["budget", "zero", "--json"])

    out = capsys.readouterr().out
    assert exit_info.value.code == 2
    assert json.loads(out)["error"].startswith("autofit budget: argument")


@pytest.mark.parametrize("via", ["command", "rule"])
def test__parser__decision_via__command_and_rule_accepted(via: str) -> None:
    from autofit.session.cli import _parser

    assert _parser().parse_args(["approve", "--via", via]).via == via


def test__render__recap__each_text_once_and_pending_ones_marked() -> None:
    from autofit.session.cli import _render

    out = {
        "session_id": "ab",
        "state": "fitted",
        "phase": "done",
        "stop_reason": "stop",
        "round": 1,
        "target": "churn",
        "data": "c.csv",
        "metric": None,
        "baseline_score": None,
        "best": None,
        "ensemble_score": None,
        "budget": {"done": 0, "max_iterations": 6},
        "context": None,
        "steers": ["tenure is in months", "tenure is in months", "try buckets"],
        "notes_for_next_round": ["tenure is in months", "later only"],
        "approval": False,
        "decisions": [],
        "last_error": None,
        "next": "Done.",
    }

    text = _render("recap", out)

    assert text.count("tenure is in months") == 1
    assert "The user said: tenure is in months (kept for the next round)" in text
    assert "The user said: try buckets\n" in text
    assert "Note for the next round: later only" in text
    assert "None:" not in text and "(-)" not in text


@pytest.mark.parametrize(
    ("asked", "legend"),
    [
        (False, "   * a new best when it ran\n"),
        (True, "   * a new best when it ran · u you asked for it\n"),
    ],
)
def test__render__status_table__a_legend_for_the_marks_shown(
    asked: bool, legend: str
) -> None:
    from autofit.session.cli import _render

    row = {"name": "x", "status": "success", "score": 0.9, "setup": False}
    out = {
        "session_id": "ab",
        "state": "fitted",
        "phase": "done",
        "round": 1,
        "stop_reason": None,
        "experiments_done": 2,
        "max_iterations": 2,
        "best": None,
        "control": {},
        "experiments": [
            {**row, "number": 1, "new_best": True, "requested_by_user": False},
            {**row, "number": 2, "new_best": False, "requested_by_user": asked},
        ],
        "next": "Done.",
    }

    text = _render("status", out)

    assert text.endswith(f"{legend}Done.")


def test__render__status_table__no_legend_without_marks() -> None:
    from autofit.session.cli import _render

    out = {
        "session_id": "ab",
        "state": "fitted",
        "phase": "done",
        "round": 1,
        "stop_reason": None,
        "experiments_done": 1,
        "max_iterations": 1,
        "best": None,
        "control": {},
        "experiments": [
            {"number": 1, "name": "x", "status": "error", "score": None}
            | {"setup": False, "new_best": False, "requested_by_user": False}
        ],
        "next": "Done.",
    }

    assert "a new best" not in _render("status", out)


def test__render__wait__the_answers_and_experiments_it_returns_are_shown() -> None:
    from autofit.session.cli import _render

    out = {
        "session_id": "ab",
        "state": "fitting",
        "phase": "agent",
        "round": 1,
        "stop_reason": None,
        "experiments_done": 1,
        "max_iterations": 5,
        "best": None,
        "control": {},
        "answers": [{"text": "try buckets", "reply": "Running it next."}],
        "user_experiments": [
            {"name": "user_buckets", "status": "success", "score": 0.91},
            {"name": "user_ratio", "status": "error", "score": None},
        ],
        "next": "Waiting.",
    }

    text = _render("wait", out)

    assert "New answer to 'try buckets': Running it next." in text
    assert "Your experiment user_buckets ran: 0.9100" in text
    assert "Your experiment user_ratio ran: error" in text


def test__start__cv_options__into_the_fit_config() -> None:
    from autofit.session.cli import _fit_config, _parser

    args = _parser().parse_args(
        ["start", "x.csv", "--target", "y", "--cv-folds", "5", "--cv-repeats", "auto"]
    )
    single = _parser().parse_args(["start", "x.csv", "--target", "y", "--single-fold"])

    assert _fit_config(args) == {"n_splits": 5, "n_repeats": "auto"}
    assert _fit_config(single) == {"single_fold": True}
    with pytest.raises(SystemExit):
        _parser().parse_args(["start", "x.csv", "--target", "y", "--cv-folds", "1"])


def test__continue__model_and_effort__to_control_continue(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.session import control

    seen: dict = {}

    def continue_fit(ref: object, iterations: object, **kwargs: object) -> dict:
        seen.update(kwargs)
        return {"session_id": "abc123", "text": "Round 2 started."}

    monkeypatch.setattr(control, "continue_fit", continue_fit)

    code = main(["continue", "--model", "fable", "--effort", "xhigh", "--json"])

    assert code == 0
    assert (seen["model"], seen["effort"]) == ("fable", "xhigh")
    with pytest.raises(SystemExit):
        main(["continue", "--effort", "extreme"])


def test__start__drop_twice__both_columns_to_control_start(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autofit.session import control

    seen: dict = {}

    def start(data: str, **kwargs: object) -> dict:
        seen.update(kwargs)
        return {"session_id": "abc123", "text": "Started."}

    monkeypatch.setattr(control, "start", start)

    code = main(
        ["start", "x.csv", "--target", "y", "--drop", "a", "--drop", "b", "--json"]
    )

    assert code == 0
    assert seen["drop_columns"] == ["a", "b"]


def test__main__no_command__full_help_with_every_command_by_section(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from autofit.session.cli import SECTIONS, _parser

    code = main([])

    out = capsys.readouterr().out
    commands = _parser()._subparsers._group_actions[0].choices  # noqa: SLF001
    listed = [name for _, names in SECTIONS for name in names]
    assert code == 0 and "A run, start to end:" in out
    assert sorted(listed) == sorted(commands)  # each command in one section
    assert all(f"{title}:" in out for title, _ in SECTIONS)
    assert all(f"\n  {name} " in out for name in commands)


@pytest.mark.parametrize("by_plugin", [True, False])
def test__main__doctor_json_not_ready__exit_0_and_every_check(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    by_plugin: bool,
) -> None:
    # The Claude Code mod reads the checks off a run that exits 0, ready or not.
    # The plugin marks its runs (hooks/autofit.sh); `autofit` in a shell is not.
    monkeypatch.delenv("TABPFN_TOKEN")
    if by_plugin:
        monkeypatch.setenv("AUTOFIT_VIA_PLUGIN", "1")

    code = main(["doctor", "--json", "--session-root", str(root)])

    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["ok"] is False
    shape = {"name", "ok", "detail", "fix"}
    # `tip` on a check that passes but is worth a change, `cause` on a failed
    # token check: the mod's line under the prompt reads it; `optional` on an
    # agent besides the default.
    assert all(
        shape <= set(c) <= shape | {"tip", "cause", "optional"} for c in out["checks"]
    )
    token = next(c for c in out["checks"] if c["name"] == "tabpfn_token")
    assert token["ok"] is False and token["cause"] == "no_token"
    assert ("/af login" in token["fix"]) is by_plugin
    assert ("export TABPFN_TOKEN=<" in token["fix"]) is not by_plugin
    assert "restart Claude Code" not in token["fix"]


@pytest.mark.parametrize(
    ("left", "line"),
    [
        (
            (2_400_000, "daily", "2026-12-01 00:00:00 UTC"),
            "TabPFN tokens left: 2,400,000 of the daily limit, resets 2026-12-01",
        ),
        ((None, None, None), "TabPFN tokens left: no limit on this account"),
        (None, "TabPFN tokens left: unknown (the API could not tell)"),
    ],
)
def test__main__doctor_tokens__what_the_tabpfn_account_has_left(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    left: tuple | None,
    line: str,
) -> None:
    from autofit.core import usage

    monkeypatch.setattr(
        usage, "tokens_left", lambda: usage.TokensLeft(*left) if left else None
    )

    main(["doctor", "--session-root", str(root)])
    plain = capsys.readouterr().out
    main(["doctor", "--tokens", "--session-root", str(root)])
    asked = capsys.readouterr().out

    assert "TabPFN tokens left" not in plain  # the start's check stays fast
    assert line in asked


def test__start__report_model__none_asks_no_model() -> None:
    from autofit.session.cli import _fit_config, _parser

    def config(*extra: str) -> dict:
        return _fit_config(
            _parser().parse_args(["start", "x.csv", "--target", "y", *extra])
        )

    assert "report_model" not in config()
    assert config("--report-model", "none")["report_model"] is None
    assert config("--report-model", "claude-haiku-5-5")["report_model"] == (
        "claude-haiku-5-5"
    )


def test__table__start_predict_and_score__by_name_to_control(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autofit.session import control

    seen: dict = {}

    def called(name: str) -> object:
        def run(*args: object, **kwargs: object) -> dict:
            seen[name] = kwargs["tables"]
            if name == "start":
                seen["keys"] = kwargs["table_keys"]
            return {"session_id": "abc123", "text": "Done."}

        return run

    for name in ("start", "predict", "score"):
        monkeypatch.setattr(control, name, called(name))
    tables = ["--table", "orders=o.csv", "--table", "events=e.csv"]
    keys = ["--table-key", "orders=customer_id"]

    codes = [
        main(["start", "x.csv", "--target", "y", *tables, *keys, "--json"]),
        main(["predict", "-s", "abc123", "new.csv", *tables, "--json"]),
        main(["score", "-s", "abc123", "test.csv", "--json"]),
        main(["start", "x.csv", "--target", "y", *tables, *tables[:2]]),
    ]

    assert codes[:3] == [0, 0, 0] and codes[3] != 0
    assert seen["start"] == {"orders": "o.csv", "events": "e.csv"}
    assert seen["keys"] == {"orders": "customer_id"}
    assert seen["predict"] == {"orders": "o.csv", "events": "e.csv"}
    assert seen["score"] is None
    assert "--table orders given more than once" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["start", "x.csv", "--target", "y", "--table", "orders.csv"])
    with pytest.raises(SystemExit):
        main(["start", "x.csv", "--target", "y", "--table-key", "customer_id"])
    assert main(["start", "x.csv", "--target", "y", *keys, *keys]) != 0
    assert "--table-key orders given more than once" in capsys.readouterr().err


def test__experiment__predict_one_score_several__to_control(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autofit.session import control

    seen: dict = {}

    def run(*args: object, **kwargs: object) -> dict:
        seen.update(kwargs)
        return {"session_id": "abc123", "text": "the table"}

    monkeypatch.setattr(control, "predict", run)
    monkeypatch.setattr(control, "score", run)

    main(["predict", "-s", "abc123", "new.csv", "--experiment", "7"])
    main(["score", "-s", "abc123", "t.csv", "--experiment", "7", "--experiment", "9"])

    assert seen["experiment"] == "7" and seen["experiments"] == ["7", "9"]
    assert capsys.readouterr().out.splitlines()[-1] == "the table"
    assert main(["predict", "new.csv", "--experiment", "7", "--experiment", "9"]) != 0
    assert "--experiment" in capsys.readouterr().err


def test__single__on_and_off__to_control_ensemble_and_shown_in_status(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autofit.session import control
    from autofit.session.cli import _render

    seen: list[dict] = []

    def ensemble(ref: object, **kwargs: object) -> dict:
        seen.append(kwargs)
        return {"session_id": "abc123", "text": "Final model: the best alone."}

    monkeypatch.setattr(control, "ensemble", ensemble)
    status = {
        "session_id": "ab",
        "state": "fitted",
        "phase": "done",
        "round": 1,
        "stop_reason": None,
        "experiments_done": 2,
        "max_iterations": 2,
        "best": None,
        "control": {"ensemble": {"pin": [], "exclude": [], "single": True}},
        "next": "Done.",
    }

    assert main(["single", "on", "--json"]) == 0
    assert main(["single", "off", "--via", "command", "--json"]) == 0
    assert [(s["single"], s["via"]) for s in seen] == [
        (True, "cli"),
        (False, "command"),
    ]
    assert "final model: the best experiment alone" in _render("status", status)
    with pytest.raises(SystemExit):
        main(["single", "maybe"])


def test__main__quote__the_tables_tokens_on_all_folds_and_on_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import pandas as pd

    from autofit.core import usage

    monkeypatch.setattr(usage, "_fold_quote", lambda rows, columns, n: 1_000 * n)
    monkeypatch.setattr(
        usage,
        "tokens_left",
        lambda: usage.TokensLeft(50_000, "daily", None, 100_000),
    )
    csv = tmp_path / "t.csv"
    pd.DataFrame({"id": range(16), "a": 1, "y": 0}).to_csv(csv, index=False)

    main(["quote", str(csv), "--target", "y", "--drop", "id", "--cv-repeats", "2"])
    out = capsys.readouterr().out

    assert "16 rows, 1 column, 8 folds, 2 times." in out
    assert "about 32,000 TabPFN tokens on 8 folds, 2 times, about 2,000 on one" in out
    assert "One fold is recommended: a budget of 20 fits on it in what is" in out
