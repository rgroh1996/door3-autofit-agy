"""The live QA's scripts and specs (`qa/`), without Claude, TabPFN or a network."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

QA = Path(__file__).resolve().parents[1] / "qa"
SCENARIOS = sorted((QA / "scenarios").glob("*.md"))


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"qa_{name}", QA / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = _load("prepare")
report = _load("report")
kaggle = _load("kaggle")
KAGGLE = {
    f"kaggle-{k}": prepare.kaggle_spec(k, c, 40)
    for k, c in prepare.competitions().items()
}


# The scenarios


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test__scenario__frontmatter__has_the_fields_prepare_reads(path: Path) -> None:
    meta = prepare.frontmatter(path.read_text(), path.name)

    assert set(meta) == {"dataset", "files", "minutes"}
    assert int(meta["minutes"]) > 0
    assert isinstance(meta["files"], list)
    if meta["files"]:
        assert meta["dataset"] in json.loads((QA / "datasets.json").read_text())


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test__scenario__ids__unique_and_named_after_the_scenario(path: Path) -> None:
    ids = report.spec_ids(path.read_text())

    every = ids["expect"] + ids["record"]
    assert ids["expect"], "a scenario needs Expect IDs"
    assert len(every) == len(set(every))
    assert all(i.startswith(f"{path.stem}.") for i in every)


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test__scenario__text__drives_no_terminal_tool(path: Path) -> None:
    text = path.read_text()

    assert not re.search(r"\b(tmux|rex|herdr)\b|qa/(prompt|key|read|wait)\.sh", text)


# fetch.py


def test__fetch__generated_dataset__same_files_every_time_and_the_churn_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pandas as pd

    fetch = _load("fetch")
    monkeypatch.setenv("AUTOFIT_QA_HOME", str(tmp_path))
    spec = json.loads((QA / "datasets.json").read_text())["churn-orders"]
    meta = prepare.frontmatter(
        (QA / "scenarios" / "multitable.md").read_text(), "multitable.md"
    )

    folder = fetch.fetch("churn-orders", spec)
    first = {p.name: p.read_bytes() for p in folder.glob("*.csv")}
    fetch.fetch("churn-orders", spec)
    again = {p.name: p.read_bytes() for p in folder.glob("*.csv")}

    assert first == again and set(meta["files"]) == set(first)
    customers = pd.concat(
        pd.read_csv(folder / f) for f in ("customers.csv", "customers_holdout.csv")
    )
    orders = pd.read_csv(folder / "orders.csv")
    later = set(orders.loc[orders["order_date"] > "2026-06-30", "customer_id"])
    assert set(customers.loc[customers["churned"] == 0, "customer_id"]) == later
    for name in ("support-tickets.csv", "orders_new.csv", "support-tickets_new.csv"):
        table = pd.read_csv(folder / name)
        assert table.filter(like="_date").max().max() <= "2026-06-30", name


# prepare.py


@pytest.mark.parametrize("name", KAGGLE)
def test__kaggle_spec__rendered__frontmatter_and_kaggle_ids(name: str) -> None:
    spec = KAGGLE[name]
    meta = prepare.frontmatter(spec, name)
    ids = report.spec_ids(spec)

    assert "$" not in spec
    assert meta["dataset"] == name and meta["files"] == []
    every = ids["expect"] + ids["record"]
    assert len(every) == len(set(every))
    assert all(i.startswith("kaggle.") for i in every)


def test__kaggle_spec__optional_keys__only_where_an_entry_has_them() -> None:
    comps = prepare.competitions()
    optional = {"tables", "folds", "checks", "records", "predict_rows"}
    for key, comp in comps.items():
        spec = KAGGLE[f"kaggle-{key}"]
        if not optional & comp.keys():
            assert "kaggle.tables" not in spec and "For how the rows relate" not in spec
    assert "pick the option for rows ordered in time" in KAGGLE["kaggle-rossmann"]
    assert "keeps each `product_uid` together" in KAGGLE["kaggle-home-depot"]
    assert "It may also pass `store_id_relation`" in KAGGLE["kaggle-recruit-restaurant"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"folds": {"kind": "grouped", "column": "x"}}, "folds.kind"),
        ({"folds": {"kind": "time", "column": "d", "holdout": "h"}}, "single_fold"),
        ({"check": {}}, "unknown keys check"),
    ],
)
def test__kaggle_spec__entry_it_would_render_wrongly__refused(
    change: dict, message: str
) -> None:
    comp = {**prepare.competitions()["otto"], **change}
    with pytest.raises(SystemExit, match=message):
        prepare.kaggle_spec("otto", comp, 40)


@pytest.mark.parametrize("key", prepare.competitions())
def test__kaggle_notes__each_competition__task_first_and_no_links(key: str) -> None:
    lines = (prepare.KAGGLE_NOTES / f"{key}.md").read_text().splitlines()

    bullets = [line for line in lines if line.startswith("- ")]
    assert bullets[0].startswith("- **Task:**")
    assert all(line.startswith(("# ", "- ")) for line in lines if line)
    assert not any("http" in line for line in lines)


def test__resolve__smoke_and_full__the_files() -> None:
    assert prepare.resolve(["smoke"], 40) == {
        "smoke": (QA / "scenarios" / "smoke.md").read_text()
    }
    assert list(prepare.resolve(["full", "smoke"], 40)) == [p.stem for p in SCENARIOS]


def test__resolve__kaggle__every_competition_and_one_by_key() -> None:
    assert prepare.resolve(["kaggle"], 40) == KAGGLE
    assert prepare.resolve(["kaggle-otto"], 40) == {
        "kaggle-otto": KAGGLE["kaggle-otto"]
    }
    assert "`budget.done` 5," in prepare.resolve(["kaggle-otto"], 5)["kaggle-otto"]


def test__kaggle_spec__qwk__checks_the_cut_points_and_whole_grades() -> None:
    spec = KAGGLE["kaggle-prudential"]

    assert "the metric is `qwk` on the task `regression`, with the cut points" in spec
    assert "`setup.postprocess` says cut points between the grades" in spec
    assert "holding a whole-number grade, one of the training target's" in spec


def test__resolve__md_path__taken_as_is(tmp_path: Path) -> None:
    spec = tmp_path / "adhoc.md"
    spec.write_text("---\n---\n")

    assert prepare.resolve([str(spec)], 40) == {"adhoc": "---\n---\n"}


def test__resolve__another_spec_under_a_taken_name__refused(tmp_path: Path) -> None:
    spec = tmp_path / "smoke.md"
    spec.write_text("---\n---\n")

    with pytest.raises(SystemExit, match="two different scenarios are named 'smoke'"):
        prepare.resolve(["smoke", str(spec)], 40)


def test__resolve__unknown_name__exits_with_the_known_ones() -> None:
    with pytest.raises(SystemExit, match="smoke"):
        prepare.resolve(["nope"], 40)


def test__launch_script__run__clean_environment_and_this_checkouts_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "claude").write_text(
        '#!/bin/sh\npwd\nenv | grep -E "^(CLAUDE|AUTOFIT|VIRTUAL_ENV)" | sort\n'
        'printf "%s\\n" "$@"\n'
    )
    (bin_dir / "claude").chmod(0o755)
    other = tmp_path / "plugins" / "data" / "autofit-x" / "bin"
    monkeypatch.setenv("PATH", f"{other}:{bin_dir}:/usr/bin:/bin")
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    folder = tmp_path / "it's a folder"
    (folder / prepare.PROJECT).mkdir(parents=True)
    script = folder / "claude-under-test.sh"
    script.write_text(prepare.launch_script(folder, "default", False))
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "CLAUDECODE": "1",
        "CLAUDE_CODE_SESSION_ID": "orchestrator",
        "CLAUDE_CODE_MESSAGING_TOKEN": "secret",
        "CLAUDE_CONFIG_DIR": "/config",
        "VIRTUAL_ENV": "/venv",
    }

    out = subprocess.run(
        ["sh", str(script)], env=env, capture_output=True, text=True, check=True
    ).stdout.splitlines()

    assert str(other) not in script.read_text()
    # The Claude under test starts in its working folder, apart from the harness.
    assert out[0] == str(folder / prepare.PROJECT)
    assert [line for line in out if "=" in line] == [
        f"AUTOFIT_SESSION_ROOT={folder / 'sessions'}",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY=1",
        "CLAUDE_CODE_DISABLE_CLAUDE_MDS=1",
        "CLAUDE_CONFIG_DIR=/config",
    ]
    args = out[out.index("--plugin-dir") :]
    assert args[1] == str(prepare.PACKAGE)
    assert args[args.index("--permission-mode") + 1] == "default"
    assert args[args.index("--setting-sources") + 1] == "project,local"
    assert json.loads(args[args.index("--settings") + 1]) == {"tui": "fullscreen"}


@pytest.fixture
def qa_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("AUTOFIT_QA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AUTOFIT_TOKEN_FILE", str(tmp_path / "no-token"))
    monkeypatch.setenv("TABPFN_TOKEN", "t")
    monkeypatch.delenv("AUTOFIT_QA_ALLOW_BYPASS", raising=False)
    return tmp_path / "home"


def _prepare(monkeypatch: pytest.MonkeyPatch, *args: str) -> dict:
    monkeypatch.setattr(sys, "argv", ["prepare.py", *args])
    prepare.main()
    (run,) = (Path(os.environ["AUTOFIT_QA_HOME"]) / "runs").iterdir()
    return json.loads((run / "run.json").read_text())


def test__main__scenario_without_files__run_folder_and_run_json(
    qa_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = _prepare(monkeypatch, "continue", "fullscreen", "--driver", "tmux 3.8")

    assert info["run_id"].endswith("-tmux")
    assert info["driver"] == "tmux 3.8"
    assert info["permissions"] == "auto"
    assert len(info["warnings"]) == 1  # the token is only in TABPFN_TOKEN
    assert (info["layout"], info["columns"], info["rows"]) == ("fullscreen", 144, 40)
    scenarios = info["scenarios"]
    assert list(scenarios) == ["continue", "fullscreen"]
    folder = Path(scenarios["continue"]["folder"])
    assert (folder / "scenario.md").read_text() == (
        QA / "scenarios" / "continue.md"
    ).read_text()
    assert (folder / "claude-under-test.sh").exists()
    assert (folder / "sessions").is_dir() and (folder / "screens").is_dir()
    # The working folder starts empty: no harness file for the Claude under test.
    assert list((folder / prepare.PROJECT).iterdir()) == []


@pytest.fixture
def kaggle_notes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty folder in place of `qa/kaggle/notes`."""
    folder = tmp_path / "notes"
    folder.mkdir()
    monkeypatch.setattr(prepare, "KAGGLE_NOTES", folder)
    return folder


def _kaggle_cache(
    key: str, notes: Path, *, leaderboard: bool = True, brief: bool = True
) -> None:
    """A built private leaderboard and written notes for competition `key`."""
    if leaderboard:
        path = kaggle.leaderboard_path(prepare.competitions()[key]["slug"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Rank,TeamName,Score\n")
    if brief:
        (notes / f"{key}.md").write_text("# notes\n")


def test__main__kaggle__notes_copied_and_hashed(
    qa_home: Path, kaggle_notes: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _kaggle_cache("amazon-access", kaggle_notes)

    info = _prepare(monkeypatch, "kaggle-amazon-access", "continue")

    assert info["kaggle_budget"] == 40
    kaggle_run = info["scenarios"]["kaggle-amazon-access"]
    folder = Path(kaggle_run["folder"])
    assert [p.name for p in (folder / prepare.PROJECT).iterdir()] == [prepare.NOTES]
    assert (folder / prepare.PROJECT / prepare.NOTES).read_text() == "# notes\n"
    assert kaggle_run["notes_sha256"] == hashlib.sha256(b"# notes\n").hexdigest()
    script = (folder / "claude-under-test.sh").read_text().splitlines()
    (export,) = [line for line in script if line.startswith("export PATH=")]
    path = shlex.split(export)[1].removeprefix("PATH=")
    assert path.split(os.pathsep)[0] == str(prepare.KAGGLE / "bin")
    other = Path(info["scenarios"]["continue"]["folder"]) / "claude-under-test.sh"
    assert str(prepare.KAGGLE / "bin") not in other.read_text()
    assert "notes_sha256" not in info["scenarios"]["continue"]


@pytest.mark.parametrize(
    ("built", "error"),
    [
        ({"leaderboard": False}, "kaggle.py leaderboards"),
        ({"brief": False}, "no notes for otto"),
    ],
)
def test__main__kaggle_without_its_leaderboard_or_notes__refused(
    qa_home: Path,
    kaggle_notes: Path,
    monkeypatch: pytest.MonkeyPatch,
    built: dict,
    error: str,
) -> None:
    _kaggle_cache("otto", kaggle_notes, **built)
    monkeypatch.setattr(sys, "argv", ["prepare.py", "kaggle-otto"])

    with pytest.raises(SystemExit, match=error):
        prepare.main()
    assert not (qa_home / "runs").exists()


def test__main__bypass_without_the_opt_in__refused(
    qa_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["prepare.py", "continue", "--permissions", "bypass"]
    )

    with pytest.raises(SystemExit, match="AUTOFIT_QA_ALLOW_BYPASS"):
        prepare.main()
    assert not qa_home.exists()


def test__main__scenario_with_a_layout__refused(
    qa_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec = tmp_path / "adhoc.md"
    spec.write_text(
        "---\ndataset: openml-1\nfiles: []\nlayout: default\nminutes: 5\n---\n"
    )
    monkeypatch.setattr(sys, "argv", ["prepare.py", str(spec)])

    with pytest.raises(SystemExit, match="remove `layout:`"):
        prepare.main()


def test__main__no_token_anywhere__refused(
    qa_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TABPFN_TOKEN")
    monkeypatch.setattr(sys, "argv", ["prepare.py", "continue"])

    with pytest.raises(SystemExit, match="no TabPFN token"):
        prepare.main()


# report.py

SPEC = """---
dataset: openml-1
files: []
minutes: 5
---
# A

## Expect

- **`a.one`**: the first.
- **`a.two`**: the second,
  on two lines.

## Record

- **`a.score`**: a score.
"""


def _scenario(
    run: Path, checks: dict[str, str], *, spec: str = SPEC, **result: object
) -> Path:
    folder = run / "a"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scenario.md").write_text(spec)
    body = {
        "scenario": "a",
        "llm_cost_usd": 0.25,
        "checks": [{"id": i, "result": r, "evidence": "x"} for i, r in checks.items()],
        "record": {"a.score": 0.9},
    }
    (folder / "result.json").write_text(json.dumps(body | result))
    info = {
        "run_id": run.name,
        "commit": "abc",
        "driver": "rex 1",
        "permissions": "auto",
        "layout": "fullscreen",
        "columns": 144,
        "rows": 40,
        "warnings": [],
        "scenarios": {"a": {}},
    }
    (run / "run.json").write_text(json.dumps(info))
    return folder


def test__problems__complete_result__none(tmp_path: Path) -> None:
    folder = _scenario(tmp_path / "r1", {"a.one": "pass", "a.two": "fail"})

    assert report.problems(folder) == ([], [])


def test__problems__broken_result__each_problem_named(tmp_path: Path) -> None:
    folder = _scenario(
        tmp_path / "r1",
        {"a.one": "PASS", "a.zero": "pass"},
        llm_cost_usd={"A": 0.1},
        record={"a.other": 1},
    )

    errors, warnings = report.problems(folder)

    assert errors == [
        f"check a.one: result 'PASS' is not one of {report.RESULTS}",
        "check a.zero is not an Expect ID of the spec",
        "check a.two is not recorded",
        "llm_cost_usd must be one number, not {'A': 0.1}",
        "record a.other is not a Record ID",
    ]
    assert warnings == ["record a.score has no value"]


def test__check__broken_result__exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    folder = _scenario(tmp_path / "r1", {"a.one": "pass"})

    with pytest.raises(SystemExit) as exit_info:
        report.check(folder)

    assert exit_info.value.code == 1
    assert "error: check a.two is not recorded" in capsys.readouterr().out


def test__report__missing_check__not_recorded_and_counted(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "20261124-100000"
    _scenario(run, {"a.one": "pass"}, llm_cost_usd={"A": 0.1})

    text = report.report(run, None).read_text()

    assert "## a: 1/2 passed · 1 not recorded" in text
    assert "| `a.two` | not recorded |" in text
    assert "check a.two is not recorded" in text
    assert "Autofit agent $0.00 in all" in text  # a non-number cost is not added


def test__report__check_gone_since_the_last_run__listed_as_a_change(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    _scenario(runs / "20261124-100000", {"a.one": "pass", "a.two": "pass"})
    run = runs / "20261124-110000"
    _scenario(run, {"a.one": "pass"}, record={"a.score": 0.95})

    text = report.report(run, None).read_text()

    assert "Compared with 20261124-100000: same setup" in text
    assert "- `a.two`: pass → not recorded" in text
    assert "`a.one`" not in text.split("Compared with")[1]
    assert "- `a.score`: 0.95 (was 0.9)" in text


def test__report__against_another_run__setup_and_spec_changes_named(
    tmp_path: Path,
) -> None:
    theirs = tmp_path / "shared" / "20991231-000000"
    _scenario(theirs, {"a.one": "fail", "a.two": "pass"}, pane="220x60")
    info = json.loads((theirs / "run.json").read_text())
    info["driver"] = "tmux 3.8"
    info["layout"] = "default"
    (theirs / "run.json").write_text(json.dumps(info))
    run = tmp_path / "runs" / "20261124-110000"
    spec = SPEC.replace("## Record", "- **`a.three`**: the third.\n\n## Record")
    _scenario(
        run,
        {"a.one": "pass", "a.two": "pass", "a.three": "pass"},
        spec=spec,
        pane="138x95",
    )

    text = report.report(run, theirs).read_text()

    assert "Compared with 20991231-000000:" in text
    assert "driver tmux 3.8 → rex 1" in text
    assert "layout default → fullscreen" in text
    assert "pane 220x60 → 138x95" in text
    assert "the spec changed (added a.three)" in text
    assert "- `a.one`: fail → pass" in text
    assert "- `a.three`: absent → pass" in text


def test__report__older_run_with_layout_per_scenario__same_layout_not_a_change(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    older = runs / "20261124-100000"
    _scenario(older, {"a.one": "pass", "a.two": "pass"})
    info = json.loads((older / "run.json").read_text())
    for key in ("layout", "columns", "rows"):
        del info[key]
    info["scenarios"]["a"] = {"layout": "fullscreen", "columns": 144}
    (older / "run.json").write_text(json.dumps(info))
    run = runs / "20261124-110000"
    _scenario(run, {"a.one": "pass", "a.two": "pass"})

    text = report.report(run, None).read_text()

    assert "Compared with 20261124-100000: same setup" in text


def test__report__dataset_changed__a_spec_change(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _scenario(runs / "20261124-100000", {"a.one": "pass", "a.two": "pass"})
    run = runs / "20261124-110000"
    spec = SPEC.replace("openml-1", "openml-2")
    _scenario(run, {"a.one": "pass", "a.two": "pass"}, spec=spec)

    text = report.report(run, None).read_text()

    assert "the spec changed" in text


def test__report__only_the_minutes_changed__not_a_spec_change(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    _scenario(runs / "20261124-100000", {"a.one": "pass", "a.two": "pass"})
    run = runs / "20261124-110000"
    spec = SPEC.replace("minutes: 5", "minutes: 10")
    _scenario(run, {"a.one": "pass", "a.two": "pass"}, spec=spec)

    text = report.report(run, None).read_text()

    assert "Compared with 20261124-100000: same setup" in text


def test__report__no_result__said_and_no_crash(tmp_path: Path) -> None:
    run = tmp_path / "20261124-100000"
    _scenario(run, {})
    (run / "a" / "result.json").unlink()

    assert "## a: no result.json" in report.report(run, None).read_text()


def _csv(path: Path, header: str, *lines: str) -> None:
    path.write_text("\n".join([header, *lines]) + "\n")


def test__scores__lower_is_better_ranks_and_earlier_ones_by_description(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "run" / "kaggle-allstate"
    folder.mkdir(parents=True)
    (folder.parent / "run.json").write_text(
        json.dumps({"started": "2026-11-30T12:00:00+00:00", "kaggle_budget": 10})
    )

    def sub(ref: str, date: str, description: str, private: float) -> dict:
        return {
            "ref": ref,
            "date": date,
            "description": description,
            "status": "COMPLETE",
            "public": private,
            "private": private,
        }

    monkeypatch.setattr(
        kaggle,
        "submissions",
        lambda slug: [
            sub("3", "2026-11-30 12:40:00", "Autofit d76b37", 1100.0),
            sub("2", "2026-11-20 08:00:00", "", 1135.0),
            sub("1", "2026-11-19 08:00:00", "TabPFN 20261119-080000", 1140.0),
        ],
    )
    monkeypatch.setattr(kaggle, "public_leaderboard", lambda slug: [1105.0, 1200.0])
    monkeypatch.setattr(kaggle, "private_leaderboard", lambda slug: [1105.0, 1200.0])

    result = kaggle.scores(folder)

    # MAE: a lower score places higher.
    assert result["submission"]["private_rank"] == {"rank": 1, "teams": 2}
    assert result["earlier"]["submission 2"]["private_rank"]["rank"] == 2
    assert set(result["earlier"]) == {"submission 2", "TabPFN"}


def test__build_leaderboards__private_scores_of_ranked_teams_only(
    qa_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kaggle, "competitions", lambda: {"x": {"slug": "Comp-X"}})
    meta = qa_home / "data" / "kaggle" / "meta-kaggle"
    meta.mkdir(parents=True)
    _csv(meta / "Competitions.csv", "Id,Slug", "7,comp-x", "8,other")
    _csv(
        meta / "Teams.csv",
        "Id,CompetitionId,TeamName,PrivateLeaderboardSubmissionId,IsBenchmark,"
        "PrivateLeaderboardRank",
        "1,7,second,101,False,2",
        "2,7,first,102,False,1",
        "3,7,benchmark,103,True,3",
        "4,7,unranked,104,False,",
        "5,8,elsewhere,105,False,1",
    )
    _csv(
        meta / "Submissions.csv",
        "Id,TeamId,PrivateScoreFullPrecision",
        "100,1,0.99",
        "101,1,0.80",
        "102,2,0.90",
        "103,3,0.50",
        "104,4,0.70",
        "105,5,0.95",
    )

    kaggle.build_leaderboards()

    path = kaggle.leaderboard_path("Comp-X")
    assert [f.name for f in path.parent.iterdir()] == ["Comp-X.csv"]
    assert path.read_text().splitlines() == [
        "Rank,TeamName,Score",
        "1,first,0.9",
        "2,second,0.8",
    ]
    assert not meta.exists()


def _kaggle_json(
    run: Path, key: str, private: float, rank: int, budget: int = 40
) -> Path:
    folder = run / f"kaggle-{key}"
    folder.mkdir(parents=True)
    sub = {
        "date": "2026-11-26 11:30:00.5",
        "private": private,
        "public": private,
        "private_rank": {"rank": rank, "teams": 200},
        "public_rank": {"rank": rank, "teams": 200},
    }
    reference = {
        "date": "2026-11-01 10:00:00",
        "private": 0.4,
        "private_rank": {"rank": 150, "teams": 200},
    }
    body = {
        "metric": "roc_auc",
        "higher_is_better": True,
        "budget": budget,
        "submission": sub,
        "earlier": {"plain TabPFN-4": reference} if key == "otto" else {},
    }
    (folder / "kaggle.json").write_text(json.dumps(body))
    return folder


def test__benchmark__newest_scored_run_of_the_budget_per_competition(
    qa_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = qa_home / "runs"
    _kaggle_json(runs / "20261125-100000", "otto", 0.5, 100)
    otto = _kaggle_json(runs / "20261126-100000", "otto", 0.6, 50)
    _kaggle_json(runs / "20261125-100000", "amazon-access", 0.9, 10)
    _kaggle_json(runs / "20261128-100000", "otto", 0.1, 190, budget=5)
    unscored = runs / "20261127-100000" / "kaggle-otto"
    unscored.mkdir(parents=True)
    (unscored / "kaggle.json").write_text(
        json.dumps({"budget": 40, "submission": None})
    )
    record = {
        "kaggle.baseline-cv": 0.8,
        "kaggle.best-cv": "0.85 (012 counts)",
        "kaggle.final-cv": "0.86, final ensemble of 3",
    }
    (otto / "result.json").write_text(
        json.dumps({"llm_cost_usd": 2.345, "record": record})
    )
    # The Claude under test's transcripts: a resumed one starts later.
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    transcripts = kaggle.transcript_dir(otto / prepare.PROJECT)
    transcripts.mkdir(parents=True)
    for name, ts in (("a", "2026-11-26T10:00:00.1Z"), ("b", "2026-11-26T11:00:00Z")):
        lines = [{"type": "mode"}, {"type": "user", "timestamp": ts}]
        (transcripts / f"{name}.jsonl").write_text(
            "".join(json.dumps(line) + "\n" for line in lines)
        )
    (otto / prepare.PROJECT).mkdir(parents=True)

    entries = kaggle.benchmark(runs, 40)
    text = kaggle.write_benchmark(entries, 40).read_text()

    assert [(e["competition"], e["run"], e["private_top_pct"]) for e in entries] == [
        ("amazon-access", "20261125-100000", 5.0),
        ("otto", "20261126-100000", 25.0),
    ]
    assert (
        "| otto | roc_auc ↑ | 0.8 | 0.85 | 0.86 | 0.6 | 0.6 | 50/200 | 25.0"
        " | 0.4 | 150/200 | 75.0 | 2.35 | 90 | 20261126-100000 |" in text
    )
    assert (
        "| amazon-access | roc_auc ↑ | – | – | – | 0.9 | 0.9 | 10/200 | 5.0"
        " | – | – | – | – | – | 20261125-100000 |" in text
    )
    every = len(kaggle.competitions())
    assert f"Mean private top %: Autofit 15.0 over 2 of {every} competitions." in text
    assert (
        "On the 1 with a TabPFN-4 submission: mean private top % Autofit 25.0,"
        " TabPFN-4 75.0; Autofit's private score is better on 1 and worse on 0." in text
    )
    assert "Autofit agent cost: 2.35 USD in all." in text
    assert (qa_home / "kaggle-benchmark-40.csv").exists()


@pytest.mark.parametrize(
    ("descriptions", "chosen"),
    [
        (
            ["Reference: plain TabPFN-4 (old)", "Reference: plain TabPFN-4, new"],
            "Reference: plain TabPFN-4, new",
        ),
        (
            [
                "TabPFN-4 tuned",
                "plain TabPFN-2.5",
                "plain TabPFN-4x",
                "plain TabPFN-4-mini",
            ],
            None,
        ),
    ],
)
def test__reference__the_newest_plain_tabpfn_4_submission(
    descriptions: list[str], chosen: str | None
) -> None:
    earlier = {d: {"date": f"2026-11-0{i + 1}"} for i, d in enumerate(descriptions)}

    found = kaggle.reference(earlier)

    assert (found[0] if found else None) == chosen


def test__write_sources__pages_then_solutions_first_then_votes(
    qa_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topics = [
        {"id": 1, "title": "Welcome", "votes": 50},
        {"id": 2, "title": "1st place solution", "votes": 10},
        {"id": 3, "title": "Solution files?", "votes": 0},
    ] + [{"id": 10 + i, "title": f"Tip {i}", "votes": 20 - i} for i in range(17)]
    post = {"votes": 9, "content": "<p>We used <a href='https://x.org'>counts</a>.</p>"}
    reply = {"votes": 2, "content": "<ul><li>nice&amp;clean</li></ul>"}

    def fake(*args: str) -> list[dict]:
        if args[:3] == ("competitions", "pages", "list"):
            return [{"name": "Evaluation", "content": "<p>AUC</p>"}]
        if args[:3] == ("competitions", "topics", "list"):
            return topics if args[4] == "1" else []
        return [post, reply]

    monkeypatch.setattr(kaggle, "kaggle_json", fake)

    text = kaggle.write_sources({"slug": "comp-x", "title": "Comp X"}).read_text()

    headings = [line for line in text.splitlines() if line.startswith("### ")]
    assert len(headings) == kaggle.TOPICS
    assert headings[:3] == [
        "### 1st place solution (10 votes)",
        "### Welcome (50 votes)",
        "### Tip 0 (20 votes)",
    ]
    assert "Solution files?" not in text
    assert "## Evaluation\n\nAUC" in text
    assert "We used counts (https://x.org)." in text
    assert "- nice&clean" in text


def test__report__notes_changed__a_setup_change(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for run, sha in (("20261124-100000", "a"), ("20261124-110000", "b")):
        _scenario(runs / run, {"a.one": "pass", "a.two": "pass"})
        info = json.loads((runs / run / "run.json").read_text())
        info["scenarios"]["a"] = {"notes_sha256": sha}
        (runs / run / "run.json").write_text(json.dumps(info))

    text = report.report(runs / "20261124-110000", None).read_text()

    assert "Compared with 20261124-100000: the competition notes changed" in text


def test__submissions__none_yet__empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kaggle, "kaggle", lambda *args: "No submissions found\n")

    assert kaggle.submissions("comp-x") == []


def test__build_sources__unknown_key__exits_with_the_known_ones() -> None:
    with pytest.raises(SystemExit, match="unknown nope; keys: .*otto"):
        kaggle.build_sources(["nope"])


def test__report__earlier_run_without_notes__no_notes_change(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _scenario(runs / "20261124-100000", {"a.one": "pass", "a.two": "pass"})
    run = runs / "20261124-110000"
    _scenario(run, {"a.one": "pass", "a.two": "pass"})
    info = json.loads((run / "run.json").read_text())
    info["scenarios"]["a"] = {"notes_sha256": "b"}
    (run / "run.json").write_text(json.dumps(info))

    text = report.report(run, None).read_text()

    assert "Compared with 20261124-100000: same setup" in text


def test__rank__ties_share_the_better_place() -> None:
    scores = [0.30, 0.35, 0.35, 0.40]

    assert kaggle.rank(0.35, scores, higher_is_better=False) == 2
    assert kaggle.rank(0.35, scores, higher_is_better=True) == 2
    assert kaggle.rank(0.50, scores, higher_is_better=True) == 1
    assert kaggle.rank(0.50, scores, higher_is_better=False) == 5


# screen.sh


@pytest.fixture
def fake_pane(tmp_path: Path) -> Path:
    """A pane whose screen is a file, and whose keys are appended to it."""
    screen = tmp_path / "screen.txt"
    screen.write_text("")
    (tmp_path / "pane").write_text(
        f"QA_READ='cat {screen}'\nQA_KEYS='sh -c \"echo key:\\$0 >> {screen}\"'\n"
    )
    return tmp_path


def _screen(folder: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["sh", str(QA / "screen.sh"), str(folder), *args],
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("screen", "state"),
    [
        ("", "starting"),
        ("Do you trust this folder?", "trust"),
        ("✻ Thinking… (esc to interrupt)", "working"),
        ("❯ 1. Yes\nEnter to select · ↑/↓ to navigate", "blocked"),
        ("Do you want to proceed?\n❯ 1. Yes", "blocked"),
        ("done.\n❯ ", "idle"),
    ],
)
def test__screen_state__screen__read_off_its_last_lines(
    fake_pane: Path, screen: str, state: str
) -> None:
    (fake_pane / "screen.txt").write_text(screen)

    assert _screen(fake_pane, "state").stdout.strip() == state


def test__screen_keys__screen_changes__each_key_sent_once(fake_pane: Path) -> None:
    result = _screen(fake_pane, "keys", "down", "enter")

    assert result.returncode == 0, result.stderr
    assert (fake_pane / "screen.txt").read_text() == "key:down\nkey:enter\n"


def test__screen_save__writes_the_screen_under_screens(fake_pane: Path) -> None:
    (fake_pane / "screen.txt").write_text("hello\n")

    result = _screen(fake_pane, "save", "1-start")

    assert (fake_pane / "screens" / "1-start.txt").read_text() == "hello\n"
    assert result.stdout.strip().endswith("screens/1-start.txt")


def test__screen__no_pane_file__exits_2(tmp_path: Path) -> None:
    result = _screen(tmp_path, "state")

    assert result.returncode == 2
    assert "no " in result.stderr and "/pane" in result.stderr


def test__screen__unreadable_pane__fails_instead_of_a_state(fake_pane: Path) -> None:
    (fake_pane / "pane").write_text("QA_READ='false'\n")

    result = _screen(fake_pane, "state")

    assert result.returncode != 0
    assert "cannot read the pane" in result.stderr


def test__screen_close__runs_qa_close(fake_pane: Path) -> None:
    closed = fake_pane / "closed"
    with (fake_pane / "pane").open("a") as f:
        f.write(f"QA_CLOSE='touch {closed}'\n")

    result = _screen(fake_pane, "close")

    assert result.returncode == 0, result.stderr
    assert closed.exists()


def test__screen_close__no_qa_close__exits_2(fake_pane: Path) -> None:
    result = _screen(fake_pane, "close")

    assert result.returncode == 2
    assert "no QA_CLOSE" in result.stderr


# autofit.sh


def test__autofit_sh__checkout_behind_a_symlink__same_install_as_the_launch(
    tmp_path: Path,
) -> None:
    link = tmp_path / "checkout"
    link.symlink_to(prepare.QA.parent)
    config = tmp_path / "config"
    data = config / "plugins" / "data" / "autofit-inline"
    # The install the Claude under test gets: keyed on `--plugin-dir`, which
    # prepare.py passes without symlinks.
    launched = subprocess.run(
        ["sh", "-c", 'root="$1" data="$2"; . "$1/hooks/install.sh"; echo "$venv"']
        + ["sh", str(prepare.PACKAGE), str(data)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    # `AUTOFIT=echo` stands in for the install's `autofit`; the trace shows which
    # install autofit.sh picked when run through the symlink.
    out = subprocess.run(
        ["sh", "-x", str(link / "qa" / "autofit.sh"), str(tmp_path), "sessions"],
        env={**os.environ, "CLAUDE_CONFIG_DIR": str(config), "AUTOFIT": "echo"},
        capture_output=True,
        text=True,
    )

    assert out.returncode == 0, out.stderr
    assert f"venv={launched}" in out.stderr


# watch.sh


def _watched_run(tmp_path: Path, statuses: dict[str, dict | None]) -> Path:
    """A run whose scenarios report these statuses; None: no session yet."""
    run = tmp_path / "run"
    for name, status in statuses.items():
        sessions = run / name / "sessions"
        sessions.mkdir(parents=True)
        if status is not None:
            (sessions / "abc123").mkdir()
            (run / name / "status.json").write_text(json.dumps(status))
    return run


def _watch(tmp_path: Path, run: Path, *args: str) -> subprocess.CompletedProcess:
    # Stands in for the install's `autofit`: the scenario's status.json.
    fake = tmp_path / "autofit"
    fake.write_text('#!/bin/sh\ncat "$AUTOFIT_SESSION_ROOT/../status.json"\n')
    fake.chmod(0o755)
    return subprocess.run(
        ["sh", str(QA / "watch.sh"), str(run), "--every", "1", *args],
        env={
            **os.environ,
            "AUTOFIT": str(fake),
            "CLAUDE_CONFIG_DIR": str(tmp_path / "config"),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )


def test__watch__returns_the_scenarios_that_need_their_driver(tmp_path: Path) -> None:
    fitting = {"phase": "agent", "pending": [], "paused": False, "control": {}}
    run = _watched_run(
        tmp_path,
        {
            "fitting": fitting,
            "ended": fitting | {"phase": "done"},
            "waiting": fitting | {"pending": [{"experiment": "004"}]},
            "limited": fitting
            | {"paused": True, "control": {"limit": {"kind": "agent"}}},
            "failed": fitting | {"phase": "idle", "last_error": "upload failed"},
            # The agent quit at its account's limit; the retrain still runs.
            "retraining": fitting | {"phase": "retrain", "last_error": "limit hit"},
            "finished": fitting | {"phase": "done"},
            "skipped": fitting | {"phase": "done"},
            "unstarted": None,
        },
    )
    (run / "finished" / "result.json").write_text("{}")

    out = _watch(tmp_path, run, "--skip", "skipped")

    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()[1:]
    assert sorted(line.split("\t", 1)[1] for line in lines) == [
        "agent\t1 pending",
        "agent\tpaused, limit agent",
        "done\tfit done",
        "idle\tfit idle, error: upload failed",
    ]
    assert all(line.startswith(str(run) + "/") for line in lines)


def test__watch__nothing_left_to_watch__exits_1(tmp_path: Path) -> None:
    run = _watched_run(tmp_path, {"a": {"phase": "done"}, "b": {"phase": "done"}})
    (run / "a" / "result.json").write_text("{}")

    out = _watch(tmp_path, run, "--skip", "b")

    assert out.returncode == 1
    assert "no fit left to watch" in out.stderr


def test__watch__no_status_readable__exits_2_instead_of_looping(tmp_path: Path) -> None:
    run = _watched_run(tmp_path, {"a": {"phase": "agent"}, "b": {"phase": "agent"}})
    for name in ("a", "b"):
        (run / name / "status.json").unlink()  # the fake `autofit` then fails

    out = _watch(tmp_path, run)

    assert out.returncode == 2
    assert "no status could be read" in out.stderr
