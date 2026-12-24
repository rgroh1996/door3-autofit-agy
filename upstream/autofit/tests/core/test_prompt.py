"""Tests for autofit.core.prompt."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import autofit.core.prompt as prompt_module
from autofit.core.agent import loop_prompts
from autofit.core.models import MAX_FEATURES_PER_ESTIMATOR
from autofit.core.prompt import _PROGRAM_MD_TEMPLATE


def test__program_md__describes_write_flow_not_new_experiment() -> None:
    # The template must direct the agent to write a self-contained train.py
    # (no `new_experiment` scaffolding) and forbid `cd` and path args.
    assert "new_experiment" not in _PROGRAM_MD_TEMPLATE
    assert "do NOT `cd`" in _PROGRAM_MD_TEMPLATE
    assert "leaderboard.md" in _PROGRAM_MD_TEMPLATE
    assert "Do **not** pass `experiment_dir`" in _PROGRAM_MD_TEMPLATE


def test__guidance__shipped__has_no_text_embedding_section() -> None:
    # Autofit has no text embeddings, so the guidance has no section on them.
    text = (Path(prompt_module.__file__).parent / "guidance" / "tabpfn.md").read_text()
    assert "**Text/String features:**" not in text
    assert "TextEmbeddingTransformer" not in text and "embed_texts" not in text
    assert "## Tuning" in text


def test__setup_working_directory__text_task__baseline_has_no_text_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autofit.core.prompt as prompt

    monkeypatch.setattr(prompt, "evaluate", lambda *a, **k: {"metrics": {"score": 0.5}})
    monkeypatch.setattr(prompt, "get_model", lambda name, **kwargs: "sentinel-model")
    X = pd.DataFrame({"text": ["a", "b"], "num": [1, 2]})
    y = pd.Series([0, 1])
    prompt.setup_working_directory(tmp_path, X, y, task="classification")
    train_py = (tmp_path / "train.py").read_text()
    assert "TextEmbedderTransformer" not in train_py
    assert "TextEmbeddingTransformer" not in train_py
    assert '("model", get_model("tabpfn"))' in train_py


def test__setup_working_directory__extra_tables__train_py_loads_via_load_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Generated train.py must parse lookup CSVs with the canonical codec."""
    import autofit.core.prompt as prompt

    monkeypatch.setattr(prompt, "evaluate", lambda *a, **k: {"metrics": {"score": 0.5}})
    monkeypatch.setattr(prompt, "get_model", lambda name, **kwargs: "sentinel-model")
    X = pd.DataFrame({"id": [1, 2], "num": [1.0, 2.0]})
    y = pd.Series([0, 1])
    prompt.setup_working_directory(
        tmp_path,
        X,
        y,
        task="classification",
        extra_tables={"events": pd.DataFrame({"id": [1, 2], "n": [3, 4]})},
    )
    train_py = (tmp_path / "train.py").read_text()
    assert f'events = load_table("{tmp_path / "data" / "events.csv"}")' in train_py
    assert "read_csv" not in train_py

    from autofit.core import load_table

    events = load_table(str(tmp_path / "data" / "events.csv"))
    assert events["n"].tolist() == [3, 4]


def test__setup_working_directory__keyed_and_reference_tables__named_as_such(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autofit.core.prompt as prompt

    monkeypatch.setattr(prompt, "evaluate", lambda *a, **k: {"metrics": {"score": 0.5}})
    monkeypatch.setattr(prompt, "get_model", lambda name, **kwargs: "sentinel-model")
    X = pd.DataFrame({"customer": [1, 2], "age": [30, 40]})
    session_dir, _ = prompt.setup_working_directory(
        tmp_path,
        X,
        pd.Series([0, 1]),
        task="classification",
        extra_tables={
            "orders": pd.DataFrame({"customer": [1, 2], "n": [3, 4]}),
            "original": pd.DataFrame({"age": [30, 50], "left": [0, 1]}),
        },
        table_keys={"orders": "customer"},
    )

    train_py = (tmp_path / "train.py").read_text()
    program = (tmp_path / "program.md").read_text()
    assert 'join_keys = {"orders": "customer"}' in train_py
    assert "join_keys=join_keys" in train_py
    assert "- `orders` joins to the rows on `customer`." in program
    assert "- `original` has no key: reference rows" in program
    assert "join_keys=join_keys" in program
    locked = json.loads((Path(session_dir) / "_cv_config.json").read_text())
    assert locked["join_keys"] == {"orders": "customer"}


def test__check_table_keys__key_missing_or_table_unknown__refused() -> None:
    import autofit.core.prompt as prompt

    X = pd.DataFrame({"customer": [1]})
    tables = {"orders": pd.DataFrame({"customer": [1]})}

    prompt.check_table_keys(X, tables, {"orders": "customer"})
    prompt.check_table_keys(X, tables, None)
    with pytest.raises(ValueError, match="not a column of the main table"):
        prompt.check_table_keys(
            X.rename(columns={"customer": "c"}), tables, {"orders": "customer"}
        )
    with pytest.raises(ValueError, match="not a column of table 'orders'"):
        prompt.check_table_keys(
            X, {"orders": pd.DataFrame({"c": [1]})}, {"orders": "customer"}
        )
    with pytest.raises(ValueError, match="'events', which is not a lookup table"):
        prompt.check_table_keys(X, tables, {"events": "customer"})
    with pytest.raises(ValueError, match="no value in the table is one of the main"):
        prompt.check_table_keys(
            X, {"orders": pd.DataFrame({"customer": ["1"]})}, {"orders": "customer"}
        )
    with pytest.raises(ValueError, match="must map table names to columns"):
        prompt.check_table_keys(X, tables, ["customer"])


@pytest.mark.parametrize(
    ("datetime_columns", "expect_section"),
    [
        ({"train.csv": ["date"], "events": ["ts"]}, True),
        ({"train.csv": []}, False),
        (None, False),
    ],
)
def test__setup_working_directory__datetime_columns__render_program_md_section(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    datetime_columns: dict[str, list[str]] | None,
    expect_section: bool,
) -> None:
    import autofit.core.prompt as prompt

    monkeypatch.setattr(prompt, "evaluate", lambda *a, **k: {"metrics": {"score": 0.5}})
    monkeypatch.setattr(prompt, "get_model", lambda name, **kwargs: "sentinel-model")
    X = pd.DataFrame({"date": ["2021-01-01", "2021-02-01"], "num": [1, 2]})
    y = pd.Series([0, 1])
    prompt.setup_working_directory(
        tmp_path, X, y, task="classification", datetime_columns=datetime_columns
    )
    program_md = (tmp_path / "program.md").read_text()
    if expect_section:
        assert "## Datetime Columns" in program_md
        assert "- `train.csv`: `date`" in program_md
        assert "- `events`: `ts`" in program_md
    else:
        assert "## Datetime Columns" not in program_md


def test__setup_working_directory__text_pattern_line__no_embedding_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autofit.core.prompt as prompt

    monkeypatch.setattr(prompt, "evaluate", lambda *a, **k: {"metrics": {"score": 0.5}})
    monkeypatch.setattr(prompt, "get_model", lambda name, **kwargs: "sentinel-model")
    X = pd.DataFrame({"text": ["a", "b"], "num": [1, 2]})
    y = pd.Series([0, 1])
    prompt.setup_working_directory(tmp_path, X, y, task="classification")
    program_md = (tmp_path / "program.md").read_text()
    assert "extract stats (length, word count)" in program_md
    assert "Text/String features section of guidance/tabpfn.md" not in program_md


def test__setup_working_directory__run_step__runs_via_relative_shim_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autofit.core.prompt as prompt

    monkeypatch.setattr(prompt, "evaluate", lambda *a, **k: {"metrics": {"score": 0.5}})
    monkeypatch.setattr(prompt, "get_model", lambda name, **kwargs: "sentinel-model")
    X = pd.DataFrame({"num": [1, 2, 3, 4]})
    y = pd.Series([0, 1, 0, 1])
    session_dir, _ = prompt.setup_working_directory(
        tmp_path, X, y, task="classification"
    )

    program_md = (tmp_path / "program.md").read_text()
    session_rel = Path(session_dir).name
    assert f"`python run.py {session_rel}/NNN_<name>/train.py`" in program_md
    assert "worker.py" not in program_md
    assert (tmp_path / "run.py").is_file()
    # Every path the agent types must be relative: a long absolute one comes
    # back with a segment dropped. The working directory is named once, as
    # context, and is the only absolute path left.
    assert program_md.count(str(tmp_path)) == 1
    assert session_dir not in program_md
    assert 'data_path="train.csv"' in (tmp_path / "train.py").read_text()
    # Which file to read after a run is said once, in the step the rest refers to.
    system, first = loop_prompts(str(tmp_path), 5)
    assert system.count("leaderboard.md") == 1 and "leaderboard.md" not in first
    assert f"4. Review results with `cat {session_rel}/leaderboard.md`" in system
    assert system.count("(step 4") == 2


def test__auto_categorical_columns__int_code_columns__detected() -> None:
    from autofit.core.prompt import _auto_categorical_columns

    X = pd.DataFrame(
        {
            "code": list(range(10)) * 4,  # int, 10 uniques -> marked
            # int code with NaNs is float in pandas -> still marked
            "nullable_code": ([float(i) for i in range(8)] + [None, None]) * 4,
            "flag": [0, 1] * 20,  # int, 2 uniques -> auto-detected already
            "id": list(range(40)),  # int, 40 uniques -> too many
            "value": [i + 0.5 for i in range(8)] * 5,  # non-integral float
            "fold": [i % 8 for i in range(40)],  # split column -> never a feature
        }
    )
    assert _auto_categorical_columns(X) == ["code", "nullable_code"]


def _capture_portfolio(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], list[dict]]:
    import autofit.core.prompt as prompt

    names: list[str] = []
    kwargs_seen: list[dict] = []

    def fake_evaluate(pipeline: object, **kwargs: object) -> dict:
        names.append(kwargs["experiment_name"])
        return {"status": "success", "metrics": {"score": 0.5}}

    def fake_get_model(name: str, **kwargs: object) -> str:
        kwargs_seen.append(kwargs)
        return "sentinel-model"

    monkeypatch.setattr(prompt, "evaluate", fake_evaluate)
    monkeypatch.setattr(prompt, "get_model", fake_get_model)
    return names, kwargs_seen


def test__setup_working_directory__portfolio__runs_configs_and_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autofit.core.prompt as prompt

    names, kwargs_seen = _capture_portfolio(monkeypatch)
    X = pd.DataFrame({"code": [1, 2, 3, 4, 5, 1, 2, 3], "num": [0.1] * 8})
    y = pd.Series([0, 1] * 4)
    prompt.setup_working_directory(tmp_path, X, y, task="classification")
    # Equal scores: no probe beats the baseline, so no adaptive combo runs.
    assert names == ["baseline", "portfolio_preprocess", "portfolio_autocat"]
    assert any(k.get("categorical_features") == ["code"] for k in kwargs_seen)
    program_md = (tmp_path / "program.md").read_text()
    assert "## Portfolio Experiments (already run)" in program_md
    assert "`002_portfolio_preprocess`" in program_md
    assert "your first is `004_<name>`" in program_md


def test__setup_working_directory__model_facts__come_from_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The next model version changes the facts in models.py only.
    import autofit.core.prompt as prompt

    _capture_portfolio(monkeypatch)
    monkeypatch.setattr(prompt, "MODEL_NAME", "TabPFN-9")
    monkeypatch.setattr(prompt, "N_ESTIMATORS", 8)
    monkeypatch.setattr(prompt, "MAX_FEATURES_PER_ESTIMATOR", 768)
    X = pd.DataFrame({"num": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]})
    y = pd.Series([float(i) for i in range(8)])
    prompt.setup_working_directory(tmp_path, X, y, task="regression", metric="rmse")

    program_md = (tmp_path / "program.md").read_text()
    assert "each estimator sees up to 768." in program_md
    assert "TabPFN-9's first two preprocessing pipelines" in program_md
    assert "4 estimators each" in program_md


def test__setup_working_directory__portfolio__each_run_has_its_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ast

    import autofit.core.prompt as prompt
    from autofit.session import control

    _, kwargs_seen = _capture_portfolio(monkeypatch)
    X = pd.DataFrame({"code": [1, 2, 3, 4, 5, 1, 2, 3], "num": [0.1] * 8})
    y = pd.Series([0, 1] * 4)
    prompt.setup_working_directory(tmp_path, X, y, task="classification")
    session = next(tmp_path.glob("experiments_*"))
    scripts = [
        session / d / "train.py"
        for d in ("002_portfolio_preprocess", "003_portfolio_autocat")
    ]

    for script, kwargs in zip(scripts, kwargs_seen[1:], strict=True):
        tree = ast.parse(script.read_text())
        call = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "get_model"
        )
        script_kwargs = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
        assert script_kwargs == {k: v for k, v in kwargs.items() if k != "random_state"}
        changes = control.changes(script)
        assert changes["against"] == "baseline"
        assert '-    ("model", get_model("tabpfn")),' in changes["diff"].splitlines()
    assert not (session / "001_baseline" / "train.py").exists()


def test__setup_working_directory__baseline_and_portfolio__fixed_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autofit.core.prompt as prompt

    names, kwargs_seen = _capture_portfolio(monkeypatch)
    X = pd.DataFrame({"code": [1, 2, 3, 4, 5, 1, 2, 3], "num": [0.1] * 8})
    y = pd.Series([0, 1] * 4)
    prompt.setup_working_directory(tmp_path, X, y, task="classification")
    assert names == ["baseline", "portfolio_preprocess", "portfolio_autocat"]
    assert [k["random_state"] for k in kwargs_seen] == [0, 2, 3]
    assert "random_state" not in (tmp_path / "train.py").read_text()


def test__setup_working_directory__no_code_columns__autocat_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autofit.core.prompt as prompt

    names, _ = _capture_portfolio(monkeypatch)
    X = pd.DataFrame({"num": [0.1, 0.2, 0.3, 0.4]})
    y = pd.Series([0, 1, 0, 1])
    prompt.setup_working_directory(tmp_path, X, y, task="classification")
    assert names == ["baseline", "portfolio_preprocess"]
    assert "your first is `003_<name>`" in (tmp_path / "program.md").read_text()


@pytest.mark.parametrize(
    ("use_portfolio", "max_iterations"),
    [(False, 20), (True, 5)],
)
def test__setup_working_directory__portfolio_disabled_or_tiny_budget__baseline_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_portfolio: bool,
    max_iterations: int,
) -> None:
    import autofit.core.prompt as prompt

    names, _ = _capture_portfolio(monkeypatch)
    X = pd.DataFrame({"code": [1, 2, 3, 4, 5, 1, 2, 3]})
    y = pd.Series([0, 1] * 4)
    prompt.setup_working_directory(
        tmp_path,
        X,
        y,
        task="classification",
        use_portfolio=use_portfolio,
        max_iterations=max_iterations,
    )
    assert names == ["baseline"]
    program_md = (tmp_path / "program.md").read_text()
    assert "## Portfolio Experiments" not in program_md
    assert "your first is `002_<name>`" in program_md


def test__setup_working_directory__stop_after_the_baseline__no_portfolio_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A stop (the user's, or a token limit) while the baseline runs.
    import autofit.core.prompt as prompt
    from autofit import hooks

    names, _ = _capture_portfolio(monkeypatch)
    X = pd.DataFrame({"code": [1, 2, 3, 4, 5, 1, 2, 3]})
    y = pd.Series([0, 1] * 4)
    hooks.send_command({"type": "stop"})
    try:
        prompt.setup_working_directory(tmp_path, X, y, task="classification")
    finally:
        hooks.reset()

    assert names == ["baseline"]


def test__setup_working_directory__budget_file__written_after_portfolio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A budget present during the baseline/portfolio runs would let
    # `_check_budget` abort setup mid-way under a tight budget.
    import autofit.core.prompt as prompt

    budget_seen: list[bool] = []

    def fake_evaluate(pipeline: object, **kwargs: object) -> dict:
        budget_seen.append((Path(kwargs["experiments_dir"]) / "_budget.json").exists())
        return {"status": "success", "metrics": {"score": 0.5}}

    monkeypatch.setattr(prompt, "evaluate", fake_evaluate)
    monkeypatch.setattr(prompt, "get_model", lambda name, **kwargs: "sentinel-model")
    X = pd.DataFrame({"code": [1, 2, 3, 4, 5, 1, 2, 3]})
    y = pd.Series([0, 1] * 4)
    session_dir, _ = prompt.setup_working_directory(
        tmp_path,
        X,
        y,
        task="classification",
    )
    assert budget_seen == [False] * 3  # baseline + 2 portfolio probes
    assert (Path(session_dir) / "_budget.json").exists()


def test__setup_working_directory__baseline_fails__no_portfolio_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The portfolio varies the baseline's model on the same table: after a
    # baseline that ran out of time, each run would wait out the same limit.
    import autofit.core.prompt as prompt

    ran: list[str] = []

    def fake_evaluate(pipeline: object, **kwargs: object) -> dict:
        ran.append(str(kwargs["experiment_name"]))
        return {"status": "error", "metrics": {"error": "_ExperimentTimeout"}}

    monkeypatch.setattr(prompt, "evaluate", fake_evaluate)
    monkeypatch.setattr(prompt, "get_model", lambda name, **kwargs: "sentinel-model")
    X = pd.DataFrame({"code": [1, 2, 3, 4, 5, 1, 2, 3]})
    y = pd.Series([0, 1] * 4)

    prompt.setup_working_directory(tmp_path, X, y, task="classification")

    assert ran == ["baseline"]


@pytest.mark.parametrize(
    ("stopped_in", "ran", "first"),
    [
        # The baseline finishes: the fit needs it.
        ("baseline", ["baseline"], "002"),
        # Dropped, unscored, and its number stays taken by its folder.
        ("portfolio_preprocess", ["baseline", "portfolio_preprocess"], "003"),
    ],
)
def test__setup_working_directory__stop__running_portfolio_run_dropped_rest_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stopped_in: str,
    ran: list[str],
    first: str,
) -> None:
    import autofit.core.prompt as prompt
    from autofit import hooks, steering

    names: list[str] = []
    running: list[list[str]] = []

    def fake_evaluate(pipeline: object, **kwargs: object) -> dict:
        names.append(str(kwargs["experiment_name"]))
        running.append([e["experiment"] for e in steering.running(tmp_path)])
        if kwargs["experiment_name"] == stopped_in:
            hooks.send_command({"type": "stop"})
            hooks.check_stop()  # what the wait for the folds does
        return {"status": "success", "metrics": {"score": 0.5}}

    monkeypatch.setattr(prompt, "evaluate", fake_evaluate)
    monkeypatch.setattr(prompt, "get_model", lambda name, **kwargs: "sentinel-model")
    X = pd.DataFrame({"code": [1, 2, 3, 4, 5, 1, 2, 3], "num": [0.1] * 8})
    y = pd.Series([0, 1] * 4)

    try:
        _, baseline_score = prompt.setup_working_directory(
            tmp_path, X, y, task="classification"
        )
    finally:
        hooks.reset()

    assert names == ran and baseline_score == 0.5
    # A portfolio run is marked running while it runs, so a stop can name it.
    assert running[1:] == [["002_portfolio_preprocess"]][: len(ran) - 1]
    assert steering.running(tmp_path) == []
    program_md = (tmp_path / "program.md").read_text()
    assert "## Portfolio Experiments (already run)" not in program_md
    assert f"your first is `{first}_<name>`" in program_md


def test__setup_working_directory__failed_portfolio_config__not_documented(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autofit.core.prompt as prompt

    def fake_evaluate(pipeline: object, **kwargs: object) -> dict:
        if kwargs["experiment_name"] == "portfolio_autocat":
            return {"status": "error", "metrics": {"error": "boom"}}
        return {"status": "success", "metrics": {"score": 0.5}}

    monkeypatch.setattr(prompt, "evaluate", fake_evaluate)
    monkeypatch.setattr(prompt, "get_model", lambda name, **kwargs: "sentinel-model")
    X = pd.DataFrame({"code": [1, 2, 3, 4, 5, 1, 2, 3]})
    y = pd.Series([0, 1] * 4)
    session_dir, _ = prompt.setup_working_directory(
        tmp_path, X, y, task="classification"
    )
    program_md = (tmp_path / "program.md").read_text()
    # The failed config occupies its number but is not sold as a known-good run.
    assert "portfolio_autocat" not in program_md
    assert "`002_portfolio_preprocess`" in program_md
    assert "your first is `004_<name>`" in program_md


@pytest.mark.parametrize("n_winners", [2, 1])
def test__setup_working_directory__portfolio_combo__runs_only_with_two_winners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_winners: int
) -> None:
    import autofit.core.prompt as prompt

    names: list[str] = []
    latest_kwargs: dict = {}
    # roc_auc (higher is better): both probes beat 0.5, or only one does.
    scores = {
        "baseline": 0.5,
        "portfolio_preprocess": 0.6,
        "portfolio_autocat": 0.55 if n_winners == 2 else 0.4,
        "portfolio_combo": 0.65,
    }

    def fake_evaluate(pipeline: object, **kwargs: object) -> dict:
        names.append(kwargs["experiment_name"])
        return {
            "status": "success",
            "metrics": {"score": scores[kwargs["experiment_name"]]},
        }

    def fake_get_model(name: str, **kwargs: object) -> str:
        latest_kwargs.clear()
        latest_kwargs.update(kwargs)
        return "sentinel-model"

    monkeypatch.setattr(prompt, "evaluate", fake_evaluate)
    monkeypatch.setattr(prompt, "get_model", fake_get_model)
    X = pd.DataFrame({"code": [1, 2, 3, 4, 5, 1, 2, 3]})
    y = pd.Series([0, 1] * 4)
    prompt.setup_working_directory(tmp_path, X, y, task="classification")
    program_md = (tmp_path / "program.md").read_text()
    if n_winners == 2:
        # The combo merges exactly the winning levers' kwargs.
        assert names[-1] == "portfolio_combo"
        assert "inference_config" in latest_kwargs
        assert latest_kwargs.get("categorical_features") == ["code"]
        assert latest_kwargs["random_state"] == 4
        assert "`004_portfolio_combo`" in program_md
        assert "your first is `005_<name>`" in program_md
    else:
        assert "portfolio_combo" not in names
        assert "your first is `004_<name>`" in program_md


def test__setup_working_directory__quote_in_target_and_metric__train_py_literals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ast

    import autofit.core.prompt as prompt

    _capture_portfolio(monkeypatch)
    X = pd.DataFrame({"num": [0.1, 0.2, 0.3, 0.4]})
    target = 'y"); import os; os.system("x'
    y = pd.Series([0, 1, 0, 1], name=target)
    prompt.setup_working_directory(
        tmp_path,
        X,
        y,
        target=target,
        task="classification",
        metric='roc_auc"',
        use_portfolio=False,
    )
    tree = ast.parse((tmp_path / "train.py").read_text())

    call = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "evaluate"
    )
    values = {k.arg: ast.literal_eval(k.value) for k in call.keywords if k.arg}
    assert values["target"] == target and values["metric"] == 'roc_auc"'
    assert not any(
        isinstance(n, ast.Import) and n.names[0].name == "os" for n in ast.walk(tree)
    )


def test__setup_working_directory__table_name_not_an_identifier__error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autofit.core.prompt as prompt

    _capture_portfolio(monkeypatch)
    X = pd.DataFrame({"id": [1, 2, 3, 4]})
    y = pd.Series([0, 1, 0, 1])

    with pytest.raises(ValueError, match="must be a Python identifier"):
        prompt.setup_working_directory(
            tmp_path,
            X,
            y,
            task="classification",
            extra_tables={"bad name": pd.DataFrame({"id": [1, 2]})},
        )


def test__setup_working_directory__context__program_points_to_the_signed_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autofit.core.prompt as prompt

    _capture_portfolio(monkeypatch)
    X = pd.DataFrame({"num": [0.1, 0.2, 0.3, 0.4]})
    y = pd.Series([0, 1, 0, 1])

    prompt.setup_working_directory(
        tmp_path, X, y, task="classification", context="Tenure is in months."
    )

    program_md = (tmp_path / "program.md").read_text()
    assert "comes as their message in your first prompt" in program_md
    assert "Read it before your first experiment" not in program_md
    assert (tmp_path / "context.md").read_text() == "Tenure is in months."


@pytest.mark.parametrize(
    "task, metric, probes",
    [
        ("classification", None, ["portfolio_preprocess"]),
        ("regression", "rmse", ["portfolio_preprocess", "portfolio_target_safepower"]),
    ],
)
def test__setup_working_directory__portfolio__v4_pipelines_spelled_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: str,
    metric: str | None,
    probes: list[str],
) -> None:
    # A field left out of a pipeline takes PreprocessorConfig's own default
    # (500 features, no sign flips), not TabPFN-4's; the target probe keeps one
    # transform so all four default pipelines still run.
    import autofit.core.prompt as prompt

    names, kwargs_seen = _capture_portfolio(monkeypatch)
    X = pd.DataFrame({"num": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]})
    y = (
        pd.Series([0, 1] * 4)
        if task == "classification"
        else pd.Series([float(i) for i in range(8)])
    )
    prompt.setup_working_directory(tmp_path, X, y, task=task, metric=metric)

    assert names == ["baseline", *probes]
    pipelines = kwargs_seen[1]["inference_config"]["PREPROCESS_TRANSFORMS"]
    assert [(p["name"], p["categorical_name"]) for p in pipelines] == [
        ("none", "ordinal"),
        ("safepower", "ordinal_shuffled"),
    ]
    for p in pipelines:
        assert set(p) == {
            "name", "categorical_name", "append_original", "differentiable",
            "global_transformer_name", "max_features_per_estimator",
            "max_onehot_cardinality", "random_sign_flip_numericals",
        }  # fmt: skip
        assert p["max_features_per_estimator"] == MAX_FEATURES_PER_ESTIMATOR
        assert p["random_sign_flip_numericals"] is True
    if task == "regression":
        target = kwargs_seen[2]["inference_config"]
        assert target == {"REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"]}


def test__setup_working_directory__program__the_model_is_the_last_step_unwrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autofit.core.prompt as prompt

    _capture_portfolio(monkeypatch)
    X = pd.DataFrame({"num": [0.1, 0.2, 0.3, 0.4]})
    y = pd.Series([0.5, 1.5, 0.7, 2.0])

    prompt.setup_working_directory(tmp_path, X, y, task="regression", metric="rmse")

    program_md = (tmp_path / "program.md").read_text()
    assert "no class\n  of your own around it" in program_md
    assert "REGRESSION_Y_PREPROCESS_TRANSFORMS" in program_md


@pytest.mark.parametrize("with_folds", [False, True])
def test__setup_working_directory__fold_column__no_fold_counts_in_train_py_or_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_folds: bool
) -> None:
    # A `fold` column sets the folds: train.py and the locked CV say so, not
    # `n_splits=8`, which evaluate() would ignore and a reader would believe.
    import json

    import autofit.core.prompt as prompt

    monkeypatch.setattr(prompt, "evaluate", lambda *a, **k: {"metrics": {"score": 0.5}})
    monkeypatch.setattr(prompt, "get_model", lambda name, **kwargs: "sentinel-model")
    X = pd.DataFrame({"num": [1, 2, 3, 4]})
    if with_folds:
        X["fold"] = [-1, -1, 0, 0]
    y = pd.Series([0.1, 0.2, 0.3, 0.4])

    session_dir, _ = prompt.setup_working_directory(
        tmp_path, X, y, task="regression", metric="rmse"
    )

    train_py = (tmp_path / "train.py").read_text()
    locked = json.loads((Path(session_dir) / "_cv_config.json").read_text())
    if with_folds:
        assert "n_splits" not in train_py and "n_repeats" not in train_py
        assert "`fold` column" in train_py
        assert locked == {
            "n_splits": None,
            "n_repeats": None,
            "single_fold": False,
            "random_state": None,
        }
    else:
        assert "n_splits=8" in train_py and "n_repeats=1" in train_py
        assert locked["n_splits"] == 8
    compile(train_py, "train.py", "exec")


def test__setup_working_directory__postprocess__in_train_py_budget_and_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import autofit.core.prompt as prompt

    calls: list[dict] = []
    monkeypatch.setattr(
        prompt,
        "evaluate",
        lambda *a, **k: calls.append(k) or {"metrics": {"score": 0.5}},
    )
    monkeypatch.setattr(prompt, "get_model", lambda name, **kwargs: "sentinel-model")
    X = pd.DataFrame({"a": range(16)})
    y = pd.Series([1, 2, 3, 4] * 4)

    session_dir, _ = prompt.setup_working_directory(
        tmp_path, X, y, task="regression", metric="qwk", postprocess="cut_points"
    )

    assert '    postprocess="cut_points",\n' in (tmp_path / "train.py").read_text()
    assert calls[0]["postprocess"] == "cut_points"
    budget = json.loads((Path(session_dir) / "_budget.json").read_text())
    assert budget["postprocess"] == "cut_points"
    program = (tmp_path / "program.md").read_text()
    assert "## Post-processing" in program
    assert "cut points between the grades" in program
    assert "do not round" in program
