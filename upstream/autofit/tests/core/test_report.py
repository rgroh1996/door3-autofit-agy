"""The session report: its facts, the checked text and the HTML page."""

import json
from pathlib import Path

import numpy as np
import pytest

from autofit.core.report import add_text, save_report
from autofit.core.report_facts import build_facts
from autofit.core.report_html import render_html, scores_chart
from autofit.core.report_text import check_text, numbers_in, write_text
from autofit.records import change_text

TEMPLATE = "from sklearn.pipeline import Pipeline\nmodel = make_model()\n"


def _session(tmp_path: Path, records: list[dict], **budget: object) -> Path:
    work = tmp_path / "work"
    session = work / "experiments_x"
    session.mkdir(parents=True)
    (work / "train.py").write_text(TEMPLATE)
    for r in records:
        d = session / r["name"]
        d.mkdir()
        script = r.pop("script", None)
        if script is not None:
            (d / "train.py").write_text(script)
        r["dir"] = str(d)
    (session / "experiments.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )
    (session / "_budget.json").write_text(json.dumps(budget))
    (session / "_cv_config.json").write_text(
        json.dumps({"n_splits": 5, "n_repeats": 1})
    )
    return session


def _ok(name: str, score: float, description: str, **extra: object) -> dict:
    return {
        "name": name,
        "status": "success",
        "metrics": {"score": score},
        "description": description,
        "timestamp": "2026-11-24T10:00:00+00:00",
        **extra,
    }


def _churn(tmp_path: Path) -> Path:
    return _session(
        tmp_path,
        [
            _ok("001_baseline", 0.80, "Baseline, no preprocessing", script=TEMPLATE),
            _ok(
                "002_ratio",
                0.82,
                "Adds a | ratio",
                script=TEMPLATE + "X['ratio'] = X.a / X.b\n",
            ),
            {
                "name": "003_bad",
                "status": "error",
                "metrics": {"error": "KeyError: id"},
                "script": TEMPLATE + "X['id'] = X.id\n",
            },
            _ok(
                "004_ratio_bins",
                0.79,
                "Bins <age> on top of 002",
                script=TEMPLATE + "X['ratio'] = X.a / X.b\nX['bins'] = cut(X.age)\n",
                ensemble={
                    "score": 0.84,
                    "size": 2,
                    "weights": {"001_baseline": 1, "002_ratio": 3},
                },
            ),
        ],
        metric="roc_auc",
        greater_is_better=True,
        max_iterations=4,
    )


def test__facts__scores_changes_counts_and_the_final_ensemble(tmp_path: Path) -> None:
    facts = build_facts(_churn(tmp_path), task="classification")
    by_id = {e["id"]: e for e in facts["experiments"]}

    assert facts["metric"]["name"] == "ROC AUC"
    assert facts["baseline"]["score_text"] == "0.8000"
    assert (
        facts["best"]["id"] == "002_ratio"
        and facts["best"]["change_text"] == "+0.0200 (2.5% better)"
    )
    assert facts["final"]["kind"] == "ensemble"
    assert facts["final"]["score_text"] == "0.8400"
    assert facts["final"]["change_text"] == "+0.0400 (5.0% better)"
    assert [(m["id"], m["share_text"]) for m in facts["final"]["members"]] == [
        ("002_ratio", "75%"),
        ("001_baseline", "25%"),
    ]
    assert facts["counts"] == {
        "experiments": 4,
        "better": 1,
        "not_better": 1,
        "failed": 1,
    }
    assert by_id["003_bad"]["score_text"] == "failed"
    assert by_id["003_bad"]["error"] == "KeyError: id"
    assert by_id["004_ratio_bins"]["change_text"] == "-0.0100 (1.3% worse)"
    assert by_id["002_ratio"]["new_best"] and not by_id["004_ratio_bins"]["new_best"]


def test__facts__diff_is_against_the_closest_earlier_script(tmp_path: Path) -> None:
    facts = build_facts(_churn(tmp_path))
    diff = {e["id"]: e["diff"] for e in facts["experiments"]}

    assert diff["001_baseline"] is None
    # The template and 001_baseline's script are the same: the oldest wins.
    assert diff["002_ratio"]["against"] == "baseline"
    assert diff["004_ratio_bins"]["against"] == "002_ratio"
    assert diff["004_ratio_bins"]["added"] == 1
    assert diff["004_ratio_bins"]["removed"] == 0
    assert "+X['bins'] = cut(X.age)" in diff["004_ratio_bins"]["lines"]


def test__facts__failed_first_run__first_scored_run_is_the_baseline(
    tmp_path: Path,
) -> None:
    session = _session(
        tmp_path,
        [
            {
                "name": "001_baseline",
                "status": "error",
                "metrics": {"error": "timeout"},
            },
            _ok("002_ratio", 0.80, "Adds a ratio"),
            _ok("003_bins", 0.84, "Bins age"),
        ],
        metric="roc_auc",
        greater_is_better=True,
    )

    facts = build_facts(session)

    assert facts["baseline"]["id"] == "002_ratio"
    assert facts["final"]["kind"] == "experiment"
    assert facts["final"]["change_text"] == "+0.0400 (5.0% better)"


def test__facts__lower_is_better__the_difference_keeps_its_sign(tmp_path: Path) -> None:
    session = _session(
        tmp_path,
        [_ok("001_baseline", 10.0, "Baseline"), _ok("002_logs", 9.0, "Logs")],
        metric="rmse",
        greater_is_better=False,
    )

    facts = build_facts(session, task="regression")

    assert (
        facts["best"]["id"] == "002_logs"
        and facts["best"]["change_text"] == "-1.00 (10.0% better)"
    )
    assert facts["metric"]["direction"] == "lower is better"


def _oof(session: Path, name: str, p1: list[list[float]]) -> None:
    """An experiment's saved out-of-fold chances of class 1, one list per repeat."""
    stack = np.array(p1)
    np.save(session / name / "oof_probas.npy", np.stack([1 - stack, stack], axis=2))
    np.save(session / name / "oof_indices.npy", np.arange(stack.shape[1]))


def test__facts__diagnostics_from_the_final_ensembles_members(tmp_path: Path) -> None:
    session = _churn(tmp_path)
    y = np.array([0, 1, 1, 0, 1, 0])
    (session.parent / "train.csv").write_text(
        "a,target\n" + "".join(f"{i},{v}\n" for i, v in enumerate(y))
    )
    # The ensemble: 001_baseline 25%, 002_ratio 75%; two repeats each, averaged.
    _oof(session, "001_baseline", [[0.1, 0.9, 0.3, 0.6, 0.8, 0.2]] * 2)
    _oof(
        session,
        "002_ratio",
        [[0.0, 1.0, 0.4, 0.5, 0.9, 0.1], [0.2, 0.8, 0.4, 0.7, 0.7, 0.3]],
    )

    facts = build_facts(session, task="classification")
    d = facts["diagnostics"]

    assert facts["rows"] == 6 and facts["columns"] == 1
    assert d["kind"] == "binary" and d["positive"] == "1" and d["source"] == "ensemble"
    # Row 3: 0.25 * 0.3 + 0.75 * 0.4 = 0.375 -> predicted 0 although it is 1.
    assert (d["tp"], d["fn"], d["fp"], d["tn"]) == (2, 1, 1, 2)
    assert d["caught_text"] == "67%" and d["right_text"] == "67%"
    assert sum(b["rows"] for b in d["calibration"]) == 6


def test__facts__y_given__train_csv_not_read(tmp_path: Path) -> None:
    session = _churn(tmp_path)
    _oof(session, "001_baseline", [[0.9, 0.1]])
    _oof(session, "002_ratio", [[0.8, 0.3]])

    facts = build_facts(session, task="classification", y=np.array([1, 0]))

    assert facts["rows"] == 2 and facts["diagnostics"]["tp"] == 1


def test__facts__excluded_best_and_no_ensemble__the_model_autofit_built(
    tmp_path: Path,
) -> None:
    from autofit import steering

    session = _churn(tmp_path)
    steering.write_control(
        session.parent, ensemble={"pin": [], "exclude": ["002_ratio"]}
    )

    facts = build_facts(session, use_ensemble=False)

    # The best experiment is still 002, but the saved model retrains 001.
    assert facts["best"]["id"] == "002_ratio"
    assert facts["final"]["kind"] == "experiment"
    assert facts["final"]["members"][0]["id"] == "001_baseline"


def test__facts__final_model_json__names_the_final_model(tmp_path: Path) -> None:
    session = _churn(tmp_path)
    (session / "final_model.json").write_text(
        json.dumps({"best": "002_ratio", "weights": None, "score": None})
    )

    facts = build_facts(session)

    assert facts["final"]["kind"] == "experiment"
    assert facts["final"]["score_text"] == "0.8200"


def test__facts__a_script_outside_the_session__not_read(tmp_path: Path) -> None:
    session = _churn(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "train.py").write_text("SECRET = 1\n")
    records = (session / "experiments.jsonl").read_text().splitlines()
    moved = json.loads(records[1])
    moved["dir"] = str(outside)
    records[1] = json.dumps(moved)
    (session / "experiments.jsonl").write_text("\n".join(records) + "\n")

    facts = build_facts(session)

    assert facts["experiments"][1]["diff"] is None
    assert "SECRET" not in json.dumps(facts)


def _good_text(facts: dict) -> dict:
    return {
        "summary": [
            "The baseline scored 0.8000. The best experiment, 002_ratio, scored "
            "0.8200, +0.0200 (2.5% better).",
            "The final ensemble scored 0.8400, 5.0% better; 002_ratio holds 75% of it.",
        ],
        "groups": [
            {
                "title": "Ratios",
                "line": "Divide one column by another.",
                "experiments": ["002_ratio", "004_ratio_bins"],
            },
            {"title": "Ids", "line": "Use the id column.", "experiments": ["003_bad"]},
        ],
    }


def test__check_text__good_text_passes(tmp_path: Path) -> None:
    facts = build_facts(_churn(tmp_path))

    assert check_text(_good_text(facts), facts) == []


def test__check_text__computed_numbers_judging_words_and_groups_fail(
    tmp_path: Path,
) -> None:
    facts = build_facts(_churn(tmp_path))
    text = _good_text(facts)
    text["summary"][0] += " That is 0.0300 more, a significant gain."
    text["groups"][1]["experiments"] = ["002_ratio"]

    problems = check_text(text, facts)

    assert any("numbers not in the facts: 0.03" in p for p in problems)
    assert any("judge" in p and "significant" in p for p in problems)
    assert any("in no group: 003_bad" in p for p in problems)
    assert any("more than one group: 002_ratio" in p for p in problems)


def test__check_text__a_flipped_sign_or_a_changed_unit_fails(tmp_path: Path) -> None:
    facts = build_facts(_churn(tmp_path))
    flipped = _good_text(facts)
    flipped["summary"][1] = "The final ensemble scored 0.8400 (-5.0%)."
    unit = _good_text(facts)
    unit["summary"][1] = "The final ensemble scored 0.84%."
    unsigned = _good_text(facts)
    unsigned["summary"][1] = "The final ensemble scored 0.84, 5% better."

    dropped = _good_text(facts)
    dropped["summary"][0] = "004_ratio_bins scored 0.7900, a change of 1.3%."
    turned = _good_text(facts)
    turned["summary"][0] = "004_ratio_bins scored 0.7900, 1.3% better."
    worse = _good_text(facts)
    worse["summary"][0] = "004_ratio_bins scored 0.7900, 1.3% worse."

    assert any("-5%" in p for p in check_text(flipped, facts))
    assert any("0.84%" in p for p in check_text(unit, facts))
    assert check_text(unsigned, facts) == []
    # A minus is never dropped: the fact is 1.3% worse.
    assert any("1.3%" in p for p in check_text(dropped, facts))
    assert any("+1.3%" in p for p in check_text(turned, facts))
    assert check_text(worse, facts) == []
    signed = _good_text(facts)
    signed["summary"][1] = "The final ensemble scored 0.8400, +5.0% worse."
    assert any("+5.0% worse" in p for p in check_text(signed, facts))


def test__check_text__lower_is_better__a_difference_keeps_its_sign_unless_better(
    tmp_path: Path,
) -> None:
    session = _session(
        tmp_path,
        [
            _ok("001_baseline", 10.0, "Baseline"),
            _ok("002_logs", 9.0, "Logs"),
            _ok("003_bins", 12.7, "Bins"),
        ],
        metric="rmse",
        greater_is_better=False,
    )
    facts = build_facts(session, task="regression")

    def summary(line: str) -> dict:
        return {
            "summary": [line],
            "groups": [
                {
                    "title": "All",
                    "line": "Two ideas.",
                    "experiments": ["002_logs", "003_bins"],
                }
            ],
        }

    # 002 is -1.00 (10.0% better): "fell by 1.00" is right.
    assert check_text(summary("002_logs lowered the RMSE by 1.00."), facts) == []
    # 003 is +2.70 (27.0% worse): a bare 2.70 would read as a gain.
    flipped = summary("003_bins scored 12.70, an RMSE 2.70 better than 10.00.")
    assert any("not in the facts: 2.7" in p for p in check_text(flipped, facts))
    assert check_text(summary("003_bins raised the RMSE by +2.70."), facts) == []


def test__check_text__a_judging_word_fails_even_from_a_description(
    tmp_path: Path,
) -> None:
    facts = build_facts(_churn(tmp_path))
    facts["experiments"][1]["description"] = "A small change with a significant gain"
    text = _good_text(facts)
    text["groups"][0]["line"] = "A significant gain."

    assert any("significant" in p for p in check_text(text, facts))


def test__check_text__a_hyphenated_compound__not_a_judging_word(
    tmp_path: Path,
) -> None:
    facts = build_facts(_churn(tmp_path))
    compound = _good_text(facts)
    compound["groups"][0]["line"] = "Mark small-value columns as categories."
    judged = _good_text(facts)
    judged["summary"][1] += " That gain is small but real."

    assert check_text(compound, facts) == []
    assert any("judge" in p and "small" in p for p in check_text(judged, facts))


def test__numbers_in__sign_and_unit_kept_precision_not() -> None:
    assert numbers_in("+2.50% of 7,043 rows, 009_x, v2 and −1.5") == {
        "+2.5%",
        "7043",
        "9",
        "-1.5",
    }


def test__write_text__model_text_that_passes__used_with_its_cost(
    tmp_path: Path,
) -> None:
    facts = build_facts(_churn(tmp_path))
    calls = []

    def complete(
        system: str, prompt: str, model: str, timeout: float
    ) -> tuple[str, float]:
        calls.append(prompt)
        return "```json\n" + json.dumps(_good_text(facts)) + "\n```", 0.03

    text = write_text(facts, model="claude-sonnet-5-5", complete=complete)

    assert text["source"] == "llm" and text["model"] == "claude-sonnet-5-5"
    assert text["cost_usd"] == pytest.approx(0.03) and len(calls) == 1
    assert text["numbers_checked"] > 0
    # The facts reach the model fenced, and with no rows of data.
    assert "<data-" in calls[0] and "002_ratio" in calls[0]


def test__write_text__fails_the_check_twice__template_with_the_reason(
    tmp_path: Path,
) -> None:
    facts = build_facts(_churn(tmp_path))
    bad = _good_text(facts)
    bad["summary"] = ["A promising result: 0.9999."]
    prompts = []

    def complete(
        system: str, prompt: str, model: str, timeout: float
    ) -> tuple[str, float]:
        prompts.append(prompt)
        return json.dumps(bad), 0.01

    text = write_text(facts, model="claude-sonnet-5-5", complete=complete)

    assert text["source"] == "template" and len(prompts) == 2
    assert "could not be used" in prompts[1] and "0.9999" in prompts[1]
    assert "did not pass the check" in text["note"]
    assert text["cost_usd"] == pytest.approx(0.02)
    assert [g["title"] for g in text["groups"]] == [
        "Better than the baseline",
        "Not better than the baseline",
        "Failed",
    ]


def test__write_text__model_cannot_be_called__template(tmp_path: Path) -> None:
    facts = build_facts(_churn(tmp_path))

    def complete(
        system: str, prompt: str, model: str, timeout: float
    ) -> tuple[str, float]:
        raise RuntimeError("claude not found")

    text = write_text(facts, model="claude-sonnet-5-5", complete=complete)

    assert text["source"] == "template" and "claude not found" in text["note"]


def test__write_text__a_reply_of_the_wrong_shape__retried_then_template(
    tmp_path: Path,
) -> None:
    facts = build_facts(_churn(tmp_path))
    replies = [json.dumps({"summary": 42, "groups": "x"}), "not json at all"]

    def complete(
        system: str, prompt: str, model: str, timeout: float
    ) -> tuple[str, float]:
        return replies.pop(0), 0.0

    text = write_text(facts, model="m", complete=complete)

    assert text["source"] == "template" and replies == []
    assert "not a JSON object" in text["note"]


def test__write_text__the_deadline_covers_the_retry(tmp_path: Path) -> None:
    import time

    facts = build_facts(_churn(tmp_path))
    timeouts = []

    def complete(
        system: str, prompt: str, model: str, timeout: float
    ) -> tuple[str, float]:
        timeouts.append(timeout)
        time.sleep(0.6)
        return "{}", 0.0

    text = write_text(facts, model="m", complete=complete, deadline_s=1.5)

    assert len(timeouts) == 1 and timeouts[0] <= 1.5
    assert "no time left" in text["note"]


def test__add_text__the_saved_page_gets_the_models_text(tmp_path: Path) -> None:
    session = _churn(tmp_path)
    out = tmp_path / "project" / "autofit-report-ab12cd.html"
    save_report(session, out)
    facts = json.loads((session / "report_facts.json").read_text())

    def complete(
        system: str, prompt: str, model: str, timeout: float
    ) -> tuple[str, float]:
        return json.dumps(_good_text(facts)), 0.02

    text = add_text(session, out, model="claude-sonnet-5-5", complete=complete)

    saved = json.loads((session / "report_facts.json").read_text())
    assert text["source"] == "llm" and saved["text"]["source"] == "llm"
    assert "written by claude-sonnet-5-5" in out.read_text()
    assert saved["text"]["groups"][0]["tried"] == 2


def test__report_model_id__any_model_of_an_agent_not_only_the_loops() -> None:
    from autofit.core.report_text import report_model_id

    assert report_model_id("claude-sonnet-5-5") == "claude-sonnet-5-5"
    assert report_model_id("anthropic/claude-haiku-5-5") == "claude-haiku-5-5"
    assert report_model_id("openai/gpt-6-luna") == "gpt-6-luna"
    assert report_model_id("codex") == "gpt-6.3-astra"
    assert report_model_id("GPT-6.3-Astra") == "gpt-6.3-astra"
    assert report_model_id("opus") == "claude-opus-5-6"
    assert report_model_id("antigravity") == "gemini-4-neon"
    assert report_model_id("google/gemini-3.8-flash-high") == "gemini-3.8-flash-high"
    with pytest.raises(ValueError, match="no agent runs 'llama-4'"):
        report_model_id("llama-4")


def test__render_html__sections_and_agent_text_escaped(tmp_path: Path) -> None:
    facts = build_facts(_churn(tmp_path), labels={"session_id": "ab12cd"})
    facts["text"] = write_text(facts, model=None)

    page = render_html(facts)

    assert page.startswith("<!doctype html>") and "<script" not in page
    assert "data:image/png;base64," in page
    for heading in (
        "What happened",
        "Every experiment, in the order it ran",
        "The final ensemble",
        "What the agent tried",
        "Use the model",
    ):
        assert heading in page
    assert "Bins &lt;age&gt; on top of 002" in page
    assert "against 002_ratio, the script it started from" in page
    assert "autofit predict -s ab12cd" in page
    assert "template text" in page


def test__scores_chart__a_far_worse_run_is_pinned_to_the_edge() -> None:
    points = [
        {"number": i + 1, "score": s, "label": f"{i + 1}"}
        for i, s in enumerate([0.890, 0.891, 0.889, 0.892, 0.850, 0.893])
    ]

    svg = scores_chart(points, baseline=0.890, final=0.895)

    # Its score is printed by its marker, and the axis does not reach down to it.
    assert ">0.8500</text>" in svg
    assert not any(f">0.85{d}" in svg for d in range(1, 10))


def test__save_report__page_and_facts__no_markdown(tmp_path: Path) -> None:
    session = _churn(tmp_path)
    out = tmp_path / "project" / "autofit-report-ab12cd.md"  # an old session's path

    path = save_report(session, out, text_model=None)

    assert path == out.with_suffix(".html") and path.is_file()
    assert not out.exists() and not (session / "report.md").exists()
    assert (session / "report.html").read_text() == path.read_text()
    facts = json.loads((session / "report_facts.json").read_text())
    assert facts["text"]["source"] == "template"
    assert facts["final"]["score_text"] == "0.8400"


def test__change_text__difference_in_units_then_percent_better_or_worse() -> None:
    assert change_text(0.82, 0.80, True) == "+0.0200 (2.5% better)"
    # The difference keeps its sign: an RMSE that drops is better.
    assert change_text(9.0, 10.0, False) == "-1.00 (10.0% better)"
    assert change_text(11.0, 10.0, False) == "+1.00 (10.0% worse)"
    assert change_text(0.80, 0.80, True) == "±0.0000 (±0.00%)"
    # Under 1%, two decimals: a small gain on a large MAE is not "no change".
    assert change_text(1102.98, 1103.53, False) == "-0.55 (0.05% better)"
    assert change_text(0.6836, 0.6828, True) == "+0.0008 (0.12% better)"
    assert change_text(1.01, 1.0, False) == "+0.0100 (1.0% worse)"
    assert change_text(None, 0.80, True) == ""
    # A change too small for the usual decimals gets more, never a ±0.
    assert change_text(0.50004, 0.5, True) == "+0.00004 (0.01% better)"
    assert change_text(14.996, 15.0, False) == "-0.004 (0.03% better)"
    # A baseline of 0 has no percent; the difference and its direction remain.
    assert change_text(0.5, 0.0, True) == "+0.5000 (better)"
    assert change_text(0.5, 0.0, False) == "+0.5000 (worse)"
    assert change_text(0.0, 0.0, True) == "±0.0000"


def test__numbers_in__better_or_worse_is_the_sign_of_a_percent() -> None:
    assert numbers_in("2.5% better, 1.3% worse, 4% of rows") == {"+2.5%", "-1.3%", "4%"}
    # A sign that says the opposite of its word matches no fact.
    assert numbers_in("+2.5% worse") == {"+2.5% worse"}
    assert numbers_in("+2.5% better, −1.3% worse") == {"+2.5%", "-1.3%"}


def test__facts__user_chose_single_model__final_is_the_best_alone(
    tmp_path: Path,
) -> None:
    from autofit import steering

    session = _churn(tmp_path)
    steering.write_control(session.parent, ensemble={"single": True})

    facts = build_facts(session)
    facts["text"] = write_text(facts, model=None)
    page = render_html(facts)
    ensemble_page = render_html(
        {**build_facts(_churn(tmp_path / "e")), "text": facts["text"]}
    )

    assert facts["final"]["kind"] == "experiment"
    assert facts["final"]["members"][0]["id"] == "002_ratio"
    # No experiment is marked as a member, so the legend names no such mark.
    assert "in the final ensemble" not in page
    assert "in the final ensemble" in ensemble_page
