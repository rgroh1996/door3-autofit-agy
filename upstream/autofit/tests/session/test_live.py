"""The live page: a snapshot of a running session as one HTML file."""

import json
import os
from pathlib import Path

from autofit import steering
from autofit.session.host import Host
from autofit.session.live import render_live
from autofit.session.progress import build_progress


def _work(tmp_path: Path) -> Path:
    work = tmp_path / "work"
    session = work / "experiments_x"
    session.mkdir(parents=True)
    (session / "_budget.json").write_text(
        json.dumps(
            {"metric": "roc_auc", "greater_is_better": True, "max_iterations": 6}
        )
    )
    rows = [
        ("001_baseline", 0.80, "Baseline", None),
        ("002_ratio", 0.82, "Adds a <ratio>", {"001_baseline": 1, "002_ratio": 3}),
        ("003_bins", None, "Bins age", None),
    ]
    with (session / "experiments.jsonl").open("w") as f:
        for name, score, description, weights in rows:
            d = session / name
            d.mkdir()
            record = {
                "name": name,
                "status": "success" if score is not None else "error",
                "metrics": {"score": score} if score is not None else {"error": "boom"},
                "description": description,
                "dir": str(d),
            }
            if weights:
                record["ensemble"] = {"score": 0.84, "weights": weights}
                record["metrics"]["score_ensemble"] = 0.84
            f.write(json.dumps(record) + "\n")
    return work


def test__write_live__pending_diff_tracks_edits_and_resubmission(
    tmp_path: Path,
) -> None:
    work = _work(tmp_path)
    (work / "train.py").write_text("feature = 0\n")
    script = work / "experiments_x" / "004_logs" / "train.py"
    script.parent.mkdir()
    script.write_text("feature = 1\n")
    request = work / steering.PENDING_DIR / "004_logs.json"
    request.parent.mkdir()
    entry = {**steering.describe(script), "pid": os.getpid()}
    steering.write_json(request, {**entry, "ts": 1})

    host = Host(tmp_path, "ab12cd")
    host.state = "fitting"
    with host.events_log:
        host.write_live()
        page = tmp_path / "autofit-live-ab12cd.html"
        assert "+feature = 1" in page.read_text()

        script.write_text("feature = 2\n")
        os.utime(script, (100, 100))
        host.write_live()
        assert "+feature = 2" in page.read_text()

        # A revision can return under the same name between watcher polls.
        request.unlink()
        script.write_text("feature = 3\n")
        steering.write_json(request, {**entry, "ts": 2})
        host.write_live()
        assert "+feature = 3" in page.read_text()

        os.utime(page, (100, 100))
        host.write_live()
        assert page.stat().st_mtime == 100


def test__write_live__logged_diff_appears_when_both_scripts_exist(
    tmp_path: Path,
) -> None:
    work = _work(tmp_path)
    host = Host(tmp_path, "ab12cd")
    host.state = "fitting"
    with host.events_log:
        host.write_live()
        page = tmp_path / "autofit-live-ab12cd.html"
        assert "View diff" not in page.read_text()

        script = work / "experiments_x" / "002_ratio" / "train.py"
        script.write_text("feature = 2\n")
        (work / "train.py").write_text("feature = 1\n")
        host.write_live()
        assert "+feature = 2" in page.read_text()

        (work / "train.py").unlink()
        host.write_live()
        assert "View diff" not in page.read_text()


def test__render_live__fitting__refreshes_and_shows_what_runs(tmp_path: Path) -> None:
    progress = build_progress(_work(tmp_path), session_id="ab12cd", phase="agent")

    page = render_live(
        progress,
        state="fitting",
        running=[{"experiment": "004_logs", "description": "Logs of charges", "ts": 1}],
        pending=[],
        paused=False,
        agent_account="api_key",
        labels={"data": "churn.csv"},
    )

    assert '<meta http-equiv="refresh" content="5">' in page
    # The agent's spend is an estimate until its turn ends.
    assert "Claude; an estimate, low until the round ends" in page
    assert '<b class="mono">~$0.00</b>' in page
    assert "<script" not in page and "Adds a &lt;ratio&gt;" in page
    assert "004_logs" in page and "Logs of charges" in page
    assert "Steer it" not in page and "autofit steer" not in page
    assert "data:image/png;base64," in page
    assert "2.5% better" in page and "new best when it ran" in page
    assert "in the ensemble" in page and "75%" in page
    assert page.index("Bins age") < page.index("Adds a &lt;ratio&gt;")  # newest first


def test__render_live__waiting__decision_in_chat(tmp_path: Path) -> None:
    progress = build_progress(_work(tmp_path), session_id="ab12cd", phase="agent")

    page = render_live(
        progress,
        state="fitting",
        running=[],
        pending=[{"experiment": "004_logs", "description": "Logs of charges"}],
        paused=False,
        agent_account=None,
    )

    assert "Waits for your decision" in page and "approve or skip" in page
    assert "autofit approve" not in page and "/af " not in page
    assert "waiting for you" in page


def test__render_live__diffs_for_logged_running_and_waiting_scripts(
    tmp_path: Path,
) -> None:
    work = _work(tmp_path)
    session = work / "experiments_x"
    (work / "train.py").write_text("feature = 0\n")
    (session / "002_ratio" / "train.py").write_text("feature = '<ratio>'\n")
    for name in ("004_logs", "005_days"):
        folder = session / name
        folder.mkdir()
        (folder / "train.py").write_text(
            f"feature = '{name}'\nevaluate(\n    based_on='002_ratio',\n)\n"
        )

    page = render_live(
        build_progress(work, session_id="ab12cd", phase="agent"),
        state="fitting",
        running=[{"experiment": "004_logs"}],
        pending=[{"experiment": "005_days"}],
        paused=False,
        agent_account=None,
    )

    assert page.count("View diff") == 3
    assert page.count("against 002_ratio") == 2
    assert "+feature = &#x27;&lt;ratio&gt;&#x27;" in page
    assert "<ratio>" not in page
    assert "details[open]" in page and "location.reload()" in page


def test__render_live__unreadable_script__other_diffs_still_render(
    tmp_path: Path,
) -> None:
    work = _work(tmp_path)
    session = work / "experiments_x"
    (work / "train.py").write_text("feature = 0\n")
    (session / "002_ratio" / "train.py").write_bytes(b"\xff")
    (session / "003_bins" / "train.py").write_text(
        "feature = 1\nevaluate(\n    based_on='002_ratio',\n)\n"
    )

    page = render_live(
        build_progress(work, session_id="ab12cd", phase="done"),
        state="fitted",
        running=[],
        pending=[],
        paused=False,
        agent_account=None,
    )

    assert "The session has ended" in page and "Adds a &lt;ratio&gt;" in page
    assert page.count("View diff") == 1
    assert "against baseline" in page and "+feature = 1" in page


def test__render_live__claude_plan__spend_at_api_prices(tmp_path: Path) -> None:
    progress = build_progress(_work(tmp_path), session_id="ab12cd", phase="agent")

    def page(state: str) -> str:
        return render_live(
            progress,
            state=state,
            running=[],
            pending=[],
            paused=False,
            agent_account="plan",
        )

    running, done = page("fitting"), page("fitted")

    assert "Claude at API prices; an estimate, low until the round ends" in running
    assert "Claude at API prices; counts toward your plan" in done
    assert '<b class="mono">$0.00</b>' in done  # Claude Code's own figure by then
    assert "Claude, writing experiments" not in running + done


def test__render_live__done__no_refresh_and_links_the_report(tmp_path: Path) -> None:
    progress = build_progress(_work(tmp_path), session_id="ab12cd", phase="done")

    page = render_live(
        progress,
        state="fitted",
        running=[],
        pending=[],
        paused=False,
        agent_account=None,
        report="/somewhere/autofit-report-ab12cd.html",
    )

    assert "refresh" not in page.split("</head>")[0]
    assert 'href="autofit-report-ab12cd.html"' in page
    assert "Steer it" not in page and "autofit steer" not in page
